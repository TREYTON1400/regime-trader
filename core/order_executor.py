"""
order_executor.py
Handles protected order submission, retry reconciliation with protected
cancellation, and local trailing-stop bookkeeping. Legacy submission, close,
liquidation and raw cancellation routes are retired and refuse.
All orders must be pre-approved by RiskManager before reaching this module.
"""

import contextlib
import logging
import math
import re
import threading
import decimal
from decimal import Decimal
import time
import types
import uuid
from dataclasses import dataclass, field, replace as _dc_replace
from datetime import date, datetime, timezone
from enum import Enum
from typing import Callable, NamedTuple, Optional

from alpaca.trading.requests import (
    LimitOrderRequest,
    MarketOrderRequest,
    StopLossRequest,
    TakeProfitRequest,
)
from alpaca.trading.enums import OrderSide as alpaca_OrderSide
from alpaca.trading.enums import OrderClass, TimeInForce

from core.alpaca_client import AlpacaClient, OrderLookupOutcome
# F17 SLICE B. THREE SYMBOLS, AND DELIBERATELY NOT A FOURTH. The adapter
# must build a `CancelTargetLookup` carrying a `CancelTargetDisposition`,
# and the outcome handler must branch on `CancelDisposition`; nothing else
# from that module is named here. `CancelBoundary` itself is absent because
# this module must never construct one, and `CancelOutcome` is absent
# because an annotation is not worth a runtime name in a census the whole
# architecture depends on -- the helper's return is annotated `object`.
from core.cancel_boundary import (
    CancelDisposition,
    CancelTargetDisposition,
    CancelTargetLookup,
)
from core.data_freshness import (
    InvalidQuoteError,
    StaleMarketDataError,
    StaleQuoteError,
    StaleRegimeError,
    assert_market_data_asof_fresh,
    assert_quote_usable,
    assert_regime_fresh,
)
from core.mutation_journal_record import (
    CancelJournalState,
    JournalOrderType,
    JournalSide,
    JournalState,
    JournalTimeInForce,
    Observation,
)
from core.mutation_journal_session import JournalSession
from core.order_intent import (
    IntentKind,
    OrderIntent,
    OrderIntentError,
    new_intent,
)
# F12 S4: the pure decision core (Decimal arithmetic, held bounds) and the
# S3 bracketed-observation module. The executor builds ONE snapshot source,
# inside its reduction factory, from its own client and a binding derived
# from its own submission boundary.
from core import portfolio_decision as pdc
from core import portfolio_snapshot as _f12_snapshot
from core.quantity_policy import (
    QuantityPolicyError,
    assess_quantity,
)
from core.risk_manager import DecisionAction
from core.spread_policy import SpreadPolicyError
from core.symbol_policy import (
    SymbolPolicyError,
    broker_symbol as _broker_symbol,
    canonical_symbol_map,
)


logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------

class DryRunMutationError(RuntimeError):
    """
    A broker mutation was attempted through OrderExecutor while the executor
    was constructed with dry_run=True.

    This is a *backstop*, not the normal dry-run mechanism. Correctly written
    callers check their own dry-run state and skip the executor call entirely
    (see the `if not self._dry_run:` guards in core/orchestrator.py), so this
    error should never be raised in working code. When it is raised, a caller
    forgot its guard and the executor refused the mutation on its behalf.

    Deliberately a dedicated type rather than a generic ValueError/RuntimeError
    so callers can distinguish "refused because we are simulating" from a real
    broker failure, exactly as ModelProvenanceError is separable from artifact
    corruption.
    """


class RetryPreflightRefusal(Exception):
    """
    A protected retry must NOT be sent, decided after lease admission.

    RAISED FROM INSIDE THE LEASE AND BEFORE THE FIRST DURABLE BYTE. The only
    thing that currently raises it is the market SELL retry's final position
    revalidation: the quantity was clamped against a position read before this
    retry queued for the mutation lease, and by the time it was admitted that
    position may be gone. Refusing there means no PREPARED record, no permit
    spent, no broker call, and authority untouched -- nothing was attempted,
    so the venue state is not in doubt.

    IT IS NOT A BROKER FAILURE and must never be reported as one. The caller
    converts it into the same refusal `FillResult` the pre-lease clamp
    produces, because to everything outside this class it IS that refusal,
    only decided later and against fresher evidence.
    """

    def __init__(self, reason: str, detail: str):
        super().__init__(detail)
        #: Short machine-readable tag, carried into the caller's message.
        self.reason = reason
        #: Operator-facing sentence, already logged by whatever raised this.
        self.detail = detail


# --- D8 lifecycle: ordinary-admission signal (OD-PS1) and gate (L2). -------
class OrdinaryMutationClosedError(RetryPreflightRefusal):
    """Ordinary admission is closed for shutdown."""

    def __init__(self, scope: str):
        super().__init__(
            "ordinary_mutation_closed",
            "ordinary mutation admission is closed for shutdown (%s); "
            "nothing was written and nothing was sent" % scope)
        self.scope = scope


class OrdinaryAdmissionSignal:
    """Lock-free pre-close signal; one plain attribute."""
    __slots__ = ("closing",)

    def __init__(self) -> None:
        self.closing = False


class _FlowTicket:
    """Identity object; constructed only by the gate."""
    __slots__ = ("thread_ident",)


class _OrdinaryAdmissionGate:
    """`_cond` wraps L2, a non-reentrant leaf lock."""

    def __init__(self, signal: OrdinaryAdmissionSignal) -> None:
        self._cond = threading.Condition(threading.Lock())   # L2
        self._open = True
        self._signal = signal
        self._active = set()

    def _admitting_locked(self) -> bool:
        return self._open and self._signal.closing is False

    @contextlib.contextmanager
    def enter_flow(self):
        ticket = _FlowTicket()
        ticket.thread_ident = threading.get_ident()
        with self._cond:
            if not self._admitting_locked():
                raise OrdinaryMutationClosedError("flow")
            self._active.add(ticket)
        try:
            yield ticket
        finally:
            with self._cond:
                self._active.discard(ticket)
                self._cond.notify_all()

    def require_mutation_open(self, kind: str) -> None:
        with self._cond:
            if not self._admitting_locked():
                raise OrdinaryMutationClosedError(kind)

    def require_cancel_admissible(self, ticket) -> None:
        """C-1. Admitted while admission is
        open; after closure ONLY with a live ticket of the calling thread."""
        with self._cond:
            if self._admitting_locked():
                return
            if (ticket is not None and ticket in self._active
                    and ticket.thread_ident == threading.get_ident()):
                return
        raise OrdinaryMutationClosedError("cancel_outside_admitted_flow")

    def close(self) -> None:
        self._signal.closing = True
        with self._cond:
            self._open = False

    def flows_active(self) -> int:
        with self._cond:
            return len(self._active)

    def wait_drained(self, timeout: float) -> bool:
        """Wait under L2 (released while waiting) until
        no admitted flow remains, at most `timeout` seconds."""
        with self._cond:
            return self._cond.wait_for(lambda: not self._active,
                                       timeout=max(0.0, float(timeout)))


class LegacyLiquidationRefused(RuntimeError):
    """
    The retired executor bulk-liquidation wrapper was called. Nothing was
    sent: bulk liquidation goes only through the protected boundary.
    """


class LegacySubmissionRefused(RuntimeError):
    """
    A retired legacy submission route was called (bracket, backward-compat
    market or limit order, rebalance, or per-position close). Nothing was
    sent: new orders go only through the protected `submit_order` path.
    """


class LegacyBulkCancellationRefused(RuntimeError):
    """
    A retired unjournalled bulk-cancellation route was called (D8-A).
    Nothing was sent and no local order record was changed: there is no
    protected bulk cancellation yet, so these routes refuse rather than
    issue an unrecorded `DELETE /orders`.
    """


class LegacyCancellationRefused(RuntimeError):
    """
    A retired raw individual-cancellation route was called. Nothing was
    sent: an individual cancellation goes only through the protected
    exact-target `CancelBoundary`, which needs a provenance and identity
    contract these routes never received.
    """


class ProtectedSubmissionError(RuntimeError):
    """
    The protected submission path refused, or could not be trusted (F17-6).

    NOT A BROKER FAILURE. Every reason this is raised is a fact about THIS
    process -- a missing mutation capability, a client that did not resolve
    to PAPER, or an outcome state the integration does not recognise. A
    genuine broker rejection or timeout arrives as a `SubmissionOutcome`
    instead, and is reported through the executor's ordinary failure path so
    that callers see the same `FillResult` they have always seen.

    Deliberately distinct from `DryRunMutationError` for the same reason
    that type exists: "refused because this process may not mutate" and
    "refused because we are simulating" are different operator situations
    and must not be collapsed into one.
    """


#: Reason strings passed to `MutationAuthority.revoke`. CONSTANTS, NOT
#: f-strings: `revoke()` converts its diagnostics while holding the
#: authority's state lock, so every argument must be a value this repository
#: built and whose conversion cannot re-enter the lease manager. Interpolating
#: a broker payload here would hand that lock a caller-controlled `__str__`.
REVOKE_REASON_AMBIGUOUS = (
    "a broker submission returned an ambiguous outcome; the order may or may "
    "not have been applied at the venue"
)
REVOKE_REASON_POST_SEND_DURABILITY = (
    "a broker submission was attempted and the durable outcome could not be "
    "recorded; the journal no longer describes what this process did"
)
REVOKE_REASON_UNRECOGNISED_OUTCOME = (
    "a broker submission returned an outcome state this integration does not "
    "recognise"
)
#: F17 SLICE B. THREE MORE, AND NOT A REUSE OF THE SUBMISSION THREE. The
#: hazards are the same shape but an operator reading the authority's
#: revocation reason must be able to tell a cancellation apart from a
#: submission without consulting anything else -- the recovery for "an order
#: may exist that we did not record" and "an order may still be live that we
#: believed cancelled" are different actions.
REVOKE_REASON_CANCEL_AMBIGUOUS = (
    "a broker cancellation returned an ambiguous outcome; the order may or "
    "may not still be live at the venue"
)
REVOKE_REASON_CANCEL_POST_SEND_DURABILITY = (
    "a broker cancellation was attempted and the durable outcome could not "
    "be recorded; the journal no longer describes what this process did"
)
REVOKE_REASON_CANCEL_UNRECOGNISED_OUTCOME = (
    "a broker cancellation returned an outcome this integration does not "
    "recognise"
)
#: F17 IN-PROCESS OUTSTANDING-TARGET SAFETY. A cancellation was ATTEMPTED
#: and nothing in what came back proved the target dead. THE TRIGGER IS
#: TERMINALITY, NOT THE REQUEST. Whether a DELETE was issued, answered,
#: refused or never sent at all is not the safety question: an order that
#: can still fill is either proven gone or it is not. That is why this is
#: a fourth reason and not a reuse of the ambiguous one -- an operator
#: reading "ambiguous" looks for a DELETE whose fate is unknown, and here
#: the DELETE's fate may be perfectly well known and still irrelevant.
#: What is unknown is whether an order that can still fill is sitting at
#: the venue, and this process must create no exposure that could overlap
#: it. The wording deliberately says "attempt", so it stays true on the
#: no-operation paths where the boundary's own pre-DELETE read ended the
#: operation before any request existed.
REVOKE_REASON_CANCEL_TARGET_UNRESOLVED = (
    "a cancellation attempt did not prove its target order terminal; it "
    "may still fill and no further exposure may be created by this process"
)
#: FULL D8 (C-5 R-11/R-12). THREE MORE, for the shutdown cancellation pass
#: only, so an operator can tell a D8 revocation from an in-flow one.
REVOKE_REASON_D8_POST_SEND_DURABILITY = (
    "a D8 shutdown cancellation was attempted and its durable outcome could "
    "not be recorded; the journal no longer describes what this process did"
)
REVOKE_REASON_D8_AMBIGUOUS = (
    "a D8 shutdown cancellation returned an ambiguous outcome; the order may "
    "or may not still be live at the venue"
)
REVOKE_REASON_D8_UNRECOGNISED_OUTCOME = (
    "a D8 shutdown cancellation returned an outcome this integration does "
    "not recognise"
)
#: F17 RC-1 (RD-2 b). TWO MORE, ONE PER TRIGGER FAMILY. A SUBMITTED order
#: whose state could not be established after its fill timeout (R-1: the
#: post-timeout read failed or answered about a different order, or the
#: initial post-acknowledgement assessment was interrupted), and a RETRY
#: order that did not fill within its timeout (R-2). Neither says
#: "cancelled", "dead" or "filled": the executor has proven none of those,
#: and the order may still execute at the venue. Constants, like the
#: others, so `revoke()` never converts a broker payload.
REVOKE_REASON_SUBMISSION_UNPROVEN = (
    "a submitted order's state could not be established after its fill "
    "timeout; it may still fill and no further exposure may be created by "
    "this process"
)
REVOKE_REASON_RETRY_UNPROVEN = (
    "a retry order did not fill within its timeout and its disposition is "
    "unproven; it may still fill and no further exposure may be created by "
    "this process"
)

#: F17 RC-1 reporting (RD-4, R3 §4.3). Fixed wording carried by
#: `record.error` and the `FillResult` on every unproven exit. It states
#: what this process did and did not do, never what the order became.
_UNPROVEN_REPORT = (
    "mutation authority revoked; no cancellation, retry or resend was "
    "made; the order may still be working or filling"
)
#: Appended when a diagnostic step after revocation failed (R3 O-3). The
#: revocation itself had already happened and cannot be undone.
_DIAGNOSTICS_INCOMPLETE = "authority revoked; diagnostics incomplete"
#: Bound on any single broker-sourced value quoted in diagnostic text.
_DIAGNOSTIC_FIELD_MAX = 64


def _request_enum_value(value: object) -> object:
    """
    The `.value` of a request field, or the field unchanged (F17-6).

    ALPACA AND JOURNAL ENUMS AGREE ON VALUES -- `buy`/`sell`, `day`/`gtc`,
    `market`/`limit` -- which is what lets the journal member be rebuilt from
    the request's own member without a hand-written mapping table. This is a
    TRANSLATION of the object being sent, not a re-derivation of it: the value
    is read off `order_req` and the resulting member is handed straight back to
    the boundary, whose drift check then compares the two. A mapping built from
    the signal instead would be exactly the divergence that check exists to
    catch.

    It tolerates a plain value because request objects are not always alpaca-py
    members in tests; an unusable one fails at the enum constructor, before any
    durable write and before any broker call.
    """
    return getattr(value, "value", value)


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------

class OrderSideLocal(Enum):
    BUY = "buy"
    SELL = "sell"


class OrderStatus(Enum):
    PENDING = "pending"
    SUBMITTED = "submitted"
    PARTIALLY_FILLED = "partially_filled"
    FILLED = "filled"
    CANCELLED = "cancelled"
    EXPIRED = "expired"
    FAILED = "failed"


# ---------------------------------------------------------------------------
# Backward-compat enums / dataclasses expected by core/__init__.py
# ---------------------------------------------------------------------------

class OrderSide(Enum):
    BUY = "buy"
    SELL = "sell"


class OrderType(Enum):
    MARKET = "market"
    LIMIT = "limit"


@dataclass
class OrderResult:
    """Outcome of a single order submission (backward-compat with main.py)."""
    order_id: str
    symbol: str
    side: "OrderSide"
    qty: float
    filled_qty: float
    filled_avg_price: float
    status: str
    error: Optional[str] = None


# ---------------------------------------------------------------------------
# New Phase 5/6 dataclasses
# ---------------------------------------------------------------------------

@dataclass
class OrderRecord:
    """Full internal record of an order throughout its lifecycle."""
    trade_id: str
    symbol: str
    side: str
    order_type: str
    qty: float
    limit_price: Optional[float]
    stop_loss: float
    take_profit: Optional[float]
    submitted_at: datetime
    filled_at: Optional[datetime]
    filled_qty: float
    filled_avg_price: float
    status: OrderStatus
    alpaca_order_id: Optional[str]
    regime_at_entry: str
    confidence_at_entry: float
    risk_decision_id: str
    error: Optional[str] = None
    modifications: list = field(default_factory=list)


@dataclass
class FillResult:
    """Result returned to the caller after submit_order."""
    trade_id: str
    order_record: OrderRecord
    success: bool
    message: str


# ---------------------------------------------------------------------------
# _ALPACA_TERMINAL_STATUSES  — string values returned by alpaca-py
# ---------------------------------------------------------------------------

_FILLED_STATUSES = {"filled"}
_CANCELLED_STATUSES = {"canceled", "cancelled", "expired", "replaced",
                       "done_for_day", "rejected", "stopped", "suspended",
                       "pending_cancel", "pending_replace"}

#: Statuses that mean the order is DEAD -- it cannot fill any further, ever.
#:
#: Deliberately STRICTER than `_CANCELLED_STATUSES` above, and the difference
#: is load-bearing rather than stylistic. That set exists to tell
#: `_poll_for_fill` when to stop waiting, so it reasonably includes
#: `pending_cancel` and `pending_replace`. But an order in `pending_cancel`
#: HAS NOT BEEN CANCELLED YET and can still fill before the cancel lands, and
#: `replaced` hands the remaining quantity to a successor order that may fill.
#: Treating either as terminal is exactly how a retry double-fills.
#:
#: `suspended` is excluded too: it is a venue-side hold, not a cancellation,
#: and an order can resume from it. Every exclusion errs toward NOT retrying,
#: which is the safe direction -- a missed retry costs a fill, a wrong retry
#: costs an unintended position.
#:
#: THE MEMBERSHIP RULE: a status belongs here only if the order cannot
#: produce any unknown future execution. Alpaca documents exactly
#: `canceled`, `expired` and `rejected` (with `filled`, kept separately) as
#: "no further updates will occur for the order"; `cancelled` is a spelling
#: alias Alpaca does not emit. `stopped` and `done_for_day` are NOT dead and
#: were removed: Alpaca defines `stopped` as "a trade is guaranteed for the
#: order ... but has not yet occurred", and `done_for_day` as "will not
#: receive further updates until the next trading day". Both can still
#: execute, so treating either as dead skipped the DELETE and authorised a
#: replacement while the original could still fill.
_TERMINAL_DEAD_STATUSES = {"canceled", "cancelled", "expired", "rejected"}

#: F17 SLICE B. The four boundary dispositions that mean NO cancellation
#: operation was created -- no identity, no durable record, no permit and
#: no request. Enumerated rather than tested with `is not MUTATED` so a new
#: disposition cannot silently be treated as a harmless no-op: an unnamed
#: one raises instead.
_CANCEL_NO_OPERATION = frozenset({
    CancelDisposition.TARGET_TERMINAL,
    CancelDisposition.TARGET_ABSENT,
    CancelDisposition.LOOKUP_INCONCLUSIVE,
    CancelDisposition.LOOKUP_PERMANENT_FAILURE,
})


class _RetryPlan(NamedTuple):
    """
    The outcome of post-timeout reconciliation (R2-B3a).

    Exactly one of three things is true:

      * `already_filled` -- the order filled (possibly after the last poll).
        Finalize it; no retry is owed.
      * `allowed` -- the order is confirmed DEAD with `qty` still owed. A
        single retry of exactly that quantity is safe.
      * neither -- refuse. The reason is recorded and, where exposure may
        differ from intent, alerted.

    `qty` is meaningful only when `allowed`. It always comes from the broker,
    never from the locally captured share count.
    """
    allowed: bool = False
    already_filled: bool = False
    qty: float = 0.0
    filled_qty: float = 0.0
    order_qty: float = 0.0
    reason: str = ""
    #: F17 RC-1. True only on the R-1 exits (T-1/T-2): authority has been
    #: revoked and `record.error` carries the fixed unproven report, which
    #: the caller appends to its message after the existing reason token.
    unproven: bool = False


def _alpaca_status_str(order) -> str:
    """Normalise alpaca order.status to a lowercase string."""
    raw = order.status
    if hasattr(raw, "value"):
        return str(raw.value).lower()
    return str(raw).lower()


# ---------------------------------------------------------------------------
# F17 RC-1: exact read identity (R3 §3.1; RD-9, RD-13)
# ---------------------------------------------------------------------------

class _OrderIdentity(Enum):
    """
    What a broker read established about WHICH order it describes.

    ONLY `MATCH` IS EVIDENCE. For every other class no field of the
    returned object -- status, quantity, price, lineage -- may be used,
    in a decision or in reported text; only the class token is reported.
    """
    UNREADABLE = "UNREADABLE"
    ID_MISSING = "ID_MISSING"
    ID_MALFORMED = "ID_MALFORMED"
    MATCH = "MATCH"
    ID_MISMATCH = "ID_MISMATCH"
    CID_MISMATCH = "CID_MISMATCH"

    @property
    def token(self) -> str:
        """The fixed, bounded token reported for this class."""
        return "identity_" + self.value


class _UnmatchedRead(NamedTuple):
    """
    A read that answered about something other than the requested order.

    Returned by `_read_order` INSTEAD of the object, so nothing the wrong
    object says can reach a decision: it carries the class and no broker
    field. Callers treat it exactly as they treat an unreadable order.
    """
    identity: "_OrderIdentity"


def _same_uuid(text: str, expected: str) -> bool:
    """True when both parse as UUIDs with equal canonical form."""
    try:
        return uuid.UUID(text) == uuid.UUID(expected)
    except (TypeError, ValueError, AttributeError):
        return False


def _order_identity_class(order, expected_broker_id,
                          expected_cid: Optional[str] = None
                          ) -> _OrderIdentity:
    """
    Classify a broker read against the order it was ISSUED for (R3 §3.1).

    Mirrors `AlpacaClient.lookup_order_by_broker_order_id`: the returned id
    must equal the requested one exactly, or both must parse as UUIDs with
    equal canonical text. `type(...) is`, never `isinstance`, so a hostile
    `__class__` cannot answer, and no `str()` is called on an id of any
    other type -- a mock, bytes or an int is MALFORMED, not converted.

    `expected_cid` is given only where the submission outcome's
    `client_order_id` is known (the retry diagnostic read); it must then be
    returned EXACTLY, never normalised.
    """
    if order is None:
        return _OrderIdentity.UNREADABLE
    expected = (str(expected_broker_id)
                if type(expected_broker_id) is uuid.UUID
                else expected_broker_id)
    oid = getattr(order, "id", None)
    if oid is None:
        return _OrderIdentity.ID_MISSING
    if type(oid) is str:
        text = oid
    elif type(oid) is uuid.UUID:
        text = str(oid)
    else:
        return _OrderIdentity.ID_MALFORMED
    if text == "":
        return _OrderIdentity.ID_MISSING
    if text != expected and not _same_uuid(text, expected):
        return _OrderIdentity.ID_MISMATCH
    if expected_cid is not None:
        cid = getattr(order, "client_order_id", None)
        if type(cid) is not str or cid != expected_cid:
            return _OrderIdentity.CID_MISMATCH
    return _OrderIdentity.MATCH


# ---------------------------------------------------------------------------
# F17 RC-2: fill accounting helpers (exact evidence, exact arithmetic,
# retained finalization claims, single publication point).
# ---------------------------------------------------------------------------

#: FD-12 plain-decimal grammar for broker/request quantities and prices:
#: ASCII digits, optional fraction with at least one digit, nothing else.
#: Rejects whitespace, sign, exponent, underscores, non-ASCII digits, "10.",
#: ".5", "NaN" and "Infinity".
_PLAIN_DECIMAL = re.compile(r"\A[0-9]+(?:\.[0-9]+)?\Z")


def _exact_quantity(value: object) -> Optional[Decimal]:
    """
    Exact Decimal of a broker or request number, or None when it is not one.

    An exact `str` must match `_PLAIN_DECIMAL`; an exact `int` is taken as
    is; an exact finite `float` is taken as the decimal text of its shortest
    repr (the text the SDK serialises). Anything else -- `bool`, `Decimal`,
    numpy scalars, mocks, None -- is not evidence.
    """
    if type(value) is str:
        return Decimal(value) if _PLAIN_DECIMAL.match(value) else None
    if type(value) is int:
        return Decimal(value)
    if type(value) is float and math.isfinite(value):
        return Decimal(float.__repr__(value))
    return None


#: Context TEMPLATES (R4-NB5). They are never used for an operation: every
#: helper takes a fresh `.copy()` per call, so no thread shares a context's
#: sticky flags and results never depend on another caller. Sums and
#: products must be exact (Inexact is trapped); the VWAP quotient is rounded
#: once at 50 significant digits, half-even.
_EXACT_CTX = decimal.Context(prec=100, rounding=decimal.ROUND_HALF_EVEN,
                             traps=[decimal.Inexact, decimal.InvalidOperation,
                                    decimal.Overflow, decimal.DivisionByZero])
_QUOT_CTX = decimal.Context(prec=50, rounding=decimal.ROUND_HALF_EVEN,
                            traps=[decimal.InvalidOperation, decimal.Overflow,
                                   decimal.DivisionByZero])

#: Finalization phases (diagnostic only; admission never consults them).
_PH_CLAIMED = "claimed"
_PH_READING = "reading"
_PH_REVOKING = "revoking"
_PH_DIAGNOSING = "diagnosing"
_PH_PUBLISHING = "publishing"
_PH_PUBLISHED = "published"
_PH_LOGGING = "logging"
_PH_REPORTING = "reporting"
_PH_DONE = "done"


class _FinalizeClaim:
    """
    The single finalization attempt for one record (RC-2 FD-9, FD-L(a)).

    Inserted once, under the executor's claim lock, and never removed: its
    existence is what refuses every later finalizer of the same record. The
    strong `record` reference keeps `id(record)` from being reused while the
    entry exists. `phase` and `failed` are diagnostics for operators.
    """
    __slots__ = ("record", "phase", "failed")

    def __init__(self, record):
        self.record = record
        self.phase = _PH_CLAIMED
        self.failed = False


def _publish_record(record, values: dict) -> None:
    """
    THE single publication point of a finalization attempt (FD-P = P-1).

    Plain per-field assignment in the order given; callers always place
    `status` last, so a failure part-way leaves the record's previous status
    in place. Readers are not locked: an un-locked reader may observe the
    intermediate fields (documented RC-2 residual).
    """
    for name, value in values.items():
        setattr(record, name, value)


def _float_of(value) -> Optional[float]:
    """float() of a Decimal when finite and > 0, else None."""
    try:
        number = float(value)
    except (OverflowError, ValueError, TypeError):
        return None
    return number if math.isfinite(number) and number > 0.0 else None


def _decimal_text(value) -> str:
    """Exact decimal text for an incident, bounded (never `:g`-rounded)."""
    text = format(value, "f") if isinstance(value, Decimal) else "unparseable"
    if len(text) <= _DIAGNOSTIC_FIELD_MAX:
        return text
    return text[:_DIAGNOSTIC_FIELD_MAX] + "..."


def _fill_evidence_exact(order):
    """
    Typed fill evidence from ONE identity-matched read (RC-2 E-2...E-6).

    Returns (token, filled, qty, price): token is None and the three are
    Decimals when the read proves a complete fill; otherwise token names the
    first failed check and the rest are None.
    """
    status = getattr(order, "status", None)
    raw = getattr(status, "value", status)
    if type(raw) is not str or raw.lower() not in _FILLED_STATUSES:
        return "fill_status_not_filled", None, None, None
    filled = _exact_quantity(getattr(order, "filled_qty", None))
    if filled is None or filled < 0:
        return "fill_qty_invalid", None, None, None
    qty = _exact_quantity(getattr(order, "qty", None))
    if qty is None or qty <= 0:
        return "order_qty_invalid", None, None, None
    if filled != qty:
        return "fill_qty_inconsistent", None, None, None
    price = _exact_quantity(getattr(order, "filled_avg_price", None))
    if price is None or price <= 0 or _float_of(price) is None:
        return "fill_price_invalid", None, None, None
    return None, filled, qty, price


def _exact_sum(a: Decimal, b: Decimal) -> Optional[Decimal]:
    """Exact a + b in a fresh exact context, or None if not exact (E-A)."""
    try:
        return _EXACT_CTX.copy().add(a, b)
    except decimal.DecimalException:
        return None


def _decimal_vwap(q1, p1, q2, p2) -> Optional[Decimal]:
    """
    Quantity-weighted price of two proven legs, or None (T-1 fallback).

    Numerator and denominator are exact; the quotient is rounded once to 50
    significant digits. Converting that to binary64 makes the published
    value faithfully rounded (one of the two doubles adjacent to the exact
    quotient; error < 1 ulp); it equals the correctly rounded double except
    when the exact quotient lies within 1e-50 relative of a binary64
    rounding midpoint (R4-NB6).
    """
    if q1 <= 0 or q2 <= 0 or p1 is None or p1 <= 0:
        return None
    exact = _EXACT_CTX.copy()
    try:
        num = exact.add(exact.multiply(q1, p1), exact.multiply(q2, p2))
        den = exact.add(q1, q2)
        vwap = _QUOT_CTX.copy().divide(num, den)
    except decimal.DecimalException:
        return None
    return vwap if _float_of(vwap) is not None else None


def _record_decided(record) -> bool:
    """True when a record's fill is already decided by other means."""
    return (record.status is OrderStatus.FILLED
            or (record.status is OrderStatus.PENDING
                and str(record.error or "").startswith("fill_unaccounted:")))


def _warn_best_effort(message: str, *args) -> None:
    """A warning that cannot raise (R3 O-3: diagnostics never escalate)."""
    try:
        logger.warning(message, *args)
    except Exception:  # pragma: no cover - logging is best-effort here
        pass


def _quantity_text(value: object) -> str:
    """
    A broker quantity or price as reported text, never coerced to 0.

    None is "not reported"; anything that is not a finite number is
    "unparseable" (contrast `float(x or 0)`, which would turn an absent
    fill into a reassuring zero).
    """
    if value is None:
        return "not reported"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "unparseable"
    if not math.isfinite(number):
        return "unparseable"
    return f"{number:g}"


def _poll_value_text(final_status: object) -> str:
    """The poll's return value as a bounded token, fail-closed."""
    if type(final_status) is OrderStatus:
        return final_status.value
    return "unrecognised"


# ---------------------------------------------------------------------------
# OrderExecutor
# ---------------------------------------------------------------------------

#: D-7 (approved; operator package S3): the exact public report of an initial
#: submission refused because shutdown closed ordinary mutation admission AFTER
#: the flow was admitted and BEFORE its send was admitted. Nothing was recorded
#: or sent. One definition, used by the producer and by the callback check.
D7_NOT_SUBMITTED_ERROR = (
    "not submitted: shutdown closed mutation admission before admission")
D7_NOT_SUBMITTED_MESSAGE = (
    "order not submitted (shutdown closed mutation admission)")


def is_shutdown_not_submitted(result) -> bool:
    """
    OBS-C1: True ONLY for the exact D-7 zero-send result.

    `success=False` is NOT proof of zero exposure: an unfilled or partially
    filled order, a refused or failed retry and a broker failure all return
    `success=False` while an order may exist or have filled. So this checks
    every zero-exposure field of the record the D-7 path writes, not the
    success flag, and anything else -- including any other pre-send refusal
    -- answers False and keeps its existing caller handling.
    """
    if type(result) is not FillResult:
        return False
    record = result.order_record
    return (result.success is False
            and result.message == D7_NOT_SUBMITTED_MESSAGE
            and type(record) is OrderRecord
            and record.status is OrderStatus.FAILED
            and record.alpaca_order_id is None
            and record.filled_qty == 0.0
            and record.filled_avg_price == 0.0
            and record.error == D7_NOT_SUBMITTED_ERROR)


# ---------------------------------------------------------------------------
# F12 S4: bounded REDUCTION route -- types (no production caller)
# ---------------------------------------------------------------------------
#
# WHAT THIS IS. The result and input types of `OrderExecutor.submit_reduction`,
# an inactive, protected SELL route whose quantity is clamped INSIDE the
# mutation lease against a FRESH bracketed broker observation. Nothing in
# production constructs any of these or calls the route; activation is a
# later, separately authorised slice (F12/F13 OPEN, D2 UNPROVEN).

#: Module-private absence marker for `RiskDecision.action`. Never ENTRY, so a
#: decision object that predates the field is refused, not defaulted.
_NO_ACTION = object()


class AttemptDisposition(Enum):
    """What the protected boundary durably established for ONE attempt."""
    NO_SEND_PROVEN = "no_send_proven"   # positive evidence: no PREPARED, broker never entered
    REJECTED = "rejected"               # durable REJECTED outcome
    ACKNOWLEDGED = "acknowledged"       # durable ACKNOWLEDGED outcome
    AMBIGUOUS = "ambiguous"             # durable AMBIGUOUS outcome; authority revoked


class NoSendStage(Enum):
    """WHERE a NO_SEND_PROVEN attempt was stopped. Each is before PREPARED."""
    ADMISSION_CLOSED = "admission_closed"        # ordinary admission closed (flow or lease body)
    FACTORY_REFUSED = "factory_refused"          # RetryPreflightRefusal from the in-lease factory
    PRE_SUBMIT_REFUSED = "pre_submit_refused"    # retry refused before `_protected_submit`


class AttemptTerminal(Enum):
    """The CURRENT terminality classification of one attempt's order."""
    FILLED = "filled"                  # full fill proven by poll or reconciliation
    DEAD_PROVEN = "dead_proven"        # positive read in _TERMINAL_DEAD_STATUSES
    NOT_PROVEN = "not_proven"          # open, unreadable, unconfirmed, contradicted or unproven
    NOT_APPLICABLE = "not_applicable"  # NO_SEND_PROVEN or REJECTED


def _is_canonical_uuid_text(value: object) -> bool:
    """True only for a str that is already canonical (lower-case) uuid text."""
    if type(value) is not str:
        return False
    try:
        return str(uuid.UUID(value)) == value
    except (TypeError, ValueError, AttributeError):
        return False


def _exact_decimal(value: object, name: str, *, allow_none: bool = False):
    if value is None and allow_none:
        return None
    if type(value) is not Decimal or not value.is_finite() or value < 0:
        raise ValueError(f"{name} must be a finite, non-negative Decimal, "
                         f"got {value!r}")
    return value


@dataclass(frozen=True)
class ClampEvidence:
    """What the in-lease clamp computed for one attempt. Evidence only."""
    bracket_attempts: int
    current_held: Decimal
    held_lower: Decimal
    other_open_sell_remaining: Decimal
    available: Decimal
    cap: Decimal
    send_qty: Decimal
    resolved_ids: tuple
    unresolved_ids: tuple
    bracket_refusal: Optional[str] = None
    contradiction: bool = False


@dataclass(frozen=True)
class ReductionAttempt:
    """ONE broker order attempt of a reduction chain (`rb/1` or `mr/1`).

    NO_SEND_PROVEN and terminality are SEPARATE fields: "nothing was sent"
    is never encoded as a terminal state, and a sent order can never be
    labelled NO_SEND_PROVEN (the biconditionals below make it
    unconstructible)."""
    intent: OrderIntent
    disposition: AttemptDisposition
    no_send_stage: Optional[NoSendStage]
    client_order_id: Optional[str]
    broker_order_id: Optional[str]
    sent_qty: Optional[Decimal]
    filled_qty: Optional[Decimal]
    terminal: AttemptTerminal
    clamp: Optional[ClampEvidence]
    reason: str

    def __post_init__(self):
        if type(self.disposition) is not AttemptDisposition:
            raise TypeError("disposition must be an AttemptDisposition")
        if type(self.terminal) is not AttemptTerminal:
            raise TypeError("terminal must be an AttemptTerminal")
        no_send = self.disposition is AttemptDisposition.NO_SEND_PROVEN
        if (self.no_send_stage is not None) != no_send:
            raise ValueError("no_send_stage is set exactly when the attempt "
                             "is NO_SEND_PROVEN")
        if no_send and type(self.no_send_stage) is not NoSendStage:
            raise TypeError("no_send_stage must be a NoSendStage")
        if (self.client_order_id is None) != no_send:
            raise ValueError("client_order_id is None exactly when the "
                             "attempt is NO_SEND_PROVEN")
        if (self.sent_qty is None) != no_send:
            raise ValueError("sent_qty is None exactly when the attempt is "
                             "NO_SEND_PROVEN")
        if self.client_order_id is not None and (
                type(self.client_order_id) is not str
                or not self.client_order_id):
            raise ValueError("client_order_id must be a non-empty str")
        if self.broker_order_id is not None and (
                self.disposition is not AttemptDisposition.ACKNOWLEDGED
                or not _is_canonical_uuid_text(self.broker_order_id)):
            raise ValueError("broker_order_id is canonical uuid text and "
                             "only on an ACKNOWLEDGED attempt")
        _exact_decimal(self.sent_qty, "sent_qty", allow_none=True)
        _exact_decimal(self.filled_qty, "filled_qty", allow_none=True)
        if (self.sent_qty is not None and self.filled_qty is not None
                and self.filled_qty > self.sent_qty):
            raise ValueError("filled_qty exceeds sent_qty")
        not_applicable = self.disposition in (
            AttemptDisposition.NO_SEND_PROVEN, AttemptDisposition.REJECTED)
        if (self.terminal is AttemptTerminal.NOT_APPLICABLE) != not_applicable:
            raise ValueError("terminal is NOT_APPLICABLE exactly for "
                             "NO_SEND_PROVEN and REJECTED attempts")
        if (self.terminal in (AttemptTerminal.FILLED,
                              AttemptTerminal.DEAD_PROVEN)
                and self.disposition is not AttemptDisposition.ACKNOWLEDGED):
            raise ValueError("only an ACKNOWLEDGED attempt can be FILLED or "
                             "DEAD_PROVEN")
        if self.clamp is not None and type(self.clamp) is not ClampEvidence:
            raise TypeError("clamp must be ClampEvidence or None")
        if type(self.reason) is not str:
            raise TypeError("reason must be a str")


#: The reason carried by the one result built BEFORE pure validation: the
#: flow was refused at admission, so no input was examined (preflight §4.1
#: step 2 / O2). It is the only result whose intent and quantity are the
#: caller's unvalidated values.
REDUCTION_REFUSED_AT_FLOW = "ordinary_mutation_closed_at_flow"


@dataclass(frozen=True)
class ReductionResult:
    """The chain of at most two attempts (`rb/1`, then `mr/1`) for one
    approved reduction. `fill` is the legacy record and message (None only
    for the pre-validation flow refusal). `authority_state` is informational:
    the authority state value read after the chain returned."""
    trade_id: Optional[str]
    symbol: Optional[str]
    approved_qty: Optional[Decimal]
    attempts: tuple
    fill: Optional[FillResult]
    authority_state: Optional[str]

    def __post_init__(self):
        if type(self.attempts) is not tuple or not 1 <= len(self.attempts) <= 2:
            raise ValueError("a reduction has one or two attempts")
        for a in self.attempts:
            if type(a) is not ReductionAttempt:
                raise TypeError("attempts must be ReductionAttempt")
        first = self.attempts[0]
        refused_at_flow = (
            len(self.attempts) == 1
            and first.disposition is AttemptDisposition.NO_SEND_PROVEN
            and first.no_send_stage is NoSendStage.ADMISSION_CLOSED
            and first.reason == REDUCTION_REFUSED_AT_FLOW
            and first.clamp is None)
        if refused_at_flow:
            if self.approved_qty is not None or self.fill is not None:
                raise ValueError("a flow refusal examined no input")
            return
        if self.fill is not None and type(self.fill) is not FillResult:
            raise TypeError("fill must be a FillResult")
        approved = _exact_decimal(self.approved_qty, "approved_qty")
        if approved <= 0:
            raise ValueError("approved_qty must be > 0")
        expected = ((IntentKind.REBALANCE_LEG, 1), (IntentKind.MARKET_RETRY, 1))
        for a, (kind, ordinal) in zip(self.attempts, expected):
            if (not isinstance(a.intent, OrderIntent)
                    or a.intent.kind is not kind
                    or a.intent.ordinal != ordinal
                    or a.intent.trade_id != self.trade_id):
                raise ValueError("attempts must be rb/1 then mr/1 under "
                                 "one trade_id")
        chain = self.chain_filled_qty
        if chain is not None and chain > approved:
            raise ValueError("chain fills %s exceed the approved %s"
                             % (chain, approved))

    @property
    def chain_filled_qty(self) -> Optional[Decimal]:
        total = Decimal(0)
        for a in self.attempts:
            if a.filled_qty is None:
                return None
            total += a.filled_qty
        return total

    @property
    def all_attempts_settled(self) -> bool:
        return all(
            a.disposition in (AttemptDisposition.NO_SEND_PROVEN,
                              AttemptDisposition.REJECTED)
            or a.terminal in (AttemptTerminal.FILLED,
                              AttemptTerminal.DEAD_PROVEN)
            for a in self.attempts)


@dataclass(frozen=True)
class ReductionClampInputs:
    """Caller-supplied FACTS for the in-lease clamp. Deliberately no writer,
    replay, session, source, binding, completeness, position or inventory
    field: a caller cannot supply provenance authority or a current read."""
    symbol: str
    account_fingerprint: str
    baseline_held: Decimal
    baseline_reconciled: bool
    baseline_listed_ids: frozenset
    baseline_fills: object
    ledger: tuple
    mark: Decimal
    rule: object

    def __post_init__(self):
        if type(self.symbol) is not str or not self.symbol \
                or self.symbol != self.symbol.strip():
            raise ValueError("symbol must be a non-empty canonical str")
        if type(self.account_fingerprint) is not str \
                or not self.account_fingerprint:
            raise ValueError("account_fingerprint must be a non-empty str")
        object.__setattr__(self, "baseline_held", pdc.to_decimal(
            self.baseline_held, "baseline_held", minimum=Decimal(0)))
        if type(self.baseline_reconciled) is not bool:
            raise TypeError("baseline_reconciled must be a bool")
        if type(self.baseline_listed_ids) is not frozenset or any(
                type(i) is not str or not i for i in self.baseline_listed_ids):
            raise TypeError("baseline_listed_ids must be a frozenset of "
                            "non-empty str")
        if not hasattr(self.baseline_fills, "items"):
            raise TypeError("baseline_fills must be a mapping")
        fills = {}
        for key, value in self.baseline_fills.items():
            if key not in self.baseline_listed_ids:
                raise ValueError(f"baseline fill for unlisted id {key!r}")
            fills[key] = pdc.to_decimal(value, f"baseline_fills[{key}]",
                                        minimum=Decimal(0))
        object.__setattr__(self, "baseline_fills",
                           types.MappingProxyType(fills))
        if type(self.ledger) is not tuple:
            raise TypeError("ledger must be a tuple")
        seen = set()
        for entry in self.ledger:
            if type(entry) is not _f12_snapshot.LedgerOrderView:
                raise TypeError("ledger entries must be LedgerOrderView")
            if entry.symbol != self.symbol:
                raise ValueError(f"ledger entry {entry.client_order_id!r} is "
                                 f"for {entry.symbol!r}, not {self.symbol!r}")
            if entry.client_order_id in seen:
                raise ValueError(f"duplicate ledger client_order_id "
                                 f"{entry.client_order_id!r}")
            seen.add(entry.client_order_id)
            if entry.broker_id is not None \
                    and not _is_canonical_uuid_text(entry.broker_id):
                raise ValueError(f"ledger broker_id {entry.broker_id!r} is "
                                 f"not canonical uuid text")
        mark = pdc.to_decimal(self.mark, "mark", minimum=Decimal(0))
        if mark <= 0:
            raise ValueError("mark must be > 0")
        object.__setattr__(self, "mark", mark)
        if type(self.rule) is not pdc.QuantityRule:
            raise TypeError("rule must be a QuantityRule")


@dataclass(frozen=True)
class TerminalOriginalEvidence:
    """The executor's own proof that the `rb/1` order is DEAD: built only by
    `submit_reduction`, only from the original ACK outcome and only after
    `_reconcile_for_retry` returned `allowed` (a positive read in
    `_TERMINAL_DEAD_STATUSES`). Consumed only by the retry's in-lease clamp,
    where a FRESH LISTING OF THE SAME ORDER OUTRANKS IT."""
    client_order_id: str
    broker_order_id: str
    symbol: str
    side: str
    original_qty: Decimal
    final_filled_qty: Decimal

    def __post_init__(self):
        if type(self.client_order_id) is not str or not self.client_order_id:
            raise ValueError("client_order_id must be a non-empty str")
        if not _is_canonical_uuid_text(self.broker_order_id):
            raise ValueError("broker_order_id must be canonical uuid text")
        if type(self.symbol) is not str or not self.symbol:
            raise ValueError("symbol must be a non-empty str")
        if self.side != "sell":
            raise ValueError("terminal evidence is for a SELL only")
        q = _exact_decimal(self.original_qty, "original_qty")
        f = _exact_decimal(self.final_filled_qty, "final_filled_qty")
        if q <= 0 or f > q:
            raise ValueError("need 0 <= final_filled_qty <= original_qty > 0")


#: Returned by the by-id classifier when a read reports LESS fill than the
#: ledger's last confirmed fill: a contradiction that refuses the clamp.
_BY_ID_REGRESSION = object()


class _ClampedReduction(NamedTuple):
    send_qty: Decimal
    evidence: ClampEvidence
    #: The initial attempt's SELL LimitOrderRequest; None on the retry, whose
    #: MarketOrderRequest is built by `_submit_market_retry`'s own factory.
    request: object


class _ReductionRetryHook:
    """Carries the reduction's in-lease clamp into `_submit_market_retry` and
    records what that method established for the `mr/1` attempt. It holds
    no capability: it can only ask the executor's own clamp for a quantity.
    `contradicted` is local evidence and cannot reopen admission."""

    def __init__(self, executor, clamp_inputs, terminal_original, retry_cap):
        self._executor = executor
        self._clamp_inputs = clamp_inputs
        self._terminal_original = terminal_original
        self._retry_cap = retry_cap
        self.contradicted = False
        self.contradiction_ids = None
        self.clamp_evidence = None
        self.sent_qty = None
        self.no_send_stage = None
        self.no_send_reason = None
        self.outcome_state = None
        self.retry_cid = None
        self.retry_broker_id = None

    def clamp(self, *, cap: float) -> float:
        bound = min(self._retry_cap,
                    pdc.to_decimal(cap, "retry cap", minimum=Decimal(0)))
        clamped = self._executor._reduction_clamp_quantity(
            self._clamp_inputs, bound,
            terminal_original=self._terminal_original, hook=self)
        self.clamp_evidence = clamped.evidence
        self.sent_qty = clamped.send_qty
        return float(clamped.send_qty)

    def no_send(self, stage: NoSendStage, reason: str) -> None:
        self.no_send_stage = stage
        self.no_send_reason = reason

    def outcome(self, outcome) -> None:
        self.outcome_state = outcome.state
        self.retry_cid = outcome.client_order_id
        if outcome.state is JournalState.ACKNOWLEDGED:
            self.retry_broker_id = str(outcome.broker_order.id)


class OrderExecutor:
    """
    Submits, tracks, and cancels orders via AlpacaClient.
    Enforces that every signal-driven order has a valid RiskDecision approval.

    The only supported order route is the protected `submit_order` path
    (with its protected retries and protected cancellation). The legacy
    bracket, market, limit, rebalance and per-position-close routes, the
    bulk liquidation wrapper and the raw cancellation routes are retired:
    each refuses immediately and reaches nothing.

    RETRY SAFETY (R2-B3a + R2-B3b):

    After an initial limit order times out, `submit_order` reconciles against
    the broker before considering a retry. A retry may happen only when the
    order is CONFIRMED dead, the remaining quantity is broker-confirmed and
    positive, and (for SELL) it is clamped to the current long position. At
    most one retry per logical trade. See `_reconcile_for_retry`.

    The retry is then dispatched by side, asymmetrically and on purpose:

      * BUY / new exposure -> `_submit_bounded_retry`. One freshly fetched
        execution-time quote, validated through R2-B1 (structure, freshness)
        and R2-B2 (spread), priced as a LimitOrderRequest at the validated
        ask VERBATIM. There is no market fallback: every failure refuses the
        retry.
      * SELL / reduction -> `_submit_market_retry`, still an unpriced market
        order, because failing to exit is worse than slippage and the
        strategy is long-only so a sell can never open a position. That
        method now REFUSES a BUY side outright.

    A bounded retry is not a guaranteed fill: a limit at the ask executes
    against the displayed size, so a larger remainder may partly fill and
    rest until this order times out -- and then stop, since a retry is never
    retried.

    VENUE QUANTITY ADMISSIBILITY (R2-B3c). Every qty-based CRYPTO BUY --
    the initial order and the bounded retry alike -- is checked against the
    broker-resolved `min_order_size` before submission, through the shared
    `_crypto_quantity_refusal` boundary. Minimums are resolved from asset
    metadata and cached; none is hardcoded. The quantity is never adjusted:
    growing a BUY to reach a minimum would manufacture exposure nobody
    sized. A crypto BUY whose admissibility cannot be established is
    refused. A sub-minimum crypto SELL is attempted with a dust WARNING,
    because refusing a reduction would guarantee residual exposure.

    Equities are untouched -- Alpaca reports no authoritative `min_order_size`
    for them, and B3c invents none. `min_trade_increment` is NOT enforced:
    it is 1e-09 for every configured pair, and a float-based check would
    refuse the exact broker minimum for BTC/USD and SOL/USD (see
    core/quantity_policy.py).
    """

    def __init__(
        self,
        client: AlpacaClient,
        risk_manager,
        config: dict = None,
        logger=None,
        *,
        dry_run: bool = False,
        now_fn: Optional[Callable[[], datetime]] = None,
        alert_manager=None,
        quote_fetcher: Optional[Callable[[str], object]] = None,
        quantity_rules_resolver: Optional[Callable[[str], object]] = None,
        journal_session: Optional[JournalSession] = None,
        submission_boundary: Optional[object] = None,
        mutation_lease_manager: Optional[object] = None,
        cancel_boundary: Optional[object] = None,
        ordinary_admission_signal: Optional[OrdinaryAdmissionSignal] = None,
    ) -> None:
        """
        Initialise with live API client, risk gate, and optional config.

        Args:
            client:       Authenticated AlpacaClient instance.
            risk_manager: RiskManager instance (for future inline checks; currently
                          the caller is responsible for pre-approval via RiskDecision).
            config:       Full application config dict.  Reads broker sub-section.
            logger:       Optional TradeLogger or stdlib logger.  All calls are
                          guarded so None is safe.
            now_fn:       Keyword-only. Callable returning the current
                          timezone-aware time, used only by the freshness
                          backstop. Injected rather than read inline so the
                          backstop is deterministically testable -- a
                          pd.Timestamp.now() buried in each mutation method
                          could not be frozen, and an untestable time source
                          is how a delayed-signal check quietly stops working.
                          Defaults to datetime.now(timezone.utc).
            dry_run:      Keyword-only. When True, every broker-mutating method
                          refuses with DryRunMutationError before contacting the
                          broker. Bound once here so a caller cannot omit it at an
                          individual call site.

        The default is False on purpose. An omitted argument must yield a *live*
        executor: silently disabling order submission would also silently disable
        circuit-breaker liquidation and shutdown order cancellation, which is more
        dangerous than an ungated executor. Safety comes from there being exactly
        one production construction site, which passes the resolved state
        explicitly.
        """
        self._client = client
        self._risk_manager = risk_manager
        self._logger = logger
        self._dry_run: bool = bool(dry_run)
        #: Optional, for execution-state incidents only (R2-B3a). Injected
        #: rather than constructed, and never used for ordinary flow: it fires
        #: only when live exposure may differ from intent. None is safe --
        #: every use is guarded and the CRITICAL log is the durable record.
        self._alert_manager = alert_manager
        #: F17 RC-2: retained per-record finalization claims, keyed by
        #: id(record). The lock guards check-and-insert only (dict
        #: operations); it is never held across a read, revoke, publication
        #: or log, and no entry is ever removed. Bounded retained metadata:
        #: one small claim per finalized record (records already live for
        #: the process lifetime in `_order_log`).
        self._finalize_claim_lock = threading.Lock()
        self._finalize_claims = {}
        #: Execution-time evidence source for the bounded BUY retry (R2-B3b).
        #: Narrow contract -- symbol -> normalized Quote -- injected rather
        #: than constructed: an executor that could build its own market-data
        #: client would be an executor testable only with a network. Absent
        #: fetcher FAILS CLOSED, refusing the BUY retry rather than falling
        #: back to an unpriced market order.
        self._quote_fetcher: Optional[Callable[[str], object]] = quote_fetcher
        #: Venue quantity rules for the admissibility check (R2-B3c). Narrow
        #: contract -- symbol -> QuantityRules or None -- injected rather than
        #: constructed, so the executor never builds a TradingClient of its
        #: own. None returned means UNRESOLVED (transient); a raised
        #: QuantityPolicyError means the broker's metadata is unusable.
        #: Absent resolver FAILS CLOSED for a crypto BUY.
        self._quantity_rules_resolver: Optional[Callable[[str], object]] = (
            quantity_rules_resolver)
        self._now_fn: Callable[[], datetime] = (
            now_fn if now_fn is not None
            else (lambda: datetime.now(timezone.utc))
        )

        # Pull broker sub-section if present
        bc = (config or {}).get("broker", config or {})

        self._offset_pct: float = float(bc.get("limit_order_offset_pct", 0.001))

        # --- Broker position identity (R2-B7) -----------------------------
        #
        # The domain speaks the CANONICAL tradable symbol everywhere, and
        # that is correct -- except at `/v2/positions/{id}`, which addresses
        # a position by the HELD ASSET. `/positions/BTC/USD` 404s because the
        # SDK interpolates the identifier raw into the URL path and the slash
        # adds a segment; `/positions/BTCUSD` answers properly. So the one
        # broker-position lookup in this class translates back.
        #
        # Same authority as R2-B6 and the PositionTracker: one module,
        # multiple consumers. A construction failure falls back to the
        # identity mapping and is remembered, never raised -- the executor
        # must stay constructable, and an unmapped symbol simply reproduces
        # the pre-B7 behaviour for that pair.
        self._symbol_map = canonical_symbol_map(None)
        self._symbol_map_error: Optional[str] = None
        try:
            self._symbol_map = canonical_symbol_map(bc.get("crypto_symbols"))
        except (SymbolPolicyError, ValueError, TypeError) as exc:
            self._symbol_map = canonical_symbol_map(None)
            self._symbol_map_error = str(exc)
            logging.getLogger(__name__).critical(
                "OrderExecutor: canonical symbol map unavailable (%s); "
                "crypto broker position lookups will use the canonical "
                "pair, which the Alpaca positions endpoint rejects, so a "
                "crypto SELL retry will refuse. BUY paths and equities are "
                "unaffected.", exc,
            )
        self._timeout: int = int(bc.get("order_timeout_seconds", 30))
        self._rr_ratio: float = float(bc.get("default_rr_ratio", 2.0))
        self._retry_as_market: bool = bool(bc.get("retry_as_market", True))

        # DURABLE MUTATION AUTHORITY, INJECTED AND UNUSED (audit F17-5).
        # An ALREADY-OPEN `JournalSession` is handed in; this class never
        # obtains one. Obtaining it is a startup decision -- the journal is
        # an exclusive, process-wide authority whose absence is deliberately
        # NOT treated as licence to make a new one -- and a submission path
        # that could manufacture its own authority would be deciding that
        # question every time it ran.
        #
        # OPTIONAL ONLY DURING MIGRATION. Nothing consults this yet, so a
        # `None` here changes no behaviour: production passes none and the
        # executor behaves exactly as before. The fail-closed rule already
        # exists below, written and tested ahead of the unit that will make
        # it load-bearing, rather than invented under pressure then.
        #
        # VALIDATED, NOT TRUSTED. `JournalSession` is a NamedTuple, so any
        # three-field object could impersonate one positionally. A bare
        # writer is refused for the same reason it is the wrong dependency:
        # it carries no evidence of how it was obtained.
        #
        # STORED EXACTLY AS GIVEN. No copy, no wrapper, and deliberately no
        # cached view of the writer or of replay state: both change under
        # this object's feet -- an append can retire the writer -- and a
        # snapshot taken here would report a health this executor no longer
        # has.
        if journal_session is not None and not isinstance(
                journal_session, JournalSession):
            raise TypeError(
                f"journal_session must be a JournalSession, got "
                f"{journal_session!r} of type "
                f"{type(journal_session).__name__}. The executor receives an "
                f"already-open session; it never obtains one."
            )
        self._journal_session: Optional[JournalSession] = journal_session

        # F17-6 MUTATION CAPABILITIES, INJECTED AND NEVER BUILT HERE. These
        # are the two narrowest objects that can protect a broker send: the
        # boundary that writes PREPARED and performs the one attempt, and the
        # manager that admits at most one mutation at a time and re-checks
        # authority after admission.
        #
        # WHAT IS DELIBERATELY ABSENT. No `MutationRuntime`, so this object
        # cannot close the journal, re-read the replay verdict or re-bootstrap;
        # no `SubmissionPermitRegistry`, which the boundary holds privately; no
        # `MutationAuthority` as a separate reference, because the lease
        # manager already exposes the exact one it serialises against and a
        # second reference could drift from it.
        #
        # `Optional[object]` RATHER THAN THE CONCRETE TYPES. Annotating them
        # would make this module name `SubmissionBoundary` and
        # `MutationLeaseManager` as types, and the census tests pin that the
        # executor CONSUMES injected capabilities rather than knowing how to
        # build them. Nothing here validates provenance: `MutationLeaseManager`
        # already refuses any authority that is not exactly one, and the
        # boundary is paired with its session by `MutationRuntime`. A type
        # check here would duplicate a guarantee made where it is enforceable.
        #
        # DEFAULTING TO None DOES NOT MEAN "UNPROTECTED". It means this
        # executor cannot perform a protected mutation at all --
        # `_require_submission_capabilities` refuses before any broker call.
        self._submission_boundary = submission_boundary
        self._mutation_lease_manager = mutation_lease_manager

        # F17 SLICE B: THE CANCELLATION HALF OF THE SAME ARRANGEMENT. A
        # THIRD capability, not a widening of the two above: `CancelBoundary`
        # protects a DELETE exactly as `SubmissionBoundary` protects a POST,
        # and the two are separate objects because they own separate journal
        # record types, separate permit registries and separate one-attempt
        # disciplines. The LEASE MANAGER IS NOT DUPLICATED -- cancellation
        # serialises against submission through the same process-wide lock
        # and the same authority, which is the whole point of there being one.
        #
        # `Optional[object]` FOR THE SAME REASON AS THE PAIR ABOVE, and
        # `None` means the same thing: not "cancel unprotected" but "cannot
        # cancel at all". `_require_cancel_capabilities` refuses, loudly,
        # before any lookup, any durable byte and any broker call. There is
        # no raw-cancel fallback anywhere on this path.
        self._cancel_boundary = cancel_boundary

        # Shutdown-request admission (OD-PS1): shared pre-created signal,
        # or a private one for a standalone executor.
        sig = (ordinary_admission_signal if ordinary_admission_signal
               is not None else OrdinaryAdmissionSignal())
        self._ordinary_admission = _OrdinaryAdmissionGate(sig)

        # Internal order log keyed by trade_id
        self._order_log: dict[str, OrderRecord] = {}

        # F12 S4: the inventory-completeness policy of the reduction route's
        # in-lease bracket. FIXED to the production policy, which never
        # answers PROVEN while D2 is unresolved, so every reduction refuses
        # before PREPARED. There is deliberately no constructor argument,
        # config key or public setter for it.
        self._reduction_completeness = _f12_snapshot.PRODUCTION_COMPLETENESS

    # ------------------------------------------------------------------
    # Dry-run backstop
    # ------------------------------------------------------------------

    def _refuse_if_dry_run(self, action: str, detail: str = "") -> None:
        """
        Refuse a broker mutation when this executor is in dry-run mode.

        Inert in live mode: returns on the first line when self._dry_run is
        False, so live behaviour — including circuit-breaker liquidation and
        shutdown order cancellation — is byte-for-byte unchanged.

        In dry-run mode it emits a CRITICAL record *before* raising. The record
        matters independently of the exception: several existing callers wrap
        executor calls in `except Exception`, which would soften a bare raise to
        an error log, so the CRITICAL line is what guarantees a durable trace of
        the missing caller-side guard.

        Args:
            action: Name of the mutation that was attempted, e.g. "submit_order".
            detail: Short non-sensitive context, e.g. a symbol. Never a credential
                    or an account identifier.

        Raises:
            DryRunMutationError: Always, when self._dry_run is True.
        """
        if not self._dry_run:
            return

        message = (
            "[DRY RUN] would %s %s — refused at the OrderExecutor boundary; "
            "no broker call was made. A caller reached the executor without "
            "checking its own dry-run state."
        )
        logger.critical(message, action, detail)
        if self._logger is not None:
            try:
                self._logger.critical(message, action, detail)
            except Exception:  # pragma: no cover - logger is best-effort
                pass

        raise DryRunMutationError(
            f"dry-run: refusing to {action} {detail}".strip()
            + " — no broker call was made"
        )

    # ------------------------------------------------------------------
    # Freshness backstop for exposure-increasing mutations (R2-A3)
    # ------------------------------------------------------------------

    def _refuse_if_stale_for_new_exposure(
        self,
        action: str,
        symbol: str,
        market_data_asof,
        regime_asof,
        *,
        timeframe: str = "1Day",
    ) -> None:
        """
        Refuse an exposure-INCREASING mutation whose provenance is stale.

        The Orchestrator's A1 and A2 gates remain the primary mechanism and
        are unchanged; a correctly written caller refuses early and this is
        never reached. It fires only on a bypass, a delayed signal, or a retry
        that aged out -- each an anomaly, hence CRITICAL rather than WARNING.

        Time comes from the injected `self._now_fn`, evaluated HERE rather
        than when the signal was built. That is the whole point: a decision
        that was fresh at 09:30 can be stale by the time a limit order times
        out and the market retry fires.

        Asset class comes from `MarketData._is_crypto`, the repository's own
        classifier, so equity provenance is judged by NYSE session semantics
        and crypto by its 24/7 age bound. `regime_asof` is ALWAYS judged by
        equity session semantics, because the regime comes from the equity
        daily HMM even when the crypto path borrows it.

        Both predicates are the ones committed for A1 and A2 -- no third rule.

        Args:
            action:           Mutation being attempted, for diagnostics.
            symbol:           Ticker.
            market_data_asof: Newest venue observation behind the decision.
            regime_asof:      Observation behind the authorising regime.
            timeframe:        For diagnostics.

        Raises:
            StaleMarketDataError: market-data provenance unknown or stale.
            StaleRegimeError:     regime provenance unknown or stale.
        """
        from core.market_data import MarketData

        now = self._now_fn()

        try:
            assert_market_data_asof_fresh(
                market_data_asof,
                now,
                symbol=symbol,
                timeframe=timeframe,
                is_crypto=MarketData._is_crypto(symbol),
            )
        except StaleMarketDataError as exc:
            self._log_stale_refusal(action, symbol, "market data", exc)
            raise

        try:
            assert_regime_fresh(regime_asof, now, label=symbol)
        except StaleRegimeError as exc:
            self._log_stale_refusal(action, symbol, "regime", exc)
            raise

    # ------------------------------------------------------------------
    # Retry reconciliation (R2-B3a)
    # ------------------------------------------------------------------

    def _log_execution_incident(self, symbol: str, detail: str,
                                *, alert: bool) -> None:
        """
        Record an execution-state incident: live exposure may differ from
        intent.

        CRITICAL first and unconditionally, for the same reason as
        `_log_stale_refusal` -- several callers wrap executor calls in
        `except Exception`, so the log line is what guarantees a trace.

        Alerts route to `AlertManager.system_error`, which is CRITICAL and
        bypasses rate limiting: "a human must compare the broker position
        against intent, now". Deliberately NOT `order_rejected`, which is a
        WARNING gated on three CONSECUTIVE occurrences -- that would mean
        three orders of unknown state before anyone was told, and it would
        mix execution incidents into R2-B2b's decision-time rejection
        counter, where a count would then mean two different things.

        Observability must never create a second trading mutation, so every
        call here is guarded and nothing in it can submit, cancel or modify
        an order.
        """
        message = (
            "[EXECUTION INCIDENT] %s: %s — no further order was submitted. "
            "Broker position may differ from intended exposure; reconcile "
            "manually."
        )
        logger.critical(message, symbol, detail)
        if self._logger is not None:
            try:
                self._logger.critical(message, symbol, detail)
            except Exception:  # pragma: no cover - logger is best-effort
                pass
        if alert and self._alert_manager is not None:
            try:
                self._alert_manager.system_error(
                    detail, context=f"order execution: {symbol}",
                )
            except Exception as exc:
                logger.warning("system_error alert failed: %s", exc)

    def _crypto_quantity_refusal(
        self,
        symbol: str,
        qty: float,
        *,
        is_buy: bool,
    ) -> Optional[str]:
        """
        The shared crypto quantity-admissibility boundary (R2-B3c).

        Returns a reason string when a crypto BUY quantity must be refused,
        or None to proceed. Called at every point where a quantity meets the
        broker, so the same invariant covers the INITIAL crypto BUY and the
        bounded crypto BUY RETRY through one implementation rather than two.

        EQUITIES ARE UNTOUCHED. Alpaca reports `min_order_size` as None for
        every configured equity, so there is no authoritative rule to apply
        and B3c invents none. Returns None immediately for them.

        BUY FAILS CLOSED. Three distinct reasons, because the operator
        actions differ:

          * `quantity_rules_unavailable` -- metadata could not be resolved.
            Transient; a later cycle may succeed.
          * `quantity_rules_invalid`     -- the broker returned metadata that
            cannot be a minimum. Investigate before resuming.
          * `quantity_below_minimum`     -- the rule resolved and this
            quantity is dust. Expected occasionally after a >99% fill.

        SELL NEVER REFUSES. A reduction that is refused guarantees residual
        exposure, whereas one that is attempted costs at most a broker
        rejection -- already handled. A sub-minimum SELL emits a distinct
        dust WARNING and proceeds. B3a's position clamp remains the only
        bound on SELL quantity, and nothing here switches to a liquidation
        endpoint or alters intended position state: dust cleanup is a
        deliberate operator action, not something to smuggle into a retry.

        Quantity is never adjusted. Growing a BUY to reach a minimum would
        manufacture exposure nobody sized; shrinking one would alter a
        broker-confirmed remainder.
        """
        from core.market_data import MarketData
        if not MarketData._is_crypto(symbol):
            return None

        resolver = self._quantity_rules_resolver
        if resolver is None:
            if is_buy:
                self._log_execution_incident(
                    symbol,
                    "no venue quantity-rules resolver is wired, so crypto "
                    "order admissibility could not be established",
                    alert=False)
                return "quantity_rules_unavailable"
            return None

        try:
            rules = resolver(symbol)
        except QuantityPolicyError as exc:
            if is_buy:
                self._log_execution_incident(
                    symbol,
                    f"venue quantity rules are unusable: {exc}",
                    alert=False)
                return "quantity_rules_invalid"
            logger.warning(
                "%s: venue quantity rules unusable (%s); SELL proceeds "
                "because a refused reduction guarantees residual exposure.",
                symbol, exc)
            return None
        except Exception as exc:
            if is_buy:
                self._log_execution_incident(
                    symbol,
                    f"venue quantity rules could not be resolved: "
                    f"{type(exc).__name__}: {exc}",
                    alert=False)
                return "quantity_rules_unavailable"
            logger.warning(
                "%s: venue quantity rules unresolved (%s: %s); SELL "
                "proceeds.", symbol, type(exc).__name__, exc)
            return None

        if rules is None:
            if is_buy:
                self._log_execution_incident(
                    symbol,
                    "venue quantity rules are unresolved for this symbol, so "
                    "order admissibility could not be established",
                    alert=False)
                return "quantity_rules_unavailable"
            return None

        try:
            assessment = assess_quantity(qty, symbol=symbol, rules=rules)
        except QuantityPolicyError as exc:
            if is_buy:
                self._log_execution_incident(
                    symbol, f"quantity could not be judged: {exc}",
                    alert=False)
                return "quantity_rules_invalid"
            return None

        if assessment.admissible:
            return None

        if is_buy:
            self._log_execution_incident(
                symbol,
                f"order quantity {assessment.qty} is below the venue "
                f"minimum {assessment.min_order_size} — refused before "
                f"submission rather than left for the broker to reject. "
                f"Quantity is NOT rounded up: that would manufacture "
                f"exposure nobody sized",
                alert=False)
            return "quantity_below_minimum"

        # SELL dust: warn, then proceed.
        logger.warning(
            "[CRYPTO DUST] %s: reduction quantity %s is below the venue "
            "minimum %s. Attempting anyway -- refusing would guarantee a "
            "residual position. If the broker rejects it, a sub-minimum "
            "residual remains and must be liquidated deliberately; B3c does "
            "NOT auto-liquidate.",
            symbol, assessment.qty, assessment.min_order_size)
        return None

    #: Reason strings for an INTERNAL INVARIANT violation at the initial BUY
    #: pricing boundary (R2-B4). These are NOT market conditions -- B2 has
    #: already proven every one of these properties for an approved BUY -- so
    #: each one means approved evidence was lost, overwritten, bypassed, or a
    #: RiskDecision was constructed by hand.
    QUOTE_EVIDENCE_MISSING = "quote_evidence_missing"
    QUOTE_EVIDENCE_INVALID = "quote_evidence_invalid"
    QUOTE_EVIDENCE_CROSSED = "quote_evidence_crossed"

    def _initial_buy_limit_from_evidence(
        self,
        signal,
    ) -> "tuple[Optional[float], Optional[str]]":
        """
        The initial BUY limit price, taken from the B1/B2 evidence (R2-B4).

        Returns `(price, None)` to proceed, or `(None, reason)` to refuse.

        THE RULE: `limit_price = signal.ask`, VERBATIM. The ask that passed
        B1 structural validation, B1 freshness validation and the B2 spread
        policy for THIS decision is the price. Nothing is rounded, offset,
        buffered, quantized or looked up.

        WHY THE ASK AND NOT THE BAR CLOSE. `signal.entry_price` is a DAILY
        bar close whose R2-A3 admissibility bound is 7 days for equities and
        26 hours for crypto, while bid/ask are bounded at 15 and 300 seconds.
        Pricing new exposure from the older evidence when the newer evidence
        is already in hand -- already fetched, already validated -- is the
        defect B4 removes. Measured on 2026-09-08 across 80 samples, the
        previous `entry_price * (1 + limit_order_offset_pct)` rule landed
        BELOW the live ask in 22% of equity cycles, because a FIXED 10 bps
        offset cannot cover a half-spread that ranged 0.20 to 25.75 bps
        across the configured universe on one afternoon. AMD failed 8 of 8
        samples, TSLA 7 of 8; GOOGL passed only because its bar close
        happened to sit 6.97 bps above mid, which is luck, not protection.

        SAME ECONOMIC RULE AS THE B3b RETRY, DIFFERENT EVIDENCE. Both price
        at a validated ask. The initial order uses the B2 DECISION-TIME
        quote; the retry fetches a NEW execution-time quote and uses
        `verdict.ask` from that. This method must never be used to price the
        retry, and the retry must never read `signal.ask`: after a 30-second
        timeout and a confirmed cancellation the decision-time quote is dead
        evidence, and repricing from it would be worse than the behaviour
        B3b replaced.

        NO RE-FETCH AND NO AGE RE-CHECK. B2 fetched exactly one quote and
        this consumes that one. Fetching again here would recreate the
        "validate quote A, submit from quote B" hazard the whole R2 series
        exists to remove. An age re-check is not merely declined but
        currently impossible: `TradeSignal` carries `bid` and `ask` but NO
        `quote_asof`, deliberately, and B4 does not add one. Measured
        intra-decision latency from the B2 fetch to submission is ~1.2 s,
        dominated by the step-14 correlation work (1 + N_positions uncached
        bar fetches), so the stored quote can be ~16.2 s old at submission
        against a 15 s equity bound. That is accepted because A LIMIT ORDER
        CAPS PRICE: if the market moved up in that window the failure mode
        is a NON-FILL, after which B3a reconciles and B3b obtains fresh
        evidence. A stale ask cannot cause a bad fill here, only no fill.

        WHY THE CHECKS BELOW EXIST AT ALL. B2 already guarantees every one
        of them for an approved BUY -- `QuoteVerdict` proves bid and ask
        present, finite, strictly positive and non-crossed, and
        `_quote_and_spread_gate` writes nothing on any refusal path. So this
        is an internal-invariant check, not a market check. It is not
        redundant, because `alpaca-py` validates NOTHING about
        `limit_price`: `LimitOrderRequest(limit_price=0.0)` and
        `limit_price=-1.0` both construct successfully and send the value.
        If this method does not refuse an unusable price, nothing between
        here and the venue will.

        CHECK ORDER IS PINNED, mirroring `assert_quote_usable`: presence,
        then type, then finiteness, then positivity, then the crossed-book
        test LAST. A crossed book must be judged after both prices are known
        sane, because `ask >= bid` on NaN is False and would otherwise
        report a crossed book for a quote whose real fault is a NaN.

        TYPES ARE CHECKED BEFORE COERCION. `float("100.05")` succeeds, so
        relying on the conversion would admit a string price -- exactly the
        gap that reached review in B3c's `assess_quantity`. bool is excluded
        for the usual int-subclass reason: `True` would price an order at
        $1.00.

        Args:
            signal: The approved TradeSignal, carrying the evidence
                    `RiskManager._quote_and_spread_gate` wrote onto it.

        Returns:
            (limit_price, None) on success -- the ask, bit-for-bit.
            (None, reason) to refuse, reason being one of the three
            QUOTE_EVIDENCE_* constants.
        """
        symbol = str(getattr(signal, "symbol", "") or "<unknown>")
        bid = getattr(signal, "bid", None)
        ask = getattr(signal, "ask", None)

        # 1. Presence. Absent or None means the evidence was never written.
        if bid is None or ask is None:
            return None, self._refuse_buy_evidence(
                symbol, self.QUOTE_EVIDENCE_MISSING,
                f"stored quote evidence is absent (bid={bid!r}, ask={ask!r})",
            )

        # 2. The untouched-default signature. `_signal_to_trade_signal` sets
        #    bid=0.0 and ask=0.0 explicitly, and B2 overwrites BOTH or
        #    NEITHER, so exactly-zero on both is the fingerprint of a BUY
        #    that never passed the gate -- a bypass rather than a corruption.
        #    Reported as MISSING rather than INVALID because the operator
        #    question differs: "why did this skip B2?" not "what corrupted
        #    this?". Any other unusable value falls through to INVALID.
        if isinstance(bid, float) and isinstance(ask, float) \
                and bid == 0.0 and ask == 0.0:
            return None, self._refuse_buy_evidence(
                symbol, self.QUOTE_EVIDENCE_MISSING,
                "stored quote evidence is still the untouched 0.0/0.0 "
                "default, so this approved BUY never passed the B2 "
                "execution-quote gate",
            )

        # 3. Type, before any coercion.
        for label, value in (("bid", bid), ("ask", ask)):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                return None, self._refuse_buy_evidence(
                    symbol, self.QUOTE_EVIDENCE_INVALID,
                    f"stored {label} is {value!r} of type "
                    f"{type(value).__name__}, which is not a price. Strings "
                    f"are not parsed and bools are not accepted",
                )

        bid_f = float(bid)
        ask_f = float(ask)

        # 4. Finite, then 5. strictly positive -- per price, so the message
        #    names the offending side.
        for label, value in (("bid", bid_f), ("ask", ask_f)):
            if math.isnan(value):
                return None, self._refuse_buy_evidence(
                    symbol, self.QUOTE_EVIDENCE_INVALID,
                    f"stored {label} is NaN, so no price can be established",
                )
            if math.isinf(value):
                return None, self._refuse_buy_evidence(
                    symbol, self.QUOTE_EVIDENCE_INVALID,
                    f"stored {label} is {value!r}, so no price can be "
                    f"established",
                )
            if value <= 0.0:
                return None, self._refuse_buy_evidence(
                    symbol, self.QUOTE_EVIDENCE_INVALID,
                    f"stored {label} is {value!r}; a quote B2 approved "
                    f"cannot carry a non-positive price",
                )

        # 6. Crossed book, LAST -- both prices are now known sane. Locked
        #    (bid == ask) is permitted, exactly as B1 permits it.
        if ask_f < bid_f:
            return None, self._refuse_buy_evidence(
                symbol, self.QUOTE_EVIDENCE_CROSSED,
                f"stored book is CROSSED (bid={bid_f!r} > ask={ask_f!r}); "
                f"B2 refuses crossed quotes, so this evidence cannot have "
                f"come from an approved gate passage",
            )

        # The ask itself. Not `ask_f` -- returning the attribute verbatim
        # keeps an int ask an int and makes it textually obvious that no
        # arithmetic happened.
        return ask, None

    def _refuse_buy_evidence(self, symbol: str, reason: str,
                             detail: str) -> str:
        """
        Record an initial-BUY quote-evidence invariant violation (R2-B4).

        Returns *reason* so the caller reads as a single expression.

        CRITICAL and ALERTED, unlike B3c's quantity refusals which log
        CRITICAL with `alert=False`. The severity difference is deliberate
        and reflects cause, not consequence: a sub-minimum quantity is an
        expected occasional consequence of a >99% fill, whereas none of these
        conditions can be produced by the market at all. B2 proved the
        opposite of each one moments earlier, so reaching here means the
        invariant itself broke.

        Routed through `_log_execution_incident`, which alerts via
        `AlertManager.system_error` -- CRITICAL and not rate limited.
        Deliberately NOT `order_rejected`: that counter is R2-B2b's
        DECISION-TIME rejection tally, gated on three consecutive
        occurrences, and feeding an internal invariant violation into it
        would both delay the alert and make one count mean two different
        things.
        """
        self._log_execution_incident(
            symbol,
            f"[QUOTE EVIDENCE] {reason}: {detail}. The initial BUY was "
            f"refused and ZERO orders were submitted. Price was NOT derived "
            f"from entry_price, an offset, or a fresh quote -- falling back "
            f"to bar-derived pricing is the defect R2-B4 removed",
            alert=True,
        )
        return reason

    @staticmethod
    def _safe_qty(value: object) -> Optional[float]:
        """
        Parse a broker quantity, or None when it cannot be trusted.

        None means UNKNOWN, and unknown must not become 0.0: a fabricated
        zero fill would make a partially-filled order look untouched and
        authorise a retry for the full quantity. Every rejection here is a
        refusal to guess.
        """
        if value is None:
            return None
        try:
            qty = float(value)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(qty) or qty < 0.0:
            return None
        return qty

    def _read_order(self, alpaca_id: str):
        """
        Re-read one order: the order itself ONLY when its identity matches.

        F17 RC-1 (RD-9). Returns the broker object when its id MATCHES
        `alpaca_id` (exact text or canonical UUID); None when the read
        failed or answered nothing; and `_UnmatchedRead(<class>)` when it
        answered about something that is not this order -- a missing,
        malformed or different id. The marker carries no broker field, so
        a wrong-order "filled" can never steer reconciliation. Every caller
        treats None and the marker alike as unreadable; the marker only
        names why. Ordinary exceptions are swallowed to None, as before;
        a `BaseException` propagates.
        """
        try:
            order = self._client._trading.get_order_by_id(alpaca_id)
            identity = _order_identity_class(order, alpaca_id)
        except Exception as exc:
            logger.warning("_read_order failed for %s: %s", alpaca_id, exc)
            return None
        if identity is _OrderIdentity.MATCH:
            return order
        if identity is _OrderIdentity.UNREADABLE:
            return None
        logger.warning("_read_order: ignoring read of %s (%s)",
                       alpaca_id, identity.token)
        return _UnmatchedRead(identity)

    def _reconcile_for_retry(
        self,
        alpaca_id: str,
        record: OrderRecord,
        requested_qty: float,
        *,
        client_order_id: Optional[str] = None,
        flow_ticket=None,
    ) -> "_RetryPlan":
        """
        Establish the broker's authoritative view before any retry (R2-B3a).

        Replaces the pre-B3a pattern -- request a cancel, swallow whatever it
        raised, assert CANCELLED locally, then retry the ORIGINAL quantity --
        which had three reproducible double-fill paths:

          * a partial fill retried in full (4 of 10 filled, retry asks 10,
            total 14 against an intended 10),
          * a late fill between the last poll and the cancel (limit fills
            10, cancel 422s, retry asks 10, total 20),
          * a cancel that raised for any reason at all, after which the
            retry proceeded regardless.

        The broker's state after reconciliation is the ONLY authority. A
        cancellation is confirmed by a positive terminal read, never by the
        absence of an exception -- and an exception from `cancel_order_by_id`
        is not proof of failure either. Alpaca returns 422 for an
        already-filled order, which is precisely the signal that a late fill
        occurred, so the exception is recorded and then superseded by the
        re-read.

        `requested_qty` is a SANITY REFERENCE only. Remaining quantity always
        comes from the broker.

        Returns:
            _RetryPlan. `already_filled` means finalize instead of retrying;
            `allowed` means a retry of exactly `qty` is safe.
        """
        # This method REQUESTS A CANCELLATION, so it is a broker-mutation
        # boundary and carries the gate. Unreachable in dry-run in practice --
        # `submit_order` refuses first -- but gated at entry rather than at
        # the cancel call so the whole boundary has one uniform rule, which is
        # what the mutation-surface detector in the dry-run suite enforces.
        self._refuse_if_dry_run("_reconcile_for_retry", record.symbol)

        symbol = record.symbol

        order = self._read_order(alpaca_id)
        if order is None or type(order) is _UnmatchedRead:
            # F17 RC-1 R-1 (T-1 unreadable, T-2 not this order). State
            # cannot be established, so neither a fill nor a cancellation
            # can be confirmed and the order may still be working. REVOKE
            # FIRST (R3 O-1): nothing -- no log, alert, record write or
            # formatting -- runs before admission is closed, so another
            # thread cannot be admitted beside this order while we report.
            self._revoke_for_unproven_submission(
                REVOKE_REASON_SUBMISSION_UNPROVEN, client_order_id)
            if order is None:
                reason, token = "order_unreadable", "unreadable_after_timeout"
            else:
                reason = token = order.identity.token
            record.status = OrderStatus.PENDING
            record.error = (f"reconciliation failed: order unreadable "
                            f"({token}); {_UNPROVEN_REPORT}")
            # DIAGNOSTICS CANNOT UNDO CONTAINMENT (R3 O-3). An ordinary
            # failure here is recorded and absorbed; an interrupt
            # propagates, after the revocation it can no longer prevent.
            try:
                self._log_execution_incident(
                    symbol,
                    f"order {alpaca_id} could not be re-read after timeout "
                    f"({token}), so neither its fill nor its cancellation "
                    f"could be confirmed; {_UNPROVEN_REPORT}",
                    alert=True)
            except Exception as exc:
                record.error = f"{record.error}; {_DIAGNOSTICS_INCOMPLETE}"
                _warn_best_effort("R-1 incident report failed after "
                                  "revocation (%s)", type(exc).__name__)
            return _RetryPlan(reason=reason, unproven=True)

        status = _alpaca_status_str(order)
        cancel_error: Optional[str] = None
        #: Set only when a cancellation was attempted and came back
        #: ambiguous. False on every path that issued no DELETE.
        cancel_ambiguous = False
        #: THE SAFETY TRIGGER, AND IT IS ABOUT THE TARGET. Set when a
        #: cancellation was ATTEMPTED and the boundary's answer did not
        #: positively establish that the target is dead. It is deliberately
        #: NOT "a DELETE was answered": the boundary's own pre-DELETE read
        #: can end the operation without sending anything -- ABSENT, an
        #: inconclusive read, a permanent lookup failure -- and every one
        #: of those leaves the order just as able to fill as an
        #: acknowledged DELETE does. Only `TARGET_TERMINAL` is proof, and
        #: only because it is built from an exact read whose status is in
        #: this module's own trusted terminal sets. Every exit below that
        #: has not since proven the target dead must revoke when this is
        #: true: from here on an order that can still fill may be sitting
        #: at the venue, and the next bar would otherwise submit over it.
        target_unproven = False

        # If the order is still OPEN, abandon it FIRST. We have already given
        # up waiting, so cancelling is unconditionally the risk-reducing move
        # -- it stops further fills. Quantity validation deliberately happens
        # afterwards, against the confirming re-read, so that an order with
        # unreadable quantities is still cancelled rather than left live.
        if status not in _FILLED_STATUSES and status not in _TERMINAL_DEAD_STATUSES:
            # F17 SLICE B. THE PRE-READ ABOVE NO LONGER AUTHORISES A DELETE;
            # it decides only whether to ENTER the protected operation. It
            # was taken with no lease held and can be stale, so the decisive
            # read is the boundary's own, performed under the lease. A stale
            # "looks open" here can now only produce a protected no-op.
            #
            # NOTHING IS WRAPPED IN `except Exception` ANY MORE, and that is
            # deliberate. The old broad catch existed because the raw call
            # raised on outcomes that were not failures -- Alpaca 422s an
            # already-filled order. The boundary now CLASSIFIES those into
            # REJECTED or AMBIGUOUS and returns them as values, so the only
            # things that could still raise here are a missing capability, a
            # non-PAPER client, a revoked authority or a broken invariant --
            # every one of which must be loud. Swallowing them would turn a
            # misconfiguration into an ordinary "cancellation unconfirmed".
            outcome = self._protected_cancel(broker_order_id=alpaca_id,
                                             symbol=symbol,
                                             flow_ticket=flow_ticket)
            cancel_error = self._cancel_error_note(outcome)

            # AMBIGUITY FORBIDS A RETRY, NOT A READ. An earlier revision
            # returned here without re-reading, on the reasoning that
            # nothing a read established could make continuing safe. That
            # was wrong in a way the fill record pays for: the post-read
            # below is also what RECORDS how much actually filled, and
            # skipping it puts `filled_qty` back to 0.0 on exactly the path
            # where a late fill is most likely -- the under-reported
            # exposure R2-B3a exists to prevent. So the read still happens
            # and the evidence is still recorded; what ambiguity removes is
            # permission to act on it, enforced at the retry decision.
            # ONE POSITIVE EXEMPTION, NAMED EXPLICITLY. Written as "is not
            # TARGET_TERMINAL" rather than as a list of the unproven
            # members so that a disposition added to the enum later is
            # unproven by DEFAULT and has to be argued into the exemption,
            # never silently inherited into it.
            target_unproven = (
                outcome.disposition
                is not CancelDisposition.TARGET_TERMINAL)
            # UNCHANGED SEMANTICS. `state` is None on every non-MUTATED
            # disposition, so the `MUTATED` conjunct is redundant today and
            # kept anyway: it states the precondition the AMBIGUOUS branch
            # relies on instead of leaning on a property of another module.
            cancel_ambiguous = (
                outcome.disposition is CancelDisposition.MUTATED
                and outcome.state is CancelJournalState.AMBIGUOUS)
            if cancel_ambiguous:
                self._log_execution_incident(
                    symbol,
                    f"order {alpaca_id} cancellation was AMBIGUOUS: the "
                    f"venue may or may not have applied it, mutation "
                    f"authority has been revoked and no retry will be "
                    f"submitted (cancel_id={outcome.cancel_id})",
                    alert=True)

            # AN UNEXPECTED RAISE HERE STILL LEAVES AN UNPROVEN TARGET. The
            # reader itself swallows broker errors, so this catches the
            # unforeseen -- and authority is revoked BEFORE the exception
            # continues on its way, because the caller above logs and the
            # next bar would otherwise submit under authority nothing has
            # re-justified. The original exception is re-raised unchanged;
            # the halt applies to FUTURE mutation, not to this failure.
            try:
                order = self._read_order(alpaca_id)
            except BaseException:
                if target_unproven and not cancel_ambiguous:
                    self._revoke_for_unresolved_cancel_target()
                raise
            if order is None or type(order) is _UnmatchedRead:
                # F17 RC-1 RD-10(a): REVOKE BEFORE DIAGNOSTICS. AMBIGUITY
                # ALREADY REVOKED, under the lease. This is the other half:
                # a cancellation was attempted, nothing proved the target
                # dead, and the read that was supposed to settle it failed
                # or answered about another order. Revoking FIRST keeps the
                # incident log and its (possibly synchronous, networked)
                # alert from holding admission open beside a live order.
                if target_unproven and not cancel_ambiguous:
                    self._revoke_for_unresolved_cancel_target()
                # AMBIGUITY IS THE STRONGER REASON, so it is the one
                # recorded. "Could not re-read" and "the venue may hold a
                # cancellation we cannot account for" are different
                # operator situations, and the second subsumes the first:
                # authority is revoked either way, but only the ambiguous
                # form says why nothing may mutate until reconciliation
                # clears it.
                reason = ("cancel_ambiguous" if cancel_ambiguous
                          else "cancel_unconfirmed_unreadable")
                read_note = ("" if order is None
                             else f", {order.identity.token}")
                self._log_execution_incident(
                    symbol,
                    f"order {alpaca_id} could not be re-read after a "
                    f"cancellation request, so cancellation is UNCONFIRMED "
                    f"(cancel_error={cancel_error}, reason={reason}"
                    f"{read_note})",
                    alert=True)
                record.error = (
                    "cancellation ambiguous: authority revoked"
                    if cancel_ambiguous
                    else "cancellation unconfirmed: order unreadable")
                return _RetryPlan(reason=reason)
            status = _alpaca_status_str(order)

        # From here on `order`/`status` are the broker's authoritative final
        # word on this order.
        order_qty = self._safe_qty(getattr(order, "qty", None))
        filled = self._safe_qty(getattr(order, "filled_qty", None))

        # Unusable broker arithmetic. Fail closed rather than guess which of
        # the two numbers to believe.
        if order_qty is None or filled is None or order_qty <= 0.0:
            # F17 RC-1 RD-10(a): revoke before the incident is reported.
            if target_unproven and not cancel_ambiguous:
                self._revoke_for_unresolved_cancel_target()
            self._log_execution_incident(
                symbol,
                f"order {alpaca_id} reported unusable quantities "
                f"(qty={getattr(order, 'qty', None)!r}, "
                f"filled_qty={getattr(order, 'filled_qty', None)!r}, "
                f"status={status})",
                alert=True)
            record.error = "reconciliation failed: unusable quantities"
            return _RetryPlan(reason="unusable_quantities")

        if filled > order_qty:
            # F17 RC-1 RD-10(a): revoke before the incident is reported.
            if target_unproven and not cancel_ambiguous:
                self._revoke_for_unresolved_cancel_target()
            self._log_execution_incident(
                symbol,
                f"order {alpaca_id} reported filled_qty={filled} greater "
                f"than qty={order_qty} (status={status}) — an impossible "
                f"broker state",
                alert=True)
            record.filled_qty = filled
            record.error = "reconciliation failed: filled_qty exceeds qty"
            return _RetryPlan(filled_qty=filled, order_qty=order_qty,
                              reason="filled_exceeds_qty")

        # Whatever happens next, the broker-confirmed fill is now known and
        # must be recorded. Leaving 0.0 here is what made the order log
        # under-report real exposure on the late-fill path.
        record.filled_qty = filled
        # F17 RC-2 T-2 (H3): keep the original leg's price only when this
        # same read proves it under the strict grammar AND its filled_qty is
        # exactly the recorded `filled` (G-1(a), Decimal domain). Otherwise
        # the price stays 0.0 and a retry finalization falls back to T-1.
        if filled > 0.0:
            leg_price = _exact_quantity(
                getattr(order, "filled_avg_price", None))
            leg_qty = _exact_quantity(getattr(order, "filled_qty", None))
            if (leg_price is not None and leg_price > 0
                    and _float_of(leg_price) is not None
                    and leg_qty is not None
                    and leg_qty == Decimal(float.__repr__(filled))):
                record.filled_avg_price = _float_of(leg_price)

        # Fully filled -- including a fill that landed after the last poll or
        # during the cancellation attempt. No retry is owed.
        if status in _FILLED_STATUSES or filled >= order_qty:
            return _RetryPlan(
                already_filled=True, filled_qty=filled, order_qty=order_qty,
                reason="late_fill" if cancel_error else "already_filled")

        # AMBIGUITY STOPS HERE, and deliberately AFTER `record.filled_qty`
        # was set and after the FILLED branch above. A confirmed fill is
        # still a fill and is still finalized; what must not happen is a
        # REPLACEMENT, because this process cannot say whether its own
        # DELETE was applied. Authority was revoked under the lease, so a
        # retry would raise `MutationHaltError` from the submit path --
        # refusing here makes it a recorded reconciliation decision rather
        # than an exception nobody expected.
        if cancel_ambiguous:
            self._log_execution_incident(
                symbol,
                f"order {alpaca_id} is {status!r} after an AMBIGUOUS "
                f"cancellation; no retry will be submitted "
                f"(filled_qty={filled}, qty={order_qty})",
                alert=True)
            record.error = "cancellation ambiguous: authority revoked"
            return _RetryPlan(filled_qty=filled, order_qty=order_qty,
                              reason="cancel_ambiguous")

        # Not filled and not dead: a successful cancel API return is NOT
        # proof the order cannot still fill. The record must not claim
        # CANCELLED here.
        if status not in _TERMINAL_DEAD_STATUSES:
            # THE CASE THIS SLICE EXISTS FOR. A cancellation was attempted,
            # nothing proved the target dead, and the exact read above shows
            # it still capable of filling. It does not matter whether the
            # venue acknowledged a DELETE, refused one, or the boundary's
            # pre-DELETE read ended the operation before one was sent --
            # the order can still execute either way. Refusing THIS retry
            # was already correct and is not enough: the process stays
            # alive, the next bar computes its allocation from FILLED
            # positions, sees the same gap, and submits again while the old
            # order can still execute. Revoking is what makes that
            # impossible -- and F17 RC-1 RD-10(a) makes it the FIRST thing
            # this branch does, before the incident log and its alert.
            if target_unproven:
                self._revoke_for_unresolved_cancel_target()
            self._log_execution_incident(
                symbol,
                f"order {alpaca_id} is still {status!r} after a cancellation "
                f"request, so it may still fill; cancellation is UNCONFIRMED "
                f"(filled_qty={filled}, qty={order_qty}, "
                f"cancel_error={cancel_error})",
                alert=True)
            record.error = f"cancellation unconfirmed: status={status}"
            return _RetryPlan(filled_qty=filled, order_qty=order_qty,
                              reason="cancel_unconfirmed_open")

        record.status = OrderStatus.CANCELLED
        return self._plan_from_remaining(record, order_qty, filled,
                                         requested_qty, status)

    def _plan_from_remaining(
        self,
        record: OrderRecord,
        order_qty: float,
        filled: float,
        requested_qty: float,
        status: str,
    ) -> "_RetryPlan":
        """
        Turn a confirmed-dead order into a retry plan.

        `status=CANCELLED` plus a broker-confirmed `filled_qty` represents
        "terminally cancelled after a partial fill" exactly, so no OrderStatus
        member needed to be added -- PARTIALLY_FILLED would lose the fact
        that the order is now dead, which is the safety-relevant half.
        """
        remaining = max(order_qty - filled, 0.0)
        if remaining <= 0.0:
            return _RetryPlan(filled_qty=filled, order_qty=order_qty,
                              reason="nothing_remaining")

        if requested_qty > 0 and order_qty > requested_qty:
            # Sanity reference only: the broker should never report a larger
            # quantity than was requested. Refuse rather than retry against
            # a number we cannot explain.
            self._log_execution_incident(
                record.symbol,
                f"broker reported qty={order_qty} for an order requested at "
                f"{requested_qty}; refusing to retry against an "
                f"unexplained quantity (status={status})",
                alert=True)
            return _RetryPlan(filled_qty=filled, order_qty=order_qty,
                              reason="qty_exceeds_request")

        return _RetryPlan(allowed=True, qty=remaining, filled_qty=filled,
                          order_qty=order_qty, reason="remaining")

    def _clamp_sell_retry_qty(self, symbol: str,
                              remaining: float) -> Optional[float]:
        """
        Bound a SELL retry by the current long position (R2-B3a).

        A SELL is exposure-REDUCING, which is why it keeps its retry. But an
        oversold retry crosses through zero into a SHORT, and this strategy
        has no short state at all: `regime_strategies.Direction` is LONG or
        FLAT, nothing produces or manages a negative position, and
        PositionTracker mirrors broker positions so it would ingest one as
        real. That makes an oversell strictly worse than a BUY overfill --
        an oversized long is a state the system understands.

        Returns the clamped quantity, or None to refuse the retry. Refusing
        is correct whenever the position cannot be established: not selling
        risks holding exposure, while selling blind risks manufacturing a
        position class the strategy cannot reason about.

        Read-only. `close_position` and `close_all_positions` are retired and
        refuse before any read or send, so neither can oversell.

        BROKER IDENTITY, NOT DOMAIN IDENTITY (R2-B7). *symbol* arrives as the
        CANONICAL tradable symbol -- the caller passes `signal.symbol` -- and
        that is invalid at `/v2/positions/{id}`, which names the HELD ASSET.
        Before B7 this sent "SOL/USD", producing a bare 404 whose message
        contains neither "404" nor "position does not exist", so
        `AlpacaClient.get_position` re-raised instead of returning None and
        `_with_retry` treated it as retryable: TEN attempts with exponential
        backoff and then a CRITICAL alert claiming the position could not be
        established. The clamp failed CLOSED, so no oversell was possible --
        but a risk-reducing crypto SELL retry could never execute, and the
        trading cycle stalled. Translating the identifier removes both.

        RETRY COST, CORRECTED TWICE. This docstring previously put that stall
        at ~511 s = 8.5 minutes. Under the pre-F15 loop it was actually
        ~1023 s = 17.05 minutes: `delay = base * 2 ** attempt` over ten
        attempts sleeps 1+2+4+...+512, and the tenth sleep ran even though
        the loop exited straight afterwards to re-raise. Audit **F15**
        (`ea1a2a7`) then changed the answer again -- a structured 404 now
        fails fast, one call and no sleep -- so this path no longer stalls at
        all. For the classes that still retry, repo-level exhaustion is
        1+2+4+...+256 = **511 s = 8.52 minutes** over nine sleeps, excluding
        alpaca-py's own internal retry of 429 and 504.

        `_with_retry`'s treatment of AMBIGUOUS failures -- 5xx, read timeouts
        -- is still deferred, as audit F17.
        """
        lookup_symbol = _broker_symbol(symbol, self._symbol_map)
        if lookup_symbol != symbol:
            logger.debug(
                "SELL clamp: looking up broker position for %s as %s "
                "(held-asset identifier)", symbol, lookup_symbol,
            )
        try:
            position = self._client.get_position(lookup_symbol)
        except Exception as exc:
            self._log_execution_incident(
                symbol,
                f"current position could not be established before a SELL "
                f"retry ({type(exc).__name__}: {exc}); refusing rather than "
                f"risk selling through zero into a short",
                alert=True)
            return None

        if position is None:
            self._log_execution_incident(
                symbol,
                "no open position before a SELL retry, so the remainder "
                "would create a short; refused",
                alert=True)
            return None

        held = self._safe_qty(getattr(position, "qty", None))
        if held is None or held <= 0.0:
            self._log_execution_incident(
                symbol,
                f"position quantity {getattr(position, 'qty', None)!r} is "
                f"not a usable long before a SELL retry; refused",
                alert=True)
            return None

        return min(remaining, held)

    def _log_stale_refusal(self, action: str, symbol: str, kind: str,
                           exc: Exception) -> None:
        """
        Emit the durable record BEFORE the refusal propagates.

        Several existing callers wrap executor calls in `except Exception`,
        which would soften a bare raise into an error log, so the CRITICAL
        line is what guarantees a trace. Carries no credential, account id,
        balance or quantity.
        """
        message = (
            "[STALE PROVENANCE] refusing %s for %s at the OrderExecutor "
            "boundary: %s provenance is not fresh — no broker call was made. "
            "The Orchestrator gates should have refused this earlier, so this "
            "indicates a bypass, a delayed signal, or a retry that aged out. "
            "%s"
        )
        logger.critical(message, action, symbol, kind, exc)
        if self._logger is not None:
            try:
                self._logger.critical(message, action, symbol, kind, exc)
            except Exception:  # pragma: no cover - logger is best-effort
                pass

    # ------------------------------------------------------------------
    # Public — signal-driven order submission
    # ------------------------------------------------------------------

    def close_ordinary_admission(self) -> None:
        """Shutdown step-1 closure of ordinary admission."""
        self._ordinary_admission.close()

    def ordinary_flows_active(self) -> int:
        """Live flow-ticket count."""
        return self._ordinary_admission.flows_active()

    def wait_ordinary_flows_drained(self, timeout: float) -> bool:
        """Bounded drain of admitted flows."""
        return self._ordinary_admission.wait_drained(timeout)

    def submit_order(self, signal, risk_decision, *,
                     intent: OrderIntent) -> FillResult:
        """
        Submit a limit order for *signal* after risk approval.

        Steps:
          1. Verify approval.
          2. Determine share count from risk_decision.adjusted_size or
             proposed_weight.
          3. Resolve the limit price. BUY: the B1/B2-validated decision-time
             ask, verbatim, or REFUSE (R2-B4). SELL: bar close minus the
             configured offset, unchanged.
          4. Venue quantity admissibility for crypto BUYs (R2-B3c).
          5. Submit as LimitOrderRequest; poll for fill.
          6. If not filled within timeout: reconcile order state (R2-B3a),
             then at most ONE bounded retry -- a fresh, newly validated
             quote for BUY (R2-B3b), market for SELL.

        Args:
            signal:        TradeSignal instance.
            risk_decision: RiskDecision that must be approved.

        Returns:
            FillResult with success flag and the updated OrderRecord.
        """
        self._refuse_if_dry_run("submit_order", signal.symbol)
        # Flow admission (D8 lifecycle; OD-PS1);
        # dry-run refusal above stays FIRST (PS-7).
        with self._ordinary_admission.enter_flow() as flow_ticket:

            # Approval and the EXACT action, before freshness and before any
            # read (F12 S4). Both are pure checks of the decision object.
            if not risk_decision.approved:
                raise ValueError(
                    f"Cannot submit order for {signal.symbol}: "
                    f"risk_decision not approved ({risk_decision.reason.value})"
                )
            # F12 S4: this boundary accepts EXACTLY DecisionAction.ENTRY, by
            # identity. A missing field reads as the private `_NO_ACTION`
            # sentinel -- never as ENTRY -- and a str, a foreign enum with an
            # equal value or REDUCE is refused. A reduction goes only through
            # `submit_reduction`.
            action = getattr(risk_decision, "action", _NO_ACTION)
            if type(action) is not DecisionAction \
                    or action is not DecisionAction.ENTRY:
                raise ValueError(
                    f"Cannot submit order for {signal.symbol}: submit_order "
                    f"accepts only DecisionAction.ENTRY, got {action!r}")

            # Freshness backstop (R2-A3), BUY side only. A "sell" TradeSignal
            # reduces exposure -- the crypto path emits Direction.FLAT -> "sell"
            # -- and stale data must never trap the bot in a position.
            if str(getattr(signal, "side", "")).lower() == "buy":
                self._refuse_if_stale_for_new_exposure(
                    "submit_order", signal.symbol,
                    getattr(signal, "market_data_asof", None),
                    getattr(signal, "regime_asof", None),
                )

            # IDENTITY IS THE CALLER'S (audit F17-5). The trade is NAMED by the
            # decision layer, above this boundary, and this method ADOPTS that
            # name rather than minting one. The difference is the whole point:
            # a `trade_id` minted here is born on ENTRY to the executor, so a
            # caller that re-entered -- today by exception-and-retry, tomorrow
            # by any wrapper someone adds -- would submit a second order under
            # a second, unrelated identity, and nothing could afterwards tell
            # the two apart. An identity minted ABOVE re-entry survives it.
            #
            # NO FALLBACK, DELIBERATELY. `intent` is keyword-only and required,
            # so omitting it is a TypeError at the call site. A default of None
            # handled here by minting one would be indistinguishable from the
            # defect this unit removes -- it would restore executor-owned
            # identity under a name that merely looks safer.
            #
            # VALIDATED, NOT TRUSTED. `OrderIntent` is a NamedTuple, so a
            # caller can build one directly with any values; and `kind` is
            # checked because this is the ENTRY path specifically -- a CLOSE or
            # a retry identity arriving here would mean the caller confused two
            # different broker orders. Symbol, side and quantity are NOT
            # cross-checked: they are deliberately not part of identity (see
            # core/order_intent.py), and validating them here would re-create
            # the coupling that module exists to avoid.
            if not isinstance(intent, OrderIntent):
                raise OrderIntentError(
                    f"submit_order requires an OrderIntent, got {intent!r} of "
                    f"type {type(intent).__name__}. The caller owns the trade "
                    f"identity; the executor does not mint one."
                )
            if intent.kind is not IntentKind.ENTRY:
                raise OrderIntentError(
                    f"submit_order requires an ENTRY intent, got "
                    f"{intent.kind!r}. Retry and close identities name "
                    f"different broker orders and must not enter here."
                )
            # ONE ENTRY PER TRADE (audit F17-5). `new_intent` bounds the ordinal
            # to 1..MAX_ORDINAL, which is a SCHEMA rule; that a trade has exactly
            # one ENTRY is a SUBMISSION rule, and only this boundary owns it.
            #
            # WHY IT IS WORTH A CHECK WHILE THE ORDINAL IS STILL INVISIBLE. The
            # ordinal reaches no broker request today, so `ENTRY/2` currently
            # submits an order indistinguishable from `ENTRY/1`. The moment the
            # identity is encoded onto a request, that stops being true: the two
            # would encode to DIFFERENT venue identities and become two
            # independently reconcilable orders under one trade the risk layer
            # approved ONCE. Nothing downstream would refuse the second -- both
            # are well-formed, both correlate, neither looks wrong. The guard is
            # cheap now and unavailable to add quietly later.
            #
            # The identifier of the encoder is deliberately not spelled here:
            # `tests/test_order_intent.py` and three journal test modules pin
            # its ABSENCE from this file by substring, and prose naming it would
            # fire those scope tripwires for no behavioural reason.
            #
            # DELIBERATELY NOT IN `new_intent`. Other kinds legitimately carry
            # higher ordinals -- REBALANCE_LEG distinguishes legs by ordinal --
            # so a global rule would forbid a shape the identity module exists
            # to express.
            if intent.ordinal != 1:
                raise OrderIntentError(
                    f"submit_order requires ENTRY ordinal 1, got "
                    f"{intent.ordinal!r}. One logical decision opens one entry; "
                    f"a second ENTRY under the same trade would be a broker "
                    f"order the risk decision never authorised."
                )

            trade_id = intent.trade_id
            shares = self._resolve_shares(signal, risk_decision)

            alpaca_side = (
                alpaca_OrderSide.BUY if signal.side.lower() == "buy" else alpaca_OrderSide.SELL
            )

            # Initial limit price (R2-B4). The two sides are priced from
            # DIFFERENT evidence, and that asymmetry is the safety property:
            #
            #   BUY  -- new exposure. Priced from the B1/B2-validated
            #           decision-time ask, VERBATIM, or REFUSED. New exposure
            #           must never be priced from evidence weaker than the
            #           evidence that authorised it.
            #   SELL -- risk reducing. Priced from the bar close minus the
            #           configured offset, unchanged by B4. SELL bypasses B2 by
            #           design (long-only: `sell` can only reduce), so it carries
            #           NO validated decision-time quote -- bid/ask are still
            #           0.0/0.0. Requiring quote evidence here would let a dead
            #           feed or a wide book impede an exit, which inverts the
            #           safety property. A dead feed must never trap the bot in
            #           a position.
            if alpaca_side == alpaca_OrderSide.BUY:
                limit_price, evidence_refusal = \
                    self._initial_buy_limit_from_evidence(signal)
                if evidence_refusal is not None:
                    record = OrderRecord(
                        trade_id=trade_id, symbol=signal.symbol, side=signal.side,
                        order_type="limit", qty=shares, limit_price=None,
                        stop_loss=signal.stop_loss, take_profit=None,
                        submitted_at=datetime.utcnow(), filled_at=None,
                        filled_qty=0.0, filled_avg_price=0.0,
                        status=OrderStatus.FAILED, alpaca_order_id=None,
                        regime_at_entry=signal.regime_name,
                        confidence_at_entry=signal.confidence,
                        risk_decision_id=str(id(risk_decision)),
                        error=f"quote evidence unusable: {evidence_refusal}",
                    )
                    self._order_log[trade_id] = record
                    return FillResult(
                        trade_id=trade_id, order_record=record, success=False,
                        message=f"order not submitted ({evidence_refusal})")
            else:
                limit_price = self._compute_limit_price(
                    signal.entry_price, signal.side)

            # Venue quantity admissibility (R2-B3c), BEFORE the broker sees it.
            # Crypto only -- equities report no authoritative minimum. A BUY
            # below the venue minimum is refused here rather than left for the
            # broker to reject, so an inadmissible order produces ZERO
            # submissions. Sizing is untouched: this judges the quantity
            # RiskManager already chose, it never proposes one.
            refusal = self._crypto_quantity_refusal(
                signal.symbol, shares,
                is_buy=(alpaca_side == alpaca_OrderSide.BUY))
            if refusal is not None:
                record = OrderRecord(
                    trade_id=trade_id, symbol=signal.symbol, side=signal.side,
                    order_type="limit", qty=shares, limit_price=limit_price,
                    stop_loss=signal.stop_loss, take_profit=None,
                    submitted_at=datetime.utcnow(), filled_at=None,
                    filled_qty=0.0, filled_avg_price=0.0,
                    status=OrderStatus.FAILED, alpaca_order_id=None,
                    regime_at_entry=signal.regime_name,
                    confidence_at_entry=signal.confidence,
                    risk_decision_id=str(id(risk_decision)),
                    error=f"quantity inadmissible: {refusal}",
                )
                self._order_log[trade_id] = record
                return FillResult(
                    trade_id=trade_id, order_record=record, success=False,
                    message=f"order not submitted ({refusal})")

            order_req = LimitOrderRequest(
                symbol=signal.symbol,
                qty=shares,
                side=alpaca_side,
                time_in_force=self._time_in_force_for(signal.symbol),
                limit_price=limit_price,
            )

            # THE PROTECTED SEND (audit F17-6). Write-before-submit, one attempt,
            # and a durable outcome, for THIS send only -- the retry below is a
            # separate broker mutation under a separate identity and is not routed
            # through the boundary in this slice.
            #
            # A REFUSAL IS NOT A BROKER FAILURE, so it is deliberately NOT caught
            # here. A missing capability, a non-PAPER client, a failed PREPARED
            # append or a refused permit all mean nothing was sent, and reporting
            # them as an ordinary unfilled order would hide a safety event inside
            # the same FillResult a rejected order produces. They propagate to the
            # callback, which logs them.
            #
            # D-7: THE ONE EXCEPTION. Shutdown closed ordinary mutation
            # admission after this flow was admitted but before its initial
            # send was admitted. `require_mutation_open` refuses as the first
            # statement of the lease body -- before `request_factory()`, any
            # PREPARED record, permit or send -- so nothing was written or
            # sent, and the approved not-submitted result is returned. Only
            # this subclass is caught; every other refusal still propagates.
            try:
                outcome = self._protected_initial_submit(
                    intent=intent, order_req=order_req)
            except OrdinaryMutationClosedError:
                record = OrderRecord(
                    trade_id=trade_id, symbol=signal.symbol,
                    side=signal.side, order_type="limit", qty=shares,
                    limit_price=limit_price, stop_loss=signal.stop_loss,
                    take_profit=None, submitted_at=datetime.utcnow(),
                    filled_at=None, filled_qty=0.0, filled_avg_price=0.0,
                    status=OrderStatus.FAILED, alpaca_order_id=None,
                    regime_at_entry=signal.regime_name,
                    confidence_at_entry=signal.confidence,
                    risk_decision_id=str(id(risk_decision)),
                    error=D7_NOT_SUBMITTED_ERROR,
                )
                self._order_log[trade_id] = record
                return FillResult(
                    trade_id=trade_id, order_record=record, success=False,
                    message=D7_NOT_SUBMITTED_MESSAGE)

            if outcome.state is not JournalState.ACKNOWLEDGED:
                # REJECTED or AMBIGUOUS: the broker was called exactly once and
                # the result is durably recorded. The original broker exception is
                # carried through unchanged so this path produces the same record
                # and the same message it produced before the boundary existed.
                # An AMBIGUOUS outcome reached by a SUCCESSFUL call -- a returned
                # identity that did not match, or a missing broker order id --
                # carries no exception, so the boundary's own bounded note is the
                # honest description of what happened.
                exc = outcome.exception
                if exc is None:
                    exc = ProtectedSubmissionError(
                        "broker submission outcome %s for %s: %s"
                        % (outcome.state.value, outcome.client_order_id,
                           getattr(outcome.observation, "note", None)
                           or "no further detail recorded")
                    )
                record = OrderRecord(
                    trade_id=trade_id,
                    symbol=signal.symbol,
                    side=signal.side,
                    order_type="limit",
                    qty=shares,
                    limit_price=limit_price,
                    stop_loss=signal.stop_loss,
                    take_profit=None,
                    submitted_at=datetime.utcnow(),
                    filled_at=None,
                    filled_qty=0.0,
                    filled_avg_price=0.0,
                    status=OrderStatus.FAILED,
                    alpaca_order_id=None,
                    regime_at_entry=signal.regime_name,
                    confidence_at_entry=signal.confidence,
                    risk_decision_id=str(id(risk_decision)),
                    error=str(exc),
                )
                self._order_log[trade_id] = record
                if self._logger:
                    self._logger.log_error(f"submit_order failed for {signal.symbol}: {exc}")
                return FillResult(
                    trade_id=trade_id,
                    order_record=record,
                    success=False,
                    message=str(exc),
                )

            order = outcome.broker_order

            alpaca_id = str(order.id)
            record = OrderRecord(
                trade_id=trade_id,
                symbol=signal.symbol,
                side=signal.side,
                order_type="limit",
                qty=shares,
                limit_price=limit_price,
                stop_loss=signal.stop_loss,
                take_profit=None,
                submitted_at=datetime.utcnow(),
                filled_at=None,
                filled_qty=0.0,
                filled_avg_price=0.0,
                status=OrderStatus.SUBMITTED,
                alpaca_order_id=alpaca_id,
                regime_at_entry=signal.regime_name,
                confidence_at_entry=signal.confidence,
                risk_decision_id=str(id(risk_decision)),
            )
            self._order_log[trade_id] = record

            # F17 RC-1 (T-6/T-7, RD-8 a). THE INITIAL POST-ACKNOWLEDGEMENT
            # REGION: the poll, reconciliation (its pre-read, the protected
            # cancel and the post-read) and the FILLED finalizations. The order
            # is acknowledged at the venue from here on, so ANY exception that
            # escapes this assessment -- an interrupt during the poll's sleep,
            # a `SystemExit`, an unforeseen error -- leaves its disposition
            # unproven. Authority is revoked through the single-call helper and
            # the original exception is re-raised unchanged with a bare
            # `raise`. If the helper itself fails, that failure propagates with
            # the original as `__context__`; nothing here is ever reported as
            # success. It ends BEFORE retry dispatch, because a dispatched
            # retry means an identity-checked read proved the original dead.
            try:
                final_status = self._poll_for_fill(alpaca_id, self._timeout)

                if final_status == OrderStatus.FILLED:
                    return self._finalize_fill(record, alpaca_id, success=True,
                                               message="limit order filled",
                                               client_order_id=outcome.client_order_id,
                                               submitted_qty=order_req.qty)

                # Not filled within the timeout. Reconcile against the broker
                # before considering a retry (R2-B3a).
                #
                # The pre-B3a code cancelled, swallowed any exception, asserted
                # CANCELLED locally, and retried the ORIGINAL quantity -- which
                # double-filled on a partial fill, on a late fill, and whenever
                # the cancel raised. Reconciliation is now the only source of
                # truth for both "can this order still fill?" and "how much is
                # still owed?".
                plan = self._reconcile_for_retry(
                    alpaca_id, record, shares,
                    client_order_id=outcome.client_order_id,
                    flow_ticket=flow_ticket)
                self._order_log[trade_id] = record

                if plan.already_filled:
                    # Includes the late-fill race: the order filled after the
                    # last poll, so no retry is owed and the real fill is
                    # recorded.
                    return self._finalize_fill(
                        record, alpaca_id, success=True,
                        message=f"limit order filled ({plan.reason})",
                        client_order_id=outcome.client_order_id,
                        submitted_qty=order_req.qty)
            except BaseException:
                self._revoke_for_unproven_submission(
                    REVOKE_REASON_SUBMISSION_UNPROVEN, outcome.client_order_id)
                raise

            if not plan.allowed:
                # Reconciliation refused. It has already logged CRITICAL and, for
                # the states where exposure may differ from intent, alerted.
                if plan.filled_qty > 0.0:
                    self._log_execution_incident(
                        signal.symbol,
                        f"partial fill of {plan.filled_qty} of {plan.order_qty} "
                        f"left unfinished: no safe retry was possible "
                        f"({plan.reason})",
                        alert=True)
                # F17 RC-1: the established reason token stays first, and an
                # R-1 exit appends its fixed unproven report after it.
                message = (f"limit order not filled within timeout; no retry "
                           f"submitted ({plan.reason})")
                if plan.unproven:
                    message = f"{message}; {record.error}"
                return FillResult(
                    trade_id=trade_id,
                    order_record=record,
                    success=False,
                    message=message,
                )

            retry_qty = plan.qty

            # SELL retries are bounded by the current long position so a
            # reduction can never cross through zero into a short.
            if alpaca_side == alpaca_OrderSide.SELL:
                clamped = self._clamp_sell_retry_qty(signal.symbol, retry_qty)
                if clamped is None or clamped <= 0.0:
                    return FillResult(
                        trade_id=trade_id,
                        order_record=record,
                        success=False,
                        message=("limit order not filled within timeout; SELL "
                                 "retry refused (position not safely "
                                 "established)"),
                    )
                retry_qty = clamped

            if self._retry_as_market:
                # RETRY DISPATCH (R2-B3b). Explicit, and asymmetric on purpose.
                #
                # BUY / new exposure is NEVER submitted unpriced: it goes to
                # _submit_bounded_retry, which fetches one fresh quote, validates
                # it through R2-B1 and R2-B2, and prices a LimitOrderRequest at
                # the validated ask. SELL keeps the unpriced market retry because
                # it reduces exposure and failing to exit is worse than slippage.
                #
                # RETRY IDENTITY IS DERIVED, NEVER MINTED (audit F17-5). Both
                # retries are GENUINELY NEW broker orders -- a bounded retry
                # re-prices from a freshly fetched and revalidated quote -- so
                # each needs its own name. But they belong to the SAME trade,
                # so the name is derived from the caller's `trade_id` with a
                # different kind, never from a fresh uuid. That is exactly the
                # case core/order_intent.py cites as proving `trade_id` alone
                # cannot name a broker order.
                #
                # Ordinal is 1 on both paths because a retry is never retried
                # (the one-retry cap below), so no allocator is needed here.
                if alpaca_side == alpaca_OrderSide.BUY:
                    return self._submit_bounded_retry(
                        signal, record, retry_qty, trade_id,
                        intent=new_intent(
                            intent.trade_id, IntentKind.BOUNDED_BUY_RETRY, 1),
                    )
                return self._submit_market_retry(
                    signal, record, retry_qty, alpaca_side, trade_id,
                    intent=new_intent(
                        intent.trade_id, IntentKind.MARKET_RETRY, 1),
                )

            if plan.filled_qty > 0.0:
                logger.warning(
                    "%s: limit order partially filled %s of %s and market retry "
                    "is disabled by config; remainder %s abandoned.",
                    signal.symbol, plan.filled_qty, plan.order_qty, retry_qty,
                )
            return FillResult(
                trade_id=trade_id,
                order_record=record,
                success=False,
                message="limit order not filled within timeout; market retry disabled",
            )

    # ------------------------------------------------------------------
    # F12 S4: bounded reduction route (inactive; no production caller)
    # ------------------------------------------------------------------

    def submit_reduction(self, signal, risk_decision, *, intent,
                         clamp) -> ReductionResult:
        """
        Submit ONE bounded, protected SELL reduction (F12 S4). NO PRODUCTION
        CALLER: activation is a later, separately authorised slice.

        ORDER (preflight cc1aa1e7 §4.1), and nothing stateful before step 4:
          1. dry-run refusal, first;
          2. ordinary flow admission (closed -> NO_SEND_PROVEN(ADMISSION_
             CLOSED), returned with no input examined);
          3. pure validation: exact `DecisionAction.REDUCE`, approved, SELL,
             `rb/1` intent, finite positive quantity, exact
             `ReductionClampInputs` for the signal's symbol;
          4. `_protected_submit`: lease -> admission -> the in-lease factory
             (binding from this executor's own submission boundary, a fresh
             bracketed observation through this executor's own client, the
             clamp) -> PREPARED -> one SELL LIMIT send.

        After an ACKNOWLEDGED initial order: poll; FILLED, or reconcile
        (`_reconcile_for_retry`, the same one-protected-cancel path ENTRY
        uses); at most ONE `mr/1` market retry, only on positive terminal
        proof, capped by the authoritative remainder, the approved quantity
        less the chain's fills and -- inside the retry's own lease -- the
        fresh conservative sellable quantity. Any exception in that region
        revokes authority and re-raises.

        A fresh listing of the original after its terminal proof is a
        CONTRADICTION: the retry clamp revokes authority inside the retry's
        lease, before refusing (§2.1). Here only the original's CURRENT
        terminality is downgraded locally; no durable fact is rewritten.

        Returns:
            ReductionResult. Any exception escaping this method is NOT
            NO_SEND evidence (S6 obligation C4).
        """
        self._refuse_if_dry_run("submit_reduction",
                                str(getattr(signal, "symbol", "")))
        with contextlib.ExitStack() as flow_scope:
            try:
                flow_ticket = flow_scope.enter_context(
                    self._ordinary_admission.enter_flow())
            except OrdinaryMutationClosedError:
                return ReductionResult(
                    trade_id=getattr(intent, "trade_id", None),
                    symbol=getattr(signal, "symbol", None),
                    approved_qty=None,
                    attempts=(ReductionAttempt(
                        intent=intent,
                        disposition=AttemptDisposition.NO_SEND_PROVEN,
                        no_send_stage=NoSendStage.ADMISSION_CLOSED,
                        client_order_id=None, broker_order_id=None,
                        sent_qty=None, filled_qty=Decimal(0),
                        terminal=AttemptTerminal.NOT_APPLICABLE, clamp=None,
                        reason=REDUCTION_REFUSED_AT_FLOW),),
                    fill=None,
                    authority_state=self._lease_authority_state_value())

            # 3. PURE VALIDATION. No read, clock, client, quote, journal or
            #    lease is touched before every check below has passed.
            action = getattr(risk_decision, "action", _NO_ACTION)
            if type(action) is not DecisionAction \
                    or action is not DecisionAction.REDUCE:
                raise ValueError(
                    f"submit_reduction accepts only DecisionAction.REDUCE, "
                    f"got {action!r}")
            if getattr(risk_decision, "approved", None) is not True:
                raise ValueError("submit_reduction requires an approved "
                                 "risk decision")
            if str(getattr(signal, "side", "")).lower() != "sell":
                raise ValueError("submit_reduction is SELL-only")
            if not isinstance(intent, OrderIntent):
                raise OrderIntentError(
                    f"submit_reduction requires an OrderIntent, got "
                    f"{type(intent).__name__}")
            if intent.kind is not IntentKind.REBALANCE_LEG \
                    or intent.ordinal != 1:
                raise OrderIntentError(
                    f"submit_reduction requires a REBALANCE_LEG intent with "
                    f"ordinal 1, got {intent.kind!r}/{intent.ordinal!r}")
            try:
                approved_qty = pdc.to_decimal(
                    getattr(risk_decision, "adjusted_size", None),
                    "adjusted_size", minimum=Decimal(0))
            except pdc.DecisionInputError as exc:
                raise ValueError(f"submit_reduction: {exc}") from None
            if not approved_qty > 0:
                raise ValueError("submit_reduction requires a positive "
                                 "approved quantity")
            if type(clamp) is not ReductionClampInputs:
                raise TypeError(
                    f"submit_reduction requires ReductionClampInputs, got "
                    f"{type(clamp).__name__}")
            if clamp.symbol != signal.symbol:
                raise ValueError(
                    f"clamp inputs are for {clamp.symbol!r}, signal is for "
                    f"{signal.symbol!r}")

            trade_id = intent.trade_id
            symbol = signal.symbol
            initial = {}

            def _reduction_initial_request():
                """In-lease factory: fresh bracket, clamp, SELL LIMIT."""
                clamped = self._reduction_clamp_quantity(
                    clamp, approved_qty, signal=signal)
                initial["clamp"] = clamped.evidence
                initial["sent_qty"] = clamped.send_qty
                return clamped.request

            def _not_submitted_record(error):
                return OrderRecord(
                    trade_id=trade_id, symbol=symbol, side="sell",
                    order_type="limit", qty=float(approved_qty),
                    limit_price=None,
                    stop_loss=getattr(signal, "stop_loss", 0.0),
                    take_profit=None, submitted_at=datetime.utcnow(),
                    filled_at=None, filled_qty=0.0, filled_avg_price=0.0,
                    status=OrderStatus.FAILED, alpaca_order_id=None,
                    regime_at_entry=getattr(signal, "regime_name", ""),
                    confidence_at_entry=getattr(signal, "confidence", 0.0),
                    risk_decision_id=str(id(risk_decision)), error=error)

            def _result(attempts, fill):
                return ReductionResult(
                    trade_id=trade_id, symbol=symbol,
                    approved_qty=approved_qty, attempts=tuple(attempts),
                    fill=fill, authority_state=self._lease_authority_state_value())

            # 4. THE FIRST STATEFUL STEP: the protected send.
            try:
                outcome = self._protected_submit(
                    intent=intent,
                    request_factory=_reduction_initial_request,
                    where="submit_reduction", symbol=symbol)
            except OrdinaryMutationClosedError as closed:
                record = _not_submitted_record(D7_NOT_SUBMITTED_ERROR)
                self._order_log[trade_id] = record
                return _result([ReductionAttempt(
                    intent=intent,
                    disposition=AttemptDisposition.NO_SEND_PROVEN,
                    no_send_stage=NoSendStage.ADMISSION_CLOSED,
                    client_order_id=None, broker_order_id=None,
                    sent_qty=None, filled_qty=Decimal(0),
                    terminal=AttemptTerminal.NOT_APPLICABLE, clamp=None,
                    reason=closed.reason)],
                    FillResult(trade_id=trade_id, order_record=record,
                               success=False,
                               message=D7_NOT_SUBMITTED_MESSAGE))
            except RetryPreflightRefusal as refusal:
                record = _not_submitted_record(
                    f"reduction refused: {refusal.reason}")
                self._order_log[trade_id] = record
                return _result([ReductionAttempt(
                    intent=intent,
                    disposition=AttemptDisposition.NO_SEND_PROVEN,
                    no_send_stage=NoSendStage.FACTORY_REFUSED,
                    client_order_id=None, broker_order_id=None,
                    sent_qty=None, filled_qty=Decimal(0),
                    terminal=AttemptTerminal.NOT_APPLICABLE, clamp=None,
                    reason=refusal.reason)],
                    FillResult(trade_id=trade_id, order_record=record,
                               success=False,
                               message=f"reduction not submitted "
                                       f"({refusal.reason})"))

            sent_qty = initial["sent_qty"]
            clamp_evidence = initial["clamp"]

            if outcome.state is not JournalState.ACKNOWLEDGED:
                # REJECTED leaves authority ALLOWED; AMBIGUOUS was revoked
                # inside the lease by the core. Neither is retried, and
                # nothing is looked up or resent.
                rejected = outcome.state is JournalState.REJECTED
                record = _not_submitted_record(
                    f"reduction {outcome.state.value} "
                    f"({outcome.client_order_id})")
                self._order_log[trade_id] = record
                return _result([ReductionAttempt(
                    intent=intent,
                    disposition=(AttemptDisposition.REJECTED if rejected
                                 else AttemptDisposition.AMBIGUOUS),
                    no_send_stage=None,
                    client_order_id=outcome.client_order_id,
                    broker_order_id=None, sent_qty=sent_qty,
                    filled_qty=Decimal(0) if rejected else None,
                    terminal=(AttemptTerminal.NOT_APPLICABLE if rejected
                              else AttemptTerminal.NOT_PROVEN),
                    clamp=clamp_evidence,
                    reason=f"initial_{outcome.state.value}")],
                    FillResult(trade_id=trade_id, order_record=record,
                               success=False,
                               message=f"reduction {outcome.state.value}"))

            alpaca_id = str(outcome.broker_order.id)
            record = OrderRecord(
                trade_id=trade_id, symbol=symbol, side="sell",
                order_type="limit", qty=float(sent_qty),
                limit_price=None,
                stop_loss=getattr(signal, "stop_loss", 0.0),
                take_profit=None, submitted_at=datetime.utcnow(),
                filled_at=None, filled_qty=0.0, filled_avg_price=0.0,
                status=OrderStatus.SUBMITTED, alpaca_order_id=alpaca_id,
                regime_at_entry=getattr(signal, "regime_name", ""),
                confidence_at_entry=getattr(signal, "confidence", 0.0),
                risk_decision_id=str(id(risk_decision)))
            self._order_log[trade_id] = record

            def _original(terminal, filled, reason):
                return ReductionAttempt(
                    intent=intent,
                    disposition=AttemptDisposition.ACKNOWLEDGED,
                    no_send_stage=None,
                    client_order_id=outcome.client_order_id,
                    broker_order_id=alpaca_id, sent_qty=sent_qty,
                    filled_qty=filled, terminal=terminal,
                    clamp=clamp_evidence, reason=reason)

            # THE REDUCTION POST-ACKNOWLEDGEMENT REGION. The original is
            # working at the venue from here on, so ANY exception -- in the
            # poll, reconciliation, its protected cancel, finalization or the
            # one retry -- leaves its disposition unproven: revoke through
            # the single-call helper, then re-raise unchanged.
            try:
                final_status = self._poll_for_fill(alpaca_id, self._timeout)
                if final_status == OrderStatus.FILLED:
                    fill = self._finalize_fill(
                        record, alpaca_id, success=True,
                        message="reduction limit order filled",
                        client_order_id=outcome.client_order_id,
                        submitted_qty=float(sent_qty))
                    return _result([self._reduction_filled_attempt(
                        _original, fill, sent_qty)], fill)

                plan = self._reconcile_for_retry(
                    alpaca_id, record, float(sent_qty),
                    client_order_id=outcome.client_order_id,
                    flow_ticket=flow_ticket)
                self._order_log[trade_id] = record

                if plan.already_filled:
                    fill = self._finalize_fill(
                        record, alpaca_id, success=True,
                        message=f"reduction limit order filled "
                                f"({plan.reason})",
                        client_order_id=outcome.client_order_id,
                        submitted_qty=float(sent_qty))
                    return _result([self._reduction_filled_attempt(
                        _original, fill, sent_qty)], fill)

                if not plan.allowed:
                    message = (f"reduction limit order not filled within "
                               f"timeout; no retry submitted ({plan.reason})")
                    if plan.unproven:
                        message = f"{message}; {record.error}"
                    if (plan.reason == "nothing_remaining"
                            and record.status is OrderStatus.CANCELLED):
                        original = _original(
                            AttemptTerminal.DEAD_PROVEN,
                            Decimal(repr(plan.filled_qty)),
                            f"original_{plan.reason}")
                    else:
                        original = _original(AttemptTerminal.NOT_PROVEN,
                                             None, f"original_{plan.reason}")
                    return _result([original], FillResult(
                        trade_id=trade_id, order_record=record,
                        success=False, message=message))

                # plan.allowed: a positive post-cancel read proved the
                # original DEAD with `plan.qty` still owed.
                filled_original = Decimal(repr(plan.filled_qty))
                original = _original(AttemptTerminal.DEAD_PROVEN,
                                     filled_original, "original_dead_proven")
                retry_cap = min(Decimal(repr(plan.qty)),
                                approved_qty - filled_original)
                if not self._retry_as_market or retry_cap <= 0:
                    reason = ("retry disabled by config"
                              if not self._retry_as_market
                              else "approved quantity already filled")
                    return _result([original], FillResult(
                        trade_id=trade_id, order_record=record,
                        success=False,
                        message=f"reduction limit order not filled within "
                                f"timeout; no retry submitted ({reason})"))

                evidence = TerminalOriginalEvidence(
                    client_order_id=outcome.client_order_id,
                    broker_order_id=alpaca_id, symbol=symbol, side="sell",
                    original_qty=sent_qty, final_filled_qty=filled_original)
                hook = _ReductionRetryHook(self, clamp, evidence, retry_cap)
                retry_intent = new_intent(
                    intent.trade_id, IntentKind.MARKET_RETRY, 1)
                fill = self._submit_market_retry(
                    signal, record, float(retry_cap), alpaca_OrderSide.SELL,
                    trade_id, intent=retry_intent, reduction=hook)
            except BaseException:
                self._revoke_for_unproven_submission(
                    REVOKE_REASON_SUBMISSION_UNPROVEN,
                    outcome.client_order_id)
                raise

            retry = self._reduction_retry_attempt(retry_intent, hook, fill)
            if hook.contradicted:
                # §5: ONLY the original's current terminality and its
                # classification evidence change. Disposition, identities,
                # sent and filled quantities and the clamp are kept exactly;
                # nothing durable is written and nothing is revoked here --
                # the clamp already revoked, inside the retry's lease.
                original = _dc_replace(
                    original, terminal=AttemptTerminal.NOT_PROVEN,
                    reason="terminal_contradicted_by_fresh_listing")
            return _result([original, retry], fill)

    def _lease_authority_state_value(self) -> Optional[str]:
        """Informational only: the authority state's value, or None."""
        state = getattr(getattr(self._mutation_lease_manager, "authority",
                                None), "state", None)
        return getattr(state, "value", None)

    @staticmethod
    def _reduction_filled_attempt(original, fill, sent_qty):
        """FILLED only when finalization succeeded and the record is FILLED;
        anything else is NOT_PROVEN with an unknown fill."""
        record = fill.order_record
        if fill.success is True and record.status is OrderStatus.FILLED:
            return original(AttemptTerminal.FILLED,
                            Decimal(repr(record.filled_qty)), "original_filled")
        return original(AttemptTerminal.NOT_PROVEN, None,
                        "original_fill_unproven")

    @staticmethod
    def _reduction_retry_attempt(retry_intent, hook, fill):
        """The `mr/1` attempt, from what `_submit_market_retry` reported to
        the hook. NO_SEND_PROVEN only with positive stage evidence."""
        if hook.no_send_stage is not None:
            return ReductionAttempt(
                intent=retry_intent,
                disposition=AttemptDisposition.NO_SEND_PROVEN,
                no_send_stage=hook.no_send_stage, client_order_id=None,
                broker_order_id=None, sent_qty=None, filled_qty=Decimal(0),
                terminal=AttemptTerminal.NOT_APPLICABLE,
                clamp=hook.clamp_evidence, reason=hook.no_send_reason)
        state = hook.outcome_state
        if state is JournalState.REJECTED:
            return ReductionAttempt(
                intent=retry_intent, disposition=AttemptDisposition.REJECTED,
                no_send_stage=None, client_order_id=hook.retry_cid,
                broker_order_id=None, sent_qty=hook.sent_qty,
                filled_qty=Decimal(0),
                terminal=AttemptTerminal.NOT_APPLICABLE,
                clamp=hook.clamp_evidence, reason="retry_rejected")
        if state is JournalState.ACKNOWLEDGED:
            filled = (fill.success is True
                      and fill.order_record.status is OrderStatus.FILLED)
            return ReductionAttempt(
                intent=retry_intent,
                disposition=AttemptDisposition.ACKNOWLEDGED,
                no_send_stage=None, client_order_id=hook.retry_cid,
                broker_order_id=hook.retry_broker_id,
                sent_qty=hook.sent_qty,
                filled_qty=hook.sent_qty if filled else None,
                terminal=(AttemptTerminal.FILLED if filled
                          else AttemptTerminal.NOT_PROVEN),
                clamp=hook.clamp_evidence,
                reason="retry_filled" if filled else "retry_unproven")
        # AMBIGUOUS (authority revoked by the core). The unreachable
        # unrecognised state raises inside `_protected_submit`.
        return ReductionAttempt(
            intent=retry_intent, disposition=AttemptDisposition.AMBIGUOUS,
            no_send_stage=None, client_order_id=hook.retry_cid,
            broker_order_id=None, sent_qty=hook.sent_qty, filled_qty=None,
            terminal=AttemptTerminal.NOT_PROVEN, clamp=hook.clamp_evidence,
            reason="retry_ambiguous")

    def _reduction_clamp_quantity(self, clamp, cap, *, signal=None,
                                  terminal_original=None, hook=None):
        """
        THE IN-LEASE REDUCTION CLAMP (F12 S4). Called only from inside a
        request factory, i.e. after `require_mutation_open` and before
        PREPARED, while this thread holds the mutation lease. Every refusal
        is `RetryPreflightRefusal`: no PREPARED, no permit, no send.

        1. Binding: derived NOW from this executor's own submission boundary
           (never cached, never caller-supplied).
        2. Source: the one production `ClientSnapshotSource`, over this
           executor's own client; every read re-verifies provenance.
        3. Bracket: O1 -> positions -> account -> O2, at most one re-read,
           under the FIXED completeness policy (UNPROVEN in production).
        4. Retry only (`terminal_original`): rule 1 refuses a caller ledger
           holding a chain order; rule 2 -- a FRESH LISTING of the original
           -- REVOKES AUTHORITY FIRST, under this lease, then refuses; rule 3
           merges the executor's terminal evidence as a resolved ledger view;
           rule 4 applies it to exactly one absent entry.
        5. By-id: each other absent order on the symbol is read once through
           the verified source and resolved only on positive evidence.
        6-9. Conservative held bound minus other open SELL remainders,
           floored to the increment, capped, minimum enforced.

        Returns:
            `_ClampedReduction`. On the initial attempt `request` is the SELL
            `LimitOrderRequest`; on the retry it is None.
        """
        symbol = clamp.symbol

        def refuse(reason, detail):
            raise RetryPreflightRefusal(
                reason,
                f"reduction for {symbol} refused before anything was "
                f"recorded or sent ({reason}): {detail}")

        if terminal_original is not None and hook is None:
            raise ProtectedSubmissionError(
                "a reduction retry clamp requires its retry hook")

        # 1. Binding.
        try:
            binding = self._submission_boundary.provenance_binding()
        except Exception as exc:
            refuse("provenance_binding_unavailable", type(exc).__name__)
        # 2. Source.
        try:
            source = _f12_snapshot.ClientSnapshotSource(
                self._client, binding,
                expected_account_fingerprint=clamp.account_fingerprint)
        except TypeError as exc:
            refuse("provenance_binding_unsupported", type(exc).__name__)
        # 3. Bracket.
        out = _f12_snapshot.take_bracketed_snapshot(
            source, completeness_policy=self._reduction_completeness,
            symbol_map=self._symbol_map, max_attempts=2)
        if not out.is_accepted:
            refuse(out.refusal.value, out.detail)
        accepted = out.accepted

        ev = terminal_original
        ledger = clamp.ledger
        if ev is not None:
            # Rule 1: a caller error, never a contradiction; no revoke.
            if any(entry.client_order_id == ev.client_order_id
                   or (entry.broker_id is not None
                       and _same_uuid(entry.broker_id, ev.broker_order_id))
                   for entry in clamp.ledger):
                refuse("ledger_contains_chain_order",
                       "the caller ledger holds an order of this chain")
            # Rule 2: fresh accepted inventory outranks terminal evidence.
            if any(_same_uuid(o.projection.id, ev.broker_order_id)
                   or o.projection.client_order_id == ev.client_order_id
                   for o in accepted.orders):
                self._revoke_for_unproven_submission(
                    REVOKE_REASON_SUBMISSION_UNPROVEN, ev.client_order_id)
                hook.contradicted = True
                hook.contradiction_ids = (ev.broker_order_id,
                                          ev.client_order_id)
                raise RetryPreflightRefusal(
                    "retry_original_listed_after_terminal",
                    f"the original reduction order {ev.broker_order_id} "
                    f"(client {ev.client_order_id}) is listed by a fresh "
                    f"accepted observation after its terminal proof; "
                    f"mutation authority was revoked and nothing was "
                    f"recorded or sent for the retry")
            # Rule 3: the executor's terminal evidence as a resolved view.
            ledger = clamp.ledger + (_f12_snapshot.LedgerOrderView(
                client_order_id=ev.client_order_id,
                broker_id=ev.broker_order_id, symbol=ev.symbol, side="sell",
                filled_qty=ev.final_filled_qty, remaining_qty=Decimal(0)),)

        merged = _f12_snapshot.merge_with_ledger(accepted, ledger)
        if not merged.ok:
            refuse("merge_" + merged.refusal.value, merged.detail)
        on_symbol = [m for m in merged.orders if m.symbol == symbol]

        resolved = {}
        if ev is not None:
            # Rule 4: exactly one absent entry carries the terminal evidence.
            matches = [i for i, m in enumerate(on_symbol)
                       if m.client_order_id == ev.client_order_id]
            if (len(matches) != 1 or ev.symbol != symbol
                    or on_symbol[matches[0]].state
                    is not _f12_snapshot.ObservationState.ABSENT_UNRESOLVED
                    or on_symbol[matches[0]].broker_id is None
                    or not _same_uuid(on_symbol[matches[0]].broker_id,
                                      ev.broker_order_id)):
                refuse("terminal_evidence_unmatched",
                       "the terminal evidence matches no single absent entry")
            resolved[matches[0]] = ev.final_filled_qty

        # 5. By-id resolution of every OTHER absent order on the symbol.
        listed_successors = {
            o.projection.replaces for o in accepted.orders
            if isinstance(o.projection.replaces, str)}
        unresolved_ids = []
        for i, m in enumerate(on_symbol):
            if (m.state is not _f12_snapshot.ObservationState.ABSENT_UNRESOLVED
                    or i in resolved):
                continue
            if m.broker_id is None:
                unresolved_ids.append(m.client_order_id)
                continue
            try:
                read = source.read_order_by_broker_id(m.broker_id)
            except _f12_snapshot.SnapshotProvenanceMismatch as exc:
                refuse("provenance_mismatch", str(exc))
            except ValueError as exc:
                refuse("by_id_malformed_id", type(exc).__name__)
            except Exception:
                unresolved_ids.append(m.broker_id)
                continue
            final = self._reduction_by_id_final_fill(
                read, m, listed_successors)
            if final is _BY_ID_REGRESSION:
                refuse("by_id_fill_regression",
                       f"order {m.broker_id} reported a fill below the "
                       f"ledger's last confirmed fill")
            if final is None:
                unresolved_ids.append(m.broker_id)
            else:
                resolved[i] = final

        # 6. Tracked orders.
        tracked = []
        try:
            for i, m in enumerate(on_symbol):
                oid = m.broker_id or m.client_order_id
                t = _f12_snapshot.to_tracked_order(
                    m, baseline_class=_f12_snapshot.baseline_class_for(
                        oid, clamp.baseline_listed_ids,
                        clamp.baseline_reconciled),
                    baseline_fill=clamp.baseline_fills.get(oid, Decimal(0)))
                if i in resolved:
                    t = _dc_replace(t, state=pdc.OrderState.RESOLVED,
                                    filled_qty=resolved[i],
                                    remaining_qty=Decimal(0))
                tracked.append(t)
            # 7. Conservative held bound.
            current_held = accepted.positions.get(symbol, Decimal(0))
            held_lower = pdc.held_bounds(pdc.SymbolPosition(
                symbol, clamp.baseline_held, current_held, clamp.mark,
                tuple(tracked))).lower
        except ValueError as exc:
            refuse("tracked_orders_invalid", str(exc))
        # 8. Every OTHER open SELL remainder, each counted once.
        other_open_sell = sum(
            (m.remaining_qty for m in on_symbol
             if m.side == "sell" and m.state in (
                 _f12_snapshot.ObservationState.LISTED,
                 _f12_snapshot.ObservationState.UNTRACKED_OBSERVED)),
            Decimal(0))
        # 9. Quantity.
        available = held_lower - other_open_sell
        send = pdc.floor_increment(min(cap, available), clamp.rule.increment)
        if send <= 0:
            refuse("reduction_nothing_sellable",
                   f"cap {cap}, available {available}")
        if send < clamp.rule.min_order_qty:
            refuse("reduction_below_minimum",
                   f"send {send} < minimum {clamp.rule.min_order_qty}")
        evidence = ClampEvidence(
            bracket_attempts=out.attempts, current_held=current_held,
            held_lower=held_lower, other_open_sell_remaining=other_open_sell,
            available=available, cap=cap, send_qty=send,
            resolved_ids=tuple(sorted(
                (on_symbol[i].broker_id or on_symbol[i].client_order_id)
                for i in resolved)),
            unresolved_ids=tuple(sorted(unresolved_ids)))
        if terminal_original is not None:
            return _ClampedReduction(send, evidence, None)
        return _ClampedReduction(send, evidence, LimitOrderRequest(
            symbol=symbol,
            qty=float(send),
            side=alpaca_OrderSide.SELL,
            time_in_force=self._time_in_force_for(symbol),
            limit_price=self._compute_limit_price(signal.entry_price, "sell"),
        ))

    @staticmethod
    def _reduction_by_id_final_fill(read, merged, listed_successors):
        """Classify ONE by-id observation of an absent order (preflight
        629170bc §4.2 step 5). Returns the final fill when RESOLVED, None
        when it stays unresolved, or `_BY_ID_REGRESSION`. Absence,
        inconclusive and permanent-failure reads never resolve anything."""
        if getattr(read, "outcome", None) is not OrderLookupOutcome.FOUND:
            return None
        order = getattr(read, "order", None)
        if not isinstance(order, dict):
            return None
        try:
            qty = pdc.to_decimal(order.get("qty"), "qty", minimum=Decimal(0))
            filled = pdc.to_decimal(order.get("filled_qty"), "filled_qty",
                                    minimum=Decimal(0))
        except pdc.DecisionInputError:
            return None
        if filled < merged.filled_qty:
            return _BY_ID_REGRESSION
        if filled > qty:
            return None
        status = str(order.get("status", "")).lower()
        if status in _TERMINAL_DEAD_STATUSES:
            return filled
        if status == "filled":
            try:
                avg = pdc.to_decimal(order.get("filled_avg_price"),
                                     "filled_avg_price", minimum=Decimal(0))
            except pdc.DecisionInputError:
                return None
            return filled if (filled == qty and avg > 0) else None
        if status == "replaced" and any(
                _same_uuid(s, merged.broker_id) for s in listed_successors):
            return filled
        return None

    def submit_bracket_order(self, signal, risk_decision) -> FillResult:
        """
        RETIRED (F17 legacy-submission containment): refuses unconditionally.

        This route submitted a bracket order (limit entry + venue-created take-profit and stop-loss children) outside the reviewed boundaries.
        It generated its own trade id, read a quote, sent the parent through `_mutate_once`, polled for a
        fill and, on timeout, sent a RAW `_trading.cancel_order_by_id` -- with no durable intent, no
        exact-target lookup, no lease and no permit for either mutation.

        It has no production caller. It refuses at entry in EVERY mode --
        dry-run, PAPER, LIVE, allowed or revoked authority -- before any
        client or SDK access, quote or position read, order-log change,
        identity generation, lease or journal access, fill wait or
        cancellation. It is NOT rerouted to `submit_order`: a caller of the
        protected path must supply that path's own intent and provenance.

        Raises:
            LegacySubmissionRefused: always. Nothing was sent.
        """
        raise LegacySubmissionRefused(
            "OrderExecutor.submit_bracket_order is retired; new orders go only through "
            "the protected submit_order path. Nothing was sent.")

    # ------------------------------------------------------------------
    # Stop modification
    # ------------------------------------------------------------------

    def modify_stop(self, symbol: str, new_stop: float) -> bool:
        """
        Tighten the LOCAL stop-loss on the most recent order record for *symbol*.

        LOCAL BOOKKEEPING ONLY -- THIS PERFORMS NO BROKER MUTATION. It used
        to PATCH `record.alpaca_order_id` via `replace_order_by_id`, but that
        id is the ENTRY order: production places no protective stop leg (the
        bracket path has no caller), so there was never a broker stop to
        move. An accepted PATCH would instead have created a successor order
        under a new UUID that this process discarded, escaping every F17
        control. The mutation was retired rather than protected.

        NOTHING HERE IS BROKER-ENFORCED. The stop lives in process memory,
        does not survive restart, and no venue order backs it.

        Only tightening is allowed:
          BUY  orders: new_stop must be > current_stop (move stop up).
          SELL orders: new_stop must be < current_stop (move stop down).

        The dry-run gate is kept so a dry-run caller that forgot its own
        guard is still reported, exactly as before.

        Args:
            symbol:   Ticker symbol.
            new_stop: New stop-loss price.

        Returns:
            True if the local record was tightened, False if there is no
            active record or the new value would widen the stop.
        """
        self._refuse_if_dry_run("modify_stop", f"{symbol} stop->{new_stop}")

        record = self._find_active_record(symbol)
        if record is None:
            logging.getLogger(__name__).debug(
                "modify_stop: no active order record for %s (normal after restart)", symbol
            )
            return False

        current_stop = record.stop_loss

        if record.side.lower() == "buy":
            if new_stop <= current_stop:
                logging.getLogger(__name__).warning(
                    "modify_stop: refused to widen stop for BUY %s "
                    "(current=%.4f new=%.4f)",
                    symbol, current_stop, new_stop,
                )
                return False
        else:  # sell / short
            if new_stop >= current_stop:
                logging.getLogger(__name__).warning(
                    "modify_stop: refused to widen stop for SELL %s "
                    "(current=%.4f new=%.4f)",
                    symbol, current_stop, new_stop,
                )
                return False

        # Local record only. `alpaca_order_id` is deliberately untouched:
        # no broker order was replaced, so there is no successor id.
        record.modifications.append({
            "ts": datetime.utcnow().isoformat(),
            "field": "stop_loss",
            "old": current_stop,
            "new": new_stop,
        })
        record.stop_loss = new_stop
        return True

    # ------------------------------------------------------------------
    # Order cancellation
    # ------------------------------------------------------------------

    def cancel_order(self, trade_id: str) -> bool:
        """
        RETIRED (F17 raw-cancel containment): refuses unconditionally, at entry.

        This was an unjournalled `DELETE /orders/{id}` keyed on a local
        trade id, with no durable PREPARED, no exact-target lookup, no lease
        and no permit -- and it reported success on the mere absence of an
        exception. An individual cancellation now has exactly one route: the
        protected `CancelBoundary`, reached through `_protected_cancel`. It
        is NOT routed there automatically: that path requires an exact
        broker target and a provenance contract this caller never supplied.

        Refuses in EVERY mode -- dry-run, PAPER and LIVE -- before reading
        the order log or touching the client, the SDK, any lookup or the
        journal. There is no fallback and no retry, and nothing is marked
        cancelled.

        Raises:
            LegacyCancellationRefused: always. Nothing was sent.
        """
        raise LegacyCancellationRefused(
            "OrderExecutor.cancel_order is retired; an individual "
            "cancellation goes only through the protected exact-target "
            "CancelBoundary. Nothing was sent.")

    def cancel_all_orders(self) -> int:
        """
        RETIRED (D8-A shutdown containment): refuses unconditionally, at entry.

        This was an unjournalled bulk `DELETE /orders` -- no durable intent,
        no outcome record, no lease and no permit -- that then marked every
        in-flight local record CANCELLED on the broker's say-so. Its one
        production caller was ordinary shutdown, which no longer calls it.
        There is no protected bulk-cancellation replacement yet (D8 remains
        OPEN), so this route refuses rather than send an unrecorded mutation.

        Refuses in EVERY mode -- dry-run, PAPER and LIVE -- before touching
        the client, the SDK or the order log. No count is returned, because
        none would be true. There is no fallback and no retry.
        `AlpacaClient.cancel_all_orders` itself is unchanged, kept for a
        future reviewed protected adapter.

        Raises:
            LegacyBulkCancellationRefused: always. Nothing was sent.
        """
        raise LegacyBulkCancellationRefused(
            "OrderExecutor.cancel_all_orders is retired (D8-A); there is no "
            "protected bulk cancellation yet. Nothing was sent and no order "
            "record was changed.")

    # ------------------------------------------------------------------
    # Position closing
    # ------------------------------------------------------------------

    def close_position(self, symbol: str, reason: str = "manual") -> FillResult:
        """
        RETIRED (F17 close-position containment): refuses unconditionally.

        This route closed a position outside the reviewed boundaries. It read
        the position with `get_position`, built a `MarketOrderRequest` with no
        client-order identity, and sent it through `_mutate_once` with no
        durable intent, no lease and no permit. Any exception -- including
        one where the venue may already have accepted the order -- was
        recorded as FAILED instead of being retained as debt.

        It has no production caller. It refuses at entry in EVERY mode --
        dry-run, PAPER, LIVE, allowed or revoked authority -- before reading
        its arguments and before the dry-run gate, any client or SDK access,
        position read, identity generation, order-log change, trade log,
        lease, permit, authority or journal access, fill wait or
        cancellation. It is NOT rerouted to `submit_order` or to the
        protected liquidation boundary, and it never returns a result.

        Raises:
            LegacySubmissionRefused: always. Nothing was sent.
        """
        raise LegacySubmissionRefused(
            "OrderExecutor.close_position is retired; new orders go only "
            "through the protected submit_order path. Nothing was sent.")

    def close_all_positions(self, reason: str = "circuit_breaker") -> tuple:
        """
        RETIRED (circuit-breaker L2-D2B): refuses unconditionally, at entry.

        Bulk liquidation now has exactly one route: the runtime's protected
        `LiquidationBoundary`, which records durable intent before the one
        broker call, records the outcome after it, and revokes mutation
        authority. A second, unjournalled route here would bypass all of
        that, so this method no longer reaches the broker under ANY mode --
        not in dry-run (no apparent success), not in PAPER, not in LIVE --
        and it has no fallback.

        Raises:
            LegacyLiquidationRefused: always. Nothing was sent.
        """
        raise LegacyLiquidationRefused(
            f"OrderExecutor.close_all_positions is retired "
            f"(reason={reason!r}); bulk liquidation goes only through the "
            f"protected LiquidationBoundary. Nothing was sent.")

    def _poll_for_fill(self, alpaca_order_id: str, timeout_seconds: int) -> OrderStatus:
        """
        Poll Alpaca every 5 seconds until the order is filled, cancelled, or
        the timeout expires.

        Args:
            alpaca_order_id: Alpaca UUID string.
            timeout_seconds: Maximum seconds to wait.

        Returns:
            OrderStatus.FILLED, OrderStatus.CANCELLED, or OrderStatus.PENDING
            on timeout. (EXPIRED is never returned: every venue status that
            stops the wait maps to CANCELLED.)

        F17 RC-1 IDENTITY FILTER (RD-9, RD-13). A read whose identity does
        not MATCH `alpaca_order_id` is treated exactly like a failed read:
        one bounded log line with the class token, then polling continues.
        So `FILLED` and `CANCELLED` can only come from a matching read, and
        another order's "filled" can never end the wait. The return
        contract, `_CANCELLED_STATUSES`, the sleep and the timeout are
        unchanged. This helper only REPORTS: it never revokes, never
        acquires a lease, and does not catch `BaseException`.
        """
        deadline = time.monotonic() + timeout_seconds

        while time.monotonic() < deadline:
            try:
                order = self._client._trading.get_order_by_id(alpaca_order_id)
                identity = _order_identity_class(order, alpaca_order_id)
                if identity is not _OrderIdentity.MATCH:
                    logging.getLogger(__name__).warning(
                        "_poll_for_fill: ignoring read of %s (%s)",
                        alpaca_order_id, identity.token,
                    )
                else:
                    status_str = _alpaca_status_str(order)

                    if status_str in _FILLED_STATUSES:
                        return OrderStatus.FILLED

                    if status_str in _CANCELLED_STATUSES:
                        return OrderStatus.CANCELLED

                # partially_filled — keep waiting
            except Exception as exc:
                logging.getLogger(__name__).warning(
                    "_poll_for_fill: error fetching order %s: %s",
                    alpaca_order_id, exc,
                )

            time.sleep(5)

        # Timed out
        return OrderStatus.PENDING

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _time_in_force_for(symbol: str) -> TimeInForce:
        """Return the correct TimeInForce for the given symbol.

        Crypto trading (Alpaca) accepts gtc and ioc only -- day is
        rejected server-side. Verified against alpaca-py 0.43.4
        enums.py:235. GTC is chosen over IOC to preserve the
        cancel-then-reconcile design in _reconcile_for_retry: under
        IOC an order is terminal within milliseconds, making
        _poll_for_fill's timeout window decorative and B3b's bounded
        retry the normal path rather than the exception.

        GTC orphan risk: unlike DAY, a GTC crypto order does not
        expire at session close, and crypto trades 24/7. If the
        process dies between submission and reconciliation, a GTC
        order can rest at the venue indefinitely. Startup does not
        currently sweep working orders. This is a known open item.

        Equity orders retain the previous day-order behaviour
        unchanged.

        This is the ONLY place an unbranched time-in-force literal may
        appear; every OrderRequest construction routes through here, and
        tests/test_time_in_force.py enforces that.
        """
        # Imported locally, matching every other _is_crypto call site in
        # this module, so the execution layer keeps no module-level
        # dependency on the retrieval layer.
        from core.market_data import MarketData

        return (
            TimeInForce.GTC
            if MarketData._is_crypto(symbol)
            else TimeInForce.DAY
        )

    def _compute_limit_price(self, current_price: float, side: str) -> float:
        """
        Offset a BAR-DERIVED price into a limit price.

        BUY:  limit = current_price * (1 + offset_pct)
        SELL: limit = current_price * (1 - offset_pct)

        NOT THE PRODUCTION BUY RULE. Since R2-B4 the production initial BUY
        is priced by `_initial_buy_limit_from_evidence` -- the validated
        decision-time ask, verbatim. This method's remaining callers are:

          * `submit_order`, SELL side only. SELL bypasses B2 and so has no
            validated quote to price from.
          * `_reduction_clamp_quantity` (F12 S4), for the inactive reduction
            route's initial SELL LIMIT only, on the same SELL terms.

        `submit_bracket_order` also used it, on BOTH sides, before that route
        was retired; the BUY branch is kept unchanged rather than narrowed.

        NO CLAIM OF IMMEDIATE EXECUTABILITY. The previous docstring said this
        made an order "likely to fill immediately", and measurement falsified
        it: a FIXED offset cannot cover a symbol-dependent half-spread. On
        2026-09-08 the 10 bps offset left the BUY limit BELOW the live ask in
        22% of 80 equity samples -- AMD 8 of 8, TSLA 7 of 8 -- because IEX
        half-spreads ranged 0.20 to 25.75 bps across the universe. The same
        arithmetic applies to the SELL side against the bid. What this
        actually provides is a bounded offset from a bar close, nothing more.

        The `round(..., 2)` is retained here deliberately, because these
        callers are unchanged by B4 and the rounding is applied to an
        already-offset price. It must NOT be copied to the B4 BUY path:
        `round(ask, 2)` was measured to land BELOW the ask for 3-decimal
        crypto asks (e.g. 78586.271 -> 78586.27), which would silently
        under-price the very order B4 exists to make executable.

        Returns:
            Rounded to 2 decimal places.
        """
        if side.lower() == "buy":
            return round(current_price * (1.0 + self._offset_pct), 2)
        return round(current_price * (1.0 - self._offset_pct), 2)

    def _require_journal_session(self) -> JournalSession:
        """
        Return this executor's journal authority, or refuse.

        DELIBERATELY UNCALLED (audit F17-5). This slice injects the
        dependency and nothing else; a census test pins that production
        reaches this method ZERO times. It exists now so the fail-closed
        rule is written, reviewed and tested before the unit that makes it
        load-bearing -- at which point the refusal is already settled rather
        than being designed at the moment a durable record first matters.

        REFUSAL IS THE SAFE DIRECTION. A mutation-capable executor with no
        journal authority must not be able to reach the venue: an order sent
        with no durable trace of the intent behind it is exactly the
        ambiguity F17 exists to bound. Returning `None` instead would put
        that judgement on every future caller.

        NOTHING IS CACHED HERE EITHER. The live session is returned so the
        caller consults the current writer, whose own append-time checks are
        the authority on whether it is still usable.

        Returns:
            JournalSession: the exact object this executor was given.

        Raises:
            RuntimeError: no session was supplied.
        """
        if self._journal_session is None:
            raise RuntimeError(
                "no journal authority: this OrderExecutor was constructed "
                "without a journal_session, so a durable record of the "
                "intent cannot be made and the mutation is refused."
            )
        return self._journal_session

    def _require_submission_capabilities(self):
        """
        Return this executor's (boundary, lease manager), or refuse (F17-6).

        FAIL CLOSED, AND AT THE MUTATION SITE RATHER THAN AT CONSTRUCTION.
        Requiring these in `__init__` would break every offline, dry-run and
        pure-calculation construction in the suite for no safety gain, and it
        would be strictly weaker: this check also catches an executor that was
        given capabilities and then had them cleared. The same reasoning
        already governs `_require_journal_session`.

        THERE IS NO FALLBACK OBJECT. A stand-in boundary would be a thing that
        writes no durable record, and a stand-in lease manager would be a thing
        that admits everything -- either would turn the absence of safety into
        the appearance of it. Refusing is the only honest answer, because the
        alternative is an unrecorded broker order.

        Returns:
            tuple: the injected `SubmissionBoundary` and
            `MutationLeaseManager`, exactly as given.

        Raises:
            ProtectedSubmissionError: either capability is missing. No journal
                record is written and no broker is contacted.
        """
        boundary = self._submission_boundary
        lease_manager = self._mutation_lease_manager
        if boundary is None or lease_manager is None:
            missing = [
                name for name, value in (
                    ("submission_boundary", boundary),
                    ("mutation_lease_manager", lease_manager),
                ) if value is None
            ]
            raise ProtectedSubmissionError(
                "refusing the broker submission: this OrderExecutor was "
                "constructed without %s, so the mutation could not be made "
                "durable before it was sent nor serialised against any other "
                "mutation. Nothing was written and nothing was sent."
                % " or ".join(missing)
            )
        return boundary, lease_manager

    def _revoke_for_unresolved_cancel_target(self) -> None:
        """
        Halt this process's mutation authority: a cancelled order may live.

        WHY THE ATTRIBUTE AND NOT `_require_cancel_capabilities`. This runs
        only after `_protected_cancel` returned, which means that gate has
        already passed and both capabilities exist. Calling it again would
        add a second caller to a census that exists to prove exactly one
        method holds those capabilities, and would buy nothing.

        FAIL CLOSED IF THERE IS NOTHING TO REVOKE. A missing lease manager
        here is an invariant violation, not a condition to shrug at: the
        one thing that must never happen is an executor that could not
        revoke carrying on as though it had. Refusing is the honest answer
        and matches what a missing capability already does one layer up.

        ONE-WAY, AND NO RE-ARM. `revoke` is the existing primitive; nothing
        in this class can restore authority, and recovery is a restart
        whose fresh replay decides. Note that until the settled-cancel
        journal slice lands, that restart does NOT yet re-examine an
        ACKNOWLEDGED or REJECTED cancellation -- see the deferred debt.
        """
        lease_manager = self._mutation_lease_manager
        if lease_manager is None:
            raise ProtectedSubmissionError(
                "a cancellation left its target unproven and this executor "
                "holds no mutation lease manager, so mutation authority "
                "cannot be revoked. Refusing rather than continuing with "
                "authority this process can no longer justify."
            )
        lease_manager.authority.revoke(
            reason=REVOKE_REASON_CANCEL_TARGET_UNRESOLVED)

    def _revoke_for_unproven_submission(
            self, reason: str, client_order_id: Optional[str]) -> None:
        """
        Halt this process's mutation authority: a submitted order is unproven.

        F17 RC-1 (R3 §2.3). ONE CALL, NO RETRY, NO `except`, NO STATE READ.
        Admission safety comes from the authority itself (F17 AUTH-1): once
        the first instruction of `revoke()` has run, every later admission
        on every thread refuses, and nothing after it can re-open
        admission. Everything that follows this call, here and in the
        caller, is diagnostic. The visible `.revoke(` call shape is kept
        deliberately (RD-15 a) so the revoke-caller census can see it.

        FAIL CLOSED IF THERE IS NOTHING TO REVOKE. No protected send reaches
        ACKNOWLEDGED without the lease manager, so a missing one here is an
        invariant violation; refusing loudly is the honest answer, and the
        caller then runs no diagnostics.

        ONE-WAY. Nothing in this class restores authority; a restart's fresh
        replay decides -- and until K1 exists that restart does NOT examine
        this order (the D2 gap).

        Args:
            reason: One of the module's revocation reason constants.
            client_order_id: The submission's own identity, or None.
        """
        lease_manager = self._mutation_lease_manager
        if lease_manager is None:
            raise ProtectedSubmissionError(
                "a submitted order's disposition is unproven and this "
                "executor holds no mutation lease manager, so mutation "
                "authority cannot be revoked. Refusing rather than "
                "continuing with authority this process can no longer "
                "justify."
            )
        lease_manager.authority.revoke(
            reason=reason, client_order_id=client_order_id)

    def _diagnostic_snapshot_text(self, retry_id: str,
                                  client_order_id: Optional[str],
                                  record: OrderRecord) -> str:
        """
        ONE post-revocation read of a retry order, as bounded text (RD-3 b).

        Runs only AFTER authority is revoked. Raw `get_order_by_id` with no
        `_with_retry`: exactly one GET. The answer is classified with the
        exact identity rule INCLUDING the client order id; only a MATCH
        contributes facts, and those facts are TEXT -- nothing here writes
        `filled_qty`, `filled_avg_price`, `filled_at` or a status, calls
        `_finalize_fill` or `log_trade` (R3 §4.2). An ordinary read failure
        is reported by exception CLASS only; an interrupt propagates.
        """
        try:
            order = self._client._trading.get_order_by_id(retry_id)
            identity = _order_identity_class(order, retry_id,
                                             client_order_id)
        except Exception as exc:
            return f"diagnostic read UNREADABLE ({type(exc).__name__})"
        if identity is not _OrderIdentity.MATCH:
            return f"diagnostic read {identity.token}"
        status = _alpaca_status_str(order)[:_DIAGNOSTIC_FIELD_MAX]
        lineage = ", ".join(
            "%s %s" % (name, "present"
                       if getattr(order, name, None) is not None
                       else "absent")
            for name in ("replaced_by", "replaces", "legs"))
        local_time = datetime.now().astimezone().isoformat(
            timespec="seconds")
        return (
            f"diagnostic read identity_MATCH; venue reported {status} at "
            f"{local_time}; not accounted; retry order reported filled_qty "
            f"{_quantity_text(getattr(order, 'filled_qty', None))} of "
            f"{_quantity_text(getattr(order, 'qty', None))}; "
            f"filled_avg_price "
            f"{_quantity_text(getattr(order, 'filled_avg_price', None))}; "
            f"prior fill {_quantity_text(record.filled_qty)}; "
            f"lineage {lineage}")

    def _report_unproven_retry(self, final_status: object,
                               record: OrderRecord, *, retry_id: str,
                               client_order_id: Optional[str],
                               trade_id: str, symbol: str,
                               label: str) -> FillResult:
        """
        Report an unproven retry exit (T-3/T-4/T-5) AFTER revocation.

        R3 O-2 order: at most one diagnostic read, then `record.status` and
        `record.error`, then the alerting incident, then the result. The
        status is PENDING -- never CANCELLED, EXPIRED or FILLED -- because
        this executor has proven none of those (RD-4). An ordinary failure
        in any step is absorbed and reported as "diagnostics incomplete"
        (O-3); an interrupt propagates. Never a success-shaped result.
        """
        text = (f"retry_not_filled:{_poll_value_text(final_status)}; "
                f"{_UNPROVEN_REPORT}")
        try:
            text = (f"{text}; "
                    f"{self._diagnostic_snapshot_text(retry_id, client_order_id, record)}")  # noqa: E501
            record.status = OrderStatus.PENDING
            record.error = text
            self._log_execution_incident(
                symbol, f"{label} order {retry_id}: {text}", alert=True)
        except Exception as exc:
            text = f"{text}; {_DIAGNOSTICS_INCOMPLETE}"
            record.status = OrderStatus.PENDING
            record.error = text
            _warn_best_effort("%s: diagnostics after revocation failed (%s)",
                              label, type(exc).__name__)
        return FillResult(
            trade_id=trade_id, order_record=record, success=False,
            message=f"{label} not filled within timeout; {text}")

    @staticmethod
    def _cancel_error_note(outcome) -> Optional[str]:
        """
        A bounded description of a cancellation that was not clean, or None.

        THIS PRESERVES AN EXISTING SIGNAL RATHER THAN INVENTING ONE. Before
        this slice, `cancel_error` was set exactly when the raw DELETE
        raised, and its truthiness is what distinguishes a `late_fill` from
        an `already_filled` below. The boundary now turns most of those
        raises into classified outcomes, so the equivalent question is "did
        the cancellation cleanly acknowledge?" -- `ACKNOWLEDGED` is the only
        answer that means yes, and every other answer keeps the late-fill
        reading alive for the post-read to confirm.

        BOUNDED AND STRUCTURAL, NEVER THE EXCEPTION'S MESSAGE. The old form
        interpolated `{exc}`, which could carry an arbitrary broker body
        into a record. Only enum values and the boundary's own short note
        appear here.
        """
        if outcome.disposition is CancelDisposition.MUTATED:
            if outcome.state is CancelJournalState.ACKNOWLEDGED:
                return None
            note = getattr(outcome.observation, "note", None)
            return "cancel %s%s" % (
                getattr(outcome.state, "value", outcome.state),
                ": %s" % note if note else "")
        return "cancel not attempted: %s" % getattr(
            outcome.disposition, "value", outcome.disposition)

    def _require_cancel_capabilities(self):
        """
        Return this executor's (cancel boundary, lease manager), or refuse.

        THE CANCELLATION TWIN OF `_require_submission_capabilities`, and
        deliberately a separate method rather than a parameterised one: the
        two refusals name different capabilities and a caller that confused
        them would be told the wrong thing is missing. The reasoning for
        checking here rather than in `__init__` is identical and is written
        out in that method -- requiring capabilities at construction would
        break every offline construction in the suite for no safety gain,
        and would be strictly weaker than a check that also catches an
        executor whose capabilities were cleared after it was built.

        THERE IS NO FALLBACK, AND THAT IS THE ENTIRE POINT OF THIS SLICE.
        The path this guards previously called the raw SDK directly. If a
        missing boundary fell back to that call, the migration would have
        added a branch that is unsafe exactly when protection is absent --
        which is the only time it matters. Refusing is the only honest
        answer, because the alternative is an unrecorded broker DELETE.

        `ProtectedSubmissionError` RATHER THAN A NEW TYPE. The existing type
        already means "a protected broker mutation was refused before
        anything was written or sent", which is precisely this. A second
        class would give callers two names for one condition and force every
        existing handler to learn the new one.

        Returns:
            tuple: the injected cancel boundary and `MutationLeaseManager`,
            exactly as given.

        Raises:
            ProtectedSubmissionError: either capability is missing. No
                lookup is performed, nothing durable is written and no
                broker is contacted.
        """
        boundary = self._cancel_boundary
        lease_manager = self._mutation_lease_manager
        if boundary is None or lease_manager is None:
            missing = [
                name for name, value in (
                    ("cancel_boundary", boundary),
                    ("mutation_lease_manager", lease_manager),
                ) if value is None
            ]
            raise ProtectedSubmissionError(
                "refusing the broker cancellation: this OrderExecutor was "
                "constructed without %s, so the cancellation could not be "
                "made durable before it was sent nor serialised against any "
                "other mutation. Nothing was read, written or sent, and "
                "there is deliberately no unprotected path to fall back to."
                % " or ".join(missing)
            )
        return boundary, lease_manager

    def _cancel_target_lookup(self, target_broker_order_id: str):
        """
        Read one order by EXACT broker id and answer in boundary terms.

        THE ADAPTER, AND IT LIVES HERE RATHER THAN IN THE BOUNDARY. The
        boundary must not import the vendor SDK or the client, so it takes
        the read as a callable and receives a `CancelTargetLookup` it
        defines. Deciding what a venue status MEANS is this layer's job,
        next to the status tables that already exist -- duplicating them
        under the boundary would create a second terminality policy free to
        drift from the one reconciliation already uses.

        THE STATUS SETS ARE THE EXISTING ONES, AND THE NARROW ONES.
        `_FILLED_STATUSES` and `_TERMINAL_DEAD_STATUSES` are exactly the two
        sets the current cancel decision already consults, so this mapping
        preserves "which orders get a DELETE" precisely.
        `_CANCELLED_STATUSES` IS DELIBERATELY NOT USED: it exists to tell
        `_poll_for_fill` when to stop waiting and therefore includes
        `pending_cancel`, `pending_replace`, `replaced` and `suspended` --
        none of which is dead. An order in `pending_cancel` can still fill,
        and `replaced` hands its remainder to a successor. Treating any of
        them as TERMINAL would skip a cancellation that is still needed,
        which is how a retry double-fills.

        `result.order` IS A DICT, NOT AN SDK OBJECT. The client shapes it
        through `_order_to_dict` before returning it, so `_alpaca_status_str`
        -- which reads `order.status` -- cannot be used here and the field is
        read by key instead.

        AN UNREADABLE STATUS IS INCONCLUSIVE, NEVER ACTIVE. ACTIVE is a
        positive claim that the order can still fill, and it is the only
        disposition that leads to a DELETE. A missing or unusable status
        establishes nothing, so it must not be the one answer that authorises
        a mutation.

        Args:
            target_broker_order_id: canonical broker order uuid text. Passed
                through unchanged; this method never re-spells it.

        Returns:
            CancelTargetLookup: the neutral verdict, carrying the exact id
            the read was issued for when -- and only when -- an order was
            identified.
        """
        result = self._client.lookup_order_by_broker_order_id(
            target_broker_order_id)
        observation = self._cancel_observation(result)
        outcome = result.outcome

        if outcome is OrderLookupOutcome.FOUND:
            order = result.order or {}
            raw = order.get("status")
            status = (str(getattr(raw, "value", raw)).lower()
                      if raw is not None else "")
            if not status:
                return CancelTargetLookup(
                    disposition=CancelTargetDisposition.INCONCLUSIVE,
                    broker_order_id=None,
                    observation=observation)
            if (status in _FILLED_STATUSES
                    or status in _TERMINAL_DEAD_STATUSES):
                disposition = CancelTargetDisposition.TERMINAL
            else:
                disposition = CancelTargetDisposition.ACTIVE
            # THE ID IS THE LOOKUP'S OWN REPORTED TARGET, which the client
            # guarantees is the canonical form of the id that was REQUESTED
            # -- never an id read off the returned object. The boundary
            # independently requires it to equal the requested target, so a
            # defect here fails closed rather than cancelling another order.
            return CancelTargetLookup(
                disposition=disposition,
                broker_order_id=result.broker_order_id,
                observation=observation)

        if outcome is OrderLookupOutcome.ABSENT:
            disposition = CancelTargetDisposition.ABSENT
        elif outcome is OrderLookupOutcome.PERMANENT_FAILURE:
            disposition = CancelTargetDisposition.PERMANENT_FAILURE
        else:
            disposition = CancelTargetDisposition.INCONCLUSIVE
        # NO ID ON THE UNIDENTIFIED PATHS. Nothing was established about a
        # specific order, so naming one would be evidence this read does not
        # have -- and the boundary refuses a result that does.
        return CancelTargetLookup(disposition=disposition,
                                  broker_order_id=None,
                                  observation=observation)

    @staticmethod
    def _cancel_observation(result: object):
        """
        Bounded diagnostics from a lookup result, or None.

        STRUCTURED FIELDS ONLY. `http_status` and `broker_code` are integers
        the client already parsed, `exception_type` is a class NAME, and the
        note is the client's own short fixed token. A raw body, an exception
        message or a rendering of the order dict could all carry broker text
        of unbounded length into a durable record, which is the one thing
        `Observation` exists to prevent.
        """
        http_status = getattr(result, "http_status", None)
        broker_code = getattr(result, "broker_code", None)
        exception_type = getattr(result, "exception_type", None)
        detail = getattr(result, "detail", None)
        if (http_status is None and broker_code is None
                and exception_type is None and detail is None):
            return None
        return Observation(
            http_status=http_status,
            broker_code=broker_code,
            exception_type=exception_type,
            note=detail,
        )

    def _protected_cancel(self, *, broker_order_id: str, symbol: str,
                          flow_ticket=None):
        """
        Cancel ONE broker order under full F17 protection (F17 Slice B).

        THE FIRST PROTECTED CANCELLATION CONSUMER. Before this, the one
        production cancellation that mattered -- reconciliation's -- reached
        `_trading.cancel_order_by_id` directly: no rate limit, no lease, no
        authority, no durable record, no permit, and no bound on how many
        times it could be attempted. This method is the whole of the
        difference, and it is deliberately built from the pieces
        `_protected_submit` already uses so the two paths cannot drift.

        THE ORDER OF THE THREE REFUSALS IS THE SAFETY PROPERTY, and it is
        the same order as the submission path: capabilities first, because
        without them nothing below is possible; PAPER next, because a live
        client must be turned away before a journal is touched; and only then
        the lease, which is where admission happens. All three precede the
        first durable byte.

        THE LOOKUP HAPPENS INSIDE THE LEASE, AND THAT IS THE POINT OF
        MOVING IT. The caller's pre-read is taken with no lease held and can
        be arbitrarily stale by the time this runs; a read that decides a
        DELETE is safe must be one that nothing can invalidate before the
        request goes out. The boundary calls this method's adapter itself,
        from inside the block below, so the decisive read and the mutation
        are separated by nothing.

        WHAT THIS DOES NOT OWN, and must not be read as owning: the
        post-cancel read, the FILLED-versus-dead distinction, remaining
        quantity, the SELL clamp and the retry submission all stay with
        `_reconcile_for_retry` and its caller, OUTSIDE this lease. They
        issue broker READS that block, and holding a process-wide mutation
        lock across them would stall the other asset class for no safety
        gain. `ACKNOWLEDGED` from here is not permission to replace
        anything; only the post-read's positive terminal evidence is.

        Args:
            broker_order_id: canonical broker order uuid text -- the venue's
                id for the order, never a client order id, a symbol or a
                position handle.
            symbol: for the dry-run gate's diagnostics only.

        Returns:
            CancelOutcome: whatever the boundary recorded. `MUTATED` carries
            the durable state; the other four dispositions mean no
            cancellation operation was created at all.

        Raises:
            ProtectedSubmissionError: a capability is missing, the client is
                not PAPER, or the outcome could not be classified.
            DryRunViolation: this executor is in dry-run.
            MutationHaltError: authority was already revoked. Raised at
                admission, before any durable write and any broker call.
            MutationLeaseError: this thread already holds the lease.
            BaseException: propagated unchanged from the boundary. If the
                broker callable had been entered, authority is revoked first.
        """
        # THE GATE STAYS HERE TOO. `_reconcile_for_retry` carries its own,
        # so this is deliberately the second of two -- exactly as the
        # protected submit helpers keep theirs. A helper that delegated its
        # only dry-run check would be independently unsafe the moment some
        # future caller reached it directly.
        self._refuse_if_dry_run("_protected_cancel", symbol)

        boundary, lease_manager = self._require_cancel_capabilities()
        self._require_paper_for_protected_mutation()

        # THE SENTINEL IS THE ONLY HONEST WAY TO KNOW, for the reason the
        # submission path documents: the boundary raises both before the
        # send and after it, the two demand opposite responses, and neither
        # the journal nor the exception type can tell them apart. Only the
        # callable knows, so it says so on entry.
        cancel_attempted = False

        def _cancel_exactly_once(target):
            nonlocal cancel_attempted
            cancel_attempted = True
            # THE PUBLIC WRAPPER, NEVER `_trading.cancel_order_by_id`. It
            # applies the rate limit and routes through `_mutate_once`,
            # which is what bounds this to a single DELETE with no blind
            # retry. Reaching past it is exactly the defect being migrated.
            self._client.cancel_order(target)

        with lease_manager.acquire():
            # C-1: FIRST statement of the lease body.
            # Refused before the boundary: no lookup, no PREPARED, no permit,
            # no DELETE; `cancel_attempted` stays False, so no revoke.
            self._ordinary_admission.require_cancel_admissible(flow_ticket)
            try:
                outcome = boundary.cancel(
                    target_broker_order_id=broker_order_id,
                    now=self._now_fn(),
                    lookup=self._cancel_target_lookup,
                    mutate=_cancel_exactly_once,
                )
            except BaseException as exc:
                # `BaseException`, NOT `Exception`, and for the reason the
                # submission path gives: a KeyboardInterrupt or SystemExit
                # landing after the broker callable was entered leaves the
                # outcome exactly as unknown as a timeout does. The original
                # is re-raised untouched -- revocation is a side effect,
                # never a substitute for the reason the cancellation failed.
                if cancel_attempted:
                    lease_manager.authority.revoke(
                        reason=REVOKE_REASON_CANCEL_POST_SEND_DURABILITY,
                        client_order_id=None,
                        exception_type=type(exc).__name__,
                    )
                raise

            if outcome.disposition is CancelDisposition.MUTATED:
                if outcome.state is CancelJournalState.AMBIGUOUS:
                    # The venue may or may not have cancelled it. Nothing is
                    # resent, nothing is looked up again, and no retry may
                    # follow -- the durable AMBIGUOUS record is the evidence
                    # a later slice will resolve from.
                    lease_manager.authority.revoke(
                        reason=REVOKE_REASON_CANCEL_AMBIGUOUS,
                        client_order_id=None,
                        exception_type=(type(outcome.exception).__name__
                                        if outcome.exception is not None
                                        else None),
                    )
                elif outcome.state not in (CancelJournalState.ACKNOWLEDGED,
                                           CancelJournalState.REJECTED):
                    # UNREACHABLE TODAY, AND CHEAP. A broker attempt was
                    # made, so the safe reading of an unrecognised state is
                    # never "treat it as acknowledged" or "as rejected":
                    # both are claims about the venue nothing established.
                    lease_manager.authority.revoke(
                        reason=REVOKE_REASON_CANCEL_UNRECOGNISED_OUTCOME,
                        client_order_id=None,
                    )
                    raise ProtectedSubmissionError(
                        f"the cancellation boundary returned outcome state "
                        f"{outcome.state!r}, which this integration does not "
                        f"recognise. A broker attempt was made, so mutation "
                        f"authority has been revoked rather than guessing "
                        f"what the state means."
                    )
            elif outcome.disposition not in _CANCEL_NO_OPERATION:
                # A disposition that is neither MUTATED nor one of the four
                # no-operation answers. NO broker attempt was made on any
                # such path, so authority is left alone; the refusal is
                # still absolute, because acting on an answer this
                # integration cannot name would be guessing.
                raise ProtectedSubmissionError(
                    f"the cancellation boundary returned disposition "
                    f"{outcome.disposition!r}, which this integration does "
                    f"not recognise. No broker attempt was made."
                )

        # ACKNOWLEDGED and REJECTED both leave authority intact, and NEITHER
        # is evidence about the order. The caller's post-read, outside this
        # lease, remains the only thing that may authorise a replacement.
        return outcome

    def run_d8_attempt(self, coord, handle, target: str):
        """
        FULL D8: ONE shutdown cancellation attempt for ONE journal-selected
        target (contract REV4 §2.1). Lease site 4: the lease body is one
        non-executing `try` whose first executing statement is the
        coordinator's admission (C-2); the SINGLE handler sits outside
        `admit` and inside the lease, so every revoke precedes release on
        every path where its first statement executes. At most one DELETE;
        no resend; no second DELETE.
        """
        from core.d8_shutdown import (
            D8BoundaryError,
            D8CancelBoundary,
            D8CancelState,
        )

        self._refuse_if_dry_run("run_d8_attempt", target)              # P0
        self._require_paper_for_protected_mutation()                   # P1
        lease_manager = self._mutation_lease_manager                   # P2
        if lease_manager is None:
            raise ProtectedSubmissionError(
                "refusing the D8 cancellation: this OrderExecutor holds no "
                "mutation lease manager. Nothing was read, written or sent.")
        coord.precheck(handle, target)                                 # P3
        sentinel = coord.new_delete_sentinel()                         # P4

        def mutate(t):                                                 # P5
            sentinel.entered = True
            self._client.cancel_order(t)

        outcome = None
        body_exc = [None]      # R-31 diagnosis only: the body's exception
        finished = [False]     # R-31 diagnosis only: body completed
        try:
            with lease_manager.acquire(
                    timeout=coord.remaining()) as lease:               # L0
                try:                                                   # L1
                    with coord.admit(handle, target,
                                     lease=lease) as token:            # A0
                        coord.arm_send_unresolved(token)               # A1
                        outcome = D8CancelBoundary(coord).attempt(
                            handle=handle, token=token,
                            lookup=self._cancel_target_lookup,
                            mutate=mutate)
                except BaseException as exc:                           # H0
                    if sentinel.entered:                               # H1
                        lease_manager.authority.revoke(                # H2
                            reason=REVOKE_REASON_D8_POST_SEND_DURABILITY,
                            client_order_id=None,
                            exception_type=type(exc).__name__)
                        coord.mark_revocation_confirmed(lease=lease)   # H3
                    body_exc[0] = exc
                    raise                                              # H4
                else:
                    if sentinel.entered and \
                            outcome.state is D8CancelState.AMBIGUOUS:  # N0
                        lease_manager.authority.revoke(
                            reason=REVOKE_REASON_D8_AMBIGUOUS,
                            client_order_id=None,
                            exception_type=outcome.exception_type)
                        coord.mark_revocation_confirmed(lease=lease)
                    elif sentinel.entered and outcome.state not in (
                            D8CancelState.ACKNOWLEDGED,
                            D8CancelState.REJECTED):                   # N2
                        lease_manager.authority.revoke(
                            reason=REVOKE_REASON_D8_UNRECOGNISED_OUTCOME,
                            client_order_id=None)
                        coord.mark_revocation_confirmed(lease=lease)
                        raise D8BoundaryError(
                            "unrecognised D8 outcome after DELETE entry; "
                            "authority revoked")
                    elif sentinel.entered and not outcome.recorded:    # N5
                        lease_manager.authority.revoke(
                            reason=REVOKE_REASON_D8_POST_SEND_DURABILITY,
                            client_order_id=None)
                        coord.mark_revocation_confirmed(lease=lease)
                    finished[0] = True
        except BaseException as exc:                                   # LX
            if finished[0] or (body_exc[0] is not None
                               and exc is not body_exc[0]):
                coord.note_lease_release_failure()
            raise
        return outcome                                                 # R0

    def _require_paper_for_protected_mutation(self) -> None:
        """
        Refuse unless this executor's client resolved to PAPER (F17-6).

        DEFENCE IN DEPTH, NOT A DUPLICATE. `bootstrap_mutation_runtime`
        already refuses to build a runtime for a live client, so the
        Orchestrator path cannot reach here live. That protects the
        ORCHESTRATOR-BUILT executor and nothing else: a test, a script or a
        future caller can construct this class directly with a live client and
        a hand-made pair of capabilities, and would then reach the broker. The
        guard lives here because this is the last point before the send.

        IT RE-RESOLVES NOTHING. `AlpacaClient.is_paper` is the public accessor
        for a mode the client settled during its own `__init__`; this method
        reads no config, no environment and no private attribute, so there is
        exactly one mode policy in the repository and this is a consumer of it.

        `is not True`, NOT A TRUTHINESS TEST, and for the same reason the
        bootstrap helper spells it that way: the accessor guarantees an exact
        bool, a structural gate should insist on one, and a stand-in that
        answered with a truthy non-bool would otherwise be admitted. If the
        client never resolved a mode the accessor raises, and that exception is
        deliberately left to propagate rather than being softened into a
        default -- either default would be a claim about where orders go.

        Raises:
            ProtectedSubmissionError: the client did not resolve to PAPER.
            RuntimeError: propagated from `is_paper` when no mode was resolved.
        """
        if self._client.is_paper is not True:
            raise ProtectedSubmissionError(
                "refusing the broker submission: this executor's client did "
                "not resolve to PAPER. Live trading is not authorised in this "
                "phase, and the protected submission path is the last place "
                "that can refuse before a live order reaches the venue. "
                "Nothing was written and nothing was sent."
            )

    def _protected_initial_submit(self, *, intent: OrderIntent,
                                  order_req: object):
        """
        Perform the INITIAL entry submission under F17 protection (F17-6).

        THIS PROTECTS ONE SEND AND SAYS SO. The site is `submit_order`'s first
        broker call. `submit_order` may afterwards perform a SECOND broker
        mutation -- the bounded or market retry -- under a different
        `OrderIntent`, and that send is NOT routed through here. F17 remains
        OPEN, and a test pins that gap rather than leaving it to be inferred.

        THE ORDER OF THE THREE REFUSALS IS THE SAFETY PROPERTY. Capabilities
        first, because without them nothing below is possible; PAPER next,
        because a live client must be turned away before a journal is touched;
        and only then the lease, which is where admission actually happens. All
        three precede the first durable byte.

        WHAT IS NOT RE-DERIVED HERE. Every field handed to the boundary is read
        back off *order_req* -- the same object the broker will receive -- so
        the durable record describes the mutation that is actually sent rather
        than a parallel reconstruction of it. Recomputing a symbol or a
        quantity from the signal would reintroduce exactly the divergence the
        boundary's drift checks exist to catch. The identity is not supplied at
        all: `SubmissionBoundary` derives `client_order_id` from *intent* and
        stamps it onto the request, and it is the only component permitted to.

        THE LEASE WRAPS THE SEND AND THE REVOCATION DECISION, AND NOTHING
        ELSE. Fill polling and retry reconciliation stay outside it: those
        block for the executor's whole fill timeout and issue broker READS, and
        holding a process-wide mutation lock across them would stall the other
        asset class for no safety gain. Equity and crypto bars arrive on
        separate threads, so this lock is what serialises them.

        REVOCATION HAPPENS INSIDE THE BLOCK, ALWAYS. A second thread may
        already be waiting on the manager; if this one released the lease while
        authority was still ALLOWED, that waiter would wake, re-check
        authority, read ALLOWED and send. `MutationLeaseManager` documents this
        requirement and the two locks are disjoint, so revoking from inside the
        body is supported rather than merely tolerated.

        Args:
            intent: The already-validated ENTRY identity for this trade.
            order_req: The policy-complete broker request, fully normalised.
                Passed to the boundary and to the broker as the SAME object.

        Returns:
            SubmissionOutcome: ACKNOWLEDGED, REJECTED or AMBIGUOUS. A returned
            outcome always means the durable transition was written.

        Raises:
            ProtectedSubmissionError: a capability is missing, the client is
                not PAPER, or the outcome state is unrecognised.
            MutationHaltError: authority was already revoked. Raised at
                admission, before any durable write and before any broker call.
            MutationLeaseError: this thread already holds the lease.
            Exception: propagated unchanged from the boundary -- a refused
                permit, detected drift, or a failed durable append.
        """
        # THE GATE STAYS HERE TOO, not only in the core. The core carries
        # its own, so this is deliberately the second of two -- exactly as
        # the two retry helpers keep theirs. A boundary that delegated its
        # only dry-run check would be independently unsafe the moment some
        # future caller reached it directly, and the mutation-surface census
        # requires every declared boundary to carry the gate it claims.
        self._refuse_if_dry_run("_protected_initial_submit", getattr(
            order_req, "symbol", ""))

        # A THIN ADAPTER OVER THE SHARED CORE. Every safety decision this
        # method used to make in line -- the three refusals, the sentinel, the
        # single send, the revocation policy -- now lives in
        # `_protected_submit`, unchanged, and the bounded and market retries
        # reach the SAME copy of it. What stays here is the one thing that is
        # specific to the initial send: its request is already policy-complete
        # when this method is called, so the factory simply hands it back.
        #
        # THE FACTORY IS NOT CEREMONY. The core builds the request INSIDE the
        # mutation lease, because the SELL retry must revalidate its position
        # after admission and before anything durable is written. The initial
        # send has nothing to revalidate, so returning the existing object is
        # both correct and the whole of its obligation -- and the object the
        # boundary sees is the SAME object, by identity, that the caller built.
        return self._protected_submit(
            intent=intent,
            request_factory=lambda: order_req,
            where="_protected_initial_submit",
            symbol=getattr(order_req, "symbol", ""),
        )


    def _retry_refused_closed(self, *, original_record: OrderRecord,
                              trade_id: str, label: str,
                              retry_qty: float) -> FillResult:
        """
        C-4: a retry refused because shutdown closed ordinary mutation
        admission. Nothing was recorded or sent for the retry.

        Touches ONLY `.error` and the order log. `filled_qty`,
        `filled_avg_price`, `alpaca_order_id`, `status`, `qty` and
        `limit_price` stay exactly as `_reconcile_for_retry` left them: the
        exact exposure evidence. "remainder X not sent" is the retry quantity
        the dispatch passed; no claim about current position or order
        terminality is made.
        """
        original_record.error = (
            f"{label} refused (ordinary_mutation_closed): filled "
            f"{original_record.filled_qty} of {original_record.qty}; "
            f"remainder {retry_qty} not sent")
        self._order_log[trade_id] = original_record
        return FillResult(
            trade_id=trade_id, order_record=original_record, success=False,
            message=(f"{label} refused (ordinary_mutation_closed); "
                     f"remainder {retry_qty} not sent"))

    def _refuse_retry_after_outcome(self, outcome, *, original_record,
                                    trade_id: str, symbol: str, label: str):
        """
        Convert a recorded non-ACKNOWLEDGED retry outcome into a `FillResult`.

        THE PUBLIC CONTRACT IS UNCHANGED BY PROTECTION. Before F17-7 a retry
        whose broker call raised produced a FAILED record and a `FillResult`
        carrying `str(exc)`. The boundary now catches that same exception and
        returns it inside a durable REJECTED or AMBIGUOUS outcome, so the
        original exception is carried through here unchanged and the caller
        sees exactly what it saw before.

        AN AMBIGUOUS OUTCOME REACHED BY A SUCCESSFUL CALL carries no exception
        -- a returned identity that did not match, or a missing broker order
        id -- so the boundary's own bounded note is the honest description.

        Authority has ALREADY been settled by `_protected_submit` before this
        runs: REJECTED left it ALLOWED, AMBIGUOUS revoked it inside the lease.
        Nothing here re-decides that, and nothing here resends.
        """
        exc = outcome.exception
        if exc is None:
            exc = ProtectedSubmissionError(
                "broker submission outcome %s for %s: %s"
                % (outcome.state.value, outcome.client_order_id,
                   getattr(outcome.observation, "note", None)
                   or "no further detail recorded")
            )
        original_record.status = OrderStatus.FAILED
        original_record.error = f"{label} failed: {exc}"
        self._order_log[trade_id] = original_record
        if self._logger:
            try:
                self._logger.log_error(f"{label} failed for {symbol}: {exc}")
            except Exception:
                pass
        return FillResult(
            trade_id=trade_id, order_record=original_record,
            success=False, message=str(exc))

    def _protected_submit(self, *, intent: OrderIntent, request_factory,
                          where: str, symbol: str):
        """
        Send ONE broker submission under full F17 protection (F17-7).

        THE ONE COPY OF THE SUBMIT SAFETY POLICY. Three sends reach this
        method -- the initial entry, the bounded BUY retry and the market SELL
        retry -- and every durable guarantee they share is written here once:
        the three refusals in their fixed order, the broker-attempt sentinel,
        write-before-send, exactly one broker attempt, and the revocation
        rules for an ambiguous outcome, an unrecognised outcome and a failed
        post-send durable write. Before F17-7 this policy existed only for the
        initial send and the two retries had none of it; duplicating it twice
        more would have been three copies of a rule whose whole value is that
        it cannot differ between call sites.

        WHAT IT DELIBERATELY DOES NOT OWN. Fill polling, reconciliation, retry
        selection, quote fetching and every other long broker READ stay with
        the callers and stay OUTSIDE the lease. This is a SEND lease, not a
        whole-retry lease: the block below holds a process-wide mutation lock,
        and equity and crypto bars arrive on separate threads, so anything
        slow inside it stalls the other asset class for no safety gain.

        WHY THE REQUEST IS BUILT INSIDE THE LEASE. *request_factory* is called
        after admission and before the first durable byte. The market SELL
        retry needs exactly that window: its quantity was clamped against a
        position read BEFORE it queued for the lease, and another thread may
        have changed that position while it waited. Building the request after
        admission lets it re-read and re-clamp, so the quantity that is
        journaled is the quantity that is sent and neither is stale. A caller
        with nothing to revalidate returns its existing request unchanged.

        NOTHING IS SENT IF THE FACTORY REFUSES. A `RetryPreflightRefusal`
        raised from it propagates out of the lease with no PREPARED record, no
        permit spent, no broker call and -- because the sentinel is still
        False -- authority untouched. That is the correct reading: nothing was
        attempted, so the venue state is not in doubt.

        REVOCATION HAPPENS INSIDE THE BLOCK, ALWAYS. A second thread may
        already be waiting on the manager; releasing while authority was still
        ALLOWED would let that waiter wake, re-check, read ALLOWED and send.

        Args:
            intent: the already-validated identity for THIS send.
            request_factory: zero-argument callable returning the
                policy-complete broker request. Called once, inside the lease,
                before anything durable. May raise `RetryPreflightRefusal`.
            where: the calling method's name, for the dry-run refusal message.
            symbol: the symbol, for that same message. Known before the
                request exists, which is why it is passed rather than read.

        Returns:
            SubmissionOutcome: ACKNOWLEDGED, REJECTED or AMBIGUOUS. A returned
            outcome always means the durable transition was written.

        Raises:
            DryRunMutationError: this executor is in dry run.
            ProtectedSubmissionError: a capability is missing, the client is
                not PAPER, or the outcome state is unrecognised.
            RetryPreflightRefusal: the factory refused after admission and
                before any durable write.
            MutationHaltError: authority was already revoked. Raised at
                admission, before any durable write and before any broker call.
            Exception: propagated unchanged from the boundary -- a refused
                permit, detected drift, or a failed durable append.
        """
        # DRY RUN DIES FIRST, as at every other mutation boundary in this
        # class. Each public caller already refused before reaching here, so
        # this is unreachable through the production path -- it is here so the
        # helper is independently safe for any future caller, and so the
        # source-derived surface census sees the gate it requires of every
        # method that reaches a broker mutation.
        self._refuse_if_dry_run(where, symbol)

        boundary, lease_manager = self._require_submission_capabilities()
        self._require_paper_for_protected_mutation()

        # THE SENTINEL IS THE ONLY HONEST WAY TO KNOW. The boundary raises
        # both before the send (record, identity, drift, PREPARED, permit) and
        # after it (a failed durable transition), and the two demand opposite
        # responses. Journal state cannot distinguish them -- a post-send
        # write failure leaves exactly the PREPARED a pre-send failure leaves
        # -- and neither can the exception type. Only the callable itself
        # knows, so it says so on entry.
        broker_attempted = False

        def _mutate_exactly_once(request):
            nonlocal broker_attempted
            broker_attempted = True
            return self._client._mutate_once(
                self._client._trading.submit_order,
                order_data=request,
            )

        with lease_manager.acquire():
            # Ordinary admission: first statement in the lease body.
            self._ordinary_admission.require_mutation_open(where)
            # BEFORE THE FIRST DURABLE BYTE, AND AFTER ADMISSION. See the
            # docstring: this is the window the SELL revalidation needs.
            order_req = request_factory()
            try:
                # EVERY FIELD IS READ BACK OFF THE REQUEST -- the same object
                # the broker will receive -- so the durable record describes
                # the mutation that is actually sent rather than a parallel
                # reconstruction of it. `limit_price` is read with `getattr`
                # because a MarketOrderRequest does not carry one; absent and
                # None are the same fact and the journal records it as None.
                outcome = boundary.submit(
                    intent,
                    order_req,
                    symbol=order_req.symbol,
                    side=JournalSide(_request_enum_value(order_req.side)),
                    order_type=JournalOrderType(
                        _request_enum_value(order_req.type)),
                    time_in_force=JournalTimeInForce(
                        _request_enum_value(order_req.time_in_force)),
                    qty=order_req.qty,
                    limit_price=getattr(order_req, "limit_price", None),
                    now=self._now_fn(),
                    mutate=_mutate_exactly_once,
                )
            except BaseException as exc:
                # `BaseException`, NOT `Exception`. A KeyboardInterrupt or
                # SystemExit landing after the broker callable was entered
                # leaves the outcome exactly as unknown as a timeout does, and
                # authority must not survive it. The original is re-raised
                # untouched: revocation is a side effect, never a substitute
                # for the reason the submission failed.
                if broker_attempted:
                    # THE IDENTITY IS READ BACK, NEVER RE-DERIVED. The
                    # boundary stamped `client_order_id` onto this very
                    # request before it made anything durable, so this is the
                    # exact value that was recorded and sent. Encoding it again
                    # here would make this module a second identity source,
                    # free to disagree with the one the journal holds.
                    lease_manager.authority.revoke(
                        reason=REVOKE_REASON_POST_SEND_DURABILITY,
                        client_order_id=getattr(
                            order_req, "client_order_id", None),
                        exception_type=type(exc).__name__,
                    )
                raise

            if outcome.state is JournalState.AMBIGUOUS:
                # The venue may hold this order. Nothing is resent, nothing is
                # looked up, and no reconciliation is attempted here -- the
                # durable AMBIGUOUS record is the evidence a later slice will
                # resolve from. All this process can honestly do is stop.
                lease_manager.authority.revoke(
                    reason=REVOKE_REASON_AMBIGUOUS,
                    client_order_id=outcome.client_order_id,
                    exception_type=(type(outcome.exception).__name__
                                    if outcome.exception is not None
                                    else None),
                )
            elif outcome.state not in (JournalState.ACKNOWLEDGED,
                                       JournalState.REJECTED):
                # UNREACHABLE TODAY, AND CHEAP. The boundary returns exactly
                # three states. If a future one appears, the safe reading is
                # never "treat it as acknowledged" or "treat it as rejected":
                # both are claims about the venue that this integration has no
                # evidence for, and the broker callable has already run.
                lease_manager.authority.revoke(
                    reason=REVOKE_REASON_UNRECOGNISED_OUTCOME,
                    client_order_id=outcome.client_order_id,
                )
                raise ProtectedSubmissionError(
                    f"the submission boundary returned outcome state "
                    f"{outcome.state!r}, which this integration does not "
                    f"recognise. A broker attempt was made, so mutation "
                    f"authority has been revoked rather than guessing what "
                    f"the state means."
                )

        # ACKNOWLEDGED and REJECTED both leave authority intact: the first is a
        # recorded success, the second a recorded non-event. Neither is
        # retried, and the caller decides what to do with the outcome.
        return outcome

    @staticmethod
    def _require_retry_intent(intent, expected_kind, parent_trade_id, where):
        """
        Require *intent* to be a retry identity DERIVED from its parent.

        Four things are checked and nothing else. The intent must be an
        `OrderIntent`; its `kind` must be the one this retry path owns, so a
        bounded-retry identity can never be submitted down the market path
        or the reverse; its `trade_id` must equal the parent order's, so the
        retry provably belongs to the trade it is retrying; and its
        `ordinal` must be 1, because a retry is never retried.

        THE ORDINAL CHECK IS NOT REDUNDANT WITH THE ONE-RETRY CAP. That cap
        refuses a second retry from `original_record.order_type` and never
        reads the ordinal, so `(parent, bq, 2)` would pass every other check
        here. `new_intent` only bounds the ordinal to 1..MAX_ORDINAL, which
        is a schema rule; that this trade has at most one retry per kind is
        a submission rule, and this is the boundary that owns it.

        Raises:
            OrderIntentError: the intent is missing, malformed, the wrong
                kind, names a different trade, or carries an ordinal other
                than 1.
        """
        if not isinstance(intent, OrderIntent):
            raise OrderIntentError(
                f"{where} requires an OrderIntent, got {intent!r} of type "
                f"{type(intent).__name__}. Retry identity is derived by the "
                f"caller, never minted here."
            )
        if intent.kind is not expected_kind:
            raise OrderIntentError(
                f"{where} requires a {expected_kind!r} intent, got "
                f"{intent.kind!r}. The two retry paths name different "
                f"broker orders and must not borrow each other's identity."
            )
        if intent.trade_id != parent_trade_id:
            raise OrderIntentError(
                f"{where} received intent for trade {intent.trade_id!r} "
                f"while retrying trade {parent_trade_id!r}. A retry must "
                f"carry its parent's trade_id -- an unrelated one would "
                f"sever the retry from the order it is retrying."
            )
        # ORDINAL 1, BECAUSE A RETRY IS NEVER RETRIED (audit F17-5). The
        # one-retry cap already refuses a second retry, but it decides that
        # from `original_record.order_type` and never consults the ordinal,
        # so it does not cover this: a hand-built `(parent, bq, 2)` would
        # pass every other check here. Once the identity is on the wire that
        # is a second, separately reconcilable broker order under one trade.
        #
        # This pins the value the two derivation sites already hardcode, so
        # the contract is enforced where it is CONSUMED rather than only
        # where it happens to be produced.
        if intent.ordinal != 1:
            raise OrderIntentError(
                f"{where} requires retry ordinal 1, got {intent.ordinal!r}. "
                f"A retry is never retried, so there is no second retry "
                f"under this trade for a higher ordinal to name."
            )

    @staticmethod
    def generate_trade_id() -> str:
        """
        Mint a new canonical trade identifier.

        PUBLIC BECAUSE THE DECISION LAYER OWNS IDENTITY (audit F17-5). The
        orchestrator names a trade at the moment the decision is taken and
        hands that name down; it must therefore be able to mint one without
        reaching for a private member and without growing a second
        `uuid.uuid4()` call of its own. ONE minting implementation exists in
        this repository, and this is it -- a second generator would make
        "same trade" depend on which code path asked.

        The canonical `uuid4` text this returns is exactly the spelling
        `core.order_intent._validate_trade_id` accepts: it PARSES and then
        requires the canonical form, refusing braced, urn-prefixed,
        uppercase and unhyphenated variants rather than normalising them.
        """
        return str(uuid.uuid4())

    #: Back-compat alias for the private spelling this method had before
    #: F17-5. Bound to the SAME staticmethod object, so the two names cannot
    #: drift into two generators; a test that needs to prove the executor
    #: never mints must patch BOTH names, which is the point.
    _generate_trade_id = generate_trade_id

    def _resolve_shares(self, signal, risk_decision) -> float:
        """
        Determine share count from risk_decision.adjusted_size if available,
        otherwise fall back to proposed_weight × (a reasonable notional guess).

        NOTE: When adjusted_size is None the caller should ideally provide a
        portfolio_value; here we use proposed_weight directly as a fractional
        quantity which will be overridden by the notional path in practice.
        """
        if risk_decision.adjusted_size is not None and risk_decision.adjusted_size > 0:
            return float(risk_decision.adjusted_size)
        # Fallback: use proposed_weight as a unit share count (caller should
        # always set adjusted_size, but this prevents a crash)
        return max(1.0, float(signal.proposed_weight))

    def _finalize_fill(self, record, alpaca_id, success, message,
                       prior_filled=0.0, **kwargs):
        """
        Account for a FILLED outcome: at most one attempt per record (RC-2).

        The record is claimed under `_finalize_claim_lock` (dict operations
        only). Insertion is the commitment: from then on no other call in
        this process reads, publishes, revokes or logs for this record --
        "at most once after claim commitment" (R4-NB1). The claim is never
        removed, so a failed attempt is terminal for the record (FD-L(a));
        nothing repairs a stale or partially published record (FD-R(a)).
        A claim-allocation failure before insertion leaves no claim and
        nothing read or published. Claim identity is the record OBJECT
        (R4-NB2): every production caller passes the same `OrderRecord` for
        a logical trade.

        `prior_filled` carries a partial fill from an EARLIER order on the
        same logical trade (one record represents the initial order and its
        retry), so the record reports total exposure.
        """
        key = id(record)
        claim = existing = None
        with self._finalize_claim_lock:            # dict ops only
            existing = self._finalize_claims.get(key)
            if existing is None and not _record_decided(record):
                claim = _FinalizeClaim(record)
                self._finalize_claims[key] = claim
        if claim is None:
            return self._refuse_finalization(record, alpaca_id, existing)
        try:
            result = self._finalize_fill_claimed(
                claim, record, alpaca_id, success, message, prior_filled,
                **kwargs)
        except BaseException:
            claim.failed = True                    # diagnostic only
            raise
        claim.phase = _PH_DONE
        return result

    def _refuse_finalization(self, record, alpaca_id, existing):
        """A second caller: nothing read, published, revoked or logged."""
        if existing is None:
            state, alert = "decided", False
        else:
            state = existing.phase + (" after failure" if existing.failed
                                      else "")
            alert = existing.phase != _PH_DONE or existing.failed
        _warn_best_effort("finalize: duplicate finalization of %s refused "
                          "(%s)", alpaca_id, state)
        if alert:
            try:
                self._log_execution_incident(
                    record.symbol,
                    f"order {alpaca_id}: second finalization refused "
                    f"({state}); finalization of a record is attempted once",
                    alert=True)
            except Exception as exc:
                _warn_best_effort("finalize: refusal incident failed (%s)",
                                  type(exc).__name__)
        return FillResult(trade_id=record.trade_id, order_record=record,
                          success=False,
                          message=f"duplicate finalization refused ({state}); "
                                  f"nothing read, published or logged")

    def _finalize_fill_claimed(
        self,
        claim,
        record: OrderRecord,
        alpaca_id: str,
        success: bool,
        message: str,
        prior_filled: float = 0.0,
        *,
        client_order_id: Optional[str] = None,
        revoke_reason: str = REVOKE_REASON_SUBMISSION_UNPROVEN,
        submitted_qty: Optional[float] = None,
        prior_avg_price: float = 0.0,
    ) -> FillResult:
        """
        The claimed attempt: ONE identity-checked broker read, typed evidence
        (E-0...E-6, E-P, E-A), exact quantity binding against the quantity
        that was sent (E-S, E-7), then exactly one outcome:

        - Proven: one publication, one trade-log call.
        - Quantity-mismatch: revoke first, publish the broker-reported fill,
          log once with `qty_basis`, alert with exact quantity text.
        - Unproven: revoke, diagnostics, one publication (`PENDING`), no log.

        `submitted_qty` is None only for test-only direct calls; every
        production site passes the `qty` of the request object it sent.
        Never retries, resends or cancels; never takes the mutation lease.
        """
        claim.phase = _PH_READING
        token = None
        filled = qty = price = None
        try:
            order = self._client._trading.get_order_by_id(alpaca_id)
            identity = _order_identity_class(order, alpaca_id)
        except Exception as exc:
            token = "finalize_read_unreadable:" + type(exc).__name__[:40]
        else:
            if identity is not _OrderIdentity.MATCH:
                token = "finalize_read_" + identity.token
            else:
                token, filled, qty, price = _fill_evidence_exact(order)
        prior = _exact_quantity(prior_filled)
        if token is None and (prior is None or prior < 0):
            token = "prior_qty_invalid"
        aggregate = None
        if token is None:
            aggregate = _exact_sum(prior, filled)
            if aggregate is None or _float_of(aggregate) is None:
                token = "aggregate_qty_unrepresentable"

        if token is not None:
            # UNPROVEN: revoke -> diagnostics -> ONE publication.
            text = f"fill_unaccounted:{token}; {_UNPROVEN_REPORT}"
            claim.phase = _PH_REVOKING
            self._revoke_for_unproven_submission(revoke_reason,
                                                 client_order_id)
            claim.phase = _PH_DIAGNOSING
            try:
                self._log_execution_incident(
                    record.symbol, f"order {alpaca_id}: {text}", alert=True)
            except Exception as exc:
                text = f"{text}; {_DIAGNOSTICS_INCOMPLETE}"
                _warn_best_effort("finalize: diagnostics after revocation "
                                  "failed (%s)", type(exc).__name__)
            values = {"error": text, "status": OrderStatus.PENDING}
            claim.phase = _PH_PUBLISHING
            _publish_record(record, values)
            claim.phase = _PH_PUBLISHED
            return FillResult(trade_id=record.trade_id, order_record=record,
                              success=False,
                              message=f"fill not accounted; {text}")

        # Quantity binding (E-S, E-7).
        mismatch = None
        if submitted_qty is not None:
            if (type(submitted_qty) is not float
                    or not math.isfinite(submitted_qty)
                    or submitted_qty <= 0.0):
                mismatch = "submitted_qty_invalid"
            elif qty != Decimal(float.__repr__(submitted_qty)):
                mismatch = "fill_qty_mismatch"

        # Pricing (T-2 with T-1 representation as fallback).
        basis = None
        filled_f, price_f, agg_f = (_float_of(filled), _float_of(price),
                                    _float_of(aggregate))
        if prior > 0:
            vwap = _decimal_vwap(prior, _exact_quantity(prior_avg_price),
                                 filled, price)
            if vwap is not None:
                basis = "aggregate"
                rec_price = log_price = _float_of(vwap)
                log_qty = agg_f
            else:
                basis = "retry_leg"
                rec_price, log_qty, log_price = 0.0, filled_f, price_f
        else:
            rec_price, log_qty, log_price = price_f, filled_f, price_f
        extras = {}
        if basis is not None:
            extras.update(price_basis=basis, aggregate_qty=agg_f,
                          prior_qty=_float_of(prior) or 0.0)
        if mismatch is not None:
            extras.update(qty_basis="broker_reported_mismatch",
                          submitted_qty=submitted_qty)
        values = {"filled_qty": agg_f, "filled_avg_price": rec_price,
                  "filled_at": datetime.utcnow()}
        if mismatch is not None:
            values["error"] = f"{mismatch}; {_UNPROVEN_REPORT}"
        values["status"] = OrderStatus.FILLED if success else record.status
        incident = (None if mismatch is None else
                    f"order {alpaca_id}: {mismatch} (submitted "
                    f"{_decimal_text(_exact_quantity(submitted_qty))}, "
                    f"returned {_decimal_text(qty)}); {_UNPROVEN_REPORT}")

        if mismatch is not None:
            claim.phase = _PH_REVOKING
            self._revoke_for_unproven_submission(revoke_reason,
                                                 client_order_id)
        claim.phase = _PH_PUBLISHING
        _publish_record(record, values)
        claim.phase = _PH_PUBLISHED

        if self._logger:
            claim.phase = _PH_LOGGING
            try:
                self._logger.log_trade(
                    record.trade_id, record.symbol, record.side,
                    log_qty, log_price,
                    getattr(record, "order_type", "market"),
                    getattr(record, "stop_loss", None),
                    getattr(record, "take_profit", None),
                    getattr(record, "regime", ""),
                    getattr(record, "confidence", 0.0),
                    record.trade_id,
                    **extras,
                )
            except Exception as exc:
                _warn_best_effort("finalize: trade log write raised (%s); "
                                  "the fill is published", type(exc).__name__)

        if mismatch is not None:
            claim.phase = _PH_REPORTING
            try:
                self._log_execution_incident(record.symbol, incident,
                                             alert=True)
            except Exception as exc:
                _warn_best_effort("finalize: mismatch incident failed (%s)",
                                  type(exc).__name__)
            return FillResult(
                trade_id=record.trade_id, order_record=record, success=False,
                message="fill quantity does not match the submitted "
                        "quantity; authority revoked; broker-reported fill "
                        "published")
        if basis == "retry_leg":
            message = f"{message}; aggregate price not proven"
        return FillResult(trade_id=record.trade_id, order_record=record,
                          success=success, message=message)

    def _submit_bounded_retry(
        self,
        signal,
        original_record: OrderRecord,
        shares: float,
        trade_id: str,
        *,
        intent: OrderIntent,
    ) -> FillResult:
        """
        Retry a timed-out BUY as a PRICE-BOUNDED limit order. BUY ONLY.

        Closes the last unguarded path from decision to fill. Before R2-B3b a
        BUY whose limit timed out was resubmitted as an unpriced
        MarketOrderRequest: it crossed the book at whatever price it found,
        and the decision-time quote R2-B2 had validated was by then
        superseded with nothing in its place.

        PINNED ORDER, and the order is a safety property:

            1. dry-run refusal
            2. caller-derived identity precondition (F17-5)
            3. one-retry cap
            4. R2-A3 provenance, re-evaluated AT RETRY TIME
            5. evidence source present?
            6. fetch exactly ONE quote
            7. R2-B1 structural + freshness validation
            8. R2-B2 spread assessment, via RiskManager
            9. derive the limit from that SAME verdict
           10. submit ONE LimitOrderRequest
           11. poll, then stop -- the retry is never retried

        A3 runs BEFORE the fetch because a decision that has aged out must
        not authorise new exposure regardless of how good the current quote
        looks; spending a market-data call on it would be wasted work.

        THE PRICE IS THE VALIDATED ASK, VERBATIM. No rounding, no tick
        table, no asset-metadata lookup, no slippage buffer. The ask is the
        venue's own published offer and has already passed structural,
        freshness and spread validation. Crypto asset metadata reports a
        1e-09 price increment, so a 3-decimal crypto ask is six orders of
        magnitude inside a valid increment; observed equity quotes never
        exceed 2 decimals. Re-quantizing a price the venue already published
        cannot make it more valid -- and `round(ask, 2)` was MEASURED to move
        34 of 165 observed crypto asks BELOW the ask (worst case SOL
        103.534 -> 103.53, 0.39 bps short), which would leave the limit
        unable to execute against the very offer that was validated.

        WHY NO SLIPPAGE CONFIG. The quote passed the B2 spread gate, so
        buying at the ask is bounded relative to mid by half the accepted
        full spread -- at most 50 bps equity, 7.5 bps BTC/ETH, 12.5 bps SOL.
        The spread policy already is the slippage bound.

        WHAT THIS DOES NOT GUARANTEE. A limit at the ask is executable
        against the DISPLAYED size. If `shares` exceeds it, part may fill and
        the remainder rests until this order times out -- and then stops,
        because a retry is never retried. That is acceptable and safe: an
        unfilled remainder costs a fill, whereas an unpriced order costs an
        unbounded price.

        Every failure refuses the retry outright. There is no fallback to a
        market order, to `signal.entry_price`, to the original limit, or to a
        rounded ask.
        """
        self._refuse_if_dry_run("_submit_bounded_retry", signal.symbol)

        # IDENTITY IS DERIVED FROM THE PARENT, NOT MINTED HERE (F17-5).
        # This retry is a new broker order under an EXISTING trade, so its
        # identity must share that trade's name and differ only in kind. A
        # fresh, unrelated `trade_id` appearing here would sever the retry
        # from the order it is retrying -- which is precisely the confusion
        # F17 exists to remove.
        self._require_retry_intent(
            intent, IntentKind.BOUNDED_BUY_RETRY, trade_id,
            "_submit_bounded_retry")

        # ONE-RETRY CAP (R2-B3a), same guard as the market path.
        if original_record.order_type in ("market", "limit_retry"):
            self._log_execution_incident(
                signal.symbol,
                f"a second retry was attempted for trade {trade_id}; refused "
                f"— one initial order plus at most one retry",
                alert=True)
            return FillResult(
                trade_id=trade_id, order_record=original_record,
                success=False,
                message="retry refused: one retry per trade already used")

        # R2-A3 provenance, re-evaluated NOW rather than at signal-build
        # time. submit_order polled for up to order_timeout_seconds, so a
        # decision that was fresh at first submission can have aged out.
        # Raises; the caller's contract is unchanged from the market path.
        self._refuse_if_stale_for_new_exposure(
            "_submit_bounded_retry", signal.symbol,
            getattr(signal, "market_data_asof", None),
            getattr(signal, "regime_asof", None),
        )

        def _refuse(detail: str, reason: str) -> FillResult:
            self._log_execution_incident(signal.symbol, detail, alert=True)
            original_record.error = f"bounded retry refused: {reason}"
            return FillResult(
                trade_id=trade_id, order_record=original_record,
                success=False,
                message=f"bounded BUY retry refused ({reason})")

        # 4. Evidence source. Absent fetcher fails CLOSED -- it must never
        #    silently fall back to an unpriced order.
        if self._quote_fetcher is None:
            return _refuse(
                "no quote source is wired into OrderExecutor, so no bounded "
                "BUY retry price could be established",
                "quote_unavailable")

        # Gate thresholds come from the RiskManager that already resolved
        # and validated them. Two copies of a safety bound is how they drift.
        risk_manager = self._risk_manager
        equity_max_age = crypto_max_age = None
        if risk_manager is not None and hasattr(risk_manager,
                                                "quote_age_bounds"):
            try:
                equity_max_age, crypto_max_age = \
                    risk_manager.quote_age_bounds()
            except Exception as exc:
                logger.warning("quote_age_bounds() failed: %s", exc)
        if equity_max_age is None or crypto_max_age is None:
            return _refuse(
                "execution-quote age bounds are unavailable from the risk "
                "manager, so a retry quote cannot be judged",
                "spread_threshold_missing")
        if not hasattr(risk_manager, "check_spread"):
            return _refuse(
                "no spread policy is reachable, so a retry quote cannot be "
                "judged", "spread_threshold_missing")

        # Asset class from the repository's one classifier.
        from core.market_data import MarketData
        is_crypto = MarketData._is_crypto(signal.symbol)

        # 5. Fetch exactly ONE quote.
        try:
            quote = self._quote_fetcher(signal.symbol)
        except Exception as exc:
            return _refuse(
                f"execution-time quote fetch failed: "
                f"{type(exc).__name__}: {exc}", "quote_unavailable")
        if quote is None:
            return _refuse("no execution-time quote available",
                           "quote_unavailable")

        # 6. R2-B1 structural + freshness validation on that one quote.
        try:
            verdict = assert_quote_usable(
                quote,
                now=self._now_fn(),
                is_crypto=is_crypto,
                symbol=signal.symbol,
                equity_max_age_seconds=equity_max_age,
                crypto_max_age_seconds=crypto_max_age,
            )
        except StaleQuoteError as exc:
            return _refuse(f"execution-time quote is stale: {exc}",
                           "quote_stale")
        except InvalidQuoteError as exc:
            return _refuse(f"execution-time quote is invalid: {exc}",
                           "quote_invalid")
        except Exception as exc:
            return _refuse(
                f"execution-time quote could not be judged: "
                f"{type(exc).__name__}: {exc}", "quote_invalid")

        # 7. R2-B2 spread policy against that SAME verdict. RiskManager
        #    remains the single spread-policy authority.
        try:
            assessment = risk_manager.check_spread(verdict)
        except SpreadPolicyError as exc:
            return _refuse(f"no spread threshold applies: {exc}",
                           "spread_threshold_missing")
        except Exception as exc:
            return _refuse(
                f"spread policy could not be evaluated: "
                f"{type(exc).__name__}: {exc}", "spread_threshold_missing")
        if not assessment.acceptable:
            return _refuse(
                f"execution-time spread {assessment.spread_bps:.2f} bps "
                f"exceeds the {assessment.max_bps:g} bps bound for "
                f"{'crypto' if is_crypto else 'equity'}",
                "spread_too_wide")

        # 8. The price: the validated ask, verbatim.
        limit_price = verdict.ask

        # Defence in depth. Guaranteed by QuoteVerdict (steps 5-9 of
        # assert_quote_usable prove both prices finite and strictly
        # positive), pinned here so a future change to either side cannot
        # let an unusable price reach the broker.
        if (not isinstance(limit_price, (int, float))
                or isinstance(limit_price, bool)
                or not math.isfinite(limit_price)
                or limit_price <= 0.0):
            return _refuse(
                f"derived retry limit {limit_price!r} is not a positive "
                f"finite number", "quote_invalid")

        # Venue quantity admissibility (R2-B3c). Placed AFTER A3 and after
        # quote validation, deliberately: A3 needs no network and refuses a
        # decision that has aged out regardless of quantity, so checking it
        # first avoids resolving metadata for an already-invalid retry. The
        # only hard requirement is that admissibility precede SUBMISSION,
        # which it does.
        refusal = self._crypto_quantity_refusal(signal.symbol, shares,
                                                is_buy=True)
        if refusal is not None:
            original_record.error = f"quantity inadmissible: {refusal}"
            return FillResult(
                trade_id=trade_id, order_record=original_record,
                success=False,
                message=f"bounded BUY retry refused ({refusal})")

        prior_filled = float(getattr(original_record, "filled_qty", 0.0) or 0.0)
        prior_avg_price = original_record.filled_avg_price

        order_req = LimitOrderRequest(
            symbol=signal.symbol,
            qty=shares,
            side=alpaca_OrderSide.BUY,
            time_in_force=self._time_in_force_for(signal.symbol),
            limit_price=limit_price,
        )

        # THE PROTECTED RETRY SEND (audit F17-7). Write-before-submit, one
        # attempt, a durable outcome, and the same revocation policy the
        # initial entry send has had since F17-6 -- one shared core, so the
        # two cannot drift apart.
        #
        # THE REQUEST IS ALREADY COMPLETE, so the factory returns it. Nothing
        # about a bounded BUY needs revalidating after lease admission: the
        # quote was fetched, structurally validated, spread-assessed and
        # priced above, and quote freshness is a PRICE-QUALITY property, not a
        # duplicate-exposure one. Re-fetching inside the lease would serialise
        # a network read behind every other mutation for no safety gain.
        #
        # A REFUSAL IS NOT A BROKER FAILURE, so it is deliberately NOT caught.
        # A missing capability, a non-PAPER client, a revoked authority, a
        # refused permit or a failed durable append all mean either that
        # nothing was sent or that the send is already recorded and authority
        # already revoked. Reporting any of them as an ordinary unfilled retry
        # would hide a safety event inside the same FillResult a rejected
        # order produces.
        #
        # C-4: THE ONE EXCEPTION is the shutdown-admission closure, which is
        # refused before anything is recorded or sent; it returns the
        # approved refusal result with the exact exposure evidence. Only this
        # subclass is caught; every other refusal still propagates.
        try:
            outcome = self._protected_submit(
                intent=intent,
                request_factory=lambda: order_req,
                where="_submit_bounded_retry",
                symbol=signal.symbol,
            )
        except OrdinaryMutationClosedError:
            return self._retry_refused_closed(
                original_record=original_record, trade_id=trade_id,
                label="bounded BUY retry", retry_qty=shares)

        if outcome.state is not JournalState.ACKNOWLEDGED:
            return self._refuse_retry_after_outcome(
                outcome, original_record=original_record, trade_id=trade_id,
                symbol=signal.symbol, label="bounded retry")

        order = outcome.broker_order
        retry_id = str(order.id)
        original_record.alpaca_order_id = retry_id
        #: Distinct from "limit" so the one-retry cap can tell an initial
        #: limit order from a bounded retry, and from "market" so the order
        #: log records which retry path was taken.
        original_record.order_type = "limit_retry"
        original_record.limit_price = limit_price
        original_record.status = OrderStatus.SUBMITTED
        self._order_log[trade_id] = original_record

        logger.info(
            "Bounded BUY retry submitted: %s qty=%s limit=%s "
            "(validated ask; quote_asof=%s, spread=%.2f bps)",
            signal.symbol, shares, limit_price,
            verdict.quote_asof.isoformat(), assessment.spread_bps,
        )

        # F17 RC-1 (T-6, RD-8 a). THE RETRY POST-ACKNOWLEDGEMENT REGION.
        # The retry is acknowledged at the venue; an exception escaping the
        # poll or the FILLED finalization leaves it unproven, so authority
        # is revoked and the original exception re-raised unchanged.
        try:
            final_status = self._poll_for_fill(retry_id, self._timeout)

            if final_status == OrderStatus.FILLED:
                return self._finalize_fill(
                    original_record, retry_id, success=True,
                    message="filled via bounded limit retry",
                    prior_filled=prior_filled,
                    client_order_id=outcome.client_order_id,
                    revoke_reason=REVOKE_REASON_RETRY_UNPROVEN,
                    submitted_qty=order_req.qty,
                    prior_avg_price=prior_avg_price)
        except BaseException:
            self._revoke_for_unproven_submission(
                REVOKE_REASON_RETRY_UNPROVEN, outcome.client_order_id)
            raise

        # F17 RC-1 (T-3/T-5). EVERY value other than FILLED -- PENDING on a
        # timeout, CANCELLED for ANY `_CANCELLED_STATUSES` member including
        # the live `pending_cancel`, or any value a future poll might
        # return -- leaves this retry's disposition unproven. REVOKE FIRST
        # (R3 O-1): nothing touches `original_record`, logs, alerts or
        # reads before admission is closed. The retry is never retried and
        # nothing is cancelled or resent.
        self._revoke_for_unproven_submission(
            REVOKE_REASON_RETRY_UNPROVEN, outcome.client_order_id)
        return self._report_unproven_retry(
            final_status, original_record, retry_id=retry_id,
            client_order_id=outcome.client_order_id, trade_id=trade_id,
            symbol=signal.symbol, label="bounded limit retry")

    def _submit_market_retry(
        self,
        signal,
        original_record: OrderRecord,
        shares: float,
        alpaca_side: alpaca_OrderSide,
        trade_id: str,
        *,
        intent: OrderIntent,
        reduction: "Optional[_ReductionRetryHook]" = None,
    ) -> FillResult:
        """
        Retry a failed order as an UNPRICED market order. SELL ONLY.

        F12 S4 `reduction`. None (every ENTRY caller): nothing below changes.
        Set only by `submit_reduction`: the in-lease factory takes its
        quantity from the reduction's fresh bracketed clamp instead of
        `_clamp_sell_retry_qty`, and each existing exit reports what it
        established to the hook. No new exit, loop, read or send is added.

        Reuses the same trade_id so the caller sees a single logical trade.

        SELL-ONLY SINCE R2-B3b. A market order crosses the book at whatever
        price it finds, which is acceptable for a REDUCTION -- failing to
        exit is worse than slippage, and the strategy is long-only so a sell
        can never open a position -- and unacceptable for new exposure. BUY
        goes to `_submit_bounded_retry`. The assertion below is not
        defensive tidiness: without it a future caller could route new
        exposure through an unpriced order, which is exactly the hole B3b
        closes.

        Note there is no R2-A3 provenance check here any more. It moved to
        `_submit_bounded_retry` with the BUY path, because A3 gates
        exposure-INCREASING mutations and this method no longer performs
        one. Leaving a BUY-only branch behind would have been dead safety
        code that looked active.
        """
        self._refuse_if_dry_run("_submit_market_retry", signal.symbol)

        # IDENTITY IS DERIVED FROM THE PARENT (F17-5) -- see the bounded
        # path for why a fresh trade_id here would be wrong.
        self._require_retry_intent(
            intent, IntentKind.MARKET_RETRY, trade_id, "_submit_market_retry")

        if alpaca_side != alpaca_OrderSide.SELL:
            self._log_execution_incident(
                signal.symbol,
                f"an unpriced market retry was attempted for side "
                f"{alpaca_side} on trade {trade_id}; refused — new exposure "
                f"must use the bounded retry",
                alert=True)
            if reduction is not None:
                reduction.no_send(NoSendStage.PRE_SUBMIT_REFUSED,
                                  "market_retry_sell_only")
            return FillResult(
                trade_id=trade_id,
                order_record=original_record,
                success=False,
                message=("market retry refused: unpriced retries are "
                         "SELL-only"),
            )

        # ONE-RETRY CAP (R2-B3a). Structurally there is one call site --
        # submit_order's timeout path -- and nothing here recurses, so a
        # logical trade can produce at most two broker submissions. This
        # guard makes the invariant explicit rather than emergent: once a
        # record has been converted to a market retry, it can never be
        # retried again.
        if original_record.order_type == "market":
            self._log_execution_incident(
                signal.symbol,
                f"a second retry was attempted for trade {trade_id}; refused "
                f"— one initial order plus at most one retry",
                alert=True)
            if reduction is not None:
                reduction.no_send(NoSendStage.PRE_SUBMIT_REFUSED,
                                  "one_retry_cap")
            return FillResult(
                trade_id=trade_id,
                order_record=original_record,
                success=False,
                message="retry refused: one retry per trade already used",
            )

        # Venue quantity admissibility (R2-B3c), SELL side. This never
        # refuses -- it emits a dust warning when the reduction is below the
        # venue minimum and proceeds, because a refused reduction guarantees
        # residual exposure while an attempted one costs at most a broker
        # rejection.
        self._crypto_quantity_refusal(signal.symbol, shares, is_buy=False)

        # Whatever the ORIGINAL order already filled. Carried into the
        # retry's finalization so the record reports total exposure for this
        # logical trade rather than only the retry's share.
        prior_filled = float(getattr(original_record, "filled_qty", 0.0) or 0.0)
        prior_avg_price = original_record.filled_avg_price
        sent_qty = [None]

        def _revalidated_market_request():
            """
            Build the SELL request AFTER lease admission, against a FRESH
            position read.

            THIS IS THE TOCTOU FIX, AND IT IS LOAD-BEARING. `shares` was
            clamped in `submit_order` against a position read that happened
            BEFORE this retry queued for the mutation lease. Equity and crypto
            bars arrive on separate threads and the lease is process-wide, so
            an arbitrary amount of time and an arbitrary number of other
            mutations can pass in between. If the position was reduced or
            closed while this retry waited, the pre-lease quantity is stale
            and selling it would cross through zero into a SHORT -- a state
            `regime_strategies.Direction` cannot express and PositionTracker
            would ingest as real.

            IT CAN ONLY EVER REDUCE. `_clamp_sell_retry_qty` returns
            `min(remaining, held)`, and *remaining* here is `shares`, the
            quantity the terminal order actually left owing. So a position
            that GREW while this retry waited cannot raise the quantity above
            that broker-authoritative bound: the reconciliation's remainder
            stays the ceiling and the live position only ever lowers it.

            ONE SIZING POLICY, NOT TWO. This calls the same clamp the
            pre-lease path calls. A second, independent rule here is exactly
            how the two would come to disagree.
            """
            if reduction is not None:
                # F12 S4: the reduction's fresh in-lease bracket clamp. It
                # refuses with RetryPreflightRefusal itself, and on a fresh
                # listing contradicting the original's terminal evidence it
                # revokes authority HERE, under this lease, before raising.
                final_qty = reduction.clamp(cap=shares)
            else:
                final_qty = self._clamp_sell_retry_qty(signal.symbol, shares)
            if final_qty is None or final_qty <= 0.0:
                # The clamp has already logged a CRITICAL incident describing
                # which of the three refusal cases this was.
                raise RetryPreflightRefusal(
                    "position not safely established",
                    f"the current position for {signal.symbol} could not be "
                    f"re-established after mutation-lease admission, so the "
                    f"market SELL retry was refused before anything was "
                    f"recorded or sent")
            _sent = MarketOrderRequest(
                symbol=signal.symbol,
                qty=final_qty,
                side=alpaca_side,
                time_in_force=self._time_in_force_for(signal.symbol),
            )
            sent_qty[0] = _sent.qty
            return _sent

        # THE PROTECTED RETRY SEND (audit F17-7). Same shared core as the
        # initial entry send and the bounded BUY retry; see
        # `_submit_bounded_retry` for why refusals are not caught here.
        #
        # THE REQUEST IS BUILT INSIDE THE LEASE, unlike the other two sends,
        # because its quantity is only trustworthy once this thread holds the
        # lock. Whatever the factory returns is what gets journaled AND what
        # gets sent -- the same object, by identity.
        try:
            outcome = self._protected_submit(
                intent=intent,
                request_factory=_revalidated_market_request,
                where="_submit_market_retry",
                symbol=signal.symbol,
            )
        except OrdinaryMutationClosedError as closed:
            # C-4: shutdown closed ordinary mutation admission before this
            # retry was admitted. A NEW clause BEFORE the existing one, so the
            # approved remainder/exposure report applies to the closure
            # subclass only; every other preflight refusal keeps its message.
            if reduction is not None:
                reduction.no_send(NoSendStage.ADMISSION_CLOSED, closed.reason)
            return self._retry_refused_closed(
                original_record=original_record, trade_id=trade_id,
                label="market retry", retry_qty=shares)
        except RetryPreflightRefusal as refusal:
            # NOT a broker failure: nothing was recorded and nothing was sent,
            # so this reports as the same refusal the pre-lease clamp
            # produces rather than as a failed order.
            if reduction is not None:
                reduction.no_send(NoSendStage.FACTORY_REFUSED, refusal.reason)
            original_record.error = (
                f"market retry refused: {refusal.reason}")
            self._order_log[trade_id] = original_record
            return FillResult(
                trade_id=trade_id,
                order_record=original_record,
                success=False,
                message=(f"market retry refused ({refusal.reason})"),
            )

        if reduction is not None:
            reduction.outcome(outcome)

        if outcome.state is not JournalState.ACKNOWLEDGED:
            return self._refuse_retry_after_outcome(
                outcome, original_record=original_record, trade_id=trade_id,
                symbol=signal.symbol, label="market retry")

        order = outcome.broker_order
        market_alpaca_id = str(order.id)
        original_record.alpaca_order_id = market_alpaca_id
        original_record.order_type = "market"
        original_record.limit_price = None
        original_record.status = OrderStatus.SUBMITTED
        self._order_log[trade_id] = original_record

        # F17 RC-1 (T-6, RD-8 a). THE RETRY POST-ACKNOWLEDGEMENT REGION;
        # see `_submit_bounded_retry`.
        try:
            final_status = self._poll_for_fill(market_alpaca_id,
                                               self._timeout)

            if final_status == OrderStatus.FILLED:
                return self._finalize_fill(
                    original_record, market_alpaca_id, success=True,
                    message="filled via market retry",
                    prior_filled=prior_filled,
                    client_order_id=outcome.client_order_id,
                    revoke_reason=REVOKE_REASON_RETRY_UNPROVEN,
                    submitted_qty=sent_qty[0],
                    prior_avg_price=prior_avg_price,
                )
        except BaseException:
            self._revoke_for_unproven_submission(
                REVOKE_REASON_RETRY_UNPROVEN, outcome.client_order_id)
            raise

        # F17 RC-1 (T-4/T-5). Every non-FILLED value is unproven; revoke
        # first, then report. See `_submit_bounded_retry`.
        self._revoke_for_unproven_submission(
            REVOKE_REASON_RETRY_UNPROVEN, outcome.client_order_id)
        return self._report_unproven_retry(
            final_status, original_record, retry_id=market_alpaca_id,
            client_order_id=outcome.client_order_id, trade_id=trade_id,
            symbol=signal.symbol, label="market retry")

    def _find_active_record(self, symbol: str) -> Optional[OrderRecord]:
        """
        Return the most recent SUBMITTED or FILLED order record for *symbol*.
        """
        active_statuses = {OrderStatus.SUBMITTED, OrderStatus.FILLED,
                           OrderStatus.PARTIALLY_FILLED}
        candidates = [
            r for r in self._order_log.values()
            if r.symbol == symbol and r.status in active_statuses
        ]
        if not candidates:
            return None
        # Most recently submitted
        return max(candidates, key=lambda r: r.submitted_at)

    # ------------------------------------------------------------------
    # Order log accessors
    # ------------------------------------------------------------------

    def get_order_log(self) -> list:
        """Return all OrderRecord instances."""
        return list(self._order_log.values())

    def get_order_by_trade_id(self, trade_id: str) -> Optional[OrderRecord]:
        """Return the OrderRecord for *trade_id*, or None."""
        return self._order_log.get(trade_id)

    def get_fills_today(self) -> list:
        """Return all OrderRecord instances filled today (UTC date)."""
        today = date.today()
        return [
            r for r in self._order_log.values()
            if r.filled_at is not None and r.filled_at.date() == today
        ]

    # ------------------------------------------------------------------
    # Backward-compat methods (used by older callers / main.py)
    # ------------------------------------------------------------------

    def submit_market_order(
        self,
        symbol: str,
        qty: float,
        side: OrderSide,
        stop_loss: float = 0.0,
        *,
        market_data_asof=None,
        regime_asof=None,
    ) -> OrderResult:
        """
        RETIRED (F17 legacy-submission containment): refuses unconditionally.

        This route submitted a backward-compat market order outside the reviewed boundaries.
        It built a `MarketOrderRequest` and sent it through `_mutate_once` with no durable intent,
        no client-order identity of its own and no lease.

        It has no production caller. It refuses at entry in EVERY mode --
        dry-run, PAPER, LIVE, allowed or revoked authority -- before any
        client or SDK access, quote or position read, order-log change,
        identity generation, lease or journal access, fill wait or
        cancellation. It is NOT rerouted to `submit_order`: a caller of the
        protected path must supply that path's own intent and provenance.

        Raises:
            LegacySubmissionRefused: always. Nothing was sent.
        """
        raise LegacySubmissionRefused(
            "OrderExecutor.submit_market_order is retired; new orders go only through "
            "the protected submit_order path. Nothing was sent.")

    def submit_limit_order(
        self,
        symbol: str,
        qty: float,
        side: OrderSide,
        limit_price: float,
        *,
        market_data_asof=None,
        regime_asof=None,
    ) -> OrderResult:
        """
        RETIRED (F17 legacy-submission containment): refuses unconditionally.

        This route submitted a backward-compat limit order outside the reviewed boundaries.
        It built a `LimitOrderRequest` and sent it through `_mutate_once` with no durable intent,
        no client-order identity of its own and no lease.

        It has no production caller. It refuses at entry in EVERY mode --
        dry-run, PAPER, LIVE, allowed or revoked authority -- before any
        client or SDK access, quote or position read, order-log change,
        identity generation, lease or journal access, fill wait or
        cancellation. It is NOT rerouted to `submit_order`: a caller of the
        protected path must supply that path's own intent and provenance.

        Raises:
            LegacySubmissionRefused: always. Nothing was sent.
        """
        raise LegacySubmissionRefused(
            "OrderExecutor.submit_limit_order is retired; new orders go only through "
            "the protected submit_order path. Nothing was sent.")

    def cancel_order_by_id(self, order_id: str) -> bool:
        """
        RETIRED (F17 raw-cancel containment): refuses unconditionally, at entry.

        This was the backward-compat raw `DELETE /orders/{id}`: no durable
        PREPARED, no exact-target lookup, no lease and no permit, and success
        was reported on the absence of an exception. It is NOT routed to
        `_protected_cancel`: that path requires the provenance and identity
        contract the protected `CancelBoundary` enforces, which a bare order
        id from this caller does not carry.

        Refuses in EVERY mode -- dry-run, PAPER and LIVE -- before touching
        the client, the SDK, any lookup, the order log or the journal. There
        is no fallback and no retry.

        Raises:
            LegacyCancellationRefused: always. Nothing was sent.
        """
        raise LegacyCancellationRefused(
            "OrderExecutor.cancel_order_by_id is retired; an individual "
            "cancellation goes only through the protected exact-target "
            "CancelBoundary. Nothing was sent.")

    def cancel_all(self) -> int:
        """
        RETIRED (D8-A): the backward-compat alias refuses on its own.

        It raises directly rather than delegating to `cancel_all_orders`, so
        the alias cannot become a bypass if that method ever changes.

        Raises:
            LegacyBulkCancellationRefused: always. Nothing was sent.
        """
        raise LegacyBulkCancellationRefused(
            "OrderExecutor.cancel_all is retired (D8-A); there is no "
            "protected bulk cancellation yet. Nothing was sent and no order "
            "record was changed.")

    def get_order_status(self, order_id: str) -> OrderResult:
        """
        Fetch current status of an order by Alpaca order ID (backward-compat).

        Args:
            order_id: Alpaca order UUID.

        Returns:
            OrderResult reflecting current fill state.

        F17 RC-1 IDENTITY (RD-13 a, R3 §3.4). The returned object is used
        ONLY when its id MATCHES `order_id` (exact text or canonical UUID).
        Otherwise the same error-shaped `OrderResult` an ordinary failure
        produces is returned, with the fixed `error="identity_<CLASS>"` --
        never another order's symbol, side, quantities or status under the
        requested id. Read-only: it never revokes and never takes a lease;
        a `BaseException` propagates unchanged.
        """
        try:
            order = self._client._trading.get_order_by_id(order_id)
            identity = _order_identity_class(order, order_id)
            if identity is not _OrderIdentity.MATCH:
                return OrderResult(
                    order_id=order_id,
                    symbol="",
                    side=OrderSide.BUY,
                    qty=0,
                    filled_qty=0,
                    filled_avg_price=0,
                    status="error",
                    error=identity.token,
                )
            side_str = _alpaca_status_str(order)
            side_enum = OrderSide.BUY if "buy" in str(order.side).lower() else OrderSide.SELL
            return OrderResult(
                order_id=order_id,
                symbol=str(order.symbol),
                side=side_enum,
                qty=float(order.qty or 0),
                filled_qty=float(order.filled_qty or 0),
                filled_avg_price=float(order.filled_avg_price or 0),
                status=_alpaca_status_str(order),
            )
        except Exception as exc:
            return OrderResult(
                order_id=order_id,
                symbol="",
                side=OrderSide.BUY,
                qty=0,
                filled_qty=0,
                filled_avg_price=0,
                status="error",
                error=str(exc),
            )

    def wait_for_fill(self, order_id: str, timeout_seconds: int = 60) -> OrderResult:
        """
        Poll order status until filled or timeout expires (backward-compat).

        Args:
            order_id:        Alpaca order UUID.
            timeout_seconds: Max seconds to wait before returning partial/unfilled.

        Returns:
            Final OrderResult after fill or timeout.
        """
        self._poll_for_fill(order_id, timeout_seconds)
        return self.get_order_status(order_id)

    def execute_rebalance(
        self,
        current_weights: dict,
        target_weights: dict,
        portfolio_value: float,
        *,
        market_data_asof=None,
        regime_asof=None,
    ) -> list:
        """
        RETIRED (F17 legacy-submission containment): refuses unconditionally.

        This route submitted a whole rebalance batch (sells, then buys) outside the reviewed boundaries.
        It read positions, computed legs and sent each one through `_mutate_once` with no durable
        intent, no per-leg identity and no lease.

        It has no production caller. It refuses at entry in EVERY mode --
        dry-run, PAPER, LIVE, allowed or revoked authority -- before any
        client or SDK access, quote or position read, order-log change,
        identity generation, lease or journal access, fill wait or
        cancellation. It is NOT rerouted to `submit_order`: a caller of the
        protected path must supply that path's own intent and provenance.

        Raises:
            LegacySubmissionRefused: always. Nothing was sent.
        """
        raise LegacySubmissionRefused(
            "OrderExecutor.execute_rebalance is retired; new orders go only through "
            "the protected submit_order path. Nothing was sent.")
