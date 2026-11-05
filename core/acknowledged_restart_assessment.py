"""
F17 K1 -- read-only startup assessment of journal-ACKNOWLEDGED orders.

WHAT THIS IS. One refusal-based containment check that the lifecycle owner
(`Orchestrator._startup`) runs after the FINAL SAFE replay verdict and before
the liquidation policy is declared or any mutation-capable component exists.
For every intent the journal records as ACKNOWLEDGED -- the only non-terminal
submission state a SAFE journal can hold -- it makes ONE exact read by
`client_order_id` and admits startup only if every read positively shows a
matching, structurally simple order that is DEAD with an EXPLICITLY REPORTED
fill of exactly zero. Anything else refuses startup.

WHAT THIS IS NOT. It is not an order owner. It adopts, monitors, cancels,
replaces and closes nothing; it attributes no fill to an intent; it does not
reconcile positions or the account; it writes no journal record, discharges
no debt, grants no authority and revokes none. A terminal read is not account
reconciliation, and a read can be followed by a broker correction.

OWNER POLICY (F17 K1 authorization, 2026-11-04):
  * KD-1 B / KD-2 (a): automatic refusal-only assessment inside `_startup`.
  * KD-3 (b): a FILLED order and a DEAD order with a partial fill REFUSE.
    There is deliberately no parameter that admits them.
  * KD-4 (a): exact per-intent reads only; no open-orders listing.
  * KD-5: cap 100 acknowledged intents; cooperative deadline 300 s.
  * KD-6 (a): every mode, including dry run (which therefore reads too).
  * KD-10 (a): the first refusal ends the pass.
  * KD-11 (a): `AlpacaClient.lookup_order_evidence_by_client_order_id`,
    unchanged -- the additive evidence read that keeps `filled_qty_present`
    and the lineage facts the shaped order drops.

THE DEADLINE IS COOPERATIVE, NOT A WALL-CLOCK BOUND. The deadline and the
shutdown flag are checked BEFORE each lookup. A lookup already in flight runs
under the client's own retry policy (up to ten attempts with back-off and
rate-limit waits) and is not interrupted by either; with the trading
process's signal handlers installed, Ctrl-C and SIGTERM only set a flag that
is seen at the next lookup boundary. Nothing here promises a startup time
limit or Ctrl-C responsiveness.

IMPORTS: `core.alpaca_client` and the standard library only. No journal,
writer, session, runtime, authority, lease or executor name is reachable from
this module, so it cannot write or mutate anything; the only client attribute
it touches besides `is_paper` is the evidence lookup.
"""

from __future__ import annotations

import math
import uuid
from collections.abc import Mapping
from typing import Callable, NamedTuple, Optional

from core.alpaca_client import OrderLookupIdentityError, OrderLookupOutcome


# ---------------------------------------------------------------------------
# Owner-set limits (KD-5). Settings may restate them; nothing may disable K1.
# ---------------------------------------------------------------------------

#: Maximum ACKNOWLEDGED intents assessed per start. Over it, startup refuses
#: before any read. Provisional owner value.
DEFAULT_ACKNOWLEDGED_CAP: int = 100

#: Cooperative pass deadline in seconds, checked before each lookup only.
#: Provisional owner value. NOT a bound on how long one lookup may take.
DEFAULT_ASSESSMENT_DEADLINE_SECONDS: float = 300.0


# ---------------------------------------------------------------------------
# Closed broker-status vocabulary. A LITERAL, deliberately not derived from
# `core.order_executor`'s sets, so an executor change cannot widen admission.
# ---------------------------------------------------------------------------

#: Statuses under which the order can still fill, or whose successor is
#: unknown. Every one refuses.
WORKING_STATUSES: frozenset = frozenset({
    "new", "accepted", "pending_new", "accepted_for_bidding", "held",
    "partially_filled", "pending_cancel", "pending_replace", "done_for_day",
    "stopped", "suspended", "calculated", "replaced",
})

#: Fully filled. Refuses under KD-3 (b).
FILLED_STATUSES: frozenset = frozenset({"filled"})

#: Dead: no further execution. Admissible only with a reported zero fill.
DEAD_STATUSES: frozenset = frozenset({
    "canceled", "cancelled", "expired", "rejected",
})

KNOWN_STATUSES: frozenset = WORKING_STATUSES | FILLED_STATUSES | DEAD_STATUSES


# ---------------------------------------------------------------------------
# Closed token vocabulary (contract §2.4).
# ---------------------------------------------------------------------------

#: The single admit class. Nothing else admits.
ADMIT_DEAD_ZERO_FILL: str = "dead_zero_fill"

REFUSE_REPLAY_MALFORMED = "k1_replay_malformed"
REFUSE_MODE_MISMATCH = "k1_mode_mismatch"
REFUSE_OVER_CAP = "k1_over_cap"
REFUSE_DUPLICATE_BROKER_ORDER_ID = "k1_duplicate_broker_order_id"
REFUSE_BROKER_ORDER_ID_MALFORMED = "k1_broker_order_id_malformed"
REFUSE_PREPARED_UNSUPPORTED = "k1_prepared_unsupported"
REFUSE_SHUTDOWN_REQUESTED = "k1_shutdown_requested"
REFUSE_DEADLINE = "k1_deadline"
REFUSE_LOOKUP_IDENTITY_MISMATCH = "k1_lookup_identity_mismatch"
REFUSE_LOOKUP_ARGUMENT_INVALID = "k1_lookup_argument_invalid"
REFUSE_ABSENT = "k1_absent"
REFUSE_INCONCLUSIVE = "k1_inconclusive"
REFUSE_PERMANENT_FAILURE = "k1_permanent_failure"
REFUSE_UNRECOGNISED_OUTCOME = "k1_unrecognised_outcome"
REFUSE_BROKER_ID_MISMATCH = "k1_broker_id_mismatch"
REFUSE_LINEAGE_PRESENT = "k1_lineage_present"
REFUSE_UNKNOWN_STATUS = "k1_unknown_status"
REFUSE_REPLACED = "k1_replaced"
REFUSE_FILL_NOT_REPORTED = "k1_fill_not_reported"
REFUSE_FILL_UNPARSEABLE = "k1_fill_unparseable"
REFUSE_FILL_INCONSISTENT = "k1_fill_inconsistent"
REFUSE_FILLED = "k1_filled"
REFUSE_DEAD_PARTIAL = "k1_dead_partial"

FIELD_CONFLICT_PREFIX = "k1_field_conflict:"
WORKING_PREFIX = "k1_working:"
LOOKUP_EXCEPTION_PREFIX = "k1_lookup_exception:"

#: The order fields compared against PREPARED, in evaluation order.
COMPARED_FIELDS: tuple = (
    "symbol", "side", "type", "time_in_force", "qty", "limit_price")

#: Every fixed refusal token. The parametrised families are
#: `FIELD_CONFLICT_PREFIX + <COMPARED_FIELDS member>`,
#: `WORKING_PREFIX + <WORKING_STATUSES member other than "replaced">` and
#: `LOOKUP_EXCEPTION_PREFIX + <exception class name>`.
FIXED_REFUSAL_TOKENS: frozenset = frozenset({
    REFUSE_REPLAY_MALFORMED, REFUSE_MODE_MISMATCH, REFUSE_OVER_CAP,
    REFUSE_DUPLICATE_BROKER_ORDER_ID, REFUSE_BROKER_ORDER_ID_MALFORMED,
    REFUSE_PREPARED_UNSUPPORTED, REFUSE_SHUTDOWN_REQUESTED, REFUSE_DEADLINE,
    REFUSE_LOOKUP_IDENTITY_MISMATCH, REFUSE_LOOKUP_ARGUMENT_INVALID,
    REFUSE_ABSENT, REFUSE_INCONCLUSIVE, REFUSE_PERMANENT_FAILURE,
    REFUSE_UNRECOGNISED_OUTCOME, REFUSE_BROKER_ID_MISMATCH,
    REFUSE_LINEAGE_PRESENT, REFUSE_UNKNOWN_STATUS, REFUSE_REPLACED,
    REFUSE_FILL_NOT_REPORTED, REFUSE_FILL_UNPARSEABLE,
    REFUSE_FILL_INCONSISTENT, REFUSE_FILLED, REFUSE_DEAD_PARTIAL,
})

_SIMPLE_ORDER_CLASSES = (None, "", "simple")
_JOURNAL_SIDES = frozenset({"buy", "sell"})
_JOURNAL_ORDER_TYPES = frozenset({"market", "limit"})
_JOURNAL_TIME_IN_FORCE = frozenset({"day", "gtc"})
_EXCEPTION_NAME_MAX = 64


def is_known_token(token: object) -> bool:
    """True only for a member of the closed refusal vocabulary."""
    if type(token) is not str:
        return False
    if token in FIXED_REFUSAL_TOKENS:
        return True
    if token.startswith(FIELD_CONFLICT_PREFIX):
        return token[len(FIELD_CONFLICT_PREFIX):] in COMPARED_FIELDS
    if token.startswith(WORKING_PREFIX):
        status = token[len(WORKING_PREFIX):]
        return status in WORKING_STATUSES and status != "replaced"
    if token.startswith(LOOKUP_EXCEPTION_PREFIX):
        name = token[len(LOOKUP_EXCEPTION_PREFIX):]
        return 0 < len(name) <= _EXCEPTION_NAME_MAX and name.isidentifier()
    return False


# ---------------------------------------------------------------------------
# Report and refusal
# ---------------------------------------------------------------------------

#: Stated in every refusal (contract §8; C22 rule). The exact operator text
#: remains an owner-acceptance item before any operational use.
REFUSAL_STATEMENT: str = (
    "Nothing was cancelled, closed, adopted, cleared or written. The named "
    "order may still be working or filling. No supported procedure ends or "
    "adopts it: escalate. A restart repeats the same broker reads."
)


class AcknowledgedAssessmentReport(NamedTuple):
    """The bounded outcome of one K1 pass. Evidence for the log, not permission."""

    admitted: bool
    #: The first refusal token, or None when admitted.
    token: Optional[str]
    #: The refusing intent's client_order_id when one intent is to blame.
    client_order_id: Optional[str]
    #: ACKNOWLEDGED intents read and classified admissible before the stop.
    admitted_count: int
    #: ACKNOWLEDGED intents never read in this pass.
    not_assessed_count: int
    total: int

    def describe(self) -> str:
        if self.admitted:
            return (
                "F17 K1: %d acknowledged order(s) read; every one is dead "
                "with an explicitly reported zero fill. This is containment "
                "only: no order was adopted, attributed or reconciled."
                % self.total)
        who = ("client_order_id %s" % self.client_order_id
               if self.client_order_id is not None else "the journal as a whole")
        return (
            "F17 K1 startup refusal: %s for %s (%d of %d acknowledged order(s) "
            "admitted before the stop, %d not assessed). %s"
            % (self.token, who, self.admitted_count, self.total,
               self.not_assessed_count, REFUSAL_STATEMENT))


class AcknowledgedOrderAssessmentRefused(RuntimeError):
    """Startup refused by K1. Carries the bounded report; no broker text."""

    def __init__(self, report: AcknowledgedAssessmentReport) -> None:
        self.report = report
        super().__init__(report.describe())


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

#: The two settings keys under `broker`. ABSENT means the owner value; a
#: PRESENT key is validated as given -- `null`, a bool, a string, a
#: non-finite number or an out-of-range value refuses, and never silently
#: becomes the default.
CAP_SETTING_KEY: str = "acknowledged_assessment_cap"
DEADLINE_SETTING_KEY: str = "acknowledged_assessment_deadline_seconds"


def assessment_limits_from_settings(broker_settings: object):
    """
    `(cap, deadline_seconds)` from the `broker` settings mapping.

    A missing key takes the owner value (`DEFAULT_ACKNOWLEDGED_CAP`,
    `DEFAULT_ASSESSMENT_DEADLINE_SECONDS`). A present key is validated by
    `validate_assessment_limits` exactly as written. No setting can disable
    or skip the assessment.

    Raises:
        ValueError: *broker_settings* is not a mapping, or a present value
            is invalid.
    """
    if not isinstance(broker_settings, Mapping):
        raise ValueError(
            "F17 K1: the broker settings must be a mapping, got %s."
            % type(broker_settings).__name__)
    cap = (broker_settings[CAP_SETTING_KEY]
           if CAP_SETTING_KEY in broker_settings
           else DEFAULT_ACKNOWLEDGED_CAP)
    deadline = (broker_settings[DEADLINE_SETTING_KEY]
                if DEADLINE_SETTING_KEY in broker_settings
                else DEFAULT_ASSESSMENT_DEADLINE_SECONDS)
    return validate_assessment_limits(cap, deadline)


def validate_assessment_limits(cap: object, deadline_seconds: object):
    """
    `(cap, deadline_seconds)` validated, or `ValueError`.

    `cap` is an `int` (never a `bool`) >= 1. `deadline_seconds` is an `int`
    or `float` (never a `bool`), finite and > 0. There is no value that
    disables the assessment.
    """
    if type(cap) is not int or cap < 1:
        raise ValueError(
            "F17 K1: acknowledged-order cap must be an int >= 1, got %r."
            % (cap,))
    if (type(deadline_seconds) not in (int, float)
            or not math.isfinite(deadline_seconds) or deadline_seconds <= 0):
        raise ValueError(
            "F17 K1: assessment deadline must be a finite number of seconds "
            "> 0, got %r." % (deadline_seconds,))
    return cap, float(deadline_seconds)


# ---------------------------------------------------------------------------
# Pure helpers
# ---------------------------------------------------------------------------

def _finite_number(value: object) -> Optional[float]:
    """The value as a finite float, or None. Bools and strings are refused."""
    if type(value) not in (int, float):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _canonical_uuid(value: object) -> Optional[str]:
    """Canonical UUID text for an exact `str`, or None."""
    if type(value) is not str or not value:
        return None
    try:
        return str(uuid.UUID(value))
    except (ValueError, AttributeError, TypeError):
        return None


def _enum_text(member: object) -> Optional[str]:
    value = getattr(member, "value", None)
    return value if type(value) is str else None


def _lower_text(value: object) -> Optional[str]:
    return value.lower() if type(value) is str else None


class _Prepared(NamedTuple):
    """The PREPARED parameters K1 compares, validated once, pre-read."""

    client_order_id: str
    broker_order_id: object
    symbol: str
    side: str
    order_type: str
    time_in_force: str
    qty: Optional[float]
    notional_present: bool
    limit_price: Optional[float]


class _Malformed(Exception):
    """Internal: the replay is not the shape a verified RESUMED replay has."""


def _read_intent(intents: Mapping, cid: str) -> _Prepared:
    """One ACKNOWLEDGED intent's fields, or `_Malformed`."""
    if cid not in intents:
        raise _Malformed()
    state = intents[cid]
    if getattr(state, "client_order_id", None) != cid:
        raise _Malformed()
    if _enum_text(getattr(state, "state", None)) != "acknowledged":
        raise _Malformed()
    prepared = getattr(state, "prepared", None)
    if prepared is None or getattr(prepared, "client_order_id", None) != cid:
        raise _Malformed()
    symbol = getattr(prepared, "symbol", None)
    side = _enum_text(getattr(prepared, "side", None))
    order_type = _enum_text(getattr(prepared, "order_type", None))
    tif = _enum_text(getattr(prepared, "time_in_force", None))
    if (type(symbol) is not str or not symbol
            or side not in _JOURNAL_SIDES
            or order_type not in _JOURNAL_ORDER_TYPES
            or tif not in _JOURNAL_TIME_IN_FORCE):
        raise _Malformed()

    raw_qty = getattr(prepared, "qty", None)
    raw_notional = getattr(prepared, "notional", None)
    raw_limit = getattr(prepared, "limit_price", None)
    qty = None
    if raw_qty is not None:
        qty = _finite_number(raw_qty)
        if qty is None or qty <= 0:
            raise _Malformed()
    if raw_notional is not None:
        notional = _finite_number(raw_notional)
        if notional is None or notional <= 0:
            raise _Malformed()
    limit_price = None
    if order_type == "limit":
        limit_price = _finite_number(raw_limit)
        if limit_price is None or limit_price <= 0:
            raise _Malformed()
    elif raw_limit is not None:
        raise _Malformed()
    return _Prepared(
        client_order_id=cid,
        broker_order_id=getattr(state, "broker_order_id", None),
        symbol=symbol, side=side, order_type=order_type,
        time_in_force=tif, qty=qty,
        notional_present=raw_notional is not None,
        limit_price=limit_price)


def _client_is_paper(client: object) -> bool:
    try:
        return getattr(client, "is_paper") is True
    except Exception:
        return False


def pre_read_check(replay: object, client: object, *, cap: int):
    """
    Contract P1-P6, in table order, with ZERO broker reads.

    Returns `(token, client_order_id, prepared_list)`: `token` is None when
    every pre-read check passed, and `prepared_list` is then the validated
    intents in `replay.acknowledged` order.
    """
    # P1 -- never infer "no history" from a replay that is not one.
    if replay is None:
        return REFUSE_REPLAY_MALFORMED, None, None
    try:
        acknowledged = getattr(replay, "acknowledged")
        intents = getattr(replay, "intents")
        mode = getattr(replay, "mode")
    except AttributeError:
        return REFUSE_REPLAY_MALFORMED, None, None
    if type(acknowledged) is not tuple or not isinstance(intents, Mapping):
        return REFUSE_REPLAY_MALFORMED, None, None
    if (any(type(cid) is not str or not cid for cid in acknowledged)
            or list(acknowledged) != sorted(set(acknowledged))):
        return REFUSE_REPLAY_MALFORMED, None, None
    prepared_list = []
    for cid in acknowledged:
        try:
            prepared_list.append(_read_intent(intents, cid))
        except _Malformed:
            return REFUSE_REPLAY_MALFORMED, cid, None

    # P2 -- PAPER only, on both the client and the journal header.
    if not _client_is_paper(client) or _enum_text(mode) != "paper":
        return REFUSE_MODE_MISMATCH, None, None

    # P3 -- bounded work, refused before any read.
    if len(acknowledged) > cap:
        return REFUSE_OVER_CAP, None, None

    # P4 -- one broker order can never certify two intents.
    seen = {}
    for item in prepared_list:
        raw = item.broker_order_id
        key = _canonical_uuid(raw) or raw
        try:
            hash(key)
        except TypeError:
            continue                      # P5 refuses it below
        if key is None:
            continue
        if key in seen:
            return REFUSE_DUPLICATE_BROKER_ORDER_ID, item.client_order_id, None
        seen[key] = item.client_order_id

    # P5 -- identity defence in depth.
    for item in prepared_list:
        if _canonical_uuid(item.broker_order_id) is None:
            return REFUSE_BROKER_ORDER_ID_MALFORMED, item.client_order_id, None

    # P6 -- no exact quantity rule for notional orders.
    for item in prepared_list:
        if item.notional_present or item.qty is None:
            return REFUSE_PREPARED_UNSUPPORTED, item.client_order_id, None

    return None, None, prepared_list


def classify(prepared: _Prepared, evidence: object) -> str:
    """
    One lookup result against one validated intent: exactly one token.

    Pure. First matching row wins (contract §2.4, L4-L10 and S1-S8). Only
    `ADMIT_DEAD_ZERO_FILL` admits.
    """
    outcome = getattr(evidence, "outcome", None)
    if outcome is OrderLookupOutcome.ABSENT:
        return REFUSE_ABSENT
    if outcome is OrderLookupOutcome.INCONCLUSIVE:
        return REFUSE_INCONCLUSIVE
    if outcome is OrderLookupOutcome.PERMANENT_FAILURE:
        return REFUSE_PERMANENT_FAILURE
    if outcome is not OrderLookupOutcome.FOUND:
        return REFUSE_UNRECOGNISED_OUTCOME

    order = getattr(evidence, "order", None)
    if not isinstance(order, Mapping):
        order = {}

    # Client-order identity, again: the client already refuses an echo
    # mismatch by raising, and this keeps that true whatever it returned.
    if (getattr(evidence, "client_order_id", None) != prepared.client_order_id
            or order.get("client_order_id") != prepared.client_order_id):
        return REFUSE_LOOKUP_IDENTITY_MISMATCH

    # L8 -- broker identity, canonical UUID equality.
    returned = _canonical_uuid(order.get("id"))
    if returned is None or returned != _canonical_uuid(prepared.broker_order_id):
        return REFUSE_BROKER_ID_MISMATCH

    # L9 -- exact PREPARED parameters.
    if type(order.get("symbol")) is not str or order["symbol"] != prepared.symbol:
        return FIELD_CONFLICT_PREFIX + "symbol"
    if _lower_text(order.get("side")) != prepared.side:
        return FIELD_CONFLICT_PREFIX + "side"
    if _lower_text(order.get("type")) != prepared.order_type:
        return FIELD_CONFLICT_PREFIX + "type"
    if _lower_text(order.get("time_in_force")) != prepared.time_in_force:
        return FIELD_CONFLICT_PREFIX + "time_in_force"
    broker_qty = _finite_number(order.get("qty"))
    if broker_qty is None or broker_qty != prepared.qty:
        return FIELD_CONFLICT_PREFIX + "qty"
    if prepared.order_type == "limit":
        broker_limit = _finite_number(order.get("limit_price"))
        if broker_limit is None or broker_limit != prepared.limit_price:
            return FIELD_CONFLICT_PREFIX + "limit_price"
    elif order.get("limit_price") is not None:
        return FIELD_CONFLICT_PREFIX + "limit_price"

    # L10 -- a successor or a leg is not a journal-named order.
    if (getattr(evidence, "order_class", None) not in _SIMPLE_ORDER_CLASSES
            or getattr(evidence, "replaces", None) is not None
            or getattr(evidence, "replaced_by", None) is not None
            or getattr(evidence, "legs_present", None) is not False):
        return REFUSE_LINEAGE_PRESENT

    # S1 / S2 -- the closed status vocabulary.
    status = order.get("status")
    if type(status) is not str or status not in KNOWN_STATUSES:
        return REFUSE_UNKNOWN_STATUS
    if status == "replaced":
        return REFUSE_REPLACED
    if status in WORKING_STATUSES:
        return WORKING_PREFIX + status

    # S3 -- "0.0" from the shaped order is not proof: it is what a MISSING
    # fill becomes there. Only an explicitly reported value counts.
    if getattr(evidence, "filled_qty_present", None) is not True:
        return REFUSE_FILL_NOT_REPORTED
    filled = _finite_number(order.get("filled_qty"))
    if filled is None or filled < 0:
        return REFUSE_FILL_UNPARSEABLE
    if status in FILLED_STATUSES:
        if filled != prepared.qty:
            return REFUSE_FILL_INCONSISTENT
        return REFUSE_FILLED                       # KD-3 (b)
    # DEAD_STATUSES from here.
    if filled >= prepared.qty:
        return REFUSE_FILL_INCONSISTENT
    if filled == 0:
        return ADMIT_DEAD_ZERO_FILL
    return REFUSE_DEAD_PARTIAL                     # KD-3 (b)


def _exception_token(exc: BaseException) -> str:
    name = type(exc).__name__
    if not name.isidentifier():
        name = "Exception"
    return LOOKUP_EXCEPTION_PREFIX + name[:_EXCEPTION_NAME_MAX]


# ---------------------------------------------------------------------------
# The pass
# ---------------------------------------------------------------------------

def assess_acknowledged_orders(
        *, replay: object, client: object, cap: int,
        deadline_seconds: float, monotonic: Callable[[], float],
        stop_requested: Callable[[], bool]) -> AcknowledgedAssessmentReport:
    """
    Run K1 once. Returns the admitting report, or raises
    `AcknowledgedOrderAssessmentRefused` carrying the refusing one.

    Exactly one `lookup_order_evidence_by_client_order_id` per ACKNOWLEDGED
    intent, in `replay.acknowledged` (sorted) order, stopping at the first
    refusal. No retry here. `stop_requested` and the monotonic deadline are
    checked before each lookup and never during one. A `BaseException` that
    is not an `Exception` (e.g. `KeyboardInterrupt`) propagates unchanged.

    Raises:
        ValueError: *cap* or *deadline_seconds* is invalid (before any read).
        AcknowledgedOrderAssessmentRefused: startup must not continue.
    """
    cap, deadline_seconds = validate_assessment_limits(cap, deadline_seconds)
    started = monotonic()

    def _refuse(token, cid, admitted, total):
        # `from None`: a lookup exception's message (possibly broker text)
        # must not ride along as context. Only its class name is reported.
        raise AcknowledgedOrderAssessmentRefused(AcknowledgedAssessmentReport(
            admitted=False, token=token, client_order_id=cid,
            admitted_count=admitted, not_assessed_count=total - admitted,
            total=total)) from None

    token, cid, prepared_list = pre_read_check(replay, client, cap=cap)
    if token is not None:
        acknowledged = getattr(replay, "acknowledged", None)
        total = len(acknowledged) if type(acknowledged) is tuple else 0
        _refuse(token, cid, 0, total)

    total = len(prepared_list)
    admitted = 0
    for item in prepared_list:
        if stop_requested():
            _refuse(REFUSE_SHUTDOWN_REQUESTED, item.client_order_id,
                    admitted, total)
        if monotonic() - started >= deadline_seconds:
            _refuse(REFUSE_DEADLINE, item.client_order_id, admitted, total)
        try:
            evidence = client.lookup_order_evidence_by_client_order_id(
                item.client_order_id)
        except OrderLookupIdentityError:
            _refuse(REFUSE_LOOKUP_IDENTITY_MISMATCH, item.client_order_id,
                    admitted, total)
        except ValueError:
            _refuse(REFUSE_LOOKUP_ARGUMENT_INVALID, item.client_order_id,
                    admitted, total)
        except Exception as exc:
            _refuse(_exception_token(exc), item.client_order_id,
                    admitted, total)
        token = classify(item, evidence)
        if token != ADMIT_DEAD_ZERO_FILL:
            _refuse(token, item.client_order_id, admitted, total)
        admitted += 1

    # ADMISSION NEVER COMES FROM OMISSION.
    if admitted != total or total != len(replay.acknowledged):
        _refuse(REFUSE_REPLAY_MALFORMED, None, admitted, total)
    return AcknowledgedAssessmentReport(
        admitted=True, token=None, client_order_id=None,
        admitted_count=admitted, not_assessed_count=0, total=total)
