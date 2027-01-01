"""
portfolio_snapshot.py -- F12 slice S3: inventory classification and the
bracketed decision snapshot (contract v3/v4 sections 4.2-4.5, v5 4.1/4.4,
v7 3.1-3.2).

WHAT THIS MODULE IS. Pure observation logic over injected read results:
  * raw open-order validation, projection and classification;
  * inventory completeness assessment -- UNPROVEN unless an injected policy
    proves it, and this module ships NO policy that can return PROVEN;
  * the I1 -> positions -> account -> I2 bracket with one re-read;
  * a read-only merge of accepted observations with a ledger VIEW, in which
    absence never completes, releases or resolves anything;
  * helpers producing S1 (`core.portfolio_decision`) inputs.

WHAT IT IS NOT. It holds no lock, owns no ledger, persists nothing, wires no
callback and grants nothing. It never adopts, cancels or modifies an order,
never restores mutation authority, never discharges journal or cancellation
debt, and never infers terminality from disappearance. The MutationAuthority
check, `decision_lock`, ledger mutation and every production caller belong to
slice S6; by-id resolution belongs to S4/S6. Inventory completeness (D2),
restart inclusion (G-RESTART), external-activity control, reduction
activation (D4/O11) and per-symbol carry release are separate gates; a
successful snapshot satisfies none of them except, when an accepted D2 policy
exists, inventory completeness for that read.
"""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from enum import Enum
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence, Tuple

from core import portfolio_decision as pdc
from core.symbol_policy import canonicalize_symbol

ZERO = Decimal(0)

#: The exact inventory request (contract 4.3). Compared against what a read
#: reports it sent; a different query is refused.
INVENTORY_QUERY: Tuple[Tuple[str, Any], ...] = (
    ("direction", "desc"), ("limit", 500), ("nested", True), ("status", "open"))
INVENTORY_LIMIT = 500


def query_is_exact(query: Any) -> bool:
    """F12 S3: TYPE-EXACT match against `INVENTORY_QUERY`.

    Plain tuple equality is not enough: Python treats `True == 1` and
    `500 == 500.0`, so `("nested", 1)` or `("limit", 500.0)` would compare
    equal. This requires a tuple of exactly four `(str, value)` pairs, in the
    contract's (sorted) order -- so missing, duplicate, unknown or reordered
    keys all fail -- and each value of EXACTLY the contract value's type
    (`str`, `int`, `bool`, `str`) and value. A valid query proves nothing
    about completeness; it is only a precondition for asking."""
    if type(query) is not tuple or len(query) != len(INVENTORY_QUERY):
        return False
    for pair, (key, value) in zip(query, INVENTORY_QUERY):
        if type(pair) is not tuple or len(pair) != 2:
            return False
        got_key, got_value = pair
        if type(got_key) is not str or got_key != key:
            return False
        if type(got_value) is not type(value) or got_value != value:
            return False
    return True

OPEN_STATUSES = frozenset({
    "new", "accepted", "pending_new", "partially_filled",
    "accepted_for_bidding", "held", "pending_cancel", "pending_replace",
})
KNOWN_ORDER_TYPES = frozenset({"market", "limit", "stop", "stop_limit", "trailing_stop"})
PRICED_BUY_TYPES = frozenset({"limit", "stop_limit"})
#: Raw `order_class` values meaning a simple order. alpaca-py 0.43.4
#: documents `simple (or "")` and maps "" to SIMPLE; the raw value is kept
#: unchanged in the projection, so "" and "simple" still compare unequal
#: across bracket reads. An ABSENT field remains MALFORMED (v4 4.3 raw
#: presence); None and every other value remain UNSUPPORTED_MULTILEG.
SIMPLE_ORDER_CLASSES = frozenset({"simple", ""})
REQUIRED_FIELDS = ("id", "client_order_id", "symbol", "side", "type", "qty",
                   "filled_qty", "status")

CROSS_READ_GUARANTEE = (
    "Observed open-order-list stability across the position and account reads "
    "(I1 == I2 on the full projection). NOT a broker-atomic snapshot: it cannot "
    "reveal untracked external orders created and completed inside the bracket "
    "or between snapshots, corporate actions, deposits/withdrawals, or server "
    "inconsistency beyond the compared fields. Local-ledger orders are covered "
    "by the ledger merge whether or not they appear in I1/I2."
)


class _Missing:
    """Sentinel: the raw record does not contain the field at all."""
    def __repr__(self) -> str:
        return "<MISSING>"


MISSING = _Missing()


# ---------------------------------------------------------------------------
# Completeness (D2): default UNPROVEN
# ---------------------------------------------------------------------------

class InventoryCompleteness(Enum):
    PROVEN = "proven"
    UNPROVEN = "unproven"


class NoAcceptedD2Evidence:
    """Production completeness policy while D2 is unresolved: never PROVEN.

    D2 requires accepted evidence that `GET /v2/orders` with this exact query
    returns every open order whenever fewer than the limit are returned. None
    has been accepted, so every read -- including an empty one -- is
    UNPROVEN."""

    def assess(self, query, count) -> InventoryCompleteness:
        return InventoryCompleteness.UNPROVEN


PRODUCTION_COMPLETENESS = NoAcceptedD2Evidence()


def assess_completeness(policy, query, count) -> InventoryCompleteness:
    """Fail-closed wrapper: only an explicit PROVEN from the policy, for the
    exact contract query and a count strictly below the limit, is PROVEN.
    Anything else -- including a policy exception or a non-enum answer -- is
    UNPROVEN."""
    if not query_is_exact(query):
        return InventoryCompleteness.UNPROVEN
    if not isinstance(count, int) or isinstance(count, bool) or count < 0 \
            or count >= INVENTORY_LIMIT:
        return InventoryCompleteness.UNPROVEN
    try:
        answer = policy.assess(tuple(query), count)
    except Exception:
        return InventoryCompleteness.UNPROVEN
    if answer is InventoryCompleteness.PROVEN:
        return InventoryCompleteness.PROVEN
    return InventoryCompleteness.UNPROVEN


# ---------------------------------------------------------------------------
# Provenance (the core/submission_determination._verify_provenance pattern)
# ---------------------------------------------------------------------------

class SnapshotProvenanceMismatch(RuntimeError):
    """Journal/client mode or account binding mismatch; nothing is read."""


def verify_inventory_provenance(binding: Any, client: Any, *,
                                expected_account_fingerprint: Any) -> None:
    """Raise SnapshotProvenanceMismatch unless ALL of the following hold, in
    this order; nothing is read from the broker on any failure:

      1. `binding` is exactly a `JournalProvenanceBinding` (F12 S4: the
         scalar identity of the journal session, derived by the submission
         boundary -- never a writer, replay or session object);
      2. its writer mode and replay mode are both PAPER;
      3. `client.is_paper is True` (any error reading it is a mismatch);
      4. the fingerprint of the client's VERIFIED account identity equals the
         binding's writer fingerprint and its replay account fingerprint;
      5. `expected_account_fingerprint` is a str equal to the binding's
         writer fingerprint. This is a CROSS-CHECK ONLY: it can refuse, but
         it can never establish provenance, because 1-4 must pass first.

    Uses the standard-library leaf `core.journal_identity` (the derivation
    the journal delegates to) so this module never reaches the journal
    writer, record or order-intent layers."""
    from core.journal_identity import (JournalMode, JournalProvenanceBinding,
                                       fingerprint_digest)

    if type(binding) is not JournalProvenanceBinding:
        raise SnapshotProvenanceMismatch("binding unsupported")
    if binding.writer_mode is not JournalMode.PAPER \
            or binding.replay_mode is not JournalMode.PAPER:
        raise SnapshotProvenanceMismatch("mode mismatch")
    try:
        paper = client.is_paper
    except Exception:
        raise SnapshotProvenanceMismatch("mode mismatch")
    if paper is not True:
        raise SnapshotProvenanceMismatch("mode mismatch")
    try:
        account_id = client.account_identity()
    except Exception:
        raise SnapshotProvenanceMismatch("account fingerprint mismatch")
    if type(account_id) is not str or not account_id.strip() \
            or fingerprint_digest(JournalMode.PAPER, account_id) \
            != binding.writer_fingerprint \
            or binding.replay_account_fingerprint != binding.writer_fingerprint:
        raise SnapshotProvenanceMismatch("account fingerprint mismatch")
    if type(expected_account_fingerprint) is not str \
            or expected_account_fingerprint != binding.writer_fingerprint:
        raise SnapshotProvenanceMismatch("baseline account cross-check failed")


# ---------------------------------------------------------------------------
# Raw order projection and classification
# ---------------------------------------------------------------------------

class OrderKind(Enum):
    PRICED_BUY = "priced_buy"
    UNPRICEABLE_BUY = "unpriceable_buy"
    PENDING_SELL = "pending_sell"
    MALFORMED = "malformed"
    UNSUPPORTED_MULTILEG = "unsupported_multileg"
    UNKNOWN_STATUS = "unknown_status"


CYCLE_REFUSING_KINDS = frozenset({OrderKind.MALFORMED, OrderKind.UNSUPPORTED_MULTILEG,
                                  OrderKind.UNKNOWN_STATUS})


@dataclass(frozen=True)
class OrderProjection:
    """The compared projection (contract v4 4.3). `order_class` keeps
    presence (MISSING vs a value); numerics are exact Decimals."""
    id: str
    client_order_id: str
    symbol: str
    side: str
    type: str
    order_class: Any
    leg_ids: Tuple[str, ...]
    replaces: Any
    replaced_by: Any
    qty: Decimal
    filled_qty: Decimal
    limit_price: Optional[Decimal]
    stop_price: Optional[Decimal]
    status: str
    notional_present: bool
    filled_avg_price: Optional[Decimal] = None

    @property
    def remaining(self) -> Decimal:
        return self.qty - self.filled_qty

    def key(self) -> tuple:
        """Bracket-comparison key (excludes filled_avg_price, which the
        contract projection does not list)."""
        return (self.id, self.client_order_id, self.symbol, self.side, self.type,
                repr(self.order_class), self.leg_ids, repr(self.replaces),
                repr(self.replaced_by), self.qty, self.filled_qty, self.limit_price,
                self.stop_price, self.status, self.notional_present)


@dataclass(frozen=True)
class ClassifiedOrder:
    kind: OrderKind
    reason: str
    projection: Optional[OrderProjection]
    raw_id: Any = None


def _text(raw: Mapping, name: str) -> Optional[str]:
    value = raw.get(name, MISSING)
    if value is MISSING or value is None or not isinstance(value, str) or not value.strip():
        return None
    return value.strip()


def _num(raw: Mapping, name: str, *, required: bool) -> Tuple[bool, Optional[Decimal]]:
    """(ok, value). Missing/None is ok only when not required. Booleans,
    non-numeric text and non-finite values are not ok."""
    value = raw.get(name, MISSING)
    if value is MISSING or value is None:
        return (not required, None)
    try:
        return (True, pdc.to_decimal(value, name))
    except pdc.DecisionInputError:
        return (False, None)


def classify_order(raw: Any, symbol_map: Mapping[str, str]) -> ClassifiedOrder:
    """Validate, project and classify one raw open-order record."""
    if not isinstance(raw, Mapping):
        return ClassifiedOrder(OrderKind.MALFORMED, "record is not an object", None)
    raw_id = raw.get("id")

    def bad(reason: str) -> ClassifiedOrder:
        return ClassifiedOrder(OrderKind.MALFORMED, reason, None, raw_id)

    for name in REQUIRED_FIELDS:
        if name in ("qty", "filled_qty"):
            continue
        if _text(raw, name) is None:
            return bad(f"missing or empty {name}")
    if "order_class" not in raw:
        return bad("order_class absent from raw record")
    notional = raw.get("notional")
    notional_present = notional is not None
    if notional_present:
        return bad("notional orders are unsupported")
    ok, qty = _num(raw, "qty", required=True)
    if not ok:
        return bad("qty missing or non-finite")
    ok, filled = _num(raw, "filled_qty", required=True)
    if not ok:
        return bad("filled_qty missing or non-finite")
    ok, limit = _num(raw, "limit_price", required=False)
    if not ok:
        return bad("limit_price non-finite or non-numeric")
    ok, stop = _num(raw, "stop_price", required=False)
    if not ok:
        return bad("stop_price non-finite or non-numeric")
    ok, avg = _num(raw, "filled_avg_price", required=False)
    if not ok:
        return bad("filled_avg_price non-finite or non-numeric")
    if qty <= 0:
        return bad("qty must be > 0")
    if filled < 0 or filled >= qty:
        return bad("filled_qty must satisfy 0 <= filled_qty < qty while open")
    side = _text(raw, "side").lower()
    if side not in ("buy", "sell"):
        return bad("side must be buy or sell")
    otype = _text(raw, "type").lower()
    if otype not in KNOWN_ORDER_TYPES:
        return bad(f"unsupported order type {otype!r}")
    symbol_raw = _text(raw, "symbol")
    symbol = canonicalize_symbol(symbol_raw, symbol_map)
    if not isinstance(symbol, str) or not symbol.strip():
        return bad("symbol cannot be canonicalised")
    legs = raw.get("legs")
    if legs is None:
        leg_ids: Tuple[str, ...] = ()
    elif isinstance(legs, list):
        leg_ids = tuple(str(l.get("id")) if isinstance(l, Mapping) else repr(l) for l in legs)
    else:
        return bad("legs is not a list")
    status = _text(raw, "status").lower()
    projection = OrderProjection(
        id=_text(raw, "id"), client_order_id=_text(raw, "client_order_id"),
        symbol=symbol, side=side, type=otype, order_class=raw.get("order_class"),
        leg_ids=leg_ids, replaces=raw.get("replaces", MISSING),
        replaced_by=raw.get("replaced_by", MISSING), qty=qty, filled_qty=filled,
        limit_price=limit, stop_price=stop, status=status,
        notional_present=notional_present, filled_avg_price=avg)
    order_class = raw.get("order_class")
    if leg_ids or not isinstance(order_class, str) \
            or order_class not in SIMPLE_ORDER_CLASSES:
        return ClassifiedOrder(OrderKind.UNSUPPORTED_MULTILEG,
                               "multi-leg or non-simple order_class", projection, raw_id)
    if status not in OPEN_STATUSES:
        return ClassifiedOrder(OrderKind.UNKNOWN_STATUS, f"status {status!r}",
                               projection, raw_id)
    if side == "sell":
        return ClassifiedOrder(OrderKind.PENDING_SELL, "sell remainder", projection, raw_id)
    if otype in PRICED_BUY_TYPES and limit is not None and limit > 0:
        return ClassifiedOrder(OrderKind.PRICED_BUY, "limit-priced buy", projection, raw_id)
    return ClassifiedOrder(OrderKind.UNPRICEABLE_BUY,
                           "buy without a finite positive limit", projection, raw_id)


# ---------------------------------------------------------------------------
# Inventory, positions and account observations
# ---------------------------------------------------------------------------

class SnapshotRefusal(Enum):
    PROVENANCE_MISMATCH = "provenance_mismatch"
    INVENTORY_READ_FAILED = "inventory_read_failed"
    INVENTORY_QUERY_MISMATCH = "inventory_query_mismatch"
    INVENTORY_MALFORMED = "inventory_malformed"
    INVENTORY_UNSUPPORTED_MULTILEG = "inventory_unsupported_multileg"
    INVENTORY_UNKNOWN_STATUS = "inventory_unknown_status"
    DUPLICATE_ORDER_ID = "duplicate_order_id"
    POSITIONS_READ_FAILED = "positions_read_failed"
    POSITIONS_INVALID = "positions_invalid"
    SHORT_POSITION = "short_position"
    ACCOUNT_READ_FAILED = "account_read_failed"
    ACCOUNT_INVALID = "account_invalid"
    TRADING_BLOCKED = "trading_blocked"
    INVENTORY_UNPROVEN = "inventory_unproven"
    BRACKET_MISMATCH = "bracket_mismatch"
    #: F12 S3: the read returned, but its collection is missing or not the
    #: interface's shape. Never interpreted as an empty observation.
    INVENTORY_COLLECTION_INVALID = "inventory_collection_invalid"
    POSITIONS_COLLECTION_INVALID = "positions_collection_invalid"


_KIND_REFUSAL = {
    OrderKind.MALFORMED: SnapshotRefusal.INVENTORY_MALFORMED,
    OrderKind.UNSUPPORTED_MULTILEG: SnapshotRefusal.INVENTORY_UNSUPPORTED_MULTILEG,
    OrderKind.UNKNOWN_STATUS: SnapshotRefusal.INVENTORY_UNKNOWN_STATUS,
}


class _Refused(Exception):
    def __init__(self, refusal: SnapshotRefusal, detail: str):
        super().__init__(detail)
        self.refusal = refusal
        self.detail = detail


@dataclass(frozen=True)
class InventoryObservation:
    orders: Tuple[ClassifiedOrder, ...]
    completeness: InventoryCompleteness
    count: int

    def keys(self) -> frozenset:
        return frozenset(o.projection.key() for o in self.orders)


@dataclass(frozen=True)
class AcceptedSnapshot:
    """An accepted bracketed observation. `orders` are I2's (equal to I1 on
    the projection). `positions` maps canonical symbol -> held quantity Hc.
    Equity and cash are exact Decimals from the account read."""
    orders: Tuple[ClassifiedOrder, ...]
    positions: Mapping[str, Decimal]
    equity: Decimal
    cash: Decimal
    completeness: InventoryCompleteness
    attempts: int
    unpriceable_buy_present: bool
    guarantee: str = CROSS_READ_GUARANTEE

    @property
    def listed_ids(self) -> frozenset:
        return frozenset(o.projection.id for o in self.orders)


@dataclass(frozen=True)
class SnapshotOutcome:
    accepted: Optional[AcceptedSnapshot]
    refusal: Optional[SnapshotRefusal]
    detail: str
    attempts: int

    @property
    def is_accepted(self) -> bool:
        return self.accepted is not None


def _observe_inventory(source, completeness_policy, symbol_map) -> InventoryObservation:
    try:
        read = source.read_inventory()
    except SnapshotProvenanceMismatch as exc:
        raise _Refused(SnapshotRefusal.PROVENANCE_MISMATCH, str(exc))
    except Exception as exc:
        # Matched by name so this module never imports core.alpaca_client
        # (which loads the environment at import time).
        name = type(exc).__name__
        if name == "InventoryProvenanceError":
            raise _Refused(SnapshotRefusal.PROVENANCE_MISMATCH, str(exc))
        raise _Refused(SnapshotRefusal.INVENTORY_READ_FAILED, f"{name}: {exc}")
    # Interface shape (`RawOpenOrdersRead`): `query` a tuple, `orders` a
    # tuple of raw rows, `count` an exact int equal to len(orders). Each is
    # checked for PRESENCE and TYPE before use; nothing is defaulted, so a
    # missing or malformed collection can never become a zero-row read.
    query = getattr(read, "query", MISSING)
    if type(query) is not tuple:
        raise _Refused(SnapshotRefusal.INVENTORY_COLLECTION_INVALID,
                       f"query is {type(query).__name__}, not tuple")
    if not query_is_exact(query):
        raise _Refused(SnapshotRefusal.INVENTORY_QUERY_MISMATCH, repr(query))
    raw_orders = getattr(read, "orders", MISSING)
    if raw_orders is MISSING:
        raise _Refused(SnapshotRefusal.INVENTORY_COLLECTION_INVALID, "orders field absent")
    if type(raw_orders) is not tuple:
        raise _Refused(SnapshotRefusal.INVENTORY_COLLECTION_INVALID,
                       f"orders is {type(raw_orders).__name__}, not tuple")
    count = getattr(read, "count", MISSING)
    if type(count) is not int:
        raise _Refused(SnapshotRefusal.INVENTORY_COLLECTION_INVALID,
                       f"count is {type(count).__name__}, not int")
    if count != len(raw_orders):
        raise _Refused(SnapshotRefusal.INVENTORY_READ_FAILED, "count does not match rows")
    classified = tuple(classify_order(o, symbol_map) for o in raw_orders)
    for c in classified:
        if c.kind in CYCLE_REFUSING_KINDS:
            raise _Refused(_KIND_REFUSAL[c.kind], f"order {c.raw_id!r}: {c.reason}")
    ids = [c.projection.id for c in classified]
    if len(set(ids)) != len(ids):
        raise _Refused(SnapshotRefusal.DUPLICATE_ORDER_ID, "duplicate order id in one read")
    completeness = assess_completeness(completeness_policy, query, count)
    return InventoryObservation(classified, completeness, count)


def _observe_positions(source, symbol_map) -> Dict[str, Decimal]:
    try:
        rows = source.read_positions()
    except SnapshotProvenanceMismatch as exc:
        raise _Refused(SnapshotRefusal.PROVENANCE_MISMATCH, str(exc))
    except Exception as exc:
        raise _Refused(SnapshotRefusal.POSITIONS_READ_FAILED, f"{type(exc).__name__}: {exc}")
    # Interface shape: a `list` of position rows (`AlpacaClient.get_positions`
    # returns list[BrokerPosition]). None, tuples, mappings, strings and
    # scalars are refused; only a genuine empty list means "no positions".
    if type(rows) is not list:
        raise _Refused(SnapshotRefusal.POSITIONS_COLLECTION_INVALID,
                       f"positions is {type(rows).__name__}, not list")
    out: Dict[str, Decimal] = {}
    for row in rows:
        symbol = canonicalize_symbol(getattr(row, "symbol", None), symbol_map)
        if not isinstance(symbol, str) or not symbol.strip():
            raise _Refused(SnapshotRefusal.POSITIONS_INVALID, "position without a symbol")
        try:
            qty = pdc.to_decimal(getattr(row, "qty", None), f"position qty {symbol}")
        except pdc.DecisionInputError as exc:
            raise _Refused(SnapshotRefusal.POSITIONS_INVALID, str(exc))
        side = getattr(row, "side", None)
        side = side.lower() if isinstance(side, str) else side
        if qty < 0 or side == "short":
            raise _Refused(SnapshotRefusal.SHORT_POSITION, f"short position in {symbol}")
        if side != "long":
            raise _Refused(SnapshotRefusal.POSITIONS_INVALID, f"unknown side {side!r}")
        if symbol in out:
            raise _Refused(SnapshotRefusal.POSITIONS_INVALID, f"duplicate position {symbol}")
        out[symbol] = qty
    return out


def _observe_account(source) -> Tuple[Decimal, Decimal]:
    try:
        acct = source.read_account()
    except SnapshotProvenanceMismatch as exc:
        raise _Refused(SnapshotRefusal.PROVENANCE_MISMATCH, str(exc))
    except Exception as exc:
        raise _Refused(SnapshotRefusal.ACCOUNT_READ_FAILED, f"{type(exc).__name__}: {exc}")
    try:
        equity = pdc.to_decimal(getattr(acct, "equity", None), "equity")
        cash = pdc.to_decimal(getattr(acct, "cash", None), "cash")
    except pdc.DecisionInputError as exc:
        raise _Refused(SnapshotRefusal.ACCOUNT_INVALID, str(exc))
    if equity <= 0:
        raise _Refused(SnapshotRefusal.ACCOUNT_INVALID, "equity <= 0")
    if getattr(acct, "trading_blocked", True) is not False \
            or getattr(acct, "account_blocked", True) is not False:
        raise _Refused(SnapshotRefusal.TRADING_BLOCKED, "trading or account blocked/unknown")
    return equity, cash


def take_bracketed_snapshot(source, *, completeness_policy=PRODUCTION_COMPLETENESS,
                            symbol_map: Mapping[str, str] = None,
                            max_attempts: int = 2) -> SnapshotOutcome:
    """Contract v4 4.4 steps 2-6. `source` provides read_inventory(),
    read_positions() and read_account(). Accept iff I1 == I2 on the full
    projection and both are PROVEN; otherwise re-read once (max_attempts=2)
    and refuse. Malformed / multileg / unknown-status inventory, provenance
    mismatch, read failures, short positions and invalid or blocked accounts
    refuse immediately. Step 1 (MutationAuthority) and step 7 (ledger merge
    under decision_lock) are the caller's (S6); `merge_with_ledger` is the
    pure merge it will use."""
    if symbol_map is None:
        symbol_map = {}
    if not isinstance(max_attempts, int) or isinstance(max_attempts, bool) \
            or not 1 <= max_attempts <= 2:
        raise ValueError("max_attempts must be 1 or 2 (contract: one re-read)")
    last = (SnapshotRefusal.INVENTORY_UNPROVEN, "no attempt")
    for attempt in range(1, max_attempts + 1):
        try:
            i1 = _observe_inventory(source, completeness_policy, symbol_map)
            positions = _observe_positions(source, symbol_map)
            equity, cash = _observe_account(source)
            i2 = _observe_inventory(source, completeness_policy, symbol_map)
        except _Refused as r:
            return SnapshotOutcome(None, r.refusal, r.detail, attempt)
        both_proven = (i1.completeness is InventoryCompleteness.PROVEN
                       and i2.completeness is InventoryCompleteness.PROVEN)
        if i1.keys() == i2.keys() and both_proven:
            return SnapshotOutcome(
                AcceptedSnapshot(
                    orders=i2.orders, positions=dict(positions), equity=equity,
                    cash=cash, completeness=InventoryCompleteness.PROVEN,
                    attempts=attempt,
                    unpriceable_buy_present=any(o.kind is OrderKind.UNPRICEABLE_BUY
                                                for o in i2.orders)),
                None, "accepted", attempt)
        if i1.keys() != i2.keys():
            last = (SnapshotRefusal.BRACKET_MISMATCH, "I1 != I2 on the projection")
        else:
            last = (SnapshotRefusal.INVENTORY_UNPROVEN,
                    "inventory completeness UNPROVEN (D2 evidence not accepted)")
    return SnapshotOutcome(None, last[0], last[1], max_attempts)


def inventory_complete_evidence(outcome: SnapshotOutcome) -> bool:
    """Only the D2 flag (ActivationEvidence.inventory_complete). True only for
    an accepted snapshot whose completeness is PROVEN. S3 never sets the
    restart, external-activity, reduction or carry-release flags."""
    return bool(outcome.is_accepted
                and outcome.accepted.completeness is InventoryCompleteness.PROVEN)


# ---------------------------------------------------------------------------
# Client adapter (constructed only by the S4 reduction factory)
# ---------------------------------------------------------------------------

class ClientSnapshotSource:
    """Binds the bracket to ONE AlpacaClient-like object and ONE journal
    provenance binding. EVERY read -- inventory, positions, account and the
    by-id order lookup -- first re-runs `verify_inventory_provenance` against
    the binding, so a client whose mode or account changes between reads is
    refused at the next read rather than trusted for the rest of the bracket.

    Holds the client, the immutable binding and the caller's cross-check
    fingerprint only. F12 S4: constructed only by the executor's reduction
    factory, inside the mutation lease, with the executor's own client and a
    binding derived from its own submission boundary."""

    def __init__(self, client: Any, binding: Any, *,
                 expected_account_fingerprint: Any):
        from core.journal_identity import JournalProvenanceBinding
        if type(binding) is not JournalProvenanceBinding:
            raise TypeError("ClientSnapshotSource requires a "
                            "JournalProvenanceBinding, got %s"
                            % type(binding).__name__)
        self._client = client
        self._binding = binding
        self._expected = expected_account_fingerprint

    def _verify(self) -> None:
        verify_inventory_provenance(
            self._binding, self._client,
            expected_account_fingerprint=self._expected)

    def read_inventory(self):
        self._verify()
        return self._client.get_open_orders_complete(
            expected_account_fingerprint=self._binding.writer_fingerprint)

    def read_positions(self):
        self._verify()
        return self._client.get_positions()

    def read_account(self):
        self._verify()
        return self._client.get_account()

    def read_order_by_broker_id(self, broker_order_id: str):
        """One by-id observation, after provenance. Returns the client's raw
        lookup result and interprets NOTHING: classification, conservatism
        and the refusal to treat absence as completion are the caller's."""
        self._verify()
        return self._client.lookup_order_by_broker_order_id(broker_order_id)


# ---------------------------------------------------------------------------
# Ledger merge (pure; the ledger itself is S6's)
# ---------------------------------------------------------------------------

class MergeRefusal(Enum):
    FILL_REGRESSION = "fill_regression"
    AMBIGUOUS_MATCH = "ambiguous_match"
    LEDGER_INCONSISTENT = "ledger_inconsistent"


class ObservationState(Enum):
    LISTED = "listed"                      # ledger order present in the accepted inventory
    ABSENT_UNRESOLVED = "absent_unresolved"  # ledger order not listed: stays reserved
    UNTRACKED_OBSERVED = "untracked_observed"  # inventory order not in the ledger


@dataclass(frozen=True)
class LedgerOrderView:
    """Read-only view of one unresolved process-ledger order. `broker_id`
    may be None before acknowledgement. `filled_qty` is the ledger's
    latest confirmed cumulative fill F; `remaining_qty` its last known
    remainder."""
    client_order_id: str
    broker_id: Optional[str]
    symbol: str
    side: str
    filled_qty: Decimal
    remaining_qty: Decimal
    reserved_limit: Optional[Decimal] = None

    def __post_init__(self):
        if not isinstance(self.client_order_id, str) or not self.client_order_id:
            raise ValueError("client_order_id required")
        if self.side not in ("buy", "sell"):
            raise ValueError("side must be buy or sell")
        object.__setattr__(self, "filled_qty",
                           pdc.to_decimal(self.filled_qty, "filled_qty", minimum=ZERO))
        object.__setattr__(self, "remaining_qty",
                           pdc.to_decimal(self.remaining_qty, "remaining_qty", minimum=ZERO))
        if self.reserved_limit is not None:
            object.__setattr__(self, "reserved_limit",
                               pdc.to_decimal(self.reserved_limit, "reserved_limit",
                                              minimum=ZERO))


@dataclass(frozen=True)
class MergedOrder:
    state: ObservationState
    client_order_id: Optional[str]
    broker_id: Optional[str]
    symbol: str
    side: str
    filled_qty: Decimal         # max(ledger F, inventory filled) when listed
    remaining_qty: Decimal      # inventory remainder when listed, else ledger last known
    limit_price: Optional[Decimal]
    kind: Optional[OrderKind]   # inventory classification when listed
    filled_avg_price: Optional[Decimal] = None


@dataclass(frozen=True)
class MergeResult:
    orders: Tuple[MergedOrder, ...]
    refusal: Optional[MergeRefusal]
    detail: str = ""

    @property
    def ok(self) -> bool:
        return self.refusal is None


def merge_with_ledger(snapshot: AcceptedSnapshot,
                      ledger: Sequence[LedgerOrderView]) -> MergeResult:
    """Contract v4 4.4 step 7 / v7 3.1(b), read-only:
      * an inventory order matching a ledger entry by broker id or
        client_order_id is counted once (remainder from the broker, reserved
        limit from the ledger when present, F = max of both);
      * an inventory fill below the ledger's F refuses (fill regression);
      * a ledger entry absent from the inventory stays reserved at its last
        known remainder as ABSENT_UNRESOLVED -- absence is not completion and
        never resolves, releases or reduces it;
      * an inventory order not in the ledger is UNTRACKED_OBSERVED (tracked
        from first observation by the caller).
    Nothing is mutated; terminality is never inferred. `ledger` must be a
    list or tuple; any other collection is refused, never read as empty."""
    if not isinstance(ledger, (list, tuple)):
        return MergeResult((), MergeRefusal.LEDGER_INCONSISTENT,
                           f"ledger is {type(ledger).__name__}, not a sequence")
    by_id: Dict[str, ClassifiedOrder] = {o.projection.id: o for o in snapshot.orders}
    by_coid: Dict[str, ClassifiedOrder] = {}
    for o in snapshot.orders:
        if o.projection.client_order_id in by_coid:
            return MergeResult((), MergeRefusal.AMBIGUOUS_MATCH,
                               f"duplicate client_order_id {o.projection.client_order_id}")
        by_coid[o.projection.client_order_id] = o
    seen_coids = set()
    used: set = set()
    merged = []
    for entry in ledger:
        if not isinstance(entry, LedgerOrderView):
            return MergeResult((), MergeRefusal.LEDGER_INCONSISTENT, "not a LedgerOrderView")
        if entry.client_order_id in seen_coids:
            return MergeResult((), MergeRefusal.LEDGER_INCONSISTENT,
                               f"duplicate ledger entry {entry.client_order_id}")
        seen_coids.add(entry.client_order_id)
        a = by_id.get(entry.broker_id) if entry.broker_id else None
        b = by_coid.get(entry.client_order_id)
        if a is not None and b is not None and a is not b:
            return MergeResult((), MergeRefusal.AMBIGUOUS_MATCH,
                               f"{entry.client_order_id}: id and client_order_id disagree")
        match = a or b
        if match is None:
            merged.append(MergedOrder(
                ObservationState.ABSENT_UNRESOLVED, entry.client_order_id, entry.broker_id,
                entry.symbol, entry.side, entry.filled_qty, entry.remaining_qty,
                entry.reserved_limit, None))
            continue
        p = match.projection
        if p.symbol != entry.symbol or p.side != entry.side:
            return MergeResult((), MergeRefusal.LEDGER_INCONSISTENT,
                               f"{entry.client_order_id}: symbol/side disagree with inventory")
        if p.filled_qty < entry.filled_qty:
            return MergeResult((), MergeRefusal.FILL_REGRESSION,
                               f"{entry.client_order_id}: inventory filled "
                               f"{p.filled_qty} < ledger {entry.filled_qty}")
        used.add(p.id)
        merged.append(MergedOrder(
            ObservationState.LISTED, entry.client_order_id, p.id, p.symbol, p.side,
            max(p.filled_qty, entry.filled_qty), p.remaining,
            entry.reserved_limit if entry.reserved_limit is not None else p.limit_price,
            match.kind, p.filled_avg_price))
    for o in snapshot.orders:
        p = o.projection
        if p.id in used:
            continue
        merged.append(MergedOrder(
            ObservationState.UNTRACKED_OBSERVED, p.client_order_id, p.id, p.symbol, p.side,
            p.filled_qty, p.remaining, p.limit_price, o.kind, p.filled_avg_price))
    return MergeResult(tuple(merged), None)


# ---------------------------------------------------------------------------
# S1 inputs
# ---------------------------------------------------------------------------

def baseline_class_for(order_id: str, baseline_listed_ids: Iterable[str],
                       baseline_reconciled: bool) -> pdc.BaselineClass:
    """Contract v5 4.1: class U iff the order was listed in the snapshot that
    established an UNRECONCILED baseline; otherwise class P. A reconciled
    baseline lists no open orders, so a listed id under one is inconsistent."""
    listed = frozenset(baseline_listed_ids)
    if order_id in listed:
        if baseline_reconciled:
            raise ValueError("a reconciled baseline lists no open orders")
        return pdc.BaselineClass.U
    return pdc.BaselineClass.P


def to_tracked_order(order: MergedOrder, *, baseline_class: pdc.BaselineClass,
                     baseline_fill=ZERO, budget_id: Optional[str] = None,
                     retained_notional=None) -> pdc.TrackedOrder:
    """S1 TrackedOrder for one merged observation. LISTED and
    UNTRACKED_OBSERVED orders are OPEN; ABSENT_UNRESOLVED stays
    ABSENT_UNRESOLVED (S1 applies the side-specific absence rule). Never
    RESOLVED: resolution comes only from executor results / by-id evidence."""
    state = (pdc.OrderState.ABSENT_UNRESOLVED
             if order.state is ObservationState.ABSENT_UNRESOLVED
             else pdc.OrderState.OPEN)
    order_id = order.broker_id or order.client_order_id
    return pdc.TrackedOrder(
        order_id=order_id,
        side=pdc.OrderSide.BUY if order.side == "buy" else pdc.OrderSide.SELL,
        baseline_class=baseline_class, state=state,
        filled_qty=order.filled_qty, remaining_qty=order.remaining_qty,
        baseline_fill=baseline_fill, limit_price=order.limit_price,
        avg_fill_price=order.filled_avg_price, budget_id=budget_id,
        retained_notional=retained_notional)
