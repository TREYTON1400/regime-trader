"""
core/portfolio_decision.py -- F12 slice S1: pure portfolio decision core.

WHAT THIS IS. The deterministic arithmetic of the F12 allocation and sizing
contract (controlling chain v3 -> v4 -> v5 -> v6 -> v7, owner conditional
policy selection of 2026-12-01): target weights, conservative held-quantity
bounds, cash headroom, BUY and REDUCTION quantities, hysteresis, budget-hold
accounting and the portfolio-accounting resolution/reconciliation
predicates.

WHAT THIS IS NOT. It performs no I/O, reads no environment, takes no lock,
talks to no broker, writes no journal and submits nothing. It has no
production caller. Every fact it consumes -- positions, orders, fills,
inventory completeness, restart evidence -- is supplied by a caller that
does not exist yet (slices S3/S4/S6). It never manufactures evidence: each
missing prerequisite is an explicit input that defaults to "not established"
and produces a refusal.

UNITS. Quantities are shares (or coins); prices are USD per unit; equity,
cash and notionals are USD; weights are fractions of equity. All arithmetic
is `Decimal`. Quantities are floored to the asset increment and never rounded
up; BUY cash consumption is rounded UP to the cent. Fees are excluded
everywhere: no bound here is a fee-inclusive affordability claim.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal, InvalidOperation
from enum import Enum
from typing import Dict, Iterable, Mapping, Optional, Sequence, Tuple

CENT = Decimal("0.01")
ZERO = Decimal(0)
ONE = Decimal(1)

#: Strict-dead statuses. Mirrors `core.order_executor._TERMINAL_DEAD_STATUSES`
#: (a test pins the equality); duplicated so this module imports nothing from
#: the executor.
TERMINAL_DEAD_STATUSES = frozenset({"canceled", "cancelled", "expired", "rejected"})
FILLED_STATUS = "filled"
REPLACED_STATUS = "replaced"


class DecisionInputError(ValueError):
    """An input is malformed, non-finite, out of range or inconsistent.

    Raised before any decision is produced; the caller must treat it as a
    refusal of the whole decision cycle (fail closed)."""


class UnpriceableCommitment(DecisionInputError):
    """A BUY commitment has no finite price bound, so cash cannot be bounded."""


def to_decimal(value, name: str, *, minimum: Optional[Decimal] = None,
               maximum: Optional[Decimal] = None) -> Decimal:
    """Convert *value* to a finite Decimal or raise DecisionInputError.

    Accepts int, Decimal, str and float (floats via their shortest repr).
    Rejects bool, None, NaN and infinities."""
    if value is None or isinstance(value, bool):
        raise DecisionInputError(f"{name} must be a finite number, got {value!r}")
    try:
        if isinstance(value, Decimal):
            d = value
        elif isinstance(value, (int, str)):
            d = Decimal(value)
        elif isinstance(value, float):
            d = Decimal(repr(value))
        else:
            raise DecisionInputError(
                f"{name} must be a number, got {type(value).__name__}")
    except (InvalidOperation, ValueError) as exc:
        raise DecisionInputError(f"{name} is not numeric: {value!r}") from exc
    if not d.is_finite():
        raise DecisionInputError(f"{name} must be finite, got {value!r}")
    if minimum is not None and d < minimum:
        raise DecisionInputError(f"{name} must be >= {minimum}, got {d}")
    if maximum is not None and d > maximum:
        raise DecisionInputError(f"{name} must be <= {maximum}, got {d}")
    return d


def floor_increment(quantity: Decimal, increment: Decimal) -> Decimal:
    """Largest multiple of *increment* not above *quantity*; 0 if quantity <= 0."""
    if quantity <= 0:
        return ZERO
    return (quantity / increment).to_integral_value(rounding=ROUND_FLOOR) * increment


def ceil_cent(amount: Decimal) -> Decimal:
    return amount.quantize(CENT, rounding=ROUND_CEILING)


# ---------------------------------------------------------------------------
# Policy and targets
# ---------------------------------------------------------------------------

class Tier(Enum):
    LOW = "low"
    MID = "mid"
    HIGH = "high"


def _cfg(config: Mapping, section: str, key: str):
    try:
        return config[section][key]
    except (KeyError, TypeError) as exc:
        raise DecisionInputError(f"config is missing {section}.{key}") from exc


@dataclass(frozen=True)
class AllocationPolicy:
    """Selected F12 policy values. Construct via `from_config` for the shipped
    configuration; direct construction validates every field."""

    low_allocation: Decimal
    mid_allocation: Decimal            # no-trend value; the trend branch is disabled
    high_allocation: Decimal
    uncertainty_mult: Decimal
    crypto_allocation_scale: Decimal
    rebalance_threshold: Decimal
    max_risk_per_trade: Decimal
    max_single_position: Decimal
    overnight_gap_multiplier: Decimal
    overnight_gap_portfolio_pct: Decimal
    max_exposure: Decimal
    max_leverage: Decimal
    max_concurrent: int
    min_position_dollars: Decimal

    def __post_init__(self):
        unit = (("low_allocation", ZERO, ONE), ("mid_allocation", ZERO, ONE),
                ("high_allocation", ZERO, ONE), ("uncertainty_mult", ZERO, ONE),
                ("crypto_allocation_scale", ZERO, ONE),
                ("rebalance_threshold", ZERO, ONE),
                ("max_risk_per_trade", ZERO, ONE),
                ("max_single_position", ZERO, ONE),
                ("overnight_gap_portfolio_pct", ZERO, ONE),
                ("max_exposure", ZERO, ONE))
        for name, lo, hi in unit:
            object.__setattr__(self, name,
                               to_decimal(getattr(self, name), name, minimum=lo, maximum=hi))
        object.__setattr__(self, "overnight_gap_multiplier",
                           to_decimal(self.overnight_gap_multiplier,
                                      "overnight_gap_multiplier", minimum=ZERO))
        object.__setattr__(self, "max_leverage",
                           to_decimal(self.max_leverage, "max_leverage", minimum=ONE))
        object.__setattr__(self, "min_position_dollars",
                           to_decimal(self.min_position_dollars,
                                      "min_position_dollars", minimum=ZERO))
        if isinstance(self.max_concurrent, bool) or not isinstance(self.max_concurrent, int) \
                or self.max_concurrent < 1:
            raise DecisionInputError(
                f"max_concurrent must be a positive int, got {self.max_concurrent!r}")
        if self.max_single_position <= 0:
            raise DecisionInputError("max_single_position must be > 0")

    @classmethod
    def from_config(cls, config: Mapping) -> "AllocationPolicy":
        """Read the shipped `config/settings.yaml` mapping. Missing keys fail.

        Strategy leverage is fixed at 1.0 by the selected policy: a
        `strategy.low_vol_leverage` other than 1 is refused, not applied."""
        lev = to_decimal(_cfg(config, "strategy", "low_vol_leverage"),
                         "strategy.low_vol_leverage")
        if lev != ONE:
            raise DecisionInputError(
                f"strategy.low_vol_leverage must be 1 under the F12 policy, got {lev}")
        return cls(
            low_allocation=_cfg(config, "strategy", "low_vol_allocation"),
            mid_allocation=_cfg(config, "strategy", "mid_vol_allocation_no_trend"),
            high_allocation=_cfg(config, "strategy", "high_vol_allocation"),
            uncertainty_mult=_cfg(config, "strategy", "uncertainty_size_mult"),
            crypto_allocation_scale=_cfg(config, "broker", "crypto_allocation_scale"),
            rebalance_threshold=_cfg(config, "strategy", "rebalance_threshold"),
            max_risk_per_trade=_cfg(config, "risk", "max_risk_per_trade"),
            max_single_position=_cfg(config, "risk", "max_single_position"),
            overnight_gap_multiplier=_cfg(config, "risk", "overnight_gap_multiplier"),
            overnight_gap_portfolio_pct=_cfg(config, "risk", "overnight_gap_portfolio_pct"),
            max_exposure=_cfg(config, "risk", "max_exposure"),
            max_leverage=_cfg(config, "risk", "max_leverage"),
            max_concurrent=_cfg(config, "risk", "max_concurrent"),
            min_position_dollars=_cfg(config, "risk", "min_position_dollars"),
        )

    @property
    def gap_adjustment(self) -> Decimal:
        """min(overnight_gap_multiplier x overnight_gap_portfolio_pct / max_single_position, 1)."""
        return min(self.overnight_gap_multiplier * self.overnight_gap_portfolio_pct
                   / self.max_single_position, ONE)

    def position_cap(self, cb_mult) -> Decimal:
        """W_cap = cb_mult x max_single_position x gap_adjustment (weight)."""
        cb = to_decimal(cb_mult, "cb_mult", minimum=ZERO, maximum=ONE)
        return cb * self.max_single_position * self.gap_adjustment

    def tier_allocation(self, tier: Optional[Tier]) -> Decimal:
        """Tier -> total allocation. An unmapped regime (None) uses the high tier."""
        if tier is None or tier is Tier.HIGH:
            return self.high_allocation
        if tier is Tier.LOW:
            return self.low_allocation
        if tier is Tier.MID:
            return self.mid_allocation
        raise DecisionInputError(f"unsupported tier {tier!r}")


def target_weights(policy: AllocationPolicy, tier: Optional[Tier], uncertain: bool,
                   equity_symbols: Sequence[str], crypto_symbols: Sequence[str],
                   cb_mult) -> Dict[str, Decimal]:
    """Effective per-symbol target weights T' = min(T, W_cap).

    Equities: T = A x u / N_eq. Crypto: T = (sum of equity T) x scale / N_crypto.
    Strategy leverage is 1.0; no target is levered."""
    if not isinstance(uncertain, bool):
        raise DecisionInputError("uncertain must be a bool")
    eq, cr = list(equity_symbols), list(crypto_symbols)
    for sym in eq + cr:
        if not isinstance(sym, str) or not sym:
            raise DecisionInputError(f"invalid symbol {sym!r}")
    if len(set(eq + cr)) != len(eq) + len(cr):
        raise DecisionInputError("duplicate symbol in the universe")
    u = policy.uncertainty_mult if uncertain else ONE
    total = policy.tier_allocation(tier) * u
    cap = policy.position_cap(cb_mult)
    out: Dict[str, Decimal] = {}
    per_eq = total / len(eq) if eq else ZERO
    for sym in eq:
        out[sym] = min(per_eq, cap)
    eq_sum = per_eq * len(eq)
    per_cr = (eq_sum * policy.crypto_allocation_scale / len(cr)) if cr else ZERO
    for sym in cr:
        out[sym] = min(per_cr, cap)
    return out


# ---------------------------------------------------------------------------
# Orders, positions and conservative held bounds (v5 4.1/4.4, v6 4.1)
# ---------------------------------------------------------------------------

class OrderSide(Enum):
    BUY = "buy"
    SELL = "sell"


class BaselineClass(Enum):
    """P: not listed in the symbol's baseline snapshot (all fills post-date it).
    U: listed in an unreconciled baseline (inclusion of its listed fill unknown)."""
    P = "P"
    U = "U"


class OrderState(Enum):
    OPEN = "open"                      # listed in the current accepted inventory
    ABSENT_UNRESOLVED = "absent"       # previously tracked, now absent, not resolved
    RESOLVED = "resolved"              # final fill known; no executable remainder


@dataclass(frozen=True)
class TrackedOrder:
    """One order tracked on a symbol since its baseline.

    `filled_qty`: cumulative fill (last known for ABSENT, final for RESOLVED).
    `remaining_qty`: open remainder (last known for ABSENT; must be 0 when
    RESOLVED). `baseline_fill`: the fill listed at baseline (class U only; 0
    for class P). `budget_id`: set for this process's ledger orders, whose
    unfilled commitment is held by the budget rather than by `remaining_qty`.

    `retained_notional` (BUY only; v6 4.3): the highest conservative consumed
    notional this ledger record has used while the order was unresolved. A
    record built for an unresolved BUY retains max(supplied, current bound);
    carrying the record forward to the next observation (for example with
    `dataclasses.replace`) carries the retained bound, so a later lower valid
    average cannot release fallback cash before resolution. Only a RESOLVED
    record with a valid average uses its final F x A (see
    `buy_consumed_notional`)."""

    order_id: str
    side: OrderSide
    baseline_class: BaselineClass
    state: OrderState
    filled_qty: Decimal
    remaining_qty: Decimal
    baseline_fill: Decimal = ZERO
    limit_price: Optional[Decimal] = None
    avg_fill_price: Optional[Decimal] = None
    budget_id: Optional[str] = None
    retained_notional: Optional[Decimal] = None

    def __post_init__(self):
        if not isinstance(self.order_id, str) or not self.order_id:
            raise DecisionInputError("order_id must be a non-empty str")
        for name, enum in (("side", OrderSide), ("baseline_class", BaselineClass),
                           ("state", OrderState)):
            if not isinstance(getattr(self, name), enum):
                raise DecisionInputError(f"{name} must be a {enum.__name__}")
        f = to_decimal(self.filled_qty, "filled_qty", minimum=ZERO)
        rem = to_decimal(self.remaining_qty, "remaining_qty", minimum=ZERO)
        base = to_decimal(self.baseline_fill, "baseline_fill", minimum=ZERO)
        object.__setattr__(self, "filled_qty", f)
        object.__setattr__(self, "remaining_qty", rem)
        object.__setattr__(self, "baseline_fill", base)
        if self.baseline_class is BaselineClass.P and base != ZERO:
            raise DecisionInputError("class P order must have baseline_fill 0")
        if base > f:
            raise DecisionInputError("baseline_fill exceeds filled_qty")
        if self.state is OrderState.RESOLVED and rem != ZERO:
            raise DecisionInputError("a RESOLVED order has no remaining quantity")
        for name in ("limit_price", "avg_fill_price"):
            v = getattr(self, name)
            if v is not None:
                object.__setattr__(self, name, to_decimal(v, name, minimum=ZERO))
        if self.budget_id is not None and (not isinstance(self.budget_id, str)
                                           or not self.budget_id):
            raise DecisionInputError("budget_id must be a non-empty str or None")
        retained = self.retained_notional
        if retained is not None:
            retained = to_decimal(retained, "retained_notional", minimum=ZERO)
        if self.side is OrderSide.SELL:
            if retained is not None and retained != ZERO:
                raise DecisionInputError("retained_notional applies to BUY orders only")
            retained = None
        elif self.state is not OrderState.RESOLVED:
            try:
                current = _current_buy_bound(self)
            except UnpriceableCommitment:
                current = None                 # O9 handles it; keep what was retained
            if current is not None:
                retained = current if retained is None else max(retained, current)
        object.__setattr__(self, "retained_notional", retained)

    # v5 4.4: absence rule. Superscript = the bound the value feeds.
    @property
    def fill_for_upper(self) -> Decimal:
        if self.state is OrderState.ABSENT_UNRESOLVED and self.side is OrderSide.BUY:
            return self.filled_qty + self.remaining_qty
        return self.filled_qty

    @property
    def fill_for_lower(self) -> Decimal:
        if self.state is OrderState.ABSENT_UNRESOLVED and self.side is OrderSide.SELL:
            return self.filled_qty + self.remaining_qty
        return self.filled_qty

    # v5 4.1 / v6 4.1: class-specific bases.
    @property
    def base_upper(self) -> Decimal:
        if self.baseline_class is BaselineClass.U and self.side is OrderSide.SELL:
            return self.baseline_fill
        return ZERO

    @property
    def base_lower(self) -> Decimal:
        if self.baseline_class is BaselineClass.U and self.side is OrderSide.BUY:
            return self.baseline_fill
        return ZERO

    @property
    def open_remaining(self) -> Decimal:
        """Executable remainder counted as an open commitment (OPEN only)."""
        return self.remaining_qty if self.state is OrderState.OPEN else ZERO


@dataclass(frozen=True)
class SymbolPosition:
    """Baseline (`baseline_held` = H0), current read (`current_held` = Hc), the
    decision mark, and every order tracked on the symbol since its baseline."""

    symbol: str
    baseline_held: Decimal
    current_held: Decimal
    mark: Decimal
    orders: Tuple[TrackedOrder, ...] = ()

    def __post_init__(self):
        if not isinstance(self.symbol, str) or not self.symbol:
            raise DecisionInputError("symbol must be a non-empty str")
        object.__setattr__(self, "baseline_held",
                           to_decimal(self.baseline_held, "baseline_held", minimum=ZERO))
        object.__setattr__(self, "current_held",
                           to_decimal(self.current_held, "current_held", minimum=ZERO))
        mark = to_decimal(self.mark, "mark", minimum=ZERO)
        if mark <= 0:
            raise DecisionInputError("mark must be > 0")
        object.__setattr__(self, "mark", mark)
        orders = tuple(self.orders)
        for o in orders:
            if not isinstance(o, TrackedOrder):
                raise DecisionInputError("orders must be TrackedOrder instances")
        if len({o.order_id for o in orders}) != len(orders):
            raise DecisionInputError(f"duplicate order_id on {self.symbol}")
        object.__setattr__(self, "orders", orders)


@dataclass(frozen=True)
class HeldBounds:
    upper: Decimal          # Hhi: never understates held
    lower: Decimal          # Hlo: never overstates held


def held_bounds(position: SymbolPosition) -> HeldBounds:
    """Hhi = max(Hc, H0 + sum_BUY(F^hi - base_hi) - sum_SELL(F^hi - base_hi));
    Hlo = min(Hc, H0 + sum_BUY(F^lo - base_lo) - sum_SELL(F^lo - base_lo)).

    H0 is the BASELINE position read; Hc is used only through max/min."""
    up = position.baseline_held
    lo = position.baseline_held
    for o in position.orders:
        sign = ONE if o.side is OrderSide.BUY else -ONE
        up += sign * (o.fill_for_upper - o.base_upper)
        lo += sign * (o.fill_for_lower - o.base_lower)
    return HeldBounds(upper=max(position.current_held, up),
                      lower=min(position.current_held, lo))


# ---------------------------------------------------------------------------
# Budgets (v4 4.8, amended v5 4.5)
# ---------------------------------------------------------------------------

class BudgetStatus(Enum):
    ACTIVE = "active"           # some member not terminal-proven: hold Q_T - F, N_T - Ncons
    UNCERTAIN = "uncertain"     # ambiguous/unproven member: hold FULL Q_T and N_T
    RELEASED = "released"       # all members resolved: unused hold released; fills remain carry


class MemberState(Enum):
    RESERVED = "reserved"
    PREPARED = "prepared"
    ACCEPTED = "accepted"
    PARTIAL = "partial"
    CANCEL_REQUESTED = "cancel_requested"
    TERMINAL_PROVEN = "terminal_proven"
    NO_SEND_PROVEN = "no_send_proven"
    REJECTED = "rejected"
    UNCERTAIN = "uncertain"


_RELEASABLE = frozenset({MemberState.TERMINAL_PROVEN, MemberState.NO_SEND_PROVEN,
                         MemberState.REJECTED})


def budget_status(member_states: Iterable[MemberState]) -> BudgetStatus:
    """TRADE_RETURNED rule: any UNCERTAIN -> full hold; release only when every
    member is terminal-proven, proven not sent, or definitively rejected."""
    states = list(member_states)
    if not states:
        raise DecisionInputError("a budget has at least one member")
    for s in states:
        if not isinstance(s, MemberState):
            raise DecisionInputError(f"invalid member state {s!r}")
    if MemberState.UNCERTAIN in states:
        return BudgetStatus.UNCERTAIN
    if all(s in _RELEASABLE for s in states):
        return BudgetStatus.RELEASED
    return BudgetStatus.ACTIVE


# Hold strength: RELEASED < ACTIVE < UNCERTAIN (full reservation).
_HOLD_RANK = {BudgetStatus.RELEASED: 0, BudgetStatus.ACTIVE: 1, BudgetStatus.UNCERTAIN: 2}

# Member states after which a broker order exists, so its fills must be
# tracked (v4 4.8 L2-L5).
_SENT = frozenset({MemberState.ACCEPTED, MemberState.PARTIAL,
                   MemberState.CANCEL_REQUESTED, MemberState.TERMINAL_PROVEN})
_NOT_SENT_OR_REJECTED = frozenset({MemberState.NO_SEND_PROVEN, MemberState.REJECTED})


@dataclass(frozen=True)
class BudgetMember:
    """One member of a trade budget: the ENTRY/1 or BOUNDED_BUY_RETRY/1
    client_order_id and its ledger lifecycle state (v4 4.8)."""

    order_id: str
    state: MemberState

    def __post_init__(self):
        if not isinstance(self.order_id, str) or not self.order_id:
            raise DecisionInputError("member order_id must be a non-empty str")
        if not isinstance(self.state, MemberState):
            raise DecisionInputError("member state must be a MemberState")


@dataclass(frozen=True)
class BudgetHold:
    """This process's reservation for one trade (`budget_id` = trade_id).

    `reserved_qty` = Q_T (shares); `reserved_notional` = N_T (USD, BUY only:
    q x L0). Member orders carry the same `budget_id`.

    `members` declares the budget's complete member set. It is REQUIRED for a
    RELEASED budget (release is only valid when every member is resolved,
    v4 4.8 L10 / v5 4.5), and when given, `status` must be at least as
    conservative as `budget_status` of the member states. Snapshot validation then checks the
    members against the tracked orders (see `PortfolioSnapshot`)."""

    budget_id: str
    symbol: str
    side: OrderSide
    reserved_qty: Decimal
    status: BudgetStatus
    reserved_notional: Decimal = ZERO
    members: Tuple[BudgetMember, ...] = ()

    def __post_init__(self):
        if not isinstance(self.budget_id, str) or not self.budget_id:
            raise DecisionInputError("budget_id must be a non-empty str")
        if not isinstance(self.symbol, str) or not self.symbol:
            raise DecisionInputError("budget symbol must be a non-empty str")
        if not isinstance(self.side, OrderSide) or not isinstance(self.status, BudgetStatus):
            raise DecisionInputError("budget side/status must be enums")
        q = to_decimal(self.reserved_qty, "reserved_qty", minimum=ZERO)
        n = to_decimal(self.reserved_notional, "reserved_notional", minimum=ZERO)
        if q <= 0:
            raise DecisionInputError("reserved_qty must be > 0")
        if self.side is OrderSide.BUY and n <= 0:
            raise DecisionInputError("a BUY budget needs reserved_notional > 0")
        if self.side is OrderSide.SELL and n != ZERO:
            raise DecisionInputError("a SELL budget reserves no notional")
        object.__setattr__(self, "reserved_qty", q)
        object.__setattr__(self, "reserved_notional", n)
        members = tuple(self.members)
        for m in members:
            if not isinstance(m, BudgetMember):
                raise DecisionInputError("members must be BudgetMember instances")
        if len({m.order_id for m in members}) != len(members):
            raise DecisionInputError(f"budget {self.budget_id} has duplicate members")
        if members and _HOLD_RANK[self.status] < _HOLD_RANK[
                budget_status(m.state for m in members)]:
            # A status MORE conservative than the members imply is allowed
            # (L5 -> L6/L10: the full hold persists until the trade returns);
            # a less conservative one would release or under-hold.
            raise DecisionInputError(
                f"budget {self.budget_id} status {self.status.value} contradicts its members")
        object.__setattr__(self, "members", members)


# ---------------------------------------------------------------------------
# Cumulative notional (v5 4.2, v6 4.3)
# ---------------------------------------------------------------------------

def _current_buy_bound(order: TrackedOrder) -> Decimal:
    """Conservative notional implied by this observation alone (v5 4.2)."""
    if order.state is OrderState.ABSENT_UNRESOLVED:
        qty = order.filled_qty + order.remaining_qty
        if qty == ZERO:
            return ZERO
        if order.limit_price is None or order.limit_price <= 0:
            raise UnpriceableCommitment(f"{order.order_id}: absent BUY without a limit")
        return ceil_cent(qty * order.limit_price)
    f = order.filled_qty
    if f == ZERO:
        return ZERO
    if order.avg_fill_price is not None and order.avg_fill_price > 0:
        return ceil_cent(f * order.avg_fill_price)
    if order.limit_price is not None and order.limit_price > 0:
        return ceil_cent(f * order.limit_price)
    raise UnpriceableCommitment(f"{order.order_id}: filled BUY with no price bound")


def _valid_average(order: TrackedOrder) -> bool:
    return order.avg_fill_price is not None and order.avg_fill_price > 0


def buy_consumed_notional(order: TrackedOrder) -> Decimal:
    """Upper bound on cash consumed by a BUY's fills since baseline (Nbase = 0).

    Current bound: valid average (finite, > 0) -> F x A; missing or 0 average
    (the SDK may report 0 until processed) -> F x limit; an ABSENT order is
    bounded as fully filled at its limit; no finite bound ->
    UnpriceableCommitment.

    v6 4.3: until resolution the consumption is max(current bound, retained
    bound), so a fallback F x limit is not released by a later lower valid
    average. A RESOLVED order with a valid average uses the resolving read's
    final F x A (the permitted release); a RESOLVED order without one stays at
    max(F x limit, retained). Retiring the remaining carry is reconciliation's
    job (v5 4.3), not this function's."""
    if order.side is not OrderSide.BUY:
        raise DecisionInputError("buy_consumed_notional is for BUY orders")
    current = _current_buy_bound(order)
    if order.state is OrderState.RESOLVED and _valid_average(order):
        return current
    retained = order.retained_notional or ZERO
    return max(current, retained)


def notional_regression(previous: Tuple, current: Tuple) -> bool:
    """True if (filled_qty, avg) observations regress: F decreased, or the
    notional of two VALID observations (avg finite > 0) decreased at equal or
    greater F. A fallback (missing/0 avg) is never compared."""
    pf = to_decimal(previous[0], "previous filled_qty", minimum=ZERO)
    cf = to_decimal(current[0], "current filled_qty", minimum=ZERO)
    if cf < pf:
        return True
    pa, ca = previous[1], current[1]
    if pa is None or ca is None:
        return False
    pa = to_decimal(pa, "previous avg", minimum=ZERO)
    ca = to_decimal(ca, "current avg", minimum=ZERO)
    if pa <= 0 or ca <= 0:
        return False
    return cf * ca < pf * pa


# ---------------------------------------------------------------------------
# Resolution, reconciliation, cash rebase (v5 4.3, v6 4.2)
# ---------------------------------------------------------------------------

def order_resolved_for_portfolio(status: str, qty, filled_qty, avg_fill_price,
                                 successor_listed: bool = False) -> bool:
    """Portfolio-accounting resolution only (no executable remainder).

    filled: requires filled_qty == qty and a valid average. Strict-dead
    statuses resolve. replaced: requires a listed successor. Nothing here
    changes executor retry/cancel terminality, journal debt or authority.

    Inputs are validated for EVERY status before any result is returned
    (fail closed): order quantity finite and > 0; filled quantity present,
    finite and 0 <= filled <= qty; an average, when supplied, finite and >= 0
    (missing/0 stays allowed and means the fill notional uses the limit
    bound); `successor_listed` a bool. Violations raise DecisionInputError."""
    if not isinstance(status, str):
        raise DecisionInputError("status must be a str")
    q = to_decimal(qty, "qty", minimum=ZERO)
    if q <= 0:
        raise DecisionInputError("qty must be > 0")
    f = to_decimal(filled_qty, "filled_qty", minimum=ZERO)
    if f > q:
        raise DecisionInputError("filled_qty exceeds qty")
    a = None if avg_fill_price is None else to_decimal(avg_fill_price, "avg_fill_price",
                                                       minimum=ZERO)
    if not isinstance(successor_listed, bool):
        raise DecisionInputError("successor_listed must be a bool")
    s = status.lower()
    if s == FILLED_STATUS:
        return f == q and a is not None and a > 0
    if s in TERMINAL_DEAD_STATUSES:
        return True
    if s == REPLACED_STATUS:
        return successor_listed is True
    return False


def symbol_reconciles(position: SymbolPosition) -> bool:
    """v5 4.3: no open/absent order, every tracked order resolved, and Hc equal
    to the projection under BOTH bases. Class U with a nonzero baseline fill
    can therefore never reconcile by equality (v6 4.1)."""
    if any(o.state is not OrderState.RESOLVED for o in position.orders):
        return False
    up = lo = position.baseline_held
    for o in position.orders:
        sign = ONE if o.side is OrderSide.BUY else -ONE
        up += sign * (o.filled_qty - o.base_upper)
        lo += sign * (o.filled_qty - o.base_lower)
    return position.current_held == up == lo


def rebased_cash_baseline(cash, cash_projection, sell_credits,
                          all_symbols_reconciled: bool, cash_baseline):
    """v5 4.3: C0 := min(C, Cproj + credits) only when every symbol reconciles
    in the same accepted snapshot; otherwise C0 is unchanged."""
    c = to_decimal(cash, "cash")
    cp = to_decimal(cash_projection, "cash_projection")
    cr = to_decimal(sell_credits, "sell_credits", minimum=ZERO)
    c0 = to_decimal(cash_baseline, "cash_baseline")
    if all_symbols_reconciled is not True:
        return c0
    return min(c, cp + cr)


# ---------------------------------------------------------------------------
# Snapshot and decisions
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ActivationEvidence:
    """Externally established prerequisites. All default to NOT established.

    inventory_complete: D2. restart_inclusion_proven: G-RESTART.
    external_activity_controlled: v7 3.1(c)1. reductions_enabled: O11/D4 and
    the C3 reduction controls."""

    inventory_complete: bool = False
    restart_inclusion_proven: bool = False
    external_activity_controlled: bool = False
    reductions_enabled: bool = False

    def __post_init__(self):
        for name in ("inventory_complete", "restart_inclusion_proven",
                     "external_activity_controlled", "reductions_enabled"):
            if not isinstance(getattr(self, name), bool):
                raise DecisionInputError(f"{name} must be a bool")

    def missing_for_admission(self) -> Tuple[str, ...]:
        missing = []
        if not self.inventory_complete:
            missing.append("D2_inventory_unproven")
        if not self.restart_inclusion_proven:
            missing.append("G_RESTART_unproven")
        if not self.external_activity_controlled:
            missing.append("external_activity_uncontrolled")
        return tuple(missing)


@dataclass(frozen=True)
class QuantityRule:
    """Asset increment and minimum order quantity (equities: whole shares)."""
    increment: Decimal = ONE
    min_order_qty: Decimal = ZERO

    def __post_init__(self):
        inc = to_decimal(self.increment, "increment", minimum=ZERO)
        if inc <= 0:
            raise DecisionInputError("increment must be > 0")
        object.__setattr__(self, "increment", inc)
        object.__setattr__(self, "min_order_qty",
                           to_decimal(self.min_order_qty, "min_order_qty", minimum=ZERO))


def _validate_budget_lifecycle(budget: BudgetHold, linked: Sequence[TrackedOrder]) -> None:
    """Fail closed on a budget whose lifecycle contradicts its tracked orders
    (v4 4.8 L5-L10, v5 4.5). Releasing a budget releases only its unused
    reservation; members' fills stay as carry in Hhi/Hlo and Cproj until
    symbol reconciliation (v5 4.3), which this check does not touch."""
    bid = budget.budget_id
    if budget.status is BudgetStatus.RELEASED:
        for o in linked:
            if o.state is not OrderState.RESOLVED:
                raise DecisionInputError(
                    f"released budget {bid} has unresolved linked order {o.order_id}")
        if not budget.members:
            raise DecisionInputError(
                f"released budget {bid} must declare its complete member set")
    if not budget.members:
        return                                     # ACTIVE/UNCERTAIN: hold is kept
    states = {m.order_id: m.state for m in budget.members}
    by_order = {o.order_id: o for o in linked}
    for o in linked:
        if o.order_id not in states:
            raise DecisionInputError(f"order {o.order_id} is linked to budget {bid} "
                                     "but not declared as a member")
    for oid, st in states.items():
        o = by_order.get(oid)
        if st in _SENT and o is None:
            raise DecisionInputError(f"member {oid} of budget {bid} was sent but is "
                                     "not tracked; its fills cannot be carried")
        if st is MemberState.TERMINAL_PROVEN and o.state is not OrderState.RESOLVED:
            raise DecisionInputError(f"member {oid} of budget {bid} is terminal-proven "
                                     "but its tracked order is not resolved")
        if st in _NOT_SENT_OR_REJECTED and o is not None and (
                o.state is not OrderState.RESOLVED or o.filled_qty != ZERO):
            raise DecisionInputError(f"member {oid} of budget {bid} is "
                                     f"{st.value} but has a live or filled order")


@dataclass(frozen=True)
class PortfolioSnapshot:
    """One accepted decision snapshot plus this process's ledger state.

    equity (E) > 0; cash (C) and cash_baseline (C0) are finite and may be
    negative (inherited margin). Every budget's symbol must be a position."""

    equity: Decimal
    cash: Decimal
    cash_baseline: Decimal
    positions: Tuple[SymbolPosition, ...]
    budgets: Tuple[BudgetHold, ...] = ()
    evidence: ActivationEvidence = field(default_factory=ActivationEvidence)

    def __post_init__(self):
        e = to_decimal(self.equity, "equity", minimum=ZERO)
        if e <= 0:
            raise DecisionInputError("equity must be > 0")
        object.__setattr__(self, "equity", e)
        object.__setattr__(self, "cash", to_decimal(self.cash, "cash"))
        object.__setattr__(self, "cash_baseline",
                           to_decimal(self.cash_baseline, "cash_baseline"))
        positions = tuple(self.positions)
        budgets = tuple(self.budgets)
        if not isinstance(self.evidence, ActivationEvidence):
            raise DecisionInputError("evidence must be ActivationEvidence")
        syms = [p.symbol for p in positions]
        if len(set(syms)) != len(syms):
            raise DecisionInputError("duplicate position symbol")
        ids = [b.budget_id for b in budgets]
        if len(set(ids)) != len(ids):
            raise DecisionInputError("duplicate budget_id")
        by_id = {b.budget_id: b for b in budgets}
        for b in budgets:
            if b.symbol not in syms:
                raise DecisionInputError(f"budget {b.budget_id} symbol has no position")
        linked: Dict[str, list] = {b.budget_id: [] for b in budgets}
        for p in positions:
            for o in p.orders:
                if o.budget_id is None:
                    continue
                b = by_id.get(o.budget_id)
                if b is None or b.symbol != p.symbol or b.side is not o.side:
                    raise DecisionInputError(
                        f"order {o.order_id} references an unknown or mismatched budget")
                linked[o.budget_id].append(o)
        seen_members = set()
        for b in budgets:
            _validate_budget_lifecycle(b, linked[b.budget_id])
            for m in b.members:
                if m.order_id in seen_members:
                    raise DecisionInputError(f"member {m.order_id} is in two budgets")
                seen_members.add(m.order_id)
        object.__setattr__(self, "positions", positions)
        object.__setattr__(self, "budgets", budgets)

    def position(self, symbol: str) -> SymbolPosition:
        for p in self.positions:
            if p.symbol == symbol:
                return p
        raise DecisionInputError(f"no position entry for {symbol!r}")


@dataclass(frozen=True)
class SymbolCommitments:
    upper_held: Decimal         # Hhi
    lower_held: Decimal         # Hlo
    open_buy: Decimal           # PBr (shares): open non-budget BUY remainders + BUY budget holds
    open_sell: Decimal          # PSr (shares): open non-budget SELL remainders + SELL budget holds


def _member_fill(snapshot: PortfolioSnapshot, budget: BudgetHold) -> Decimal:
    pos = snapshot.position(budget.symbol)
    return sum((o.filled_qty for o in pos.orders if o.budget_id == budget.budget_id), ZERO)


def _budget_share_hold(snapshot: PortfolioSnapshot, budget: BudgetHold) -> Decimal:
    if budget.status is BudgetStatus.RELEASED:
        return ZERO
    if budget.status is BudgetStatus.UNCERTAIN:
        return budget.reserved_qty
    filled = _member_fill(snapshot, budget)
    if filled > budget.reserved_qty:
        raise DecisionInputError(f"budget {budget.budget_id} fills exceed its reservation")
    return budget.reserved_qty - filled


def _budget_cash_hold(snapshot: PortfolioSnapshot, budget: BudgetHold) -> Decimal:
    if budget.side is not OrderSide.BUY or budget.status is BudgetStatus.RELEASED:
        return ZERO
    if budget.status is BudgetStatus.UNCERTAIN:
        return budget.reserved_notional
    pos = snapshot.position(budget.symbol)
    consumed = sum((buy_consumed_notional(o) for o in pos.orders
                    if o.budget_id == budget.budget_id), ZERO)
    if consumed > budget.reserved_notional:
        raise DecisionInputError(f"budget {budget.budget_id} consumption exceeds its notional")
    return budget.reserved_notional - consumed


def symbol_commitments(snapshot: PortfolioSnapshot, symbol: str) -> SymbolCommitments:
    pos = snapshot.position(symbol)
    hb = held_bounds(pos)
    pbr = psr = ZERO
    for o in pos.orders:
        if o.budget_id is not None:
            continue                               # held by its budget instead
        if o.side is OrderSide.BUY:
            pbr += o.open_remaining
        else:
            psr += o.open_remaining
    for b in snapshot.budgets:
        if b.symbol != symbol:
            continue
        hold = _budget_share_hold(snapshot, b)
        if b.side is OrderSide.BUY:
            pbr += hold
        else:
            psr += hold
    return SymbolCommitments(hb.upper, hb.lower, pbr, psr)


def projected_gross(snapshot: PortfolioSnapshot) -> Decimal:
    """G = sum over symbols of (Hhi + PBr) x mark."""
    total = ZERO
    for p in snapshot.positions:
        c = symbol_commitments(snapshot, p.symbol)
        total += (c.upper_held + c.open_buy) * p.mark
    return total


def slots_used(snapshot: PortfolioSnapshot) -> int:
    """N = #{s : Hhi_s > 0 or PBr_s > 0} (Hhi: carried fills occupy a slot)."""
    n = 0
    for p in snapshot.positions:
        c = symbol_commitments(snapshot, p.symbol)
        if c.upper_held > 0 or c.open_buy > 0:
            n += 1
    return n


def has_unpriceable_buy(snapshot: PortfolioSnapshot) -> bool:
    """O9: an open/absent non-budget BUY without a finite limit, or any BUY
    whose fill notional cannot be bounded."""
    for p in snapshot.positions:
        for o in p.orders:
            if o.side is not OrderSide.BUY:
                continue
            if o.state is not OrderState.RESOLVED and o.budget_id is None \
                    and (o.limit_price is None or o.limit_price <= 0):
                return True
            try:
                buy_consumed_notional(o)
            except UnpriceableCommitment:
                return True
    return False


def cash_headroom(snapshot: PortfolioSnapshot) -> Decimal:
    """CH = min(C, Cproj) - open non-budget BUY remainder x limit - BUY budget
    holds, with Cproj = C0 - sum of BUY consumed notional. SELL proceeds are
    never credited here. Raises UnpriceableCommitment if unbounded."""
    consumed = ZERO
    commitments = ZERO
    for p in snapshot.positions:
        for o in p.orders:
            if o.side is not OrderSide.BUY:
                continue
            consumed += buy_consumed_notional(o)
            if o.budget_id is None and o.open_remaining > 0:
                if o.limit_price is None or o.limit_price <= 0:
                    raise UnpriceableCommitment(f"{o.order_id}: open BUY without a limit")
                commitments += o.open_remaining * o.limit_price
    for b in snapshot.budgets:
        commitments += _budget_cash_hold(snapshot, b)
    cproj = snapshot.cash_baseline - consumed
    return min(snapshot.cash, cproj) - commitments


class PortfolioAction(Enum):
    BUY = "buy"
    SELL = "sell"
    NONE = "none"           # no order needed (within threshold / nothing to do)
    REFUSE = "refuse"       # an order may be wanted but a rule or gate refuses it


@dataclass(frozen=True)
class PortfolioDecision:
    action: PortfolioAction
    symbol: str
    quantity: Decimal
    reason: str
    binding: Optional[str] = None
    full_close_order: bool = False


def _refuse(symbol: str, reason: str) -> PortfolioDecision:
    return PortfolioDecision(PortfolioAction.REFUSE, symbol, ZERO, reason)


def _none(symbol: str, reason: str) -> PortfolioDecision:
    return PortfolioDecision(PortfolioAction.NONE, symbol, ZERO, reason)


def decide_buy(policy: AllocationPolicy, snapshot: PortfolioSnapshot, symbol: str,
               target_weight, atr, limit_price, cb_mult,
               rule: QuantityRule = QuantityRule()) -> PortfolioDecision:
    """BUY (open or increase), v4 4.7 with Hhi and the v5 cash headroom.

    q = floor_increment(min(gap, risk, cap, exposure, cash)). Refuses on any
    unestablished activation evidence, an unpriceable BUY (O9), an outstanding
    SELL on the symbol, slots, or a quantity below the minimums."""
    missing = snapshot.evidence.missing_for_admission()
    if missing:
        return _refuse(symbol, "gate:" + ",".join(missing))
    t = to_decimal(target_weight, "target_weight", minimum=ZERO, maximum=ONE)
    a = to_decimal(atr, "atr", minimum=ZERO)
    l0 = to_decimal(limit_price, "limit_price", minimum=ZERO)
    if a <= 0 or l0 <= 0:
        raise DecisionInputError("atr and limit_price must be > 0")
    cap = policy.position_cap(cb_mult)
    t = min(t, cap)
    if has_unpriceable_buy(snapshot):
        return _refuse(symbol, "O9_unpriceable_buy_present")
    pos = snapshot.position(symbol)
    c = symbol_commitments(snapshot, symbol)
    if c.open_sell > 0:
        return _refuse(symbol, "one_direction_in_flight:sell_outstanding")
    E, p = snapshot.equity, pos.mark
    new_position = c.upper_held == 0 and c.open_buy == 0
    w = (c.upper_held + c.open_buy - c.open_sell) * p / E
    if not new_position and abs(t - w) <= policy.rebalance_threshold:
        return _none(symbol, "within_threshold")
    if t <= w:
        return _none(symbol, "at_or_above_target")
    if new_position and slots_used(snapshot) >= policy.max_concurrent:
        return _refuse(symbol, "max_concurrent")
    ch = cash_headroom(snapshot)
    if ch < policy.min_position_dollars:
        return _refuse(symbol, "cash_headroom_below_minimum")
    stop = p - 2 * a
    G = projected_gross(snapshot)
    held = c.upper_held + c.open_buy
    candidates = {
        "target_gap": (t * E - held * p) / p,
        "risk_size": E * policy.max_risk_per_trade / (p - stop),
        "position_cap": (cap * E - held * p) / p,
        "exposure": (policy.max_exposure * E - G) / p,
        "cash": ch / l0,
    }
    binding = min(candidates, key=lambda k: candidates[k])
    q = floor_increment(min(candidates.values()), rule.increment)
    if q <= 0:
        return PortfolioDecision(PortfolioAction.REFUSE, symbol, ZERO,
                                 "no_headroom", binding)
    if q < rule.min_order_qty:
        return PortfolioDecision(PortfolioAction.REFUSE, symbol, ZERO,
                                 "below_min_order_qty", binding)
    if q * p < policy.min_position_dollars:
        return PortfolioDecision(PortfolioAction.REFUSE, symbol, ZERO,
                                 "below_min_position_dollars", binding)
    if G + q * p > policy.max_leverage * E:       # invariant; max_exposure <= 1 binds first
        return PortfolioDecision(PortfolioAction.REFUSE, symbol, ZERO,
                                 "leverage_invariant", binding)
    return PortfolioDecision(PortfolioAction.BUY, symbol, q, "approved", binding)


def decide_reduction(policy: AllocationPolicy, snapshot: PortfolioSnapshot, symbol: str,
                     target_weight, rule: QuantityRule = QuantityRule()) -> PortfolioDecision:
    """REDUCTION, v4 4.9 / v3 4.9 with Hlo and pending-SELL residual excess.

    Inactive unless evidence.reductions_enabled (O11/D4) and the admission
    evidence is established. Never sized by a risk formula; never above
    available held quantity; positive targets are never full closes."""
    if not snapshot.evidence.reductions_enabled:
        return _refuse(symbol, "gate:O11_reductions_inactive")
    missing = snapshot.evidence.missing_for_admission()
    if missing:
        return _refuse(symbol, "gate:" + ",".join(missing))
    t = to_decimal(target_weight, "target_weight", minimum=ZERO, maximum=ONE)
    pos = snapshot.position(symbol)
    c = symbol_commitments(snapshot, symbol)
    if c.open_buy > 0:
        return _none(symbol, "one_direction_in_flight:buy_outstanding")
    ah = c.lower_held - c.open_sell
    if ah < 0:
        return _refuse(symbol, "inconsistent_state:pending_sells_exceed_lower_bound")
    if ah == 0:
        return _none(symbol, "nothing_available")
    E, p = snapshot.equity, pos.mark
    if t == 0:
        q = floor_increment(ah, rule.increment)
        if q <= 0 or q < rule.min_order_qty:
            return _none(symbol, "zero_target_residual")
        return PortfolioDecision(PortfolioAction.SELL, symbol, q, "zero_target",
                                 full_close_order=(q == ah))
    if ah * p / E - t <= policy.rebalance_threshold:
        return _none(symbol, "within_threshold")
    rx = ah - t * E / p
    q = floor_increment(min(rx, ah), rule.increment)
    if q <= 0:
        return _none(symbol, "no_residual_excess")
    if q < rule.min_order_qty or q * p < policy.min_position_dollars:
        return _refuse(symbol, "below_minimum")
    return PortfolioDecision(PortfolioAction.SELL, symbol, q, "approved")
