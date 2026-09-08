"""
quantity_policy.py

Venue order-quantity admissibility (R2-B3c).

WHAT THIS OWNS. One question: is this order quantity large enough for the
venue to accept? That is a broker ADMISSIBILITY rule -- a property of the
listing, not of the market or the clock -- so it lives apart from the two
policy modules it sits beside:

  * `core/spread_policy.py`   owns execution-market WIDTH.
  * `core/data_freshness.py`  owns TEMPORAL validity.
  * this module               owns venue quantity ADMISSIBILITY.

Mixing them would put broker-specific listing metadata inside a module whose
every other rule is about markets or clocks.

WHAT THIS DOES NOT OWN. Position SIZING is `RiskManager`'s
(`calculate_position_size`, `min_position_dollars`); this module never
proposes a quantity, only judges one. Nothing here rounds, clamps or
adjusts: an inadmissible quantity is REFUSED for new exposure rather than
silently grown into an admissible one, because growing it would manufacture
exposure nobody sized.

THE GAP THIS CLOSES. R2-B3a made the retry quantity the broker-confirmed
remainder, which is correct but unbounded below: a near-complete fill leaves
a remainder that can fall under the venue minimum, and the broker would
reject the retry at submission. Measured on 2026-09-08, a remainder becomes
inadmissible only after a fill above ~99% of the order, so the practical
consequence is a rejected order rather than a bad position -- a correctness
and observability defect, not a capital hazard. The INITIAL order was
protected only INCIDENTALLY, by `min_position_dollars: 100` giving roughly
100x quantity headroom over every configured pair; that headroom is a dollar
constraint and shrinks as price rises (it reaches 1x for SOL/USD around
$10,400). B3c replaces the coincidence with the venue's own rule.

RUNTIME MINIMUMS ARE METADATA-DERIVED, NEVER HARDCODED. The values observed
on 2026-09-08 --

    BTC/USD  min_order_size ~1.2593e-05
    ETH/USD  min_order_size ~4.00272e-04
    SOL/USD  min_order_size ~9.594166e-03

-- appear in this repository only as test fixtures and documentation. A
hardcoded table would silently diverge from the venue the first time Alpaca
changed a listing, and an unconfigured pair would inherit a number chosen
for a different asset. The rule always comes from
`AlpacaClient.get_asset_quantity_rules`.

A LIMIT ON WHAT CAN BE CLAIMED. `alpaca.trading.models.Asset` DECLARES
`min_order_size`, `min_trade_increment` and `price_increment` but does not
document any of them -- its `Attributes:` docstring stops at
`fractionable` -- and the SDK performs no request-side quantity validation.
So the semantics used here rest on the field names plus observed values, and
Alpaca's server-side enforcement was NOT verified (doing so would require
submitting an order). The contract is therefore treated as the plain reading
of `min_order_size`: the smallest quantity the venue will accept for a
qty-based order.

MIN_TRADE_INCREMENT IS DELIBERATELY NOT ENFORCED -- see
`QuantityRules.min_trade_increment`.
"""
from __future__ import annotations

import math
from typing import Any, Mapping, NamedTuple, Optional

__all__ = [
    "QuantityPolicyError",
    "QuantityRules",
    "QuantityAssessment",
    "validate_min_order_size",
    "quantity_rules_from_asset",
    "assess_quantity",
]


class QuantityPolicyError(ValueError):
    """
    The venue quantity rules for a symbol are missing or unusable.

    Subclasses ValueError so it reads as the metadata fault it is.

    Raised for RULES-SHAPE problems -- absent metadata, a malformed
    `min_order_size`. It is deliberately NOT raised for a quantity that is
    merely too small: `assess_quantity` RETURNS an inadmissible assessment
    for that, exactly as `spread_policy.assess_spread` returns an
    unacceptable one for a wide book. The two conditions demand different
    operator actions -- "the broker told us something impossible" versus
    "this remainder is dust" -- and collapsing them would make the
    distinction invisible to a caller that has to react differently.
    """


class QuantityRules(NamedTuple):
    """
    The venue quantity rules for one symbol, validated.

    `min_order_size` is the enforced rule.

    `min_trade_increment` is carried for PROVENANCE ONLY and is deliberately
    NOT ENFORCED anywhere in R2-B3c. Three reasons, in order of weight:

      1. NON-BINDING. Every configured crypto pair reports 1e-09, and every
         realistic quantity is an exact multiple of that -- verified in both
         float and Decimal. There is nothing for a check to catch.
      2. A FLOAT TRAP. `min_order_size / min_trade_increment` is an exact
         integer in DECIMAL for all three pairs, but `float.is_integer()`
         returns False for BTC/USD (12593) and SOL/USD (9594166). A naive
         `qty % incr == 0` or `(qty / incr).is_integer()` would therefore
         REFUSE the very quantity the venue defines as its minimum. The
         obvious implementation is the dangerous one.
      3. UNDOCUMENTED SEMANTICS. The SDK does not say whether the increment
         constrains order quantity, and that was not verified against the
         broker.

    Any future increment enforcement must use decimal-safe arithmetic and
    rest on authoritative broker semantics, not on the field name.
    """
    symbol: str
    #: Smallest quantity the venue accepts for a qty-based order. Enforced.
    min_order_size: float
    #: Provenance only. NEVER enforced -- see the class docstring.
    min_trade_increment: Optional[float] = None


class QuantityAssessment(NamedTuple):
    """
    The admissibility verdict for one quantity, plus the evidence.

    Returned rather than raised for the too-small case, because that is a
    policy outcome a caller turns into a refusal (BUY) or a dust warning
    (SELL). `admissible` is the verdict; the rest is why.
    """
    symbol: str
    qty: float
    min_order_size: float
    admissible: bool


def validate_min_order_size(value: object, *, key: str) -> float:
    """
    Validate one venue minimum: a positive, finite quantity.

    Contract deliberately mirrors `spread_policy.validate_spread_max_bps` and
    `data_freshness.validate_quote_max_age_seconds`: a positive finite real
    number, int or float, fractional allowed, bool excluded, strings not
    parsed. Nothing is coerced, clamped or rounded -- a minimum nobody chose
    is worse than one that refuses to load.

    Fractional values are not merely allowed but expected: every observed
    crypto minimum is fractional.

    Args:
        value: Raw metadata value.
        key:   Fully-qualified source, for the message.

    Returns:
        The validated minimum as a float.

    Raises:
        QuantityPolicyError: not a positive finite real number.
    """
    # bool is an int subclass, so True would become a minimum of 1.0 unit --
    # far above every real crypto minimum, refusing essentially every order.
    if isinstance(value, bool):
        raise QuantityPolicyError(
            f"{key} must be a positive quantity, got the boolean {value!r}. "
            f"A bool would silently become a minimum of 1.0 (True) or 0.0 "
            f"(False)."
        )
    if not isinstance(value, (int, float)):
        raise QuantityPolicyError(
            f"{key} must be a positive quantity, got {value!r} of type "
            f"{type(value).__name__}. Strings are not parsed: a venue "
            f"minimum that depended on string coercion could differ between "
            f"metadata sources."
        )
    qty = float(value)
    if math.isnan(qty):
        raise QuantityPolicyError(
            f"{key} must be a positive quantity, got NaN. Every comparison "
            f"against NaN is False, so a NaN minimum would refuse every "
            f"order while looking configured."
        )
    if math.isinf(qty):
        raise QuantityPolicyError(
            f"{key} must be finite, got {value!r}. An infinite minimum would "
            f"refuse every order."
        )
    if qty <= 0.0:
        raise QuantityPolicyError(
            f"{key} must be > 0, got {value!r}. A minimum of zero or less "
            f"is not a constraint the venue could have meant."
        )
    return qty


def quantity_rules_from_asset(
    asset: Mapping[str, Any],
    *,
    symbol: str,
) -> QuantityRules:
    """
    Build validated rules from one asset-metadata mapping.

    Pure: it reads the mapping it is given and returns rules or raises. It
    performs no I/O -- acquisition is `AlpacaClient`'s job, so this stays
    testable with a plain dict and no client.

    `min_order_size` is MANDATORY. Absent metadata is refused rather than
    defaulted: a symbol whose minimum is unknown cannot be judged, and
    guessing one would either invent a constraint or disable the check.

    `min_trade_increment` is optional and validated only if present, purely
    so a malformed value is visible in logs. It is never enforced.

    Args:
        asset:  Mapping with at least `min_order_size`, as returned by
                `AlpacaClient.get_asset_quantity_rules`.
        symbol: Ticker, for the rules and the messages.

    Returns:
        QuantityRules.

    Raises:
        QuantityPolicyError: not a mapping, or `min_order_size` absent or
                             malformed.
    """
    label = str(symbol).strip()
    if not label:
        raise QuantityPolicyError(
            "quantity rules cannot be attributed to an empty symbol."
        )
    if not isinstance(asset, Mapping):
        raise QuantityPolicyError(
            f"{label}: asset metadata must be a mapping, got "
            f"{type(asset).__name__}."
        )
    if "min_order_size" not in asset or asset["min_order_size"] is None:
        raise QuantityPolicyError(
            f"{label}: asset metadata reports no min_order_size, so the "
            f"venue minimum is UNKNOWN. Refused rather than defaulted -- a "
            f"guessed minimum would either invent a constraint or disable "
            f"the check, and another pair's minimum is not this pair's."
        )
    minimum = validate_min_order_size(
        asset["min_order_size"], key=f"{label}.min_order_size")

    increment: Optional[float] = None
    raw_incr = asset.get("min_trade_increment")
    if raw_incr is not None:
        try:
            increment = validate_min_order_size(
                raw_incr, key=f"{label}.min_trade_increment")
        except QuantityPolicyError:
            # Provenance only, and never enforced, so a malformed increment
            # must not disable an otherwise usable minimum. Recorded as
            # unknown instead.
            increment = None

    return QuantityRules(symbol=label, min_order_size=minimum,
                         min_trade_increment=increment)


def assess_quantity(
    qty: object,
    *,
    symbol: str,
    rules: Optional[QuantityRules],
) -> QuantityAssessment:
    """
    Judge one order quantity against the venue minimum.

    The comparison is `qty >= min_order_size`, INCLUSIVE and EXACT:

      * inclusive, because the minimum is the smallest quantity the venue
        accepts, not the largest it refuses. A quantity exactly equal to the
        minimum must pass.
      * exact, with NO epsilon. Every observed minimum round-trips through
        `float(str(m)) == m`, so equality is well-behaved at the boundary,
        and a tolerance would either admit sub-minimum quantities or refuse
        the exact minimum.

    Nothing is rounded. `min_trade_increment` is not consulted.

    A quantity that is not a positive finite number is INADMISSIBLE rather
    than an error: it can only arrive from a broker read or a sizing bug, and
    the safe response at an order boundary is to refuse, not to raise past a
    caller that may swallow it.

    Args:
        qty:    Proposed order quantity.
        symbol: Ticker, for the assessment.
        rules:  Validated rules. None means the venue minimum is unknown.

    Returns:
        QuantityAssessment.

    Raises:
        QuantityPolicyError: *rules* is None -- admissibility cannot be
                             established, which is a metadata fault rather
                             than a quantity outcome.
    """
    label = str(symbol).strip()
    if rules is None:
        raise QuantityPolicyError(
            f"{label or '<unknown>'}: no venue quantity rules available, so "
            f"admissibility cannot be established."
        )

    # Type is checked BEFORE coercion. `float("0.5")` succeeds, so relying
    # on the conversion alone would admit a string quantity -- a caller bug
    # that must fail closed at an order boundary rather than be silently
    # parsed. bool is excluded for the usual int-subclass reason.
    if isinstance(qty, bool) or not isinstance(qty, (int, float)):
        quantity = float("nan")
        usable = False
    else:
        quantity = float(qty)
        usable = math.isfinite(quantity) and quantity > 0.0

    # Phrased as "does it reach the minimum?" so a NaN quantity lands on the
    # INADMISSIBLE side: every comparison against NaN is False.
    admissible = bool(usable and quantity >= rules.min_order_size)

    return QuantityAssessment(
        symbol=label,
        qty=quantity,
        min_order_size=rules.min_order_size,
        admissible=admissible,
    )
