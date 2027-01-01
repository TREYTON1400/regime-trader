"""
order_intent.py

Broker-order intent identity (audit F17-2).

WHAT THIS OWNS. One question: what is the stable name of ONE INTENDED BROKER
ORDER? That name is what a later step can correlate an ambiguous submission
against, so it must exist before any reconciliation can be designed. This
module is PURE -- no I/O, no broker calls, no filesystem, no global mutable
state, no clock, no randomness -- and at F17-2 it is UNUSED BY PRODUCTION.

THE GRANULARITY, WHICH IS THE WHOLE POINT. The identity sits strictly
between two things that already exist:

  * FINER THAN `trade_id`. One logical trade may legitimately span several
    broker orders -- R2-B3b submits a bounded retry under the SAME
    `trade_id`, and `OrderRecord.alpaca_order_id` is a single slot that the
    retry OVERWRITES. So `trade_id` cannot name a broker order.
  * COARSER THAN A TRANSPORT ATTEMPT. Every transport retry of the SAME
    intended order must carry the SAME identity, or the identity would be
    useless for correlation: a per-attempt name guarantees that a resubmit
    looks like a different order, which is precisely the confusion F17
    exists to remove.

WHAT THIS IS NOT. A CORRELATION IDENTITY ONLY. It is emphatically NOT an
idempotency key, and nothing here depends on Alpaca's duplicate-
`client_order_id` semantics, which are UNDOCUMENTED and were deliberately
NOT tested during the F17 paper probe. Submitting the same identity twice is
not made safe by this module and must never be attempted on that basis. What
the F17 probe DID establish, on paper, is narrower and sufficient: a
caller-supplied `client_order_id` is accepted and returned unchanged, an
order is retrievable by it, and an absent one yields HTTP 404 with Alpaca
code 40410000.

WHAT THIS DOES NOT OWN.

  * LIFECYCLE AND STATE. Nothing here allocates, remembers or advances an
    ordinal. There is deliberately NO global counter and NO registry: a
    counter would be exactly the mutable global state that makes a pure
    module untestable, and it would silently reuse identities across a
    restart. Ordinal allocation and durability belong to F17-3's journal.
  * TRADE-ID MINTING. `OrderExecutor._generate_trade_id` keeps that job.
    Generating one here would put randomness inside a module whose entire
    contract is determinism.
  * SUBMISSION. Nothing here builds, sends or names an Alpaca request. No
    production caller invokes this module at F17-2.

WHY THE ENCODER VALIDATES AGAIN. `OrderIntent` is a `NamedTuple`, so a
caller can bypass `new_intent` and construct one directly with any values at
all. `encode_client_order_id` therefore re-validates from scratch rather
than trusting the tuple it is handed. The consequence that matters: an
untrusted or malformed string cannot become a `client_order_id`, regardless
of how the intent object reached the encoder.
"""
from __future__ import annotations

import re
import uuid
from enum import Enum
from typing import NamedTuple

__all__ = [
    "OrderIntentError",
    "IntentKind",
    "OrderIntent",
    "new_intent",
    "encode_client_order_id",
    "CLIENT_ORDER_ID_SCHEMA",
    "CLIENT_ORDER_ID_MAX_LENGTH",
    "CLIENT_ORDER_ID_PATTERN",
    "MAX_ORDINAL",
]


class OrderIntentError(ValueError):
    """
    An order-intent identity could not be formed from the given inputs.

    Subclasses ValueError so it reads as the input fault it is.

    Raised for every invalid construction and every invalid encode. There is
    deliberately no "returned verdict" variant here, unlike
    `quantity_policy.assess_quantity`: a malformed identity is not a policy
    outcome a caller can act on, it is a programming or provenance error,
    and continuing with a degraded identity would defeat the purpose of
    having one.
    """


# ---------------------------------------------------------------------------
# Encoding constants
# ---------------------------------------------------------------------------

#: Schema version prefix. Present so the shape can change later without an
#: old and a new identity being mistaken for one another -- a bare
#: `<uuid>-<kind>-<ordinal>` would be indistinguishable from a future
#: variant. Bump this, never redefine `rt1` in place.
CLIENT_ORDER_ID_SCHEMA: str = "rt1"

#: Alpaca documents `client_order_id` as "<= 128 characters". Enforced here
#: as a hard ceiling rather than assumed from the shape.
CLIENT_ORDER_ID_MAX_LENGTH: int = 128

#: The conservative character set. Alpaca documents the LENGTH bound but no
#: character constraints, and the F17 paper probe exercised only lowercase
#: alphanumerics and hyphens -- so nothing else is permitted. This is why no
#: symbol is embedded: `BTC/USD` carries a slash, and a raw slash in an
#: identifier interpolated into a URL path is the exact shape of audit F13's
#: defect (`GET /v2/positions/BTC/USD` producing a bare 404). Symbol, side,
#: quantity and price belong in the journal, never in the identity string.
CLIENT_ORDER_ID_PATTERN: "re.Pattern[str]" = re.compile(r"^[a-z0-9-]+$")

#: Upper bound on an ordinal. Not a venue rule and not a trading limit: it
#: makes the encoded length PROVABLY bounded instead of merely implausible,
#: and an ordinal beyond it indicates a runaway allocation loop rather than
#: a real sequence of broker orders. Six digits keeps the longest possible
#: encoding at 46 characters, far inside the 128 ceiling.
MAX_ORDINAL: int = 999_999


class IntentKind(Enum):
    """
    The kind of broker order an intent names.

    The VALUE is the token that appears in the encoded `client_order_id`, so
    every value is short, lowercase and stable.

    WHAT A RENAME IS AND IS NOT SAFE FOR -- the distinction matters, and is
    conditional rather than absolute:

      * ENCODED IDENTITY. Stability depends on the enum VALUE, never on the
        member name. Renaming a member while leaving its value unchanged
        does not alter any encoded `client_order_id`.
      * DURABLE JOURNAL. Such a rename is compatible with F17-3's records
        ONLY IF that journal persists `kind.value`. If it were ever to
        persist `kind.name` or `str(kind)`, a rename would break
        reconstruction -- see `OrderIntent` for the required fields.

    Changing a VALUE is identity-breaking in both senses: it would rewrite
    the identity of orders that may already exist at the broker and
    invalidate stored records, so it requires schema/migration review (see
    `CLIENT_ORDER_ID_SCHEMA`).

    The kinds mirror the eight `submit_order` call sites the F17 audit
    mapped, so every submission path has exactly one kind available to it
    and none has to borrow another's.
    """

    #: Initial entry order -- `OrderExecutor.submit_order`.
    ENTRY = "en"
    #: Bracket parent -- `OrderExecutor.submit_bracket_order`.
    BRACKET = "br"
    #: Position close -- `OrderExecutor.close_position`.
    CLOSE = "cl"
    #: R2-B3b bounded BUY retry -- `_submit_bounded_retry`. A GENUINELY NEW
    #: broker order under an existing `trade_id`, which is the case that
    #: makes `trade_id` alone insufficient.
    BOUNDED_BUY_RETRY = "bq"
    #: Market retry after a timed-out limit -- `_submit_market_retry`.
    MARKET_RETRY = "mr"
    #: Backward-compat market order -- `submit_market_order`.
    MARKET = "mo"
    #: Backward-compat limit order -- `submit_limit_order`.
    LIMIT = "lo"
    #: One leg of a rebalance batch -- `execute_rebalance`. Legs are
    #: distinguished by ORDINAL; the caller owns deriving a deterministic
    #: leg index (this module imposes no ordering).
    #: F12 S4: also the initial attempt of a bounded reduction --
    #: `OrderExecutor.submit_reduction` accepts exactly ordinal 1 (`rb/1`); its
    #: one possible retry is `MARKET_RETRY/1` under the same trade_id. The
    #: token, value and encoding are unchanged.
    REBALANCE_LEG = "rb"


class OrderIntent(NamedTuple):
    """
    The identity of one intended broker order.

    Immutable, comparable and hashable, matching the value-object pattern
    used by `QuantityRules`, `SpreadPolicy` and `_RetryPlan`. Immutability is
    the property that matters: an identity that could be mutated after an
    order was submitted under it would be worse than no identity at all.

    IT IS NOT TRIVIALLY SERIALISABLE, AND F17-3 MUST NOT ASSUME OTHERWISE.
    The `kind` field holds an `IntentKind` MEMBER, not a scalar, so neither
    `tuple(intent)` nor `intent._asdict()` is directly JSON-encodable --
    `json.dumps` raises `TypeError: Object of type IntentKind is not JSON
    serializable` on both. To persist an intent durably, F17-3 must
    explicitly serialise at least:

        trade_id      the canonical uuid text, as held here
        kind.value    the token, NEVER `kind.name` or `str(kind)`
        ordinal       the int
        schema        the identity schema/version its journal format needs

    and reconstruction must explicitly map `kind.value -> IntentKind(...)`.
    No serialiser is provided here: F17-2 is an identity, not a format, and
    inventing a wire format before the journal exists would fix the wrong
    decision first.

    `trade_id` is held in the repository's own canonical form -- the text of
    a `uuid4`, exactly as `OrderExecutor._generate_trade_id` produces it --
    rather than a re-spelled or hex-stripped variant, so a log line here
    matches a log line there without transformation.

    Construct via `new_intent`, which validates. Direct construction is
    possible (NamedTuple), which is why `encode_client_order_id` validates
    independently.
    """

    #: Canonical `uuid4` text, e.g. "81753ae0-5dbc-4db3-97f9-1769a59f0b61".
    trade_id: str
    #: Which broker order under that trade.
    kind: IntentKind
    #: 1-based position within `(trade_id, kind)`. NOT a transport counter.
    ordinal: int


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def _validate_trade_id(trade_id: object) -> uuid.UUID:
    """
    Parse *trade_id* as the repository's canonical trade identifier.

    PARSED, NOT MUNGED. `OrderExecutor._generate_trade_id` returns
    `str(uuid.uuid4())`, so the valid input is canonical lowercase
    hyphenated UUID text. This validates by PARSING and then requiring the
    input to be exactly the canonical spelling of what it parsed. Two
    consequences, both deliberate:

      * No characters are ever stripped or lowercased. Silently repairing an
        identifier would let two different inputs produce one identity, and
        the caller would never learn its provenance was wrong.
      * Non-canonical spellings that `uuid.UUID` happens to accept -- braced
        `{...}`, `urn:uuid:...`, uppercase, or the 32-character unhyphenated
        form -- are REFUSED rather than normalised, because accepting them
        would mean two distinguishable trade_id strings mapping onto the
        same broker-order identity.

    Returns the parsed UUID, whose `.hex` is a 32-character lowercase
    `[0-9a-f]` string -- the full 128 bits, so collision resistance is
    exactly that of the underlying uuid4.
    """
    if isinstance(trade_id, bool) or not isinstance(trade_id, str):
        raise OrderIntentError(
            f"trade_id must be canonical uuid text, got {trade_id!r} of type "
            f"{type(trade_id).__name__}. Non-string identifiers are not "
            f"coerced: an identity built from a coerced value would not "
            f"match the trade_id recorded elsewhere."
        )
    if not trade_id:
        raise OrderIntentError(
            "trade_id must be canonical uuid text, got an empty string. An "
            "empty identifier would encode to a well-formed but meaningless "
            "client_order_id that correlates to nothing."
        )

    try:
        parsed = uuid.UUID(trade_id)
    except (ValueError, AttributeError, TypeError) as exc:
        raise OrderIntentError(
            f"trade_id must be canonical uuid text, got {trade_id!r}, which "
            f"is not a parseable UUID ({exc}). It is refused rather than "
            f"sanitised -- see _validate_trade_id."
        ) from exc

    if str(parsed) != trade_id:
        raise OrderIntentError(
            f"trade_id must be the CANONICAL spelling of its UUID. Got "
            f"{trade_id!r}, whose canonical form is {str(parsed)!r}. "
            f"Non-canonical spellings (uppercase, braced, urn:, or "
            f"unhyphenated) are refused rather than normalised, so two "
            f"distinguishable trade_id strings can never collapse onto one "
            f"broker-order identity."
        )

    return parsed


def _validate_kind(kind: object) -> IntentKind:
    """
    Require an `IntentKind` member.

    A bare string is refused even when it matches a member value: accepting
    `"en"` would make the token an informal second API, and a typo in it
    would produce a silently wrong identity instead of an error.
    """
    if not isinstance(kind, IntentKind):
        raise OrderIntentError(
            f"kind must be an IntentKind member, got {kind!r} of type "
            f"{type(kind).__name__}. Raw strings are not accepted: a typo "
            f"would encode a valid-looking identity for the wrong kind of "
            f"broker order."
        )
    return kind


def _validate_ordinal(ordinal: object) -> int:
    """
    Require a 1-based positive integer within `MAX_ORDINAL`.

    `bool` is rejected explicitly and first. `isinstance(True, int)` is True
    in Python, so an unguarded check would accept `True` as the ordinal 1
    and `False` as 0 -- the same trap `quantity_policy` guards against for
    quantities, and here it would quietly alias two different intents.
    """
    if isinstance(ordinal, bool):
        raise OrderIntentError(
            f"ordinal must be a positive int, got the boolean {ordinal!r}. "
            f"A bool would silently become the ordinal 1 (True) or 0 "
            f"(False), aliasing two different broker-order intents."
        )
    if not isinstance(ordinal, int):
        raise OrderIntentError(
            f"ordinal must be a positive int, got {ordinal!r} of type "
            f"{type(ordinal).__name__}. Floats and numeric strings are not "
            f"parsed: 1.0 and '1' must not become the ordinal 1 by "
            f"coercion."
        )
    if ordinal < 1:
        raise OrderIntentError(
            f"ordinal must be >= 1, got {ordinal!r}. Ordinals are 1-based so "
            f"that the first broker order under a trade reads as 1, and so "
            f"that a zero from an uninitialised counter is an error rather "
            f"than a valid identity."
        )
    if ordinal > MAX_ORDINAL:
        raise OrderIntentError(
            f"ordinal must be <= {MAX_ORDINAL}, got {ordinal!r}. The bound "
            f"keeps the encoded client_order_id provably within "
            f"{CLIENT_ORDER_ID_MAX_LENGTH} characters, and an ordinal this "
            f"large indicates a runaway allocation loop rather than a real "
            f"sequence of broker orders."
        )
    return ordinal


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def new_intent(trade_id: str, kind: IntentKind, ordinal: int) -> OrderIntent:
    """
    Build a validated `OrderIntent`.

    The documented constructor. Every argument is validated and nothing is
    coerced; see the `_validate_*` helpers for why each refusal exists.

    ORDINAL IS THE CALLER'S. This function does not allocate, look up or
    advance it. The caller states which broker order under the trade this is
    -- the initial entry is `(ENTRY, 1)`, a B3b bounded retry is
    `(BOUNDED_BUY_RETRY, 1)`, a second one would be `(BOUNDED_BUY_RETRY, 2)`
    -- and durable allocation is F17-3's job.

    Args:
        trade_id: Canonical `uuid4` text, as `_generate_trade_id` produces.
        kind: Which submission path this order belongs to.
        ordinal: 1-based position within `(trade_id, kind)`.

    Returns:
        OrderIntent: the validated identity.

    Raises:
        OrderIntentError: any argument is missing, malformed or unsafe.
    """
    _validate_trade_id(trade_id)
    validated_kind = _validate_kind(kind)
    validated_ordinal = _validate_ordinal(ordinal)
    return OrderIntent(
        trade_id=trade_id, kind=validated_kind, ordinal=validated_ordinal
    )


def encode_client_order_id(intent: OrderIntent) -> str:
    """
    Encode *intent* as a `client_order_id` string.

    Shape: `rt1-<32 hex>-<kind>-<ordinal>`, e.g.
    `rt1-81753ae05dbc4db397f91769a59f0b61-bq-1`.

    The UUID is carried as `.hex` -- 32 lowercase `[0-9a-f]` characters --
    rather than its hyphenated text, for one reason: hyphens are the field
    separator, and a value containing the separator makes the string
    ambiguous to parse. Entropy is unchanged; all 128 bits are present.

    DETERMINISTIC AND PURE. Identical inputs always produce an identical
    string. Nothing here reads a clock, a random source, an environment
    variable or any mutable state, so the same intent encodes the same way
    in this process, in a later process, and in a test.

    RE-VALIDATED FROM SCRATCH. `OrderIntent` is a NamedTuple and can be
    constructed directly, bypassing `new_intent`, so this function trusts
    nothing about the object it is given. It then asserts the finished
    string against `CLIENT_ORDER_ID_PATTERN` and
    `CLIENT_ORDER_ID_MAX_LENGTH` before returning it. Those two final checks
    are unreachable for any input the validators accept -- they exist so
    that a future edit to this encoder cannot emit an out-of-contract
    identifier silently.

    Args:
        intent: The identity to encode. Need not have come from
            `new_intent`.

    Returns:
        str: the `client_order_id`, matching `^[a-z0-9-]+$` and at most
        `CLIENT_ORDER_ID_MAX_LENGTH` characters.

    Raises:
        OrderIntentError: the intent is malformed, or -- defensively -- the
            encoded result would violate the character or length contract.
    """
    if not isinstance(intent, OrderIntent):
        raise OrderIntentError(
            f"intent must be an OrderIntent, got {intent!r} of type "
            f"{type(intent).__name__}."
        )

    parsed = _validate_trade_id(intent.trade_id)
    kind = _validate_kind(intent.kind)
    ordinal = _validate_ordinal(intent.ordinal)

    encoded = f"{CLIENT_ORDER_ID_SCHEMA}-{parsed.hex}-{kind.value}-{ordinal}"

    if not CLIENT_ORDER_ID_PATTERN.match(encoded):
        raise OrderIntentError(
            f"encoded client_order_id {encoded!r} does not match "
            f"{CLIENT_ORDER_ID_PATTERN.pattern}. Reaching this means the "
            f"encoder itself is wrong, not the caller."
        )
    if len(encoded) > CLIENT_ORDER_ID_MAX_LENGTH:
        raise OrderIntentError(
            f"encoded client_order_id is {len(encoded)} characters, over the "
            f"{CLIENT_ORDER_ID_MAX_LENGTH} Alpaca documents. Reaching this "
            f"means the encoder itself is wrong, not the caller."
        )

    return encoded
