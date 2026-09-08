"""
symbol_policy.py

Canonical symbol representation and correlation source-history sizing
(R2-B6).

WHAT THIS OWNS. Two pure questions, both about turning broker-shaped inputs
into evidence the risk layer can compare:

  * WHICH STRING NAMES THIS INSTRUMENT? Alpaca deliberately uses two
    representations, and B6 exists to make that distinction explicit rather
    than to paper over it.
  * HOW MUCH HISTORY MUST BE REQUESTED to obtain a given number of
    COMPARABLE return observations, given that crypto and equities keep
    different calendars?

It sits beside the repository's other pure policy modules and imports no
trading component:

  * `core/spread_policy.py`     owns execution-market WIDTH.
  * `core/data_freshness.py`    owns TEMPORAL validity.
  * `core/quantity_policy.py`   owns venue quantity ADMISSIBILITY.
  * this module                 owns symbol IDENTITY and history SIZING.

ALPACA'S ASSET-VS-PAIR DISTINCTION IS DELIBERATE, NOT LEGACY DATA. This is
the fact the whole module rests on, and it is documented by the venue:

    HELD ASSET      (positions)             BTCUSD, ETHUSD, SOLUSD
    TRADABLE PAIR   (orders, market data)   BTC/USD, ETH/USD, SOL/USD

Alpaca's own support documentation explains that the positions list shows
`BTCUSD` "to denote you hold BTC asset", while an order for `BTC/USD`
expresses "exchanging USD with BTC". One names what you own; the other names
what you trade. `alpaca-py` performs no translation between them --
`Position.symbol` is a bare `str` with no alias and no validator, and
`get_all_positions` is `TypeAdapter(List[Position]).validate_python(...)` --
so the broker's representation arrives in the domain untouched.

The two representations are not interchangeable at either boundary, which is
why a canonical form has to be chosen deliberately:

    GET /v2/positions/BTCUSD    -> {"code":40410000,"message":"position does not exist"}
    GET /v2/positions/BTC/USD   -> bare 404; the slash adds a path segment
                                   (the SDK interpolates the identifier raw)
    crypto bars for "BTCUSD"    -> {"message":"invalid symbol: BTCUSD does not
                                   match ^[A-Z]+x?/[A-Z]+$"}
    crypto bars for "BTC/USD"   -> data

So NO single string works everywhere. Any code path that carries one form
across both boundaries is wrong for one of them.

CANONICAL FORM = THE CONFIGURED TRADABLE PAIR. `broker.crypto_symbols` is
the authority: it defines the universe this bot can actually trade, every
other policy module already keys off it, and market data requires it.

THE MAPPING IS DERIVED, NEVER GUESSED. Going canonical -> broker form is
mechanical (drop the slash). Going the other way is NOT: recovering
`BTC/USD` from `BTCUSD` means deciding where the slash belongs, and
`BTCUSD` could as easily be split `B/TCUSD`. Guessing would silently name a
DIFFERENT instrument -- exactly the hazard `MarketData.get_latest_quote`
already refuses ("guessing between 'BTC/USD', 'BTCUSD' and 'BTC-USD' could
silently return a DIFFERENT instrument's quote, which is worse than a
KeyError"). So the inverse map is built by inverting the configured set,
which makes it EXACT over the tradable universe and undefined outside it.

UNKNOWN SYMBOLS PASS THROUGH UNCHANGED. `AAPL` stays `AAPL`. `DOGEUSD`
stays `DOGEUSD` unless `DOGE/USD` is configured. This preserves the existing
boundary semantics: `MarketData._is_crypto` already returns False for
anything slash-free, `get_latest_bars` already routes those to the equity
endpoint, and a genuinely unusable symbol is already skipped per-pair.

CONSUMERS. This module decides nothing on its own; it is a pure authority
with three boundaries as of R2-B7:

  * `core/risk_manager.py`     correlation evidence (R2-B6)
  * `core/position_tracker.py` position ingest -- broker form -> canonical
                               (R2-B7)
  * `core/order_executor.py`   the SELL-clamp position lookup -- canonical
                               -> broker form (R2-B7)

Multiple immutable mappings derived from the same configured universe are
CONSUMERS, not competing authorities: the rule lives here and only here.

WHAT THIS DOES NOT DO. It performs no I/O, keeps no state, and never
decides whether a symbol is tradable -- only which string names it at a
given boundary.
"""
from __future__ import annotations

import math
from types import MappingProxyType
from typing import Iterable, Mapping, Optional

__all__ = [
    "SymbolPolicyError",
    "EQUITY_SESSIONS_PER_WEEK",
    "CALENDAR_DAYS_PER_WEEK",
    "HOLIDAY_MARGIN_DAYS",
    "EQUITY_SOURCE_MARGIN_BARS",
    "canonical_symbol_map",
    "canonicalize_symbol",
    "broker_symbol",
    "source_bars_required",
]


class SymbolPolicyError(ValueError):
    """
    The configured symbol set cannot yield an unambiguous canonical mapping.

    Subclasses ValueError so it reads as the configuration fault it is.

    Raised only for MAPPING-SHAPE problems -- a non-string entry, a blank
    entry, or two canonical pairs that collapse to the same broker form.
    It is deliberately NOT raised for an unrecognised symbol at lookup time:
    `canonicalize_symbol` returns that symbol unchanged, exactly as
    `spread_policy` distinguishes "no threshold applies" from "this book is
    too wide".
    """


#: NYSE trades five sessions per seven calendar days. Used to convert a
#: required number of equity SESSIONS into the CALENDAR span that contains
#: them -- which is the number of daily bars a 24/7 crypto feed emits over
#: the same stretch. Not a tuned parameter: it is the shape of the week.
EQUITY_SESSIONS_PER_WEEK: int = 5
CALENDAR_DAYS_PER_WEEK: int = 7

#: Extra calendar days requested for crypto to absorb US market holidays,
#: which remove an equity session without removing a crypto bar. NYSE closes
#: ~9 full days a year, so a ~90-day window contains ~2-3; 7 is a little over
#: double that. Deliberately generous: over-requesting costs one larger
#: payload on a call that happens anyway, while under-requesting silently
#: shrinks the statistical sample.
HOLIDAY_MARGIN_DAYS: int = 7

#: The pre-B6 equity margin, preserved exactly. `lookback + 5` was already
#: the equity request and remains correct: 65 bars are 65 sessions, and 61
#: are needed for 60 returns.
EQUITY_SOURCE_MARGIN_BARS: int = 5


def canonical_symbol_map(
    crypto_symbols: Optional[Iterable[str]],
) -> "Mapping[str, str]":
    """
    Build the broker-form -> canonical-form mapping from configured pairs.

    The result is READ-ONLY (`MappingProxyType`), mirroring
    `SpreadPolicy`'s crypto map, so a caller cannot mutate a resolved
    policy after construction.

    Contains, for every configured pair:

      * the BROKER form as key      ("BTCUSD"  -> "BTC/USD")
      * the CANONICAL form as key   ("BTC/USD" -> "BTC/USD")

    The identity entries matter as much as the translations. They mean the
    mapping is a no-op when a symbol already arrives canonical, so the same
    lookup is correct whether the caller is holding a position symbol, a
    signal symbol, or a config symbol -- and it stays correct if Alpaca ever
    starts reporting positions slash-bearing.

    Args:
        crypto_symbols: Configured `broker.crypto_symbols`, or None/empty.
                        A non-crypto deployment yields an empty mapping and
                        every symbol then passes through unchanged.

    Returns:
        Read-only mapping. Empty when no crypto pairs are configured.

    Raises:
        SymbolPolicyError: an entry is not a non-blank string, or two
                           configured pairs collapse to the same broker form.
    """
    mapping: dict[str, str] = {}
    if not crypto_symbols:
        return MappingProxyType({})

    origin: dict[str, str] = {}      # broker form -> the pair that produced it
    for raw in crypto_symbols:
        if not isinstance(raw, str):
            raise SymbolPolicyError(
                f"configured crypto symbol {raw!r} is "
                f"{type(raw).__name__}, not a string; a symbol that is not "
                f"text cannot name an instrument."
            )
        pair = raw.strip()
        if not pair:
            raise SymbolPolicyError(
                "configured crypto symbols contain a blank entry; a blank "
                "symbol cannot name an instrument."
            )

        broker_form = pair.replace("/", "")

        # COLLISION REFUSED, never last-write-wins. Two configured pairs that
        # collapse to one broker key make the inverse direction genuinely
        # ambiguous, and silently keeping the last one would route a holding
        # to whichever pair happened to be configured later -- a DIFFERENT
        # instrument. Refusing is the only honest outcome, and it is the same
        # discipline spread_policy applies to its two-way symbol cross-check.
        previous = origin.get(broker_form)
        if previous is not None and previous != pair:
            raise SymbolPolicyError(
                f"configured crypto symbols {previous!r} and {pair!r} both "
                f"reduce to the broker form {broker_form!r}, so a held "
                f"{broker_form!r} position could not be attributed to either "
                f"one. Refused rather than resolved by configuration order: "
                f"picking a winner would silently name a different "
                f"instrument."
            )
        origin[broker_form] = pair

        mapping[broker_form] = pair
        mapping[pair] = pair          # identity, so a canonical input is a no-op

    return MappingProxyType(mapping)


def canonicalize_symbol(
    symbol: str,
    mapping: "Mapping[str, str]",
) -> str:
    """
    Translate one symbol into its canonical tradable form.

    A recognised broker form becomes its configured pair; a canonical form
    is returned unchanged; ANYTHING ELSE IS RETURNED UNCHANGED.

    The pass-through is the important half of the contract. It means this
    function cannot invent an instrument: it only ever answers with a string
    the configuration already named, or with the caller's own input. No
    slash is inserted, no case is folded, no separator is guessed. `AAPL`
    stays `AAPL` because it is an equity; `DOGEUSD` stays `DOGEUSD` because
    `DOGE/USD` is not configured and this module will not guess that a
    four-letter prefix is the base asset.

    Args:
        symbol:  Symbol in either representation.
        mapping: From `canonical_symbol_map`.

    Returns:
        The canonical symbol, or *symbol* itself when unrecognised. A
        non-string or blank input is returned unchanged rather than raised
        on, because this sits on a read path where an unusable symbol is
        already skipped downstream.
    """
    if not isinstance(symbol, str):
        return symbol
    return mapping.get(symbol, symbol)


def broker_symbol(
    symbol: str,
    mapping: "Mapping[str, str]",
) -> str:
    """
    Translate a canonical symbol into the broker's HELD-ASSET identifier.

    The inverse of `canonicalize_symbol`, and the one place the domain is
    allowed to speak the broker's representation: `/v2/positions/{id}`
    addresses a position by the held asset, and a slash-bearing pair is
    invalid there because the SDK interpolates the identifier raw into the
    URL path (`/positions/BTC/USD` is an extra path segment and 404s, while
    `/positions/BTCUSD` returns a structured domain answer).

    So this is NOT "undoing" canonicalization -- it is crossing back to the
    boundary where the other representation is the correct one:

        BTC/USD -> BTCUSD          configured crypto pair
        SPY     -> SPY             equity: no distinct held-asset form
        DOGEUSD -> DOGEUSD         unconfigured: unchanged, never guessed

    DERIVED FROM THE SAME MAPPING, not from a second rule. It is tempting to
    write `symbol.replace("/", "")` here, and for the configured pairs that
    would agree -- but it would be an INDEPENDENT algorithm that could drift
    from `canonical_symbol_map`, and it would happily strip a slash from an
    UNCONFIGURED pair, inventing a broker identifier for an instrument this
    bot cannot trade. Inverting the mapping keeps exactly one source of
    truth: the configured universe.

    Args:
        symbol:  Canonical symbol (or anything else).
        mapping: From `canonical_symbol_map`.

    Returns:
        The broker held-asset identifier when *symbol* is a configured
        crypto pair; otherwise *symbol* unchanged. A non-string is returned
        unchanged, matching `canonicalize_symbol`.
    """
    if not isinstance(symbol, str):
        return symbol
    for broker_form, canonical in mapping.items():
        # Skip the identity entries: only a broker form that DIFFERS from
        # its canonical pair is a distinct held-asset identifier.
        if canonical == symbol and broker_form != canonical:
            return broker_form
    return symbol


def source_bars_required(
    lookback_returns: int,
    *,
    is_crypto: bool,
) -> int:
    """
    How many daily source bars to request for *lookback_returns* comparable
    return observations.

    THE CONTRACT `correlation_lookback_days` NOW EXPRESSES. Before B6 the
    config value meant "request lookback + 5 bars", which was neither a
    number of days nor a number of observations, and silently meant
    different things per asset class. It now means COMPARABLE RETURN
    OBSERVATIONS -- the only reading under which one threshold has a stable
    statistical meaning across equity/equity, crypto/crypto and cross-asset
    pairs. The key keeps its name for compatibility; `_days` is historical.

    THE DERIVATION, not a magic number:

        required_dates = L + 1          N returns need N+1 observation dates

        EQUITY: one bar per session, so L + 1 sessions need L + 1 bars.
                Request L + EQUITY_SOURCE_MARGIN_BARS, which reproduces the
                pre-B6 value exactly (60 -> 65) and leaves 4 bars of slack.

        CRYPTO: one bar per CALENDAR day. Paired against an equity holding
                the comparable grid is the equity SESSION grid, so the crypto
                window must SPAN L + 1 sessions:

                    calendar_days = ceil(required_dates * 7 / 5)
                    request       = calendar_days + HOLIDAY_MARGIN_DAYS

                For L = 60: ceil(61 * 1.4) = 86, + 7 = 93 bars.

    Measured on 2026-09-08 against real bars, common equity session dates as
    a function of the crypto request: 65 -> 46 dates (45 returns), 85 -> 58,
    90 -> 61 (60 returns), 95 -> 64. So the pre-B6 universal 65 delivered
    ~45 of the configured 60 -- a 25% shortfall -- and 93 lands just above
    the target with the holiday margin absorbing the irregularity.

    The crypto window is requested UNCONDITIONALLY for crypto symbols, not
    only when an equity holding is involved. One API call is made either
    way, only the payload differs, and the alternative would mean knowing
    the other leg's asset class before fetching -- a coupling that buys
    nothing.

    Args:
        lookback_returns: Configured comparable-observation count.
        is_crypto:        Asset class of the symbol being fetched, from
                          `MarketData._is_crypto` -- the repository's one
                          classifier. This module does not re-derive it.

    Returns:
        Number of daily bars to request, always >= 2 so a single return is
        at least representable.

    Raises:
        SymbolPolicyError: *lookback_returns* is not a positive integer.
    """
    if isinstance(lookback_returns, bool) or not isinstance(
            lookback_returns, int):
        raise SymbolPolicyError(
            f"lookback_returns must be a positive integer, got "
            f"{lookback_returns!r} of type {type(lookback_returns).__name__}."
        )
    if lookback_returns <= 0:
        raise SymbolPolicyError(
            f"lookback_returns must be > 0, got {lookback_returns!r}; a "
            f"correlation window of zero observations is not a window."
        )

    required_dates = lookback_returns + 1

    if not is_crypto:
        return max(lookback_returns + EQUITY_SOURCE_MARGIN_BARS, 2)

    calendar_days = math.ceil(
        required_dates * CALENDAR_DAYS_PER_WEEK / EQUITY_SESSIONS_PER_WEEK
    )
    return max(calendar_days + HOLIDAY_MARGIN_DAYS, 2)
