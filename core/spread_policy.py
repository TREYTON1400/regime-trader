"""
spread_policy.py

Execution spread-width policy (R2-B2a).

WHY THIS MODULE EXISTS SEPARATELY. `core/data_freshness.py` owns TEMPORAL
validity -- is this observation recent enough to act on? Spread width is a
different question entirely: given a quote that is already structurally valid
and fresh, is the market too wide to cross? Folding the two together would
put a market-microstructure policy inside a module whose every other rule is
about clocks, and B1 already committed to the separation in prose ("spread
width ... is a policy question answered by RiskManager as a RiskDecision,
which is why there is no WideSpreadError in this module").

WHAT B2a DOES AND DOES NOT DO. B2a defines the policy, validates it, and
refuses startup on a malformed one. It does NOT gate a single trade: nothing
here has a production caller in the decision path, `RiskManager.check_spread`
is untouched and still fails open, and production TradeSignal bid/ask are
still 0.0/0.0. R2-B2b activates this.

THE ARITHMETIC, pinned here so every layer agrees:

    spread_usd = ask - bid
    mid        = (ask + bid) / 2
    spread_bps = spread_usd / mid * 10_000

The threshold compares against the FULL bid/ask spread and is SYMMETRIC --
there is deliberately no side-specific half-spread rule. That is not an
omission but algebra: because `mid` is defined as the midpoint, execution-side
slippage from mid is

    BUY:  (ask - mid) / mid = (ask - bid) / 2 / mid = spread_bps / 2
    SELL: (mid - bid) / mid = (ask - bid) / 2 / mid = spread_bps / 2

-- exactly half the full spread on BOTH sides, identically. A "side-aware"
threshold would therefore be this rule with every number halved and a branch
that computes the same verdict twice. Side WILL matter in B2b, but only for
WHETHER the gate applies (BUY / new exposure is gated; SELL / reduction
bypasses it, because bad market data must never trap the bot in a position),
never for what the threshold IS. Do not describe the threshold as
side-aware.

TWO ASSET CLASSES, TWO DIFFERENT KINDS OF CLAIM -- the same asymmetry R2-B1.1
established for quote age, and for a related reason:

  * EQUITY is a PROVISIONAL GROSS-DISLOCATION BACKSTOP, not an
    execution-cost limit. The account has no SIP entitlement, so the only
    real-time equity book available is single-venue IEX, and IEX spread is a
    proxy whose inflation factor over the consolidated book was measured at
    1.4x-30.8x, VARYING BY SYMBOL. No single bps number read on that book can
    express execution cost.
  * CRYPTO is a real execution-spread policy. Alpaca serves crypto from a
    single `us` feed with no venue consolidation, so the quote IS the book
    the order would cross. There is no proxy problem, and the threshold means
    what it says.

FAIL-CLOSED CONFIG, by design. A missing crypto threshold is refused rather
than defaulted, there is no `default` key, and an unknown pair never inherits
another pair's bound. See CRYPTO_MAX_SPREAD_BPS's deliberate absence below.
"""
from __future__ import annotations

import math
from types import MappingProxyType
from typing import Iterable, Mapping, NamedTuple, Optional

__all__ = [
    "EQUITY_MAX_SPREAD_BPS",
    "SpreadPolicyError",
    "SpreadPolicy",
    "SpreadAssessment",
    "mid_price",
    "spread_usd",
    "spread_bps",
    "validate_spread_max_bps",
    "spread_bounds_from_config",
    "validate_spread_policy",
    "assess_spread",
]


# ---------------------------------------------------------------------------
# Thresholds
# ---------------------------------------------------------------------------

#: PROVISIONAL gross-dislocation backstop for EQUITY execution spread, in
#: basis points of mid.
#:
#: THIS IS NOT AN EXECUTION-COST LIMIT and must never be described as one. It
#: is also not an NBBO spread, and 100 bps is emphatically not an acceptable
#: cost of crossing a book. It is the width beyond which an equity quote is
#: taken to be dislocated or broken rather than merely expensive.
#:
#: WHY IT CANNOT BE TIGHTER. Live observation on 2026-09-08 (paper account,
#: read-only, ~11:56-12:18 ET, 14 synchronised snapshots of the full
#: configured 10-symbol universe) measured the real-time IEX book:
#:
#:     symbol   bps p50   bps p90   bps max
#:     SPY         0.39      1.43      1.43
#:     QQQ         0.56      0.83      1.39
#:     NVDA        0.88      1.77      1.77
#:     AAPL        1.90      7.90      8.22
#:     AMZN        2.73      4.67      4.67
#:     GOOGL       5.02     15.37     15.37
#:     MSFT       10.35     19.67     20.48
#:     TSLA       23.68     75.60     75.60
#:     AMD        24.35     28.68     29.07
#:     META       27.85     43.10     43.10
#:
#: SPY is the TIGHTEST name in its own universe and is badly unrepresentative
#: of it. A 10 bps threshold -- which earlier SPY-only sampling suggested --
#: would have refused 53 of 140 samples (38%), and would have refused META,
#: AMD and TSLA on essentially every cycle.
#:
#: WHY THOSE WIDTHS ARE A VENUE ARTIFACT, NOT A MARKET STATE. Paired
#: snapshots of the same symbols against the delayed consolidated feed --
#: used STRICTLY as an offline calibration reference and NEVER in the
#: execution path -- put the consolidated spread of every one of those names
#: at 5.31 bps or less. IEX was never narrower than consolidated in 60 paired
#: observations, so it is a directionally conservative proxy, but the
#: inflation factor ran 1.4x (AMZN) to 30.8x (TSLA: IEX 75.60 bps against a
#: consolidated 2.46 bps). An inflation factor that varies twenty-fold across
#: the symbols being gated cannot be calibrated away by choosing a better
#: number.
#:
#: WHY 100. It is ~1.3x the worst legitimate IEX observation (TSLA 75.60) and
#: refuses 0 of the 140 measured samples, while still catching a book an
#: order of magnitude beyond anything observed. Setting it where the DATA
#: alone would suggest -- around 3-5 bps, the true consolidated width --
#: would refuse almost every cycle on a feed artifact. That is precisely the
#: error R2-B1.1 corrected for crypto quote age: a bound calibrated against a
#: quantity that does not measure what the name claims.
#:
#: A REAL equity execution-cost gate requires suitable CURRENT consolidated
#: market data. Recent SIP is refused outright on this account. Delayed
#: consolidated data exists but is 15 minutes behind and must never enter the
#: execution path -- a 15-minute-old spread authorising an order is exactly
#: the stale-price failure R2-A1 and R2-B1.1 exist to prevent.
#:
#: Config/default parity is intentional here: `risk.equity_max_spread_bps` in
#: settings.yaml carries the same 100, so a caller that omits the key
#: enforces the documented bound rather than a different hidden one.
EQUITY_MAX_SPREAD_BPS = 100.0

# NOTE THE DELIBERATE ABSENCE of a CRYPTO_MAX_SPREAD_BPS module default.
#
# There is no module-level crypto mapping and no `default` threshold, and
# that asymmetry with the equity bound above is the point. A default would
# silently grant every future pair an allowance derived from measurements of
# three of the most liquid pairs on the venue; an illiquid pair whose real
# spread is 100+ bps would be waved through by a number nobody chose for it,
# and the failure would surface only as bad fills. Adding a pair to
# `broker.crypto_symbols` is a deliberate config act, so requiring a matching
# threshold in the same file converts a silent mispricing into a startup
# refusal. See `spread_bounds_from_config`.
#
# THE CRYPTO BOUNDS THEMSELVES therefore live only in
# `risk.crypto_max_spread_bps`, with no constant here to attach a rationale
# to -- so the calibration is recorded here instead, alongside the equity
# evidence above, rather than existing solely in config.
#
# Unlike equity these ARE real execution-spread limits: Alpaca serves crypto
# from a single `us` feed with no venue consolidation, so the quote IS the
# book the order would cross and there is no proxy inflation to reason
# around. Measured 2026-09-08 across two windows (~11:29-11:39 ET, 45
# samples/pair; ~11:56-12:18 ET, 14 samples/pair):
#
#     pair       bps p50   worst observed   shipped bound   headroom
#     BTC/USD       2.73          ~3.98              15       ~3.8x
#     ETH/USD       2.04          ~3.34              15       ~4.5x
#     SOL/USD       6.73         ~11.02              25       ~2.3x
#
# PER-SYMBOL rather than one shared number because the gradient is
# structural and reproduced across both windows: SOL's median is ~2.5x BTC's
# and its worst ~2.8x BTC's worst. A single bound loose enough for SOL would
# be roughly 6x looser than BTC needs -- it would admit a BTC book six times
# wider than anything ever observed.
#
# ALL THREE ARE PROVISIONAL. The sample is two SHORT DAYTIME windows on one
# account. Overnight and weekend crypto spreads were NOT measured and are
# plausibly wider on the thinner pairs, so these bounds are expected to move
# once a longer measurement exists -- the same caveat, from the same
# unmeasured window, that R2-B1.1 attached to the crypto quote-age bound.


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------

class SpreadPolicyError(ValueError):
    """
    The configured spread policy is unusable.

    Subclasses ValueError so it reads as the configuration fault it is and so
    existing `except ValueError` config handling keeps working.

    Raised for policy SHAPE problems -- a missing bound, a malformed mapping,
    a pair with no threshold. It is deliberately NOT raised for a quote whose
    spread merely exceeds its threshold: B1 established that spread width is a
    RiskDecision rather than an exception, so `assess_spread` RETURNS an
    unacceptable verdict instead of raising one. Confusing "you configured me
    wrongly" with "this market is too wide right now" would make the two
    indistinguishable to a caller that has to react differently to each.
    """


# ---------------------------------------------------------------------------
# Pure arithmetic
#
# Separated and named so every layer computes spread the SAME way. R2-B0's
# `MarketData.Quote` derives the identical quantities at retrieval, and B1's
# `QuoteVerdict` recomputes them from validated bid/ask; these functions are
# the canonical statement of the formula so a third variant cannot appear.
#
# They perform NO validation. Callers are expected to hold a structurally
# valid quote already -- in production that means a B1 `QuoteVerdict`, whose
# bid and ask are proven finite, strictly positive and non-crossed. Validating
# again here would duplicate B1's pinned 13-step order in a second place.
# ---------------------------------------------------------------------------

def mid_price(bid: float, ask: float) -> float:
    """Midpoint, the repository's canonical `(ask + bid) / 2`."""
    return (float(ask) + float(bid)) / 2.0


def spread_usd(bid: float, ask: float) -> float:
    """Absolute spread in quote currency, `ask - bid`. Not abs(): a crossed
    book yields a NEGATIVE value, and hiding that sign is how a crossed quote
    passes a width test. B1 refuses crossed books before this is reached."""
    return float(ask) - float(bid)


def spread_bps(bid: float, ask: float) -> float:
    """
    Spread in basis points of mid.

    Returns NaN when mid is not a usable positive finite number, matching
    R2-B0's choice for `Quote.spread_pct`: NaN keeps the return a float while
    comparing False against any threshold, so an unanswerable arithmetic
    question cannot read as a tight spread. A 0.0 here would be the most
    permissive possible answer.
    """
    mid = mid_price(bid, ask)
    if not math.isfinite(mid) or mid <= 0.0:
        return float("nan")
    return spread_usd(bid, ask) / mid * 10_000.0


# ---------------------------------------------------------------------------
# Threshold validation
# ---------------------------------------------------------------------------

def validate_spread_max_bps(value: object, *, key: str) -> float:
    """
    Validate one spread bound: a positive, finite number of basis points.

    Contract deliberately mirrors `data_freshness.validate_quote_max_age_
    seconds`: a positive finite real number, int or float, FRACTIONAL VALUES
    ALLOWED, bool excluded, strings not parsed. Nothing is coerced, clamped or
    rounded -- a silently clamped spread bound is a disabled spread bound, and
    a safety threshold nobody chose is worse than one that refuses to load.

    Fractional bps are permitted because a bound is a continuous quantity and
    2.5 bps is a meaningful thing to want, even though no currently configured
    threshold is fractional.

    Args:
        value: Raw config value.
        key:   Fully-qualified config key, for the message.

    Returns:
        The validated bound as a float.

    Raises:
        SpreadPolicyError: not a positive finite real number.
    """
    # bool is a subclass of int, so True would otherwise become a 1 bps bound
    # -- tighter than any real market -- and False a 0 bps bound, which
    # refuses everything except a locked book.
    if isinstance(value, bool):
        raise SpreadPolicyError(
            f"{key} must be a positive number of basis points, got the "
            f"boolean {value!r}. A bool would silently become a 1 bps bound "
            f"(True) or a 0 bps bound (False)."
        )
    if not isinstance(value, (int, float)):
        raise SpreadPolicyError(
            f"{key} must be a positive number of basis points, got {value!r} "
            f"of type {type(value).__name__}. Strings are not parsed: a "
            f"spread bound that depended on string coercion could differ "
            f"between config sources."
        )
    bps = float(value)
    if math.isnan(bps):
        raise SpreadPolicyError(
            f"{key} must be a positive number of basis points, got NaN. "
            f"Every comparison against NaN is False, so a NaN bound would "
            f"refuse every quote while looking configured."
        )
    if math.isinf(bps):
        raise SpreadPolicyError(
            f"{key} must be finite, got {value!r}. An infinite bound would "
            f"accept a book of any width -- a spread check that cannot fail."
        )
    if bps <= 0.0:
        raise SpreadPolicyError(
            f"{key} must be > 0, got {value!r}. A bound of zero or less "
            f"would refuse every quote except a perfectly locked book."
        )
    return bps


# ---------------------------------------------------------------------------
# Policy
# ---------------------------------------------------------------------------

#: Rejected outright as a crypto threshold key. Accepting it would reinstate
#: exactly the silent inheritance this module refuses -- see the note beside
#: the absent CRYPTO_MAX_SPREAD_BPS above. Refusing the KEY rather than
#: ignoring it means an operator who reaches for a catch-all is told no
#: instead of believing one is in force.
_FORBIDDEN_CRYPTO_KEY = "default"


class SpreadPolicy(NamedTuple):
    """
    The validated spread policy.

    Immutable, and the crypto mapping is wrapped read-only, so a caller
    cannot acquire a threshold for an unconfigured pair by mutating the
    policy it was handed.
    """
    #: Provisional IEX gross-dislocation backstop, bps. NOT a cost limit.
    equity_max_bps: float
    #: Per-symbol crypto execution-spread bounds, bps. No default member.
    crypto_max_bps: Mapping[str, float]

    def max_bps_for(self, symbol: str, *, is_crypto: bool) -> float:
        """
        The bound that applies to *symbol*.

        Args:
            symbol:    Ticker. Crypto uses the slash-bearing form ("BTC/USD")
                       exactly as it appears in `broker.crypto_symbols`.
            is_crypto: Supplied by the caller, which owns classification via
                       `MarketData._is_crypto` -- the repository's one
                       classifier. A second parser here would drift from it.

        Returns:
            The applicable bound in bps.

        Raises:
            SpreadPolicyError: crypto symbol with no explicit threshold. Fail
                               closed: an unconfigured pair never inherits
                               another pair's bound, and never falls back to
                               the equity backstop, which is calibrated for a
                               different feed and a different kind of claim.
        """
        if not is_crypto:
            return self.equity_max_bps
        label = str(symbol).strip()
        try:
            return self.crypto_max_bps[label]
        except KeyError:
            raise SpreadPolicyError(
                f"no crypto spread threshold configured for {label!r}. "
                f"Configured pairs: {sorted(self.crypto_max_bps)}. This is "
                f"refused rather than defaulted: an unknown pair may be far "
                f"less liquid than the configured ones, and inheriting their "
                f"bound would authorise crossing a book nobody measured. Add "
                f"risk.crypto_max_spread_bps[{label!r}] to settings.yaml."
            ) from None


class SpreadAssessment(NamedTuple):
    """
    The spread facts for one quote, plus the verdict.

    Returned rather than raised for the too-wide case, because spread width
    is a policy outcome a caller turns into a RiskDecision -- not a
    structural fault. `acceptable` is the verdict; every other field is the
    evidence behind it, so a caller can log WHY without recomputing anything.
    """
    symbol: str
    bid: float
    ask: float
    mid: float
    spread_usd: float
    spread_bps: float
    max_bps: float
    is_crypto: bool
    acceptable: bool


def assess_spread(
    bid: float,
    ask: float,
    *,
    symbol: str,
    is_crypto: bool,
    policy: SpreadPolicy,
) -> SpreadAssessment:
    """
    Measure *bid*/*ask* against the applicable bound.

    Pure, offline, and with NO production caller in R2-B2a; R2-B2b activates
    it. It expects an already-validated quote -- in production a B1
    `QuoteVerdict`, whose bid and ask are proven finite, strictly positive and
    non-crossed. Structure must be settled BEFORE this runs: a crossed quote
    has a negative spread and `negative <= max_bps` is True, so a width test
    on unvalidated input waves a crossed book straight through. That ordering
    is a safety property, which is why validation lives in B1 and is not
    repeated here.

    The comparison is `spread_bps <= max_bps`, inclusive. A quote exactly at
    the bound is ACCEPTABLE -- the bound is the widest permitted book, not the
    narrowest refused one, matching how B1 treats its age bounds.

    A locked book (ask == bid, 0.0 bps) is acceptable under any positive
    bound, which is correct: it is the tightest a market can be.

    NaN spread_bps -- possible only on input B1 would have refused -- compares
    False and therefore yields `acceptable=False`. Fail closed.

    Args:
        bid, ask:  Validated prices.
        symbol:    Ticker, for the assessment and diagnostics.
        is_crypto: Caller-supplied classification.
        policy:    Validated policy.

    Returns:
        SpreadAssessment.

    Raises:
        SpreadPolicyError: no threshold applies to *symbol* (see
                           `SpreadPolicy.max_bps_for`).
    """
    max_bps = policy.max_bps_for(symbol, is_crypto=is_crypto)
    measured = spread_bps(bid, ask)
    return SpreadAssessment(
        symbol=str(symbol),
        bid=float(bid),
        ask=float(ask),
        mid=mid_price(bid, ask),
        spread_usd=spread_usd(bid, ask),
        spread_bps=measured,
        max_bps=max_bps,
        is_crypto=bool(is_crypto),
        # Phrased as "is it within the bound?" rather than "does it exceed
        # the bound?" so NaN lands on the REFUSING side. Every comparison
        # against NaN is False, so `measured <= max_bps` is False and the
        # quote is refused; the inverse spelling (`not measured > max_bps`)
        # would be True for NaN and accept it.
        acceptable=bool(measured <= max_bps),
    )


# ---------------------------------------------------------------------------
# Config ingestion
# ---------------------------------------------------------------------------

def spread_bounds_from_config(
    config: object,
    crypto_symbols: Optional[Iterable[str]] = None,
) -> SpreadPolicy:
    """
    Read and validate the whole spread policy from config.

    Pure: it reads the mapping it is given and returns a policy or raises. It
    performs no I/O and touches no client.

    EQUITY. `risk.equity_max_spread_bps` may be ABSENT, in which case the
    module default applies. That is safe here because settings.yaml carries
    the same value, so parity means an omitted key enforces the documented
    bound rather than a hidden different one, and because the equity bound is
    a universe-wide backstop rather than a per-symbol claim. Present but
    malformed is always refused.

    CRYPTO. `risk.crypto_max_spread_bps` is MANDATORY and must be a mapping.
    There is no default, at either the policy or the per-symbol level, and
    four separate shapes are refused:

      * the key is absent            -> a policy with no crypto bounds would
                                        leave B2b nothing to enforce
      * the value is not a mapping   -> a scalar or list cannot express a
                                        per-symbol policy, and silently
                                        reading a scalar as a shared default
                                        is the inheritance this refuses
      * a `default` key is present   -> refused explicitly, see
                                        _FORBIDDEN_CRYPTO_KEY
      * *crypto_symbols* and the mapping disagree in EITHER direction

    The two-way symbol cross-check is what makes "no default" safe rather
    than merely strict. A configured pair with no threshold would otherwise
    fail at execution time, in a WebSocket callback, on the first cycle that
    wanted to trade it -- the worst possible moment to discover a config
    error. A threshold for a pair NOT in `broker.crypto_symbols` is refused as
    likely drift: it is nearly always a pair that was removed from trading
    while its bound was left behind, or a typo ("BTCUSD" for "BTC/USD") that
    would leave the REAL pair unconfigured while the file looks complete. The
    repository's established convention is to refuse questionable config
    rather than proceed on a guess (`_validate_max_bars_without_data`,
    `resolve_timeframe`, `_resolve_trading_mode`), so refusing is consistent
    rather than novel.

    Args:
        config:         Full application config dict, or its `risk` sub-dict.
        crypto_symbols: The tradable crypto universe, normally
                        `broker.crypto_symbols`. None SKIPS the cross-check
                        only -- every other rule still applies -- so a caller
                        validating a bare `risk` section is not forced to
                        invent a universe. `validate_spread_policy` always
                        supplies it.

    Returns:
        Validated SpreadPolicy.

    Raises:
        SpreadPolicyError: any rule above.
    """
    rc = config.get("risk", config) if isinstance(config, dict) else {}
    if not isinstance(rc, dict):
        rc = {}

    equity = validate_spread_max_bps(
        rc.get("equity_max_spread_bps", EQUITY_MAX_SPREAD_BPS),
        key="risk.equity_max_spread_bps",
    )

    if "crypto_max_spread_bps" not in rc:
        raise SpreadPolicyError(
            "risk.crypto_max_spread_bps is required and has no default. "
            "Crypto spread bounds are per-symbol and were measured per "
            "symbol: BTC/USD and ETH/USD sit near 3 bps while SOL/USD runs "
            "roughly three times wider, so one shared number would be far "
            "too loose for the tighter pairs. A missing mapping is refused "
            "rather than defaulted so no pair is ever gated by a bound "
            "nobody chose for it."
        )

    raw = rc["crypto_max_spread_bps"]
    if not isinstance(raw, dict):
        raise SpreadPolicyError(
            f"risk.crypto_max_spread_bps must be a mapping of symbol -> "
            f"basis points, got {raw!r} of type {type(raw).__name__}. A "
            f"scalar cannot express a per-symbol policy, and reading one as "
            f"a shared bound is exactly the silent inheritance this policy "
            f"refuses."
        )

    if _FORBIDDEN_CRYPTO_KEY in raw:
        raise SpreadPolicyError(
            f"risk.crypto_max_spread_bps must not contain a "
            f"{_FORBIDDEN_CRYPTO_KEY!r} key. A catch-all would grant every "
            f"future pair -- including illiquid ones never measured -- an "
            f"allowance derived from three of the venue's most liquid pairs, "
            f"and the only symptom would be bad fills. Configure each pair "
            f"explicitly."
        )

    bounds: dict = {}
    for sym, value in raw.items():
        label = str(sym).strip()
        if not label:
            raise SpreadPolicyError(
                "risk.crypto_max_spread_bps contains an empty symbol key. A "
                "threshold that cannot be attributed to a pair can never be "
                "matched to one."
            )
        bounds[label] = validate_spread_max_bps(
            value, key=f"risk.crypto_max_spread_bps[{label!r}]"
        )

    if crypto_symbols is not None:
        configured = {str(s).strip() for s in crypto_symbols if str(s).strip()}
        missing = sorted(configured - set(bounds))
        if missing:
            raise SpreadPolicyError(
                f"crypto symbols are configured for trading but have no "
                f"spread threshold: {missing}. Every symbol in "
                f"broker.crypto_symbols needs an explicit entry in "
                f"risk.crypto_max_spread_bps. Refused at startup rather than "
                f"at execution: the alternative is discovering it inside a "
                f"WebSocket callback on the first cycle that wants to trade "
                f"the pair."
            )
        extra = sorted(set(bounds) - configured)
        if extra:
            raise SpreadPolicyError(
                f"risk.crypto_max_spread_bps has thresholds for pairs that "
                f"are not in broker.crypto_symbols: {extra}. Refused as "
                f"likely config drift -- typically a pair removed from "
                f"trading whose bound was left behind, or a symbol-format "
                f"typo (e.g. 'BTCUSD' for 'BTC/USD') that would leave the "
                f"real pair unconfigured while the file looks complete. "
                f"Tradable pairs: {sorted(configured)}."
            )

    return SpreadPolicy(
        equity_max_bps=equity,
        crypto_max_bps=MappingProxyType(bounds),
    )


def validate_spread_policy(config: object) -> SpreadPolicy:
    """
    Startup entry point: validate the spread policy or refuse to start.

    The one function wired into configuration loading. It exists so a
    malformed spread policy stops the process at startup, where an operator
    is watching, instead of surfacing later inside a WebSocket callback on the
    first cycle that wanted to trade.

    Deliberately WIDER in scope than `data_freshness.quote_age_bounds_from_
    config`, which is still unwired: the quote-age bounds have no production
    reader until B2b, so wiring them would only add a way for startup to fail
    without adding any protection. The spread policy's per-symbol
    cross-check, by contrast, protects something real the moment it runs --
    it catches a tradable pair with no bound before any trading begins.

    Reads `broker.crypto_symbols` itself so callers cannot forget to supply
    it and silently skip the cross-check.

    Wiring this changes NO trading behaviour. It validates and returns; it
    fetches no quote, gates no trade, and its result has no consumer in the
    decision path until B2b.

    Args:
        config: Full application config dict.

    Returns:
        Validated SpreadPolicy.

    Raises:
        SpreadPolicyError: the policy is missing or malformed.
    """
    broker = config.get("broker", {}) if isinstance(config, dict) else {}
    if not isinstance(broker, dict):
        broker = {}
    symbols = broker.get("crypto_symbols", [])
    if isinstance(symbols, str) or not isinstance(symbols, Iterable):
        raise SpreadPolicyError(
            f"broker.crypto_symbols must be a list of symbols, got "
            f"{symbols!r} of type {type(symbols).__name__}. The spread "
            f"policy cross-check cannot run against a non-list, and skipping "
            f"it silently would defeat the point of having no default."
        )
    return spread_bounds_from_config(config, crypto_symbols=symbols)
