"""
tests/test_quote_gate.py -- R2-B2b execution-quote + spread gate activation.

Offline only. Every quote is a fabricated `Quote` handed to RiskManager
through an injected fetcher; no client, no MarketData, no socket. The
autouse guard below makes that enforced rather than asserted.

What B2b activates:

    BUY / NEW EXPOSURE:
        one decision-time quote
          -> B1 structural validation
          -> B1 freshness validation
          -> B2 spread assessment
          -> RiskDecision

    SELL / REDUCTION:
        no quote, no gate, no network.

The SELL bypass is the load-bearing safety property, not a convenience: a
bad feed or a wide market must never trap the system in exposure it is
trying to shed. It is sound only because the strategy has no SHORT state, so
`side == "sell"` can never be opening a position. That assumption is pinned
in TestNoShortAssumption -- if a SHORT direction is ever added, these tests
fail and the bypass must be revisited before it ships.

Three orderings this file defends:

  * ONE QUOTE -- the same evidence flows through freshness and spread. A
    second fetch would mean validating quote A and judging quote B.
  * STRUCTURE, THEN FRESHNESS, THEN WIDTH -- a crossed quote has a negative
    spread and `negative <= bound` is True, so width can never be allowed to
    speak first.
  * DECISION TIME ONLY -- B2 says nothing about conditions at fill or retry
    time. That is R2-B3, and TestB3Boundary pins that it has not landed.
"""

import inspect
import math
import re
import socket
import subprocess
from dataclasses import fields
from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

from core.market_data import Quote
from core.risk_manager import (
    PortfolioState,
    RejectionReason,
    RiskManager,
    TradeSignal,
)
from core.spread_policy import SpreadPolicyError


# ---------------------------------------------------------------------------
# Offline guard
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    def _refuse(*_a, **_k):
        raise AssertionError("network access attempted in an offline test")
    monkeypatch.setattr(socket.socket, "connect", _refuse, raising=True)
    monkeypatch.setattr(socket.socket, "connect_ex", _refuse, raising=True)
    yield


# ---------------------------------------------------------------------------
# Fixed instants and builders
#
# `now` is injected into RiskManager so "exactly at the bound" and "one
# microsecond past it" can both be expressed in the same run.
# ---------------------------------------------------------------------------

NOW = datetime(2026, 9, 14, 17, 30, 0, tzinfo=timezone.utc)

CONFIG = {
    "broker": {"crypto_symbols": ["BTC/USD", "ETH/USD", "SOL/USD"]},
    "risk": {
        "equity_max_spread_bps": 100,
        "crypto_max_spread_bps": {"BTC/USD": 15, "ETH/USD": 15,
                                  "SOL/USD": 25},
        "equity_quote_max_age_seconds": 15,
        "crypto_quote_max_age_seconds": 300,
    },
}

_UNSET = object()


def q(*, symbol="SPY", bid=399.50, ask=400.50, age_seconds=1.0,
      asof=_UNSET, spread_pct=_UNSET):
    """A real R2-B0 Quote, built without touching a provider."""
    if asof is _UNSET:
        asof = pd.Timestamp(NOW) - pd.Timedelta(seconds=age_seconds)
    try:
        mid = (ask + bid) / 2.0
        spread = ask - bid
    except TypeError:
        mid = spread = float("nan")
    return Quote(symbol=symbol, bid=bid, ask=ask, mid=mid, spread=spread,
                 spread_pct=(float("nan") if spread_pct is _UNSET
                             else spread_pct),
                 quote_asof=asof)


class Fetcher:
    """Counting fetcher. Records every symbol asked about."""

    def __init__(self, quote=None, raises=None, returns_none=False):
        self.calls = []
        self._quote = quote
        self._raises = raises
        self._none = returns_none

    def __call__(self, symbol):
        self.calls.append(symbol)
        if self._raises is not None:
            raise self._raises
        if self._none:
            return None
        if callable(self._quote):
            return self._quote(symbol)
        return self._quote if self._quote is not None else q(symbol=symbol)

    @property
    def count(self):
        return len(self.calls)


def rm(fetcher=None, config=None, now=NOW, logger=None, tmp_lock=None):
    return RiskManager(
        config if config is not None else CONFIG,
        logger=logger,
        lock_file_path=tmp_lock,
        quote_fetcher=fetcher,
        now_fn=lambda: now,
    )


def sig(symbol="SPY", side="buy", entry=400.0, stop=380.0, weight=0.10):
    if side == "sell" and stop <= entry:
        stop = entry + 20.0        # sell-side stop sanity (step 3)
    return TradeSignal(symbol=symbol, side=side, entry_price=entry,
                       stop_loss=stop, proposed_weight=weight,
                       regime_name="low_vol")


PORT = PortfolioState(equity=100_000.0, buying_power=100_000.0)


def decide(fetcher, signal, **kw):
    return rm(fetcher, **kw).validate_signal(signal, PORT)


def _read(path):
    import pathlib
    return (pathlib.Path(__file__).resolve().parent.parent / path).read_text()


_TQ = '"""'


def _code_only(obj_or_src):
    src = (obj_or_src if isinstance(obj_or_src, str)
           else inspect.getsource(obj_or_src))
    src = re.sub(_TQ + ".*?" + _TQ, "", src, flags=re.S)
    src = re.sub("'''.*?'''", "", src, flags=re.S)
    return "\n".join(
        l for l in src.splitlines() if not l.strip().startswith("#"))


# ===========================================================================
# 1-3  ONE FETCH FOR BUY, ZERO FOR SELL
# ===========================================================================

class TestFetchCount:

    def test_01_buy_fetches_exactly_once(self):
        """
        The single-fetch invariant. One quote is the evidence for BOTH
        freshness and spread; a second fetch would mean validating quote A
        and judging quote B.
        """
        f = Fetcher()
        d = decide(f, sig())
        assert d.approved is True, d.message
        assert f.count == 1
        assert f.calls == ["SPY"]

    def test_02_sell_fetches_zero_times(self):
        """
        Not merely "a SELL is approved anyway" -- that would also pass if the
        fetch happened and the result were ignored. The fetch must not occur
        at all: no network on a risk-reducing path.
        """
        f = Fetcher(raises=RuntimeError("feed down"))
        d = decide(f, sig(side="sell"))
        assert f.count == 0, "a reduction must not touch the quote feed"
        assert d.reason != RejectionReason.QUOTE_UNAVAILABLE

    def test_02b_sell_fetches_zero_even_when_a_good_quote_is_available(self):
        f = Fetcher()
        decide(f, sig(side="sell"))
        assert f.count == 0

    def test_03_valid_fresh_narrow_buy_proceeds(self):
        d = decide(Fetcher(), sig())
        assert d.approved is True, d.message
        assert d.reason == RejectionReason.APPROVED

    def test_03b_one_fetch_per_decision_not_per_check(self):
        """Two separate decisions -> two fetches. One decision -> one."""
        f = Fetcher()
        decide(f, sig())
        assert f.count == 1
        r = rm(f)
        r.validate_signal(sig(symbol="QQQ"), PORT)
        r.validate_signal(sig(symbol="AAPL"), PORT)
        assert f.count == 3


# ===========================================================================
# 4-11  REJECTION MAPPING -- STRUCTURE AND FRESHNESS
# ===========================================================================

class TestRejectionMapping:

    @pytest.mark.parametrize("exc", [
        RuntimeError("feed down"), ConnectionError("socket"),
        ValueError("SPY: provider quote is missing bid_price"),
        KeyError("SPY"), TimeoutError(),
    ])
    def test_04_fetch_failure_is_quote_unavailable(self, exc):
        """
        Any fetcher exception. Includes the ValueError that
        `_normalize_quote_price` raises for a MISSING bid/ask -- normalization
        happens inside the fetcher, so an absent price surfaces here as an
        availability failure rather than a structural one (requirement 6).
        """
        d = decide(Fetcher(raises=exc), sig())
        assert d.approved is False
        assert d.reason == RejectionReason.QUOTE_UNAVAILABLE

    def test_05_none_quote_is_quote_unavailable(self):
        """
        PINNED CONTRACT. A fetcher returning None means no quote exists,
        which is an availability fact, not a structural one -- so it maps to
        QUOTE_UNAVAILABLE, and it is checked before the validator ever runs.
        (assert_quote_usable would call it InvalidQuoteError; the gate's
        earlier None check is what makes this contract deterministic.)
        """
        d = decide(Fetcher(returns_none=True), sig())
        assert d.reason == RejectionReason.QUOTE_UNAVAILABLE

    def test_06_missing_price_surfaces_through_the_fetcher(self):
        """The production shape: _normalize_quote raises at retrieval."""
        def _boom(symbol):
            raise ValueError(f"{symbol}: provider quote is missing ask_price")
        assert decide(Fetcher(quote=_boom), sig()).reason == \
            RejectionReason.QUOTE_UNAVAILABLE

    def test_06b_none_price_reaching_the_validator_is_quote_invalid(self):
        """
        The non-production path, pinned for completeness: if a None price
        somehow reaches the validator as an attribute rather than raising at
        normalization, it is a STRUCTURAL fault.
        """
        d = decide(Fetcher(quote=q(bid=None)), sig())
        assert d.reason == RejectionReason.QUOTE_INVALID

    @pytest.mark.parametrize("bid,ask", [(0.0, 400.5), (399.5, 0.0),
                                         (0.0, 0.0)])
    def test_07_zero_prices_are_quote_invalid(self, bid, ask):
        d = decide(Fetcher(quote=q(bid=bid, ask=ask)), sig())
        assert d.reason == RejectionReason.QUOTE_INVALID

    @pytest.mark.parametrize("bid,ask", [
        (float("nan"), 400.5), (399.5, float("nan")),
        (float("inf"), 400.5), (399.5, float("inf")),
        (-1.0, 400.5), (399.5, -1.0),
    ])
    def test_08_nan_inf_negative_prices_are_quote_invalid(self, bid, ask):
        d = decide(Fetcher(quote=q(bid=bid, ask=ask)), sig())
        assert d.reason == RejectionReason.QUOTE_INVALID

    def test_09_crossed_quote_is_quote_invalid(self):
        d = decide(Fetcher(quote=q(bid=401.0, ask=400.0)), sig())
        assert d.reason == RejectionReason.QUOTE_INVALID
        assert "CROSSED" in d.message

    @pytest.mark.parametrize("asof", [
        None,
        pd.NaT,
        pd.Timestamp("2026-09-14 17:29:59"),                    # naive
        pd.Timestamp(NOW) + pd.Timedelta(minutes=10),           # future
    ])
    def test_10_bad_provenance_is_quote_invalid(self, asof):
        d = decide(Fetcher(quote=q(asof=asof)), sig())
        assert d.reason == RejectionReason.QUOTE_INVALID

    def test_11_stale_quote_is_quote_stale(self):
        d = decide(Fetcher(quote=q(age_seconds=30.0)), sig())   # equity 15s
        assert d.reason == RejectionReason.QUOTE_STALE
        assert "STALE QUOTE" in d.message

    def test_11b_crypto_uses_its_own_longer_bound(self):
        """A 30s quote: stale as equity, fresh as crypto. Asset class selects
        only WHICH bound applies."""
        assert decide(Fetcher(quote=q(age_seconds=30.0)), sig()).reason == \
            RejectionReason.QUOTE_STALE
        d = decide(
            Fetcher(quote=q(symbol="BTC/USD", bid=61_000.0, ask=61_060.0,
                            age_seconds=30.0)),
            sig(symbol="BTC/USD"))
        assert d.approved is True, d.message


# ===========================================================================
# 12-15  REJECTION MAPPING -- POLICY
# ===========================================================================

class TestPolicyMapping:

    def test_12_wide_valid_quote_is_spread_too_wide(self):
        d = decide(Fetcher(quote=q(bid=390.0, ask=420.0)), sig())   # ~740 bps
        assert d.reason == RejectionReason.SPREAD_TOO_WIDE
        assert "bps" in d.message

    def test_13_missing_policy_is_spread_threshold_missing(self):
        """No usable policy must refuse, never fail open."""
        d = decide(Fetcher(), sig(), config={"risk": {}})
        assert d.approved is False
        assert d.reason == RejectionReason.SPREAD_THRESHOLD_MISSING

    def test_13b_malformed_policy_is_spread_threshold_missing(self):
        for bad in ({"risk": {"crypto_max_spread_bps": 25}},
                    {"risk": {"equity_max_spread_bps": 0,
                              "crypto_max_spread_bps": {}}},
                    {"risk": {"equity_max_spread_bps": "wide",
                              "crypto_max_spread_bps": {}}}):
            d = decide(Fetcher(), sig(), config=bad)
            assert d.reason == RejectionReason.SPREAD_THRESHOLD_MISSING

    def test_14_unknown_crypto_symbol_is_spread_threshold_missing(self):
        """
        Startup validation (R2-B2a) makes this unreachable under normal
        config, but execution must still defend itself -- an unconfigured
        pair must never inherit another pair's bound.
        """
        cfg = {
            "broker": {"crypto_symbols": ["BTC/USD"]},
            "risk": {"equity_max_spread_bps": 100,
                     "crypto_max_spread_bps": {"BTC/USD": 15}},
        }
        d = decide(
            Fetcher(quote=q(symbol="DOGE/USD", bid=0.10, ask=0.1001)),
            sig(symbol="DOGE/USD"), config=cfg)
        assert d.reason == RejectionReason.SPREAD_THRESHOLD_MISSING
        assert "DOGE/USD" in d.message

    @pytest.mark.parametrize("symbol", ["", "   ", None, 123])
    def test_15_unclassifiable_symbol_refuses(self, symbol):
        """
        Unknown asset class: no classifier verdict means no applicable
        policy. Refused before any fetch is attempted.
        """
        f = Fetcher()
        s = sig()
        s.symbol = symbol
        d = rm(f).validate_signal(s, PORT)
        assert d.approved is False
        assert d.reason == RejectionReason.SPREAD_THRESHOLD_MISSING
        assert f.count == 0, "must refuse before fetching"


# ===========================================================================
# 16-17  PRECEDENCE
# ===========================================================================

class TestPrecedence:

    def test_16_crossed_and_wide_reports_quote_invalid(self):
        """Structure before width. A crossed book has a NEGATIVE spread, and
        `negative <= bound` is True, so a width test that ran first would
        wave it through as narrow."""
        d = decide(Fetcher(quote=q(bid=420.0, ask=390.0)), sig())
        assert d.reason == RejectionReason.QUOTE_INVALID
        assert "CROSSED" in d.message

    def test_17_stale_and_wide_reports_quote_stale(self):
        """Freshness before width: the earlier fault is the actionable one."""
        d = decide(Fetcher(quote=q(bid=390.0, ask=420.0, age_seconds=30.0)),
                   sig())
        assert d.reason == RejectionReason.QUOTE_STALE

    def test_17b_invalid_beats_stale_too(self):
        d = decide(Fetcher(quote=q(bid=0.0, ask=0.0, age_seconds=9999.0)),
                   sig())
        assert d.reason == RejectionReason.QUOTE_INVALID

    def test_17c_unavailable_beats_everything(self):
        d = decide(Fetcher(raises=RuntimeError("down")), sig())
        assert d.reason == RejectionReason.QUOTE_UNAVAILABLE


# ===========================================================================
# 18-21  THRESHOLDS AND BOUNDARIES
# ===========================================================================

class TestThresholds:

    def test_19_20_equity_exactly_at_100_bps_accepts(self):
        d = decide(Fetcher(quote=q(bid=99.5, ask=100.5)),
                   sig(entry=100.0, stop=90.0))
        assert d.approved is True, d.message

    def test_21_equity_one_representable_step_over_refuses(self):
        over = math.nextafter(100.5, math.inf)
        d = decide(Fetcher(quote=q(bid=99.5, ask=over)),
                   sig(entry=100.0, stop=90.0))
        assert d.reason == RejectionReason.SPREAD_TOO_WIDE

    @pytest.mark.parametrize("pair,bound,bid,ask", [
        ("BTC/USD", 15, 999.25, 1000.75),     # exactly 15 bps
        ("ETH/USD", 15, 999.25, 1000.75),
        ("SOL/USD", 25, 99.875, 100.125),     # exactly 25 bps
    ])
    def test_18_crypto_exact_per_symbol_bounds_accept(self, pair, bound,
                                                      bid, ask):
        d = decide(Fetcher(quote=q(symbol=pair, bid=bid, ask=ask)),
                   sig(symbol=pair, entry=(bid + ask) / 2,
                       stop=(bid + ask) / 2 * 0.9))
        assert d.approved is True, d.message

    @pytest.mark.parametrize("pair,bid,ask", [
        ("BTC/USD", 999.25, math.nextafter(1000.75, math.inf)),
        ("ETH/USD", 999.25, math.nextafter(1000.75, math.inf)),
        ("SOL/USD", 99.875, math.nextafter(100.125, math.inf)),
    ])
    def test_18b_crypto_one_step_over_refuses(self, pair, bid, ask):
        d = decide(Fetcher(quote=q(symbol=pair, bid=bid, ask=ask)),
                   sig(symbol=pair, entry=(bid + ask) / 2,
                       stop=(bid + ask) / 2 * 0.9))
        assert d.reason == RejectionReason.SPREAD_TOO_WIDE

    def test_18c_per_symbol_distinction_is_real_end_to_end(self):
        """
        THE per-symbol test, through the production entry point: one
        identical 20 bps book, accepted for SOL (bound 25) and refused for
        BTC (bound 15), from the same config.
        """
        bid, ask = 499.5, 500.5          # exactly 20 bps
        sol = decide(Fetcher(quote=q(symbol="SOL/USD", bid=bid, ask=ask)),
                     sig(symbol="SOL/USD", entry=500.0, stop=450.0))
        btc = decide(Fetcher(quote=q(symbol="BTC/USD", bid=bid, ask=ask)),
                     sig(symbol="BTC/USD", entry=500.0, stop=450.0))
        assert sol.approved is True, sol.message
        assert btc.reason == RejectionReason.SPREAD_TOO_WIDE

    def test_19b_equity_uses_100_not_a_crypto_bound(self):
        """A 50 bps equity book passes (inside 100) where the same width
        would fail every crypto bound."""
        d = decide(Fetcher(quote=q(bid=99.75, ask=100.25)),
                   sig(entry=100.0, stop=90.0))
        assert d.approved is True, d.message

    def test_20b_locked_book_accepts(self):
        d = decide(Fetcher(quote=q(bid=400.0, ask=400.0)), sig())
        assert d.approved is True, d.message


# ===========================================================================
# 22-26  ONE SOURCE OF TRUTH, ONE PIECE OF EVIDENCE
# ===========================================================================

class TestEvidence:

    def test_22_no_max_spread_pct_attribute_remains(self):
        assert not hasattr(rm(Fetcher()), "_max_spread_pct")

    def test_23_no_max_spread_pct_fallback_remains(self):
        code = _code_only(_read("core/risk_manager.py"))
        assert "max_spread_pct" not in code
        assert "0.005" not in code
        import yaml
        cfg = yaml.safe_load(_read("config/settings.yaml"))
        assert "max_spread_pct" not in cfg["risk"]

    def test_24_the_same_quote_is_used_for_freshness_and_spread(self):
        """
        A fetcher that returns a DIFFERENT quote on each call: fresh-but-wide
        first, then stale-but-narrow. If the gate fetched twice, the second
        quote could launder the first's width. One fetch means the verdict
        must come from quote #1.
        """
        seq = [q(bid=390.0, ask=420.0),                 # wide, fresh
               q(bid=399.5, ask=400.5, age_seconds=0)]  # narrow, fresh
        f = Fetcher(quote=lambda _s: seq.pop(0))
        d = decide(f, sig())
        assert f.count == 1, "a second fetch would change the verdict"
        assert d.reason == RejectionReason.SPREAD_TOO_WIDE
        assert seq, "the second quote must never have been requested"

    def test_25_fetch_count_is_exactly_one_on_every_outcome(self):
        for quote in (q(), q(bid=390.0, ask=420.0), q(age_seconds=30.0),
                      q(bid=0.0, ask=0.0), q(bid=401.0, ask=400.0)):
            f = Fetcher(quote=quote)
            decide(f, sig())
            assert f.count == 1

    def test_26_validated_bid_ask_reach_the_signal(self):
        s = sig()
        assert (s.bid, s.ask) == (0.0, 0.0)
        d = rm(Fetcher(quote=q(bid=399.25, ask=400.75))).validate_signal(
            s, PORT)
        assert d.approved is True, d.message
        assert s.bid == 399.25 and s.ask == 400.75

    @pytest.mark.parametrize("quote,none_", [
        (q(bid=390.0, ask=420.0), False),
        (q(age_seconds=30.0), False),
        (q(bid=0.0, ask=0.0), False),
        (None, True),
    ])
    def test_26b_refusal_leaves_bid_ask_untouched(self, quote, none_):
        """A partially populated signal must never escape the gate."""
        s = sig()
        decide(Fetcher(quote=quote, returns_none=none_), s)
        assert (s.bid, s.ask) == (0.0, 0.0)

    def test_26c_sell_never_gets_quote_evidence(self):
        s = sig(side="sell")
        decide(Fetcher(), s)
        assert (s.bid, s.ask) == (0.0, 0.0)


# ===========================================================================
# 27-30  EXECUTION AND EXIT PATHS
# ===========================================================================

class TestExecutionPaths:

    def test_27_buy_refusal_prevents_submission(self):
        """Structural: both decision sites guard submit_order on approval, so
        a gate refusal cannot reach the broker."""
        src = _code_only(_read("core/orchestrator.py"))
        assert src.count("order_executor.submit_order(") == 2
        for chunk in src.split("order_executor.submit_order(")[:-1]:
            tail = chunk[-700:]
            assert "if risk_decision.approved:" in tail, (
                "every submit_order must sit under an approval guard"
            )

    def test_27b_a_refused_decision_is_not_approved(self):
        for quote in (q(bid=390.0, ask=420.0), q(age_seconds=30.0),
                      q(bid=0.0, ask=0.0)):
            assert decide(Fetcher(quote=quote), sig()).approved is False

    def test_28_reduction_remains_available_under_total_quote_failure(self):
        """The core safety property: the feed is dead, and the SELL still
        goes through the ordinary risk chain."""
        f = Fetcher(raises=RuntimeError("feed dead"))
        d = decide(f, sig(side="sell"))
        assert f.count == 0
        assert d.approved is True, d.message

    def test_29_trailing_stop_exit_bypasses_the_gate(self):
        """`_update_trailing_stops` calls modify_stop directly and never
        routes through validate_signal, so the gate cannot reach it."""
        from core.orchestrator import Orchestrator
        code = _code_only(Orchestrator._update_trailing_stops)
        assert "modify_stop" in code
        assert "validate_signal" not in code
        assert "quote" not in code.lower()

    def test_30_circuit_breaker_close_path_bypasses_the_gate(self):
        """
        INVERTED BY CIRCUIT-BREAKER L1. The bar thread used to call
        `close_all_positions` directly on a breaker trip. That unprotected
        liquidation was retired: `_on_bar` now only OBSERVES the halt, and
        neither evaluates the breaker nor liquidates.
        """
        from core.orchestrator import Orchestrator
        code = _code_only(Orchestrator._on_bar)
        assert "close_all_positions" not in code
        assert "liquidate_all" not in code
        assert ".evaluate(" not in code
        assert "circuit_breaker.is_halted()" in code

        executor = _code_only(_read("core/order_executor.py"))
        for name in ("def close_position", "def close_all_positions",
                     "def modify_stop"):
            assert name in executor
        assert "validate_signal" not in executor

    def test_30b_execute_rebalance_still_keeps_sell_legs(self):
        """
        INVERTED (F17 legacy-submission containment). The per-leg rebalance
        treatment B2b once cited as precedent no longer exists: the whole
        rebalance route refuses unconditionally, so neither leg is ever
        sent and there is no buy-dropping branch left to keep or lose.
        """
        from core.order_executor import OrderExecutor
        code = _code_only(OrderExecutor.execute_rebalance)
        assert "raise LegacySubmissionRefused(" in code
        assert "buys_allowed" not in code and "buys = []" not in code

    def test_30c_a3_backstop_is_still_buy_only(self):
        """
        R2-B3b moved the retry-time A3 check from `_submit_market_retry`
        (now SELL-only) to `_submit_bounded_retry` (BUY only). A3 still gates
        exactly the exposure-INCREASING boundaries.
        """
        from core.order_executor import OrderExecutor
        entry = _code_only(OrderExecutor.submit_order)
        assert "_refuse_if_stale_for_new_exposure" in entry
        assert '== "buy"' in entry

        bounded = _code_only(OrderExecutor._submit_bounded_retry)
        assert "_refuse_if_stale_for_new_exposure" in bounded

        market = _code_only(OrderExecutor._submit_market_retry)
        assert "_refuse_if_stale_for_new_exposure" not in market, (
            "the SELL-only retry must not carry a dead BUY-only branch"
        )
        assert "alpaca_OrderSide.SELL" in market


# ===========================================================================
# 31-35  ALERT COUNTER STATE
# ===========================================================================

class _Alerts:
    def __init__(self):
        self.calls = []

    def order_rejected(self, symbol, rejection_reason, consecutive_rejections):
        self.calls.append((symbol, rejection_reason, consecutive_rejections))


def _orc():
    """A bare Orchestrator carrying only the state the counter needs."""
    from core.orchestrator import Orchestrator
    o = object.__new__(Orchestrator)
    o._quote_gate_rejections = {}
    o._quote_gate_alerted = set()
    o.alert_manager = _Alerts()
    return o


def _decision(reason, approved=False):
    from core.risk_manager import CircuitBreakerStatus, RiskDecision
    return RiskDecision(approved=approved, reason=reason,
                        cb_status=CircuitBreakerStatus.CLEAR)


class TestAlertCounter:

    def test_31_alert_fires_once_at_three_and_never_again(self):
        o = _orc()
        s = sig()
        d = _decision(RejectionReason.QUOTE_STALE)

        o._record_quote_gate_outcome(s, d)
        assert o.alert_manager.calls == [], "1 refusal: no alert"
        o._record_quote_gate_outcome(s, d)
        assert o.alert_manager.calls == [], "2 refusals: no alert"
        o._record_quote_gate_outcome(s, d)
        assert len(o.alert_manager.calls) == 1, "3 refusals: exactly one"
        assert o.alert_manager.calls[0] == ("SPY", "quote_stale", 3)

        for _ in range(5):
            o._record_quote_gate_outcome(s, d)
        assert len(o.alert_manager.calls) == 1, "4+ must not re-alert"
        assert o._quote_gate_rejections[("SPY", "quote_stale")] == 8, (
            "counting continues even though alerting does not"
        )

    def test_32_counters_are_independent_per_symbol(self):
        o = _orc()
        d = _decision(RejectionReason.SPREAD_TOO_WIDE)
        for _ in range(3):
            o._record_quote_gate_outcome(sig(symbol="SPY"), d)
        o._record_quote_gate_outcome(sig(symbol="QQQ"), d)
        assert o._quote_gate_rejections[("SPY", "spread_too_wide")] == 3
        assert o._quote_gate_rejections[("QQQ", "spread_too_wide")] == 1
        assert [c[0] for c in o.alert_manager.calls] == ["SPY"]

    def test_33_counters_are_independent_per_reason(self):
        """QUOTE_STALE and SPREAD_TOO_WIDE must NOT share a counter: they are
        different faults needing different operator actions."""
        o = _orc()
        s = sig()
        for _ in range(2):
            o._record_quote_gate_outcome(
                s, _decision(RejectionReason.QUOTE_STALE))
        for _ in range(2):
            o._record_quote_gate_outcome(
                s, _decision(RejectionReason.SPREAD_TOO_WIDE))
        assert o.alert_manager.calls == [], (
            "2+2 must not add up to the threshold of 3"
        )
        assert o._quote_gate_rejections == {
            ("SPY", "quote_stale"): 2,
            ("SPY", "spread_too_wide"): 2,
        }

    def test_33b_all_five_gate_reasons_are_counted(self):
        o = _orc()
        for reason in (RejectionReason.QUOTE_UNAVAILABLE,
                       RejectionReason.QUOTE_INVALID,
                       RejectionReason.QUOTE_STALE,
                       RejectionReason.SPREAD_TOO_WIDE,
                       RejectionReason.SPREAD_THRESHOLD_MISSING):
            o._record_quote_gate_outcome(sig(), _decision(reason))
        assert len(o._quote_gate_rejections) == 5

    def test_33c_non_gate_reasons_are_not_counted(self):
        """A duplicate signal or an exposure cap says nothing about quote
        health."""
        o = _orc()
        for reason in (RejectionReason.DUPLICATE_SIGNAL,
                       RejectionReason.TOTAL_EXPOSURE,
                       RejectionReason.CIRCUIT_BREAKER_HALTED,
                       RejectionReason.MAX_DAILY_TRADES):
            o._record_quote_gate_outcome(sig(), _decision(reason))
        assert o._quote_gate_rejections == {}

    def test_34_approved_buy_clears_all_gate_state_for_that_symbol(self):
        """
        The documented reset choice. An approved BUY cannot say WHICH reason
        recovered, and a quote that is fresh AND narrow means every quote
        fault for that symbol has cleared -- so passage clears them all.
        """
        o = _orc()
        for _ in range(3):
            o._record_quote_gate_outcome(
                sig(), _decision(RejectionReason.QUOTE_STALE))
        o._record_quote_gate_outcome(
            sig(), _decision(RejectionReason.SPREAD_TOO_WIDE))
        o._record_quote_gate_outcome(sig(symbol="QQQ"),
                                     _decision(RejectionReason.QUOTE_INVALID))
        assert len(o.alert_manager.calls) == 1

        o._record_quote_gate_outcome(
            sig(), _decision(RejectionReason.APPROVED, approved=True))

        assert not [k for k in o._quote_gate_rejections if k[0] == "SPY"], (
            "every SPY counter must clear, not just the last reason"
        )
        assert not [k for k in o._quote_gate_alerted if k[0] == "SPY"], (
            "the latch must clear too, or recovery could never re-alert"
        )
        assert ("QQQ", "quote_invalid") in o._quote_gate_rejections, (
            "another symbol's state must survive"
        )

    def test_34b_after_reset_a_new_run_can_alert_again(self):
        o = _orc()
        s, d = sig(), _decision(RejectionReason.QUOTE_STALE)
        for _ in range(3):
            o._record_quote_gate_outcome(s, d)
        o._record_quote_gate_outcome(
            s, _decision(RejectionReason.APPROVED, approved=True))
        for _ in range(3):
            o._record_quote_gate_outcome(s, d)
        assert len(o.alert_manager.calls) == 2

    def test_35_sell_does_not_clear_buy_gate_state(self):
        """A routine reduction must not wipe accumulated degradation and hide
        a persistently unusable feed."""
        o = _orc()
        for _ in range(3):
            o._record_quote_gate_outcome(
                sig(), _decision(RejectionReason.QUOTE_STALE))
        before = dict(o._quote_gate_rejections)

        o._record_quote_gate_outcome(
            sig(side="sell"), _decision(RejectionReason.APPROVED,
                                        approved=True))
        assert o._quote_gate_rejections == before
        assert ("SPY", "quote_stale") in o._quote_gate_alerted

    def test_35b_sell_refusals_are_not_counted_either(self):
        o = _orc()
        o._record_quote_gate_outcome(
            sig(side="sell"), _decision(RejectionReason.QUOTE_STALE))
        assert o._quote_gate_rejections == {}

    def test_35c_non_gate_rejection_does_not_clear_state(self):
        o = _orc()
        for _ in range(2):
            o._record_quote_gate_outcome(
                sig(), _decision(RejectionReason.QUOTE_STALE))
        o._record_quote_gate_outcome(
            sig(), _decision(RejectionReason.DUPLICATE_SIGNAL))
        assert o._quote_gate_rejections[("SPY", "quote_stale")] == 2

    def test_35d_counter_state_is_session_scoped_only(self):
        """Not persisted, not in the snapshot schema -- a restart re-earns
        degraded status from observation, exactly like A4's feed health."""
        src = _code_only(_read("core/orchestrator.py"))
        save = src.split("def _save_snapshot")[1].split("def ")[0]
        assert "_quote_gate_rejections" not in save
        assert "_quote_gate_alerted" not in save
        restore = src.split("def _restore_snapshot")[1].split("def ")[0]
        assert "_quote_gate" not in restore


# ===========================================================================
# 36-37  DURABLE LOGGING AND ALERT ARGUMENTS
# ===========================================================================

class TestObservability:

    def test_36_log_rejection_called_for_each_gate_refusal(self):
        from unittest.mock import MagicMock
        for quote, none_, expected in (
            (q(bid=390.0, ask=420.0), False, "spread_too_wide"),
            (q(age_seconds=30.0), False, "quote_stale"),
            (q(bid=0.0, ask=0.0), False, "quote_invalid"),
            (None, True, "quote_unavailable"),
        ):
            log = MagicMock()
            decide(Fetcher(quote=quote, returns_none=none_), sig(),
                   logger=log)
            log.log_rejection.assert_called_once()
            kw = log.log_rejection.call_args.kwargs
            assert kw["symbol"] == "SPY"
            assert kw["side"] == "buy"
            assert kw["rejection_reason"] == expected
            assert kw["proposed_weight"] == 0.10
            assert kw["regime"] == "low_vol"

    def test_36b_no_log_rejection_on_success_or_on_sell(self):
        from unittest.mock import MagicMock
        log = MagicMock()
        decide(Fetcher(), sig(), logger=log)
        log.log_rejection.assert_not_called()

        log2 = MagicMock()
        decide(Fetcher(raises=RuntimeError("x")), sig(side="sell"),
               logger=log2)
        log2.log_rejection.assert_not_called()

    def test_36c_logging_failure_does_not_break_the_gate(self):
        """Observability must never turn a refusal into an exception."""
        class _Broken:
            def log_rejection(self, **kw):
                raise RuntimeError("disk full")
        d = decide(Fetcher(returns_none=True), sig(), logger=_Broken())
        assert d.reason == RejectionReason.QUOTE_UNAVAILABLE

    def test_36d_refusal_messages_carry_no_sensitive_material(self):
        msgs = []
        for quote, none_ in ((q(bid=390.0, ask=420.0), False),
                             (q(age_seconds=30.0), False),
                             (q(bid=0.0, ask=0.0), False),
                             (q(bid=401.0, ask=400.0), False),
                             (None, True)):
            msgs.append(decide(Fetcher(quote=quote, returns_none=none_),
                               sig()).message.lower())
        for m in msgs:
            for token in ("api_key", "apikey", "secret", "account_id",
                          "buying_power", "balance", "portfolio", "qty="):
                assert token not in m, f"{token!r} in {m!r}"
        assert all("spy" in m for m in msgs)

    def test_37_order_rejected_receives_symbol_reason_and_count(self):
        o = _orc()
        d = _decision(RejectionReason.SPREAD_THRESHOLD_MISSING)
        for _ in range(3):
            o._record_quote_gate_outcome(sig(symbol="SOL/USD"), d)
        assert o.alert_manager.calls == [
            ("SOL/USD", "spread_threshold_missing", 3)]

    def test_37b_alert_failure_does_not_break_the_loop(self):
        class _Broken:
            def order_rejected(self, *a, **k):
                raise RuntimeError("webhook down")
        o = _orc()
        o.alert_manager = _Broken()
        for _ in range(3):
            o._record_quote_gate_outcome(
                sig(), _decision(RejectionReason.QUOTE_STALE))
        assert o._quote_gate_rejections[("SPY", "quote_stale")] == 3

    def test_37c_alert_manager_rate_limiting_was_not_modified(self):
        code = _code_only(_read("core/alerts.py"))
        assert "def _is_rate_limited" in code
        assert "rate_limited = self._is_rate_limited(event.event_type)" in code
        from core.alerts import AlertManager
        src = _code_only(AlertManager.order_rejected)
        assert "if consecutive_rejections < 3:" in src, (
            "AlertManager's own floor must be untouched"
        )


# ===========================================================================
# 38-42  B3 BOUNDARY
#
# B2 guarantees quote and spread quality at RiskDecision time ONLY. It says
# nothing about conditions at fill or retry time. These pin that B3 has not
# landed and that B2b did not quietly start it.
# ===========================================================================

class TestB3Boundary:

    def test_38_executor_change_is_confined_to_retry_reconciliation(self):
        """
        Was "byte-identical to the parent commit". R2-B3a legitimately edits
        the executor -- that is its subject -- so the boundary narrows from
        "untouched" to "touched ONLY for retry quantity and order-state
        correctness". Pricing, quote fetching and spread policy stay out;
        those are R2-B3b.
        """
        code = _code_only(_read("core/order_executor.py"))
        # B3a's additions are present...
        for added in ("_reconcile_for_retry", "_clamp_sell_retry_qty",
                      "_TERMINAL_DEAD_STATUSES", "_RetryPlan"):
            assert added in code, f"{added} missing from B3a"
        # ...and the pre-B3a double-fill pattern is gone.
        assert "record.status = OrderStatus.CANCELLED\n\n        if self._retry_as_market:" \
            not in code, "the unconditional local CANCELLED assertion must be gone"

    def test_38b_executor_validates_only_at_retry_time(self):
        """
        Was "carries no quote or spread token". R2-B3b gives the executor
        execution-time validation, which is its whole purpose. What must stay
        absent is any way for it to build its own evidence or policy.
        """
        code = _code_only(_read("core/order_executor.py"))
        assert "assert_quote_usable" in code
        assert "check_spread(verdict)" in code
        for token in ("get_latest_quote", "MarketData(", "SpreadPolicy(",
                      "assess_spread", "spread_bounds_from_config",
                      "get_asset", "get_all_assets"):
            assert token not in code, f"{token} reached the executor"

    def test_39_limit_pricing_unchanged(self):
        from core.order_executor import OrderExecutor
        code = _code_only(OrderExecutor._compute_limit_price)
        assert "current_price * (1.0 + self._offset_pct)" in code
        assert "current_price * (1.0 - self._offset_pct)" in code
        for token in ("bid", "ask", "mid", "quote"):
            assert token not in code, (
                f"limit price references {token}; repricing is R2-B3"
            )
        assert list(inspect.signature(
            OrderExecutor._compute_limit_price).parameters) == [
                "self", "current_price", "side"]

    def test_40_market_retry_unchanged(self):
        from core.order_executor import OrderExecutor
        code = _code_only(OrderExecutor._submit_market_retry)
        assert "MarketOrderRequest(" in code
        assert "limit_price" not in code.split("MarketOrderRequest(")[1][:400]
        for token in ("assert_quote_usable", "assess_spread",
                      "get_latest_quote"):
            assert token not in code, f"{token} in the retry; that is R2-B3"

    def test_40b_order_timeout_unchanged(self):
        import yaml
        cfg = yaml.safe_load(_read("config/settings.yaml"))
        assert cfg["broker"]["order_timeout_seconds"] == 30
        assert cfg["broker"]["retry_as_market"] is True

    def test_41_trade_signal_quote_asof_still_absent(self):
        names = {f.name for f in fields(TradeSignal)}
        assert "quote_asof" not in names, "TradeSignal.quote_asof is R2-B3"
        assert {"market_data_asof", "regime_asof", "bid", "ask"} <= names

    def test_42_entry_price_fallback_defect_still_pinned(self):
        code = _code_only(_read("core/orchestrator.py"))
        assert "entry_price = 1.0" in code, (
            "the literal 1.0 fallback is a known deferred defect; fixing it "
            "is a different step"
        )

    def test_42b_equity_bound_is_shorter_than_the_order_timeout(self):
        """
        The B2/B3 seam, quantified. A quote validated at decision time can be
        15s old at most, and the limit order polls for up to 30s before the
        market retry -- so the validated quote CAN age out mid-flight. That
        gap is exactly what B3 exists to close, and the ordering of these two
        numbers is what makes a re-fetch mandatory rather than optional.
        """
        import yaml
        cfg = yaml.safe_load(_read("config/settings.yaml"))
        assert (cfg["risk"]["equity_quote_max_age_seconds"]
                < cfg["broker"]["order_timeout_seconds"])


# ===========================================================================
# THE NO-SHORT ASSUMPTION
#
# The SELL bypass is safe ONLY because a sell can never open a position.
# ===========================================================================

class TestNoShortAssumption:

    def test_direction_has_no_short_member(self):
        from core.regime_strategies import Direction
        names = {d.name for d in Direction}
        assert names == {"LONG", "FLAT"}, (
            "a SHORT direction would make `side == 'sell'` ambiguous between "
            "a reduction and NEW exposure, and the B2b SELL bypass would "
            "then skip the gate on an exposure-INCREASING trade. Revisit "
            "RiskManager._quote_and_spread_gate before adding one."
        )

    def test_signal_construction_only_ever_emits_long_or_flat(self):
        code = _code_only(_read("core/orchestrator.py"))
        assert "Direction.SHORT" not in code
        assert code.count("Direction.LONG if side ==") == 2

    def test_strategy_module_documents_long_only(self):
        assert "ALWAYS LONG" in _read("core/regime_strategies.py")

    def test_the_gate_keys_on_side_not_on_direction(self):
        """RiskManager sees a TradeSignal, which carries `side`, so the gate
        must read that -- and the mapping from Direction to side lives in the
        Orchestrator."""
        code = _code_only(inspect.getsource(RiskManager.validate_signal))
        assert '"buy"' in code
        assert "Direction" not in code
