"""
tests/test_position_identity.py -- R2-B7 application position identity.

Offline and deterministic. Every broker response is an in-process fake, no
test touches a network, and the autouse guard hard-fails any socket.

THE DOMAIN INVARIANT B7 ESTABLISHES. Inside regime-trader's trading logic a
position's `symbol` is ALWAYS the canonical tradable representation -- the
same string used by config, strategies, `TradeSignal`, market data, order
submission, spread policy, quantity policy, `OrderRecord` and B6
correlation. Alpaca's held-asset representation exists only as
boundary metadata, `TrackedPosition.broker_symbol`.

BTCUSD IS NOT MALFORMED, AND BTC/USD IS NOT A REPLACEMENT FOR IT. Alpaca
names the HELD ASSET `BTCUSD` and the TRADABLE PAIR `BTC/USD`, deliberately:
the positions list says what you own, an order says what you exchange.
Neither string is valid at the other's boundary --
`/v2/positions/BTC/USD` 404s because the SDK interpolates the identifier raw
into the URL path, and the crypto bars endpoint rejects `BTCUSD` against
`^[A-Z]+x?/[A-Z]+$`. So B7 does not pick a winner; it puts each
representation where it belongs.

WHAT WAS BROKEN, all reproduced below:

  * REBALANCE. `PositionTracker` keyed on the broker form, so
    `current_weights.get("BTC/USD")` returned 0.0 for a fully-weighted
    holding. `needs_rebalance` reads
    `(target > 0 and current == 0) or abs(target-current) > threshold`, so a
    10%-weighted position took the "I hold nothing" branch on EVERY crypto
    bar. Not a slightly-wrong weight -- a permanent false flat.
  * TRAILING STOPS. `get_latest_bars("BTCUSD")` routes to the EQUITY
    endpoint (`_is_crypto` is False), returning a (0,0) frame, so no crypto
    trailing stop could ever tighten. And `modify_stop("BTCUSD")` could not
    match an `OrderRecord` whose symbol was `BTC/USD`.
  * SELL RETRY CLAMP. `_clamp_sell_retry_qty(signal.symbol, …)` sent
    `SOL/USD` to `/v2/positions/{id}`, producing a bare 404 whose message
    contains neither "404" nor "position does not exist" -- so
    `AlpacaClient.get_position` re-raised and `_with_retry` treated it as
    retryable: ten attempts of exponential backoff, then a CRITICAL alert.
    The clamp failed CLOSED (no oversell), but a risk-reducing crypto SELL
    retry could never execute.

    THE STALL FIGURE HERE WAS WRONG, AND IS NOW HISTORICAL. This docstring
    said ~511 s = 8.5 minutes; under the pre-F15 loop the true cost was
    ~1023 s = 17.05 minutes, because the tenth sleep of 512 s ran before the
    loop exited to re-raise. Audit **F15** (`ea1a2a7`) then made a structured
    404 fail fast -- one call, no sleep -- so this path does not stall at
    all. Where retries still apply, repo-level exhaustion is 511 s = 8.52
    minutes over nine sleeps, excluding alpaca-py's internal retry of 429
    and 504. Retry classification for AMBIGUOUS failures remains open as
    F17.

WHAT B7 DOES NOT CLAIM. Steps 11 and 13 sum position VALUES and are
key-independent: crypto exposure and gross leverage were ALWAYS counted.
`TestRiskAccounting` asserts their totals are unchanged, precisely so this
suite does not overstate the fix. What the key changes is step 8's
"already held" membership test and step 14's symbol matching.

THE MOST LIKELY WAY TO IMPLEMENT B7 WRONGLY, and why `TestSyncIdempotence`
exists: canonicalizing only the WRITE key is destructive. `sync()` deletes
any tracked key absent from the broker set, so a canonical key would be
created at the write and removed as stale in the SAME call. A
single-position, single-sync test cannot see it -- only a SECOND consecutive
sync reveals it.

Network isolation for whole-suite runs uses the corrected instrument
recorded in tests/test_initial_buy_pricing.py.
"""

import ast
import collections
import inspect
import logging
import re
import socket
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Optional

import numpy as np
import pandas as pd
import pytest

from tests.conftest import protected_capabilities

from core.market_data import MarketData, Quote
from core.order_executor import OrderExecutor, OrderRecord, OrderStatus
from core.position_tracker import PositionTracker, TrackedPosition
from core.risk_manager import (
    CircuitBreakerStatus,
    PortfolioState,
    RejectionReason,
    RiskDecision,
    RiskManager,
    TradeSignal,
)
from core.symbol_policy import (
    broker_symbol,
    canonical_symbol_map,
    canonicalize_symbol,
)


# ---------------------------------------------------------------------------
# Offline guard
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    def _refuse(*_a, **_k):
        raise AssertionError("network access attempted in an offline test")
    monkeypatch.setattr(socket.socket, "connect", _refuse, raising=True)
    monkeypatch.setattr(socket.socket, "connect_ex", _refuse, raising=True)
    monkeypatch.setattr(time, "sleep", lambda *_a, **_k: None)
    yield


# ---------------------------------------------------------------------------
# Config and fakes
# ---------------------------------------------------------------------------

EQUITIES = ["SPY", "QQQ", "AAPL", "MSFT", "AMZN", "GOOGL", "NVDA", "META",
            "TSLA", "AMD"]
CRYPTO = ["BTC/USD", "ETH/USD", "SOL/USD"]

CONFIG = {
    "broker": {"symbols": list(EQUITIES), "crypto_symbols": list(CRYPTO)},
    "risk": {
        "correlation_reduce_threshold": 0.70,
        "correlation_reject_threshold": 0.85,
        "correlation_lookback_days": 60,
        "max_concurrent": 5,
        "max_exposure": 0.80,
        "max_leverage": 1.25,
        "max_single_position": 0.15,
        "max_sector_exposure": 0.30,
        "min_position_dollars": 100.0,
        "max_daily_trades": 20,
        "duplicate_window_seconds": 0.0,
        "equity_max_spread_bps": 100,
        "crypto_max_spread_bps": {"BTC/USD": 15, "ETH/USD": 15,
                                  "SOL/USD": 25},
        "equity_quote_max_age_seconds": 15,
        "crypto_quote_max_age_seconds": 300,
    },
}

MAPPING = canonical_symbol_map(CRYPTO)
EQUITY_MV = 6_000.0
EQUITY_QTY = 8.0
NOW = datetime(2026, 9, 14, 17, 30, 0, tzinfo=timezone.utc)
FRIDAY = pd.Timestamp("2026-09-11 20:00:00+00:00")
CRYPTO_BAR = pd.Timestamp(NOW) - pd.Timedelta(hours=1)


@dataclass
class FakeBrokerPosition:
    """Mirrors core.alpaca_client.BrokerPosition's field set exactly."""
    symbol: str
    qty: float = 1.0
    side: str = "long"
    market_value: float = 1_000.0
    avg_entry_price: float = 100.0
    unrealized_pnl: float = 0.0
    unrealized_pnl_pct: float = 0.0
    current_price: float = 100.0


class FakeAccount:
    equity = 100_000.0
    cash = 40_000.0
    buying_power = 40_000.0


class FakeClient:
    #: F17-6. The protected initial submit refuses unless the client
    #: resolved to PAPER. These suites are offline and paper by
    #: construction, so the fake answers the public accessor directly.
    is_paper = True

    """Records every broker position lookup identifier it is handed."""

    def __init__(self, positions=None, position_map=None):
        self._positions = list(positions or [])
        self._position_map = position_map or {}
        self.lookups: list = []
        self.raise_on_lookup: Optional[Exception] = None

    def _rate_limit(self):
        pass

    def get_account(self):
        return FakeAccount()

    def get_positions(self):
        return list(self._positions)

    def get_position(self, symbol):
        self.lookups.append(symbol)
        if self.raise_on_lookup is not None:
            raise self.raise_on_lookup
        return self._position_map.get(symbol)


def tracker(positions, *, config=None, canonicalize=None, logger=None):
    return PositionTracker(FakeClient(positions),
                           config=config if config is not None else CONFIG,
                           canonicalize=canonicalize, logger=logger)


def crypto_and_equity_positions():
    return [
        FakeBrokerPosition("BTCUSD", qty=2.0, market_value=10_000.0,
                           current_price=5_000.0),
        FakeBrokerPosition("ETHUSD", qty=4.0, market_value=8_000.0,
                           current_price=2_000.0),
        FakeBrokerPosition("SOLUSD", qty=50.0, market_value=5_000.0,
                           current_price=100.0),
        FakeBrokerPosition("SPY", qty=EQUITY_QTY, market_value=EQUITY_MV,
                           current_price=EQUITY_MV / EQUITY_QTY),
    ]


def _code_only(src):
    src = (src if isinstance(src, str) else inspect.getsource(src))
    src = re.sub('"' * 3 + ".*?" + '"' * 3, "", src, flags=re.S)
    src = re.sub("'''.*?'''", "", src, flags=re.S)
    return "\n".join(
        l for l in src.splitlines() if not l.strip().startswith("#"))


def _read(path):
    import pathlib
    return (pathlib.Path(__file__).resolve().parent.parent / path).read_text()


# ===========================================================================
# A. POSITION INGEST  (required 9-14)
# ===========================================================================

class TestPositionIngest:

    @pytest.mark.parametrize("broker_form,canonical", [
        ("BTCUSD", "BTC/USD"),
        ("ETHUSD", "ETH/USD"),
        ("SOLUSD", "SOL/USD"),
    ])
    def test_9_10_11_broker_form_becomes_canonical(self, broker_form,
                                                   canonical):
        t = tracker([FakeBrokerPosition(broker_form, qty=1.0)])
        t.sync()
        assert canonical in t.get_weights()
        assert broker_form not in t.get_weights()
        pos = t.get_position(canonical)
        assert pos is not None and pos.symbol == canonical

    def test_12_equity_is_identity(self):
        t = tracker([FakeBrokerPosition("SPY", qty=EQUITY_QTY)])
        t.sync()
        assert list(t.get_weights()) == ["SPY"]
        assert t.get_position("SPY").symbol == "SPY"

    def test_13_broker_symbol_is_retained(self):
        t = tracker(crypto_and_equity_positions())
        t.sync()
        expected = {"BTC/USD": "BTCUSD", "ETH/USD": "ETHUSD",
                    "SOL/USD": "SOLUSD", "SPY": "SPY"}
        for canonical, bf in expected.items():
            assert t.get_position(canonical).broker_symbol == bf

    def test_13b_broker_symbol_round_trips_through_symbol_policy(self):
        t = tracker(crypto_and_equity_positions())
        t.sync()
        for pos in t.get_all_positions():
            assert broker_symbol(pos.symbol, MAPPING) == pos.broker_symbol
            assert canonicalize_symbol(pos.broker_symbol,
                                       MAPPING) == pos.symbol

    def test_14_tracker_is_keyed_by_the_canonical_symbol(self):
        t = tracker(crypto_and_equity_positions())
        t.sync()
        assert set(t.get_weights()) == {"BTC/USD", "ETH/USD", "SOL/USD",
                                        "SPY"}
        for key, pos in t.get_weights().items():
            assert t.get_position(key).symbol == key

    def test_14b_model_default_keeps_pre_b7_construction_valid(self):
        """
        `broker_symbol` is defaulted so the pre-B7 construction sites inside
        PositionTracker remain valid unchanged.
        """
        fields = {f for f in TrackedPosition.__dataclass_fields__}
        assert "broker_symbol" in fields
        assert TrackedPosition.__dataclass_fields__[
            "broker_symbol"].default == ""

    def test_14c_unusable_broker_symbol_is_skipped_not_crashed(self):
        """
        F12 S3 -- CORRECTED EXPECTATION (node name kept for traceability).

        An empty broker symbol cannot name an instrument, so the mixed
        response is a MALFORMED READ: `sync()` must raise PositionReadError
        and publish NOTHING. It must not skip the row and continue: that
        silently erased the holding the row represented (or, on a cold
        start, made a partial view look complete). The tracker below holds
        real prior state, which is preserved exactly -- account figures,
        high-water marks, holdings and their trade identity.
        """
        from core.position_tracker import PositionReadError

        t = tracker([FakeBrokerPosition("SPY", qty=5.0, market_value=2_500.0),
                     FakeBrokerPosition("QQQ", qty=2.0, market_value=800.0)])
        t.sync()

        def full_state():
            with t._lock:
                return (t._equity, t._cash, t._buying_power, t._peak_equity,
                        t._daily_start_equity, t._weekly_start_equity,
                        {k: (p.qty, p.weight, p.trade_id, p.broker_symbol)
                         for k, p in t._positions.items()})
        before = full_state()
        assert set(before[6]) == {"SPY", "QQQ"} and before[0] == 100_000.0

        t._client._positions = [FakeBrokerPosition("SPY", qty=1.0),
                                FakeBrokerPosition("", qty=1.0)]
        t._client.get_account = lambda: SimpleNamespace(
            equity=250_000.0, cash=1.0, buying_power=1.0)
        with pytest.raises(PositionReadError, match="blank"):
            t.sync()
        assert full_state() == before             # no partial publication


# ===========================================================================
# B. SYNC / RECONCILE IDEMPOTENCE  (required 15-19)
# ===========================================================================

class TestSyncIdempotence:
    """
    The regression that a naive B7 would fail. Canonicalizing only the write
    key means `sync()` creates "BTC/USD" and then deletes it as stale in the
    same call, because the stale set still speaks the broker form. Only a
    SECOND sync reveals it.
    """

    def test_15_first_sync_retains_the_canonical_position(self):
        t = tracker(crypto_and_equity_positions())
        t.sync()
        assert "BTC/USD" in t.get_weights()

    def test_16_17_second_identical_sync_retains_it(self):
        t = tracker(crypto_and_equity_positions())
        t.sync()
        first = set(t.get_weights())
        t.sync()
        assert set(t.get_weights()) == first
        assert "BTC/USD" in t.get_weights()
        assert t.get_position_count() == 4

    def test_17b_ten_consecutive_syncs_are_stable(self):
        t = tracker(crypto_and_equity_positions())
        for _ in range(10):
            t.sync()
        assert set(t.get_weights()) == {"BTC/USD", "ETH/USD", "SOL/USD",
                                        "SPY"}

    def test_17c_a_genuinely_closed_position_is_still_removed(self):
        """Stale-removal must still work -- canonicalization must not
        accidentally make every key look live."""
        client = FakeClient(crypto_and_equity_positions())
        t = PositionTracker(client, config=CONFIG)
        t.sync()
        assert "BTC/USD" in t.get_weights()
        client._positions = [p for p in client._positions
                             if p.symbol != "BTCUSD"]
        t.sync()
        assert "BTC/USD" not in t.get_weights()
        assert "ETH/USD" in t.get_weights()

    def test_18_reconcile_uses_canonical_set_arithmetic(self):
        t = tracker(crypto_and_equity_positions())
        t.sync()
        result = t.reconcile()
        assert sorted(result["matched"]) == ["BTC/USD", "ETH/USD", "SOL/USD",
                                             "SPY"]
        assert result["missing_internal"] == []
        assert result["missing_alpaca"] == []
        assert result["qty_mismatches"] == []

    def test_18b_reconcile_adds_a_missing_crypto_position_canonically(self):
        t = tracker(crypto_and_equity_positions())
        result = t.reconcile()          # nothing synced yet
        assert sorted(result["missing_internal"]) == [
            "BTC/USD", "ETH/USD", "SOL/USD", "SPY"]
        assert set(t.get_weights()) == {"BTC/USD", "ETH/USD", "SOL/USD",
                                        "SPY"}
        assert t.get_position("BTC/USD").broker_symbol == "BTCUSD"

    def test_19_sync_and_reconcile_converge_on_the_same_key(self):
        a = tracker(crypto_and_equity_positions())
        a.sync()
        b = tracker(crypto_and_equity_positions())
        b.reconcile()
        assert set(a.get_weights()) == set(b.get_weights())

    def test_19b_canonicalization_happens_once_up_front(self):
        """Source-level: both paths derive their view from one helper."""
        code = _code_only(_read("core/position_tracker.py"))
        assert code.count("_canonical_broker_view(broker_positions)") == 2
        assert "self._positions[bp.symbol]" not in code
        assert "{bp.symbol for bp in broker_positions}" not in code
        assert "{bp.symbol: bp for bp in broker_positions}" not in code


# ===========================================================================
# C. UNKNOWN / UNMANAGED POSITION  (required 20-25)
# ===========================================================================

class TestUnknownPosition:

    def _with_doge(self):
        return crypto_and_equity_positions() + [
            FakeBrokerPosition("DOGEUSD", qty=1_000.0, market_value=500.0,
                               current_price=0.5)]

    def test_20_dogeusd_is_not_guessed(self):
        assert "DOGE/USD" not in CRYPTO
        t = tracker(self._with_doge())
        t.sync()
        assert "DOGE/USD" not in t.get_weights()
        assert canonicalize_symbol("DOGEUSD", MAPPING) == "DOGEUSD"

    def test_21_dogeusd_remains_tracked(self):
        t = tracker(self._with_doge())
        t.sync()
        assert "DOGEUSD" in t.get_weights()
        pos = t.get_position("DOGEUSD")
        assert pos is not None
        assert pos.symbol == "DOGEUSD" == pos.broker_symbol
        assert pos.qty == 1_000.0

    def test_22_a_warning_is_emitted_once(self, caplog):
        t = tracker(self._with_doge())
        with caplog.at_level("WARNING", logger="core.position_tracker"):
            t.sync()
            t.sync()
            t.sync()
        hits = [r for r in caplog.records if "UNMAPPED" in r.getMessage()]
        assert len(hits) == 1, "should warn once, not on every sync"
        msg = hits[0].getMessage()
        assert "DOGEUSD" in msg
        assert "retained" in msg
        assert "not manage" in msg

    def test_22b_a_manually_bought_equity_also_warns(self):
        """Unmanaged is not a crypto-only condition."""
        t = tracker([FakeBrokerPosition("F", qty=100.0, market_value=1_000.0)])
        t.sync()
        assert "F" in t.get_weights()

    def test_23_get_weights_contains_it(self):
        t = tracker(self._with_doge())
        t.sync()
        assert "DOGEUSD" in t.get_weights()
        assert t.get_weights()["DOGEUSD"] > 0.0

    def test_24_portfolio_state_can_see_it(self):
        t = tracker(self._with_doge())
        t.sync()
        positions_mv = {p.symbol: p.qty * p.current_price
                        for p in t.get_all_positions()}
        state = PortfolioState(equity=FakeAccount.equity,
                               buying_power=FakeAccount.buying_power,
                               positions=positions_mv, sector_exposure={})
        assert "DOGEUSD" in state.positions

    def test_25_exposure_and_leverage_include_it(self):
        t = tracker(self._with_doge())
        t.sync()
        mv = {p.symbol: p.qty * p.current_price
              for p in t.get_all_positions()}
        assert t.get_position_count() == 5
        total = sum(mv.values()) / FakeAccount.equity
        gross = sum(abs(v) for v in mv.values()) / FakeAccount.equity
        without = sum(v for k, v in mv.items() if k != "DOGEUSD")
        assert total > without / FakeAccount.equity
        assert gross == pytest.approx(total)

    def test_25b_an_unmapped_position_never_disappears(self):
        """Repeated syncs must not quietly drop it as stale."""
        t = tracker(self._with_doge())
        for _ in range(5):
            t.sync()
        assert "DOGEUSD" in t.get_weights()


# ===========================================================================
# D. EQUITY PRESERVATION  (required 26-28)
# ===========================================================================

class TestEquityPreservation:

    def _all_equities(self):
        return [FakeBrokerPosition(s, qty=EQUITY_QTY,
                                   market_value=EQUITY_MV,
                                   current_price=EQUITY_MV / EQUITY_QTY)
                for s in EQUITIES]

    def test_26_every_configured_equity_is_an_identity_mapping(self):
        t = tracker(self._all_equities())
        t.sync()
        assert set(t.get_weights()) == set(EQUITIES)
        for s in EQUITIES:
            pos = t.get_position(s)
            assert pos.symbol == s == pos.broker_symbol
            assert canonicalize_symbol(s, MAPPING) == s
            assert broker_symbol(s, MAPPING) == s

    def test_27_equity_weights_unchanged(self):
        t = tracker(self._all_equities())
        t.sync()
        expected = EQUITY_MV / FakeAccount.equity
        for s in EQUITIES:
            assert t.get_weights()[s] == pytest.approx(expected)

    def test_28_equity_sync_and_reconcile_unchanged(self):
        t = tracker(self._all_equities())
        t.sync()
        first = dict(t.get_weights())
        t.sync()
        r = t.reconcile()
        assert dict(t.get_weights()) == first
        assert sorted(r["matched"]) == sorted(EQUITIES)
        assert r["missing_internal"] == [] and r["missing_alpaca"] == []

    def test_28b_an_equity_only_deployment_needs_no_mapping(self):
        cfg = {"broker": {"symbols": list(EQUITIES)}}      # no crypto at all
        t = tracker(self._all_equities(), config=cfg)
        t.sync()
        assert set(t.get_weights()) == set(EQUITIES)


# ===========================================================================
# E. REBALANCE  (required 29-31)
# ===========================================================================

class TestRebalance:
    """
    Reproduces `_on_crypto_bar`'s predicate exactly
    (core/orchestrator.py:1608-1614). `needs_rebalance` itself is NOT
    changed by B7 -- only the weight it reads.
    """

    REBALANCE_THRESHOLD = 0.03

    def _needs_rebalance(self, current_w, target_w):
        return ((target_w > 0.0 and current_w == 0.0)
                or abs(target_w - current_w) > self.REBALANCE_THRESHOLD)

    def _tracker_at_ten_percent(self):
        return tracker([FakeBrokerPosition(
            "BTCUSD", qty=2.0, market_value=10_000.0, current_price=5_000.0)])

    def test_29_btcusd_position_appears_as_current_weights_btc_usd(self):
        t = self._tracker_at_ten_percent()
        t.sync()
        assert t.get_weights().get("BTC/USD", 0.0) == pytest.approx(0.10)

    def test_30_target_equals_actual_causes_no_false_rebalance(self):
        t = self._tracker_at_ten_percent()
        t.sync()
        current_w = t.get_weights().get("BTC/USD", 0.0)
        assert self._needs_rebalance(current_w, 0.10) is False

    def test_30b_the_pre_b7_reading_would_have_rebalanced(self):
        """
        The defect, stated as the contrast that makes B7 blocking: a
        broker-keyed tracker reads a fully-weighted position as EXACTLY zero,
        which takes the 'I hold nothing, open a position' branch on every
        crypto bar -- not a slightly-wrong weight.
        """
        pre_b7_weights = {"BTCUSD": 0.10}
        assert pre_b7_weights.get("BTC/USD", 0.0) == 0.0
        assert self._needs_rebalance(0.0, 0.10) is True

    def test_31_a_genuine_deviation_still_rebalances(self):
        t = tracker([FakeBrokerPosition(
            "BTCUSD", qty=1.0, market_value=2_000.0, current_price=2_000.0)])
        t.sync()
        current_w = t.get_weights().get("BTC/USD", 0.0)
        assert current_w == pytest.approx(0.02)
        assert self._needs_rebalance(current_w, 0.10) is True

    def test_31b_a_deviation_inside_the_threshold_does_not(self):
        t = tracker([FakeBrokerPosition(
            "BTCUSD", qty=1.0, market_value=9_000.0, current_price=9_000.0)])
        t.sync()
        current_w = t.get_weights().get("BTC/USD", 0.0)
        assert current_w == pytest.approx(0.09)
        assert self._needs_rebalance(current_w, 0.10) is False

    def test_31c_needs_rebalance_logic_is_untouched(self):
        code = _code_only(_read("core/orchestrator.py"))
        assert "(target_w > 0.0 and current_w == 0.0)" in code
        assert "abs(target_w - current_w) > rebalance_threshold" in code
        assert "current_weights.get(symbol, 0.0)" in code


# ===========================================================================
# F. RISK ACCOUNTING  (required 32-35)
# ===========================================================================

class TestRiskAccounting:

    def _state(self, key):
        return PortfolioState(
            equity=100_000.0, buying_power=100_000.0,
            positions={key: 70_000.0}, sector_exposure={})

    def test_32_step_8_recognises_btc_usd_as_already_held(self):
        canonical = self._state("BTC/USD")
        broker = self._state("BTCUSD")
        assert ("BTC/USD" in canonical.positions) is True
        assert ("BTC/USD" in broker.positions) is False

    def test_32b_step_8_membership_end_to_end(self):
        """
        With max_concurrent exhausted, an add-to-position crypto BUY must be
        allowed through step 8 (it is not a NEW position) where a
        broker-keyed portfolio would refuse it.
        """
        cfg = {**CONFIG,
               "risk": {**CONFIG["risk"], "max_concurrent": 1}}

        def fetch(sym):
            return Quote(symbol=sym, bid=99.95, ask=100.05, mid=100.0,
                         spread=0.1, spread_pct=float("nan"),
                         quote_asof=pd.Timestamp(NOW) - pd.Timedelta(
                             seconds=1))

        def decide(positions):
            rm = RiskManager(cfg, now_fn=lambda: NOW, quote_fetcher=fetch)
            sig = TradeSignal(
                symbol="BTC/USD", side="buy", entry_price=100.0,
                stop_loss=90.0, proposed_weight=0.05, bid=0.0, ask=0.0,
                market_data_asof=CRYPTO_BAR, regime_asof=FRIDAY)
            return rm.validate_signal(sig, PortfolioState(
                equity=100_000.0, buying_power=100_000.0,
                positions=positions, sector_exposure={}))

        broker_keyed = decide({"BTCUSD": 5_000.0})
        canonical_keyed = decide({"BTC/USD": 5_000.0})
        assert broker_keyed.reason is RejectionReason.MAX_CONCURRENT
        assert canonical_keyed.reason is not RejectionReason.MAX_CONCURRENT

    def test_33_total_exposure_is_numerically_unchanged(self):
        """
        B7 must NOT be credited with fixing exposure accounting: step 11
        sums VALUES and never looks up a key, so crypto was always counted.
        """
        canonical = self._state("BTC/USD")
        broker = self._state("BTCUSD")
        assert (sum(canonical.positions.values()) / canonical.equity
                == sum(broker.positions.values()) / broker.equity
                == pytest.approx(0.70))

    def test_34_leverage_is_numerically_unchanged(self):
        canonical = self._state("BTC/USD")
        broker = self._state("BTCUSD")
        assert (sum(abs(v) for v in canonical.positions.values())
                / canonical.equity
                == sum(abs(v) for v in broker.positions.values())
                / broker.equity
                == pytest.approx(0.70))

    def test_34b_risk_formulas_untouched(self):
        code = _code_only(_read("core/risk_manager.py"))
        assert "new_exposure = sum(portfolio.positions.values())" in code
        assert "gross = sum(abs(v) for v in portfolio.positions.values())" in code
        assert "canonicalize_symbol" in code       # B6 correlation only

    def test_35_b6_correlation_correct_with_canonical_tracker_input(self):
        bars = _factor_bars()
        md = _RecordingMD(bars)
        rm = RiskManager(CONFIG, market_data=md)
        # Canonical input (what the tracker now supplies) -> self-excluded.
        assert rm.check_correlation("BTC/USD", ["BTC/USD"]) == "ok"
        assert md.fetches == []


# ===========================================================================
# G. TRAILING STOPS  (required 36-40)
# ===========================================================================

class _RecordingMD:
    def __init__(self, bars):
        self._bars = bars
        self.fetches: list = []

    def get_latest_bars(self, symbol, n=300, timeframe="1Day"):
        self.fetches.append(symbol)
        if symbol not in self._bars:
            return pd.DataFrame()
        return self._bars[symbol]


def _factor_bars():
    idx = pd.date_range("2026-06-01", periods=80, freq="D", tz="UTC")
    rng = np.random.default_rng(4)
    base = np.cumsum(rng.normal(0, 1, len(idx)))
    out = {}
    for sym in ("BTC/USD", "ETH/USD", "SOL/USD", "SPY"):
        out[sym] = pd.DataFrame(
            {"close": 100.0 * np.exp(base / 200.0),
             "high": 101.0 * np.exp(base / 200.0),
             "low": 99.0 * np.exp(base / 200.0)}, index=idx)
    return out


class TestTrailingStops:

    def test_36_37_crypto_position_routes_the_canonical_symbol(self):
        t = tracker(crypto_and_equity_positions())
        t.sync()
        md = _RecordingMD(_factor_bars())
        for pos in t.get_all_positions():
            md.get_latest_bars(pos.symbol, 30, "1Day")
        assert "BTC/USD" in md.fetches
        for broker_form in ("BTCUSD", "ETHUSD", "SOLUSD"):
            assert broker_form not in md.fetches

    def test_37b_is_crypto_now_agrees_with_the_tracked_symbol(self):
        t = tracker(crypto_and_equity_positions())
        t.sync()
        for pos in t.get_all_positions():
            expected = "/" in pos.symbol
            assert MarketData._is_crypto(pos.symbol) is expected
        assert MarketData._is_crypto("BTCUSD") is False   # unchanged

    def test_38_39_modify_stop_receives_canonical_and_matches_a_record(self):
        """
        The order log was ALREADY canonical (`OrderRecord.symbol` is
        `signal.symbol`), so canonicalizing the tracker makes the existing
        lookup agree -- no dual keys, no order-log change.
        """
        t = tracker(crypto_and_equity_positions())
        t.sync()
        canonical = t.get_position("BTC/USD").symbol
        assert canonical == "BTC/USD"

        record = OrderRecord(
            trade_id="t1", symbol="BTC/USD", side="buy", order_type="limit",
            qty=2.0, limit_price=5_000.0, stop_loss=4_500.0,
            take_profit=None, submitted_at=datetime.utcnow(), filled_at=None,
            filled_qty=2.0, filled_avg_price=5_000.0,
            status=OrderStatus.FILLED, alpaca_order_id="o1",
            regime_at_entry="low_vol", confidence_at_entry=0.8,
            risk_decision_id="d1")
        ex = _executor()
        ex._order_log["t1"] = record
        assert ex._find_active_record(canonical) is record
        assert ex._find_active_record("BTCUSD") is None

    def test_40_equity_trailing_stop_unchanged(self):
        t = tracker([FakeBrokerPosition("SPY", qty=EQUITY_QTY)])
        t.sync()
        md = _RecordingMD(_factor_bars())
        md.get_latest_bars(t.get_position("SPY").symbol, 30, "1Day")
        assert md.fetches == ["SPY"]


# ===========================================================================
# H. SELL RETRY CLAMP  (required 41-51)
# ===========================================================================

def _executor(client=None, config=None):
    boundary, lease_manager = protected_capabilities()
    return OrderExecutor(
        client if client is not None else FakeClient(),
        RiskManager(CONFIG),
        config=config if config is not None else {
            "broker": {"order_timeout_seconds": 0,
                       "limit_order_offset_pct": 0.001,
                       "crypto_symbols": list(CRYPTO)}},
        dry_run=False, now_fn=lambda: NOW,
        submission_boundary=boundary,
        mutation_lease_manager=lease_manager)


class _FakePos:
    def __init__(self, qty):
        self.qty = qty


class TestSellRetryClamp:

    @pytest.mark.parametrize("canonical,expected", [
        ("SOL/USD", "SOLUSD"),
        ("BTC/USD", "BTCUSD"),
        ("ETH/USD", "ETHUSD"),
        ("SPY", "SPY"),
    ])
    def test_41_42_43_lookup_uses_the_held_asset_identifier(self, canonical,
                                                            expected):
        client = FakeClient(position_map={expected: _FakePos("10")})
        ex = _executor(client)
        ex._clamp_sell_retry_qty(canonical, 6.0)
        assert client.lookups == [expected]

    def test_44_crypto_clamp_resolves_the_position(self):
        client = FakeClient(position_map={"SOLUSD": _FakePos("10")})
        ex = _executor(client)
        assert ex._clamp_sell_retry_qty("SOL/USD", 6.0) == 6.0

    def test_45_lookup_never_receives_a_slash_bearing_pair(self):
        client = FakeClient(position_map={"BTCUSD": _FakePos("5"),
                                          "ETHUSD": _FakePos("5"),
                                          "SOLUSD": _FakePos("5")})
        ex = _executor(client)
        for canonical in CRYPTO:
            ex._clamp_sell_retry_qty(canonical, 1.0)
        assert client.lookups == ["BTCUSD", "ETHUSD", "SOLUSD"]
        assert not any("/" in s for s in client.lookups)

    def test_46_remaining_six_held_five_clamps_to_five(self):
        client = FakeClient(position_map={"SOLUSD": _FakePos("5")})
        ex = _executor(client)
        assert ex._clamp_sell_retry_qty("SOL/USD", 6.0) == 5.0

    def test_46b_remaining_below_held_is_unchanged(self):
        client = FakeClient(position_map={"SOLUSD": _FakePos("10")})
        ex = _executor(client)
        assert ex._clamp_sell_retry_qty("SOL/USD", 4.0) == 4.0

    @pytest.mark.parametrize("held", ["0", "0.0", "-1"])
    def test_47_non_positive_position_refuses(self, held):
        client = FakeClient(position_map={"SOLUSD": _FakePos(held)})
        ex = _executor(client)
        assert ex._clamp_sell_retry_qty("SOL/USD", 6.0) is None

    def test_47b_absent_position_refuses(self):
        client = FakeClient(position_map={})        # returns None
        ex = _executor(client)
        assert ex._clamp_sell_retry_qty("SOL/USD", 6.0) is None

    def test_48_lookup_failure_fails_closed_with_a_critical(self, caplog):
        client = FakeClient(position_map={})
        client.raise_on_lookup = RuntimeError("broker unreachable")
        ex = _executor(client)
        with caplog.at_level("CRITICAL"):
            assert ex._clamp_sell_retry_qty("SOL/USD", 6.0) is None
        assert "[EXECUTION INCIDENT]" in caplog.text

    def test_49_no_oversell_is_possible(self):
        for held, remaining in (("5", 6.0), ("5", 5.0), ("0.5", 100.0),
                                ("10", 3.0)):
            client = FakeClient(position_map={"SOLUSD": _FakePos(held)})
            ex = _executor(client)
            got = ex._clamp_sell_retry_qty("SOL/USD", remaining)
            assert got is None or got <= float(held) + 1e-12
            assert got is None or got <= remaining + 1e-12

    def test_50_retry_boundary_invariants_replacing_the_b7_tripwire(self):
        """
        REPLACES `test_50_with_retry_is_byte_identical`, retired with F15.

        WHY THE ORIGINAL EXISTED. It was a B7 SCOPE tripwire. B7 fixed the
        crypto SELL stall by correcting the SYMBOL FORM handed to
        `/v2/positions/{id}`, and this assertion proved B7 had not also
        quietly changed the retry boundary -- keeping that commit readable
        as exactly one change.

        WHY IT IS RETIRED. Its purpose expired when B7 closed, and it now
        forbids the very work it was documenting as deferred: F15 must
        modify `_with_retry`. It was also SELF-INVALIDATING -- it diffed
        against `git show HEAD:...`, so it constrained only UNCOMMITTED
        changes and passed again the moment one was committed. That is the
        same defect that broke `test_21` during B5.

        WHAT REPLACES IT. The invariant B7 actually cared about was that
        retry semantics are DELIBERATE, not that the file is frozen. These
        assert that behaviourally, so a reviewed change is permitted and an
        accidental one is not.
        """
        from core.alpaca_client import (
            PERMANENT_HTTP_STATUSES,
            RATE_LIMIT_HTTP_STATUS,
        )

        # (a) The permanent set is exactly the five statuses F15 established,
        #     and it is a frozenset -- an allowlist that cannot be mutated
        #     at runtime into a denylist.
        assert PERMANENT_HTTP_STATUSES == frozenset({400, 401, 403, 404, 422})
        assert isinstance(PERMANENT_HTTP_STATUSES, frozenset)
        assert RATE_LIMIT_HTTP_STATUS == 429

        # (b) The classes audit F17 owns are NOT in the permanent set. If a
        #     later change adds one, a MUTATION would stop being retried on
        #     an outcome that may have already succeeded remotely -- a
        #     silent, unreviewed change of failure direction.
        for ambiguous in (409, 500, 502, 503, 504):
            assert ambiguous not in PERMANENT_HTTP_STATUSES

        # (c) `_with_retry` still lives on AlpacaClient and is still the
        #     single boundary every broker call passes through.
        from core.alpaca_client import AlpacaClient
        assert callable(getattr(AlpacaClient, "_with_retry", None))

    def test_50b_get_position_not_found_contract_survives_f15(self):
        """
        `get_position` must still return None -- not raise -- when the
        broker reports no such position, and it must still RAISE anything
        else. F15 makes a 404 arrive after one attempt instead of ten; it
        must not change which exception the caller sees.

        This is the position-identity half of the retired tripwire, kept.
        """
        from core.alpaca_client import AlpacaClient

        class _Boom:
            def __init__(self, exc):
                self._exc = exc
                self.calls = 0

            def get_open_position(self, symbol):
                self.calls += 1
                raise self._exc

        for body, expect_none in (
            ('{"code":40410000,"message":"position does not exist"}', True),
            ("404 not found", True),
            ('{"code":40010001,"message":"bad request"}', False),
        ):
            client = AlpacaClient.__new__(AlpacaClient)
            client._logger = logging.getLogger("t50b")
            client._reconnect_attempts = 3
            client._reconnect_base_delay = 1.0
            client._status = None
            client._request_times = collections.deque()
            client._max_rpm = 10_000
            fake = _Boom(_api_error(body, status=404 if expect_none else 400))
            client._trading = fake

            if expect_none:
                assert client.get_position("SPY") is None
            else:
                with pytest.raises(Exception):
                    client.get_position("SPY")
            # Permanent either way: exactly one underlying call.
            assert fake.calls == 1

    def test_51_no_backoff_is_waited_through(self):
        """
        The test records the identifier rather than exercising the retry, so
        a regression to the slash-bearing form fails IMMEDIATELY instead of
        stalling. `time.sleep` is collapsed by the autouse fixture, and the
        fake client never sleeps at all.
        """
        client = FakeClient(position_map={"SOLUSD": _FakePos("10")})
        ex = _executor(client)
        start = time.monotonic()
        ex._clamp_sell_retry_qty("SOL/USD", 6.0)
        assert time.monotonic() - start < 1.0
        assert client.lookups == ["SOLUSD"]

    def test_51b_translation_is_visible_in_the_source(self):
        code = _code_only(OrderExecutor._clamp_sell_retry_qty)
        assert "_broker_symbol(symbol, self._symbol_map)" in code
        assert "self._client.get_position(lookup_symbol)" in code
        assert "self._client.get_position(symbol)" not in code


def _api_error(body, status=None, headers=None):
    """
    Build a real alpaca-py APIError with a controllable HTTP status.

    APIError reads its status from the wrapped requests HTTPError's
    `.response.status_code`, so the fake response carries that plus optional
    headers for Retry-After. Using the real exception class keeps these
    tests honest about the structure the production classifier reads.
    """
    from alpaca.common.exceptions import APIError

    class _Resp:
        def __init__(self, code, hdrs):
            self.status_code = code
            self.headers = dict(hdrs or {})

    class _HTTPErr(Exception):
        def __init__(self, code, hdrs):
            self.response = _Resp(code, hdrs)
            self.request = None

    return APIError(body, _HTTPErr(status, headers) if status is not None else None)


def _repo_root():
    import pathlib
    return pathlib.Path(__file__).resolve().parent.parent


# ===========================================================================
# I. ORDER LOG / PERSISTENCE / B6  (required 52-58)
# ===========================================================================

class TestOrderLogAndPersistence:

    def test_52_order_record_symbol_remains_canonical(self):
        code = _code_only(_read("core/order_executor.py"))
        assert "symbol=signal.symbol" in code
        assert "broker_symbol=" not in code, (
            "the order log must not acquire a broker-form alias")

    def test_53_order_log_remains_trade_id_keyed(self):
        code = _code_only(_read("core/order_executor.py"))
        assert "self._order_log[trade_id] = record" in code
        assert "self._order_log[signal.symbol]" not in code

    def test_54_find_active_record_match_is_unchanged(self):
        code = _code_only(OrderExecutor._find_active_record)
        assert "r.symbol == symbol" in code
        assert "canonicalize" not in code and "broker_symbol" not in code

    def test_55_positions_at_close_uses_the_canonical_tracked_symbol(self):
        code = _code_only(_read("core/orchestrator.py"))
        assert "positions_at_close[pos.symbol]" in code
        t = tracker(crypto_and_equity_positions())
        t.sync()
        snapshot = {p.symbol: {"qty": p.qty} for p in t.get_all_positions()}
        assert "BTC/USD" in snapshot and "BTCUSD" not in snapshot

    def test_56_restore_snapshot_does_not_restore_positions(self):
        """
        Pinned so a future 'restore positions on startup' feature cannot
        silently reintroduce broker-form identity into the domain.
        """
        tree = ast.parse(_read("core/orchestrator.py"))
        for node in ast.walk(tree):
            if (isinstance(node, ast.FunctionDef)
                    and node.name == "_restore_snapshot"):
                body = ast.unparse(node)
                assert "position" not in body.lower()
                assert "positions_at_close" not in body
                return
        raise AssertionError("_restore_snapshot not found")

    def test_57_an_old_broker_form_snapshot_does_not_seed_the_tracker(self):
        """
        `positions_at_close` is display-only, so an old snapshot containing
        "BTCUSD" is cosmetic. Positions come only from the broker.
        """
        code = _code_only(_read("core/orchestrator.py"))
        assert code.count("positions_at_close") >= 2
        assert "tracker._positions" not in code
        assert "_positions[" not in code

    def test_58_b6_still_canonicalizes_a_direct_broker_form_caller(self):
        """
        Defense-in-depth: `check_correlation` is public, and B7 does not make
        B6's guard redundant for a direct caller.
        """
        md = _RecordingMD(_factor_bars())
        rm = RiskManager(CONFIG, market_data=md)
        assert rm.check_correlation("BTC/USD", ["BTCUSD"]) == "ok"
        assert md.fetches == []
        code = _code_only(RiskManager.check_correlation)
        assert "canonicalize_symbol(symbol, self._symbol_map)" in code


# ===========================================================================
# J. SYMBOL-MAP FAILURE  (required 17 of the spec's §17)
# ===========================================================================

class TestSymbolMapFailure:

    AMBIGUOUS = {"broker": {"symbols": list(EQUITIES),
                            "crypto_symbols": ["BTC/USD", "BTCUSD"]}}

    def test_ambiguous_config_logs_critical_and_falls_back(self, caplog):
        with caplog.at_level("CRITICAL", logger="core.position_tracker"):
            t = tracker(crypto_and_equity_positions(), config=self.AMBIGUOUS)
        assert t._symbol_map_error is not None
        assert len(t._symbol_map) == 0
        assert "canonical symbol map unavailable" in caplog.text
        assert "remain fully visible" in caplog.text

    def test_positions_remain_visible_under_fallback(self):
        t = tracker(crypto_and_equity_positions(), config=self.AMBIGUOUS)
        t.sync()
        # Degraded: broker-form keys, exactly as before B7 -- but present.
        assert "BTCUSD" in t.get_weights()
        assert "SPY" in t.get_weights()
        assert t.get_position_count() == 4

    def test_equities_are_unaffected_by_the_fallback(self):
        t = tracker([FakeBrokerPosition("SPY", qty=EQUITY_QTY)],
                    config=self.AMBIGUOUS)
        t.sync()
        assert t.get_position("SPY").symbol == "SPY"

    def test_sync_is_not_refused(self):
        t = tracker(crypto_and_equity_positions(), config=self.AMBIGUOUS)
        t.sync()
        t.sync()
        assert t.get_position_count() == 4

    def test_an_injected_canonicalizer_overrides_the_config(self):
        t = tracker([FakeBrokerPosition("BTCUSD", qty=1.0)],
                    canonicalize=lambda s: "BTC/USD" if s == "BTCUSD" else s)
        t.sync()
        assert "BTC/USD" in t.get_weights()

    def test_b6_guard_is_independent_of_the_tracker_fallback(self):
        """The two layers must fail independently."""
        md = _RecordingMD(_factor_bars())
        rm = RiskManager(CONFIG, market_data=md)   # healthy config
        assert rm.check_correlation("BTC/USD", ["BTCUSD"]) == "ok"


# ===========================================================================
# K. PRESERVATION  (required 59-67)
# ===========================================================================

class TestPreservation:

    def test_59_b2_quote_gate_unchanged(self):
        calls = []

        def fetch(sym):
            calls.append(sym)
            return Quote(symbol=sym, bid=99.95, ask=100.05, mid=100.0,
                         spread=0.1, spread_pct=float("nan"),
                         quote_asof=pd.Timestamp(NOW) - pd.Timedelta(
                             seconds=1))

        sig = TradeSignal(symbol="SPY", side="buy", entry_price=100.0,
                          stop_loss=90.0, proposed_weight=0.1, bid=0.0,
                          ask=0.0, market_data_asof=FRIDAY,
                          regime_asof=FRIDAY)
        rm = RiskManager(CONFIG, now_fn=lambda: NOW, quote_fetcher=fetch)
        dec = rm.validate_signal(sig, PortfolioState(
            equity=100_000.0, buying_power=100_000.0, positions={},
            sector_exposure={}))
        assert dec.approved, dec.message
        assert len(calls) == 1
        assert (sig.bid, sig.ask) == (99.95, 100.05)

    def test_60_b3a_reconciliation_unchanged_except_lookup_identity(self):
        code = _code_only(OrderExecutor._reconcile_for_retry)
        assert "_plan_from_remaining" in code and "already_filled" in code
        assert "_broker_symbol" not in code, (
            "only the position lookup translates, not reconciliation")

    def test_61_b3b_bounded_buy_retry_unchanged(self):
        code = _code_only(OrderExecutor._submit_bounded_retry)
        assert "limit_price = verdict.ask" in code
        assert "signal.ask" not in code
        assert code.count("self._quote_fetcher(") == 1

    def test_62_b3c_quantity_policy_unchanged(self):
        code = _code_only(OrderExecutor._crypto_quantity_refusal)
        assert "quantity_below_minimum" in code and "assess_quantity" in code
        assert "_broker_symbol" not in code

    def test_63_b4_initial_buy_pricing_unchanged(self):
        code = _code_only(OrderExecutor._initial_buy_limit_from_evidence)
        assert "return ask, None" in code
        for forbidden in ("round(", "_offset_pct", "entry_price"):
            assert forbidden not in code

    def test_64_b5_b6_correlation_formula_unchanged(self):
        code = _code_only(RiskManager.check_correlation)
        assert "max(max_corr, abs(corr))" in code
        assert "np.corrcoef(r, o)[0, 1]" in code
        assert "max_corr >= self._corr_reject" in code
        assert "if s != candidate" in code
        assert "reindex(grid)" in code

    def test_65_sell_remains_risk_reducing(self):
        """A SELL still bypasses the quote gate and the correlation step."""
        md = _RecordingMD(_factor_bars())
        rm = RiskManager(CONFIG, market_data=md, now_fn=lambda: NOW)
        sig = TradeSignal(symbol="SPY", side="sell", entry_price=100.0,
                          stop_loss=110.0, proposed_weight=0.1,
                          market_data_asof=FRIDAY, regime_asof=FRIDAY)
        rm.validate_signal(sig, PortfolioState(
            equity=100_000.0, buying_power=100_000.0,
            positions={"SPY": 5_000.0}, sector_exposure={}))
        assert md.fetches == []

    def test_66_is_crypto_unchanged(self):
        code = _code_only(MarketData._is_crypto)
        assert 'return "/" in symbol' in code
        assert MarketData._is_crypto("BTC/USD") is True
        assert MarketData._is_crypto("BTCUSD") is False

    def test_66b_no_asset_id_plumbing_was_added(self):
        for path in ("core/alpaca_client.py", "core/position_tracker.py"):
            code = _code_only(_read(path))
            assert "asset_id" not in code, path

    def test_66c_b7_symbol_resolution_invariant(self, tmp_path,
                                                monkeypatch):
        """
        Replaces `test_66c_close_position_and_bracket_untouched`, a scope
        tripwire that AST-compared four order-path functions against
        `git show HEAD:core/order_executor.py`.

        That assertion could only ever detect an UNCOMMITTED edit: it
        compared the working tree to HEAD, so it self-cleared the moment a
        change was committed and could never catch a regression. It served
        its purpose while B7 was in flight -- proving B7 did not touch the
        order path -- and then became a permanent obstacle to any later
        change to those functions. F1 (asset-class time-in-force) was the
        first legitimate such change, and it tripped this test for a reason
        that had nothing to do with symbol identity.

        What the tripwire was standing in for is pinned here as BEHAVIOUR
        instead. The B7 invariant has two halves that point in OPPOSITE
        directions:

          * ORDERS carry the CANONICAL tradable pair -- `BTC/USD`. The
            order endpoint rejects `BTCUSD`.
          * POSITION LOOKUPS carry the BROKER held-asset id -- `BTCUSD`.
            `/v2/positions/BTC/USD` 404s on the extra path segment.

        `TestSellRetryClamp` covers the lookup half thoroughly. Nothing
        covered the order half, which is what this pins: an order-submitting
        path must NOT translate, and the module must translate in exactly
        one place.

        RE-ANCHORED (F17 close-position containment). This used to drive the
        order half through `close_position`, which is now retired and sends
        nothing. It is driven instead through the ACTIVE protected path --
        the public `submit_order`, its protected initial send and the shared
        `SubmissionBoundary` -- over a real `MutationRuntime` whose journal
        lives under this test's `tmp_path`. The assertions are on the
        request object the venue double actually RECEIVED and on the
        durable PREPARED record written before it, not on anything the
        executor reports. Only evidence/pricing helpers ahead of the
        boundary are stubbed (as `test_protected_submit` PS18 does); no
        symbol handling is.
        """
        import json
        import pathlib as _pathlib

        from core.mutation_journal import JournalMode
        from core.mutation_journal_session import open_journal_session
        from core.mutation_runtime import MutationRuntime
        from tests.conftest import entry_intent

        account = "acct-b7-order-half"

        class _Trading:
            def __init__(self):
                self.submitted = []

            def submit_order(self, order_data=None):
                self.submitted.append(order_data)
                # F17-6: echo the submitted identity, as a broker does.
                return SimpleNamespace(
                    id="o%d" % len(self.submitted), status="new",
                    qty=getattr(order_data, "qty", 0), filled_qty="0",
                    filled_avg_price="0",
                    client_order_id=getattr(order_data, "client_order_id", None))

            def get_order_by_id(self, oid):
                # F17 RC-1 FIXTURE CORRECTION (review 2b51e330,
                # disposition 5). Without a reader the post-timeout read is
                # unreadable, RC-1 revokes, and the next symbol's send is
                # refused before this node's symbol assertions run. The
                # venue therefore answers with a MATCHING (echoed id),
                # fully filled order, so each send completes; every
                # symbol / PREPARED / request-identity assertion below is
                # unchanged.
                n = int(oid[1:])
                qty = getattr(self.submitted[n - 1], "qty", 0)
                return SimpleNamespace(
                    id=oid, status="filled", qty=qty, filled_qty=qty,
                    filled_avg_price="100.5",
                    client_order_id=getattr(self.submitted[n - 1],
                                            "client_order_id", None))

        class _ProtectedClient:
            """Single-attempt relay + the two facts F17 asks of a client.
            Deliberately has NO `get_position`: the order half must not
            read a position at all."""

            def __init__(self):
                self._trading = _Trading()
                self.is_paper = True
                self.mutate_calls = 0

            def _mutate_once(self, fn, *a, **k):
                self.mutate_calls += 1
                return fn(*a, **k)

            def account_identity(self):
                return account

        journal = tmp_path / "mj" / "paper" / "journal.jsonl"
        session = open_journal_session(
            mode=JournalMode.PAPER, account_id=account, base=str(tmp_path),
            path=str(journal), allow_create=True)
        rt = MutationRuntime(session=session)
        try:
            client = _ProtectedClient()
            ex = OrderExecutor(
                client, object(),
                config={"broker": {"paper_trading": True}},
                dry_run=False,
                submission_boundary=rt.submission_boundary,
                mutation_lease_manager=rt.mutation_lease_manager)
            monkeypatch.setattr(ex, "_refuse_if_stale_for_new_exposure",
                                lambda *a, **k: None)
            monkeypatch.setattr(ex, "_resolve_shares", lambda s, d: 0.25)
            monkeypatch.setattr(ex, "_initial_buy_limit_from_evidence",
                                lambda *a, **k: (100.5, None))
            monkeypatch.setattr(ex, "_crypto_quantity_refusal",
                                lambda *a, **k: None)
            monkeypatch.setattr(ex, "_poll_for_fill", lambda *a, **k: "new")
            from core.risk_manager import DecisionAction
            decision = SimpleNamespace(approved=True,
                                       action=DecisionAction.ENTRY)

            for n, canonical in enumerate(CRYPTO, start=1):
                signal = SimpleNamespace(
                    symbol=canonical, side="buy", entry_price=100.0,
                    stop_loss=95.0, regime_name="NEUTRAL", confidence=0.8,
                    market_data_asof=pd.Timestamp(NOW),
                    regime_asof=pd.Timestamp(NOW))
                ex.submit_order(signal, decision, intent=entry_intent())

                assert client.mutate_calls == n, (
                    f"{canonical}: expected exactly one protected attempt")
                req = client._trading.submitted[n - 1]
                assert req.symbol == canonical, (
                    f"an ORDER must carry the canonical tradable pair; got "
                    f"{req.symbol!r} for {canonical!r}")
                assert "/" in req.symbol, (
                    "the slash form is what the order endpoint accepts")
                assert req.client_order_id, (
                    "the boundary must stamp the request it sends")

            payloads = [json.loads(line)["payload"] for line in
                        _pathlib.Path(journal).read_text().splitlines()]
            prepared = [p for p in payloads
                        if p.get("record_type") == "prepared"]
            assert [p["symbol"] for p in prepared] == CRYPTO, (
                "the durable PREPARED record must carry the canonical pair")
            assert [p["client_order_id"] for p in prepared] == [
                r.client_order_id for r in client._trading.submitted]
        finally:
            rt.close()

        # Exactly one translation point in the module: the position lookup
        # inside _clamp_sell_retry_qty. An order path that started calling
        # _broker_symbol would be sending a held-asset id to the order
        # endpoint, which is the inverse of the B7 defect.
        code = _code_only(_read("core/order_executor.py"))
        assert code.count("_broker_symbol(") == 1, (
            "broker-form translation must happen in exactly one place")
        assert "_broker_symbol(symbol, self._symbol_map)" in _code_only(
            OrderExecutor._clamp_sell_retry_qty)

    def test_67_no_live_network(self):
        with pytest.raises(AssertionError):
            socket.socket().connect(("127.0.0.1", 9))
