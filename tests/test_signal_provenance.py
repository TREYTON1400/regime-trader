"""
tests/test_signal_provenance.py

Provenance must survive all the way to the execution boundary, and an
exposure-INCREASING mutation whose provenance is stale must be refused there
(R2-A3).

Why an executor backstop at all. A1 and A2 refuse stale decisions in the
Orchestrator, and that is the primary mechanism. But until now `TradeSignal`
carried no market or regime provenance -- `_signal_to_trade_signal` dropped
`sig.timestamp`, the venue bar timestamp that `RegimeState.timestamp` had
faithfully preserved, and `TradeSignal.timestamp` defaulted to `time.time()`.
So this remained possible:

    fresh data checked -> signal waits / limit order times out / retry fires
    -> a stale decision reaches execution -> the executor cannot know

The retry path makes it concrete: `submit_order` polls for up to
`order_timeout_seconds` before delegating to `_submit_market_retry`, which
submits a second, independent order later.

Freshness gates ENTRY only. Blocking a close or a cancel on stale data would
turn a data problem into an inability to exit a position, so the gates are
side-aware rather than name-based: a "sell" TradeSignal, a SELL market order
and the sell legs of a rebalance all proceed.

Mocked broker clients only. No AlpacaClient, no credentials, no network.
"""
import inspect
import re
from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock

import pandas as pd
import pytest

from tests.conftest import canonical_trade_id, mutation_capabilities, protected_capabilities

from core.data_freshness import StaleMarketDataError, StaleRegimeError
from core.alpaca_client import ClosePositionResult, CloseOutcome
from core.order_executor import (
    DryRunMutationError,
    OrderExecutor,
    OrderSide,
    OrderStatus,
)
from core.trading_calendar import NYSE_TZ
from core.order_intent import IntentKind
from tests.conftest import entry_intent, retry_intent


UTC = timezone.utc

#: Frozen "now": Tuesday 2026-09-08 20:30 UTC == 16:30 EDT, just after the
#: close, so 2026-09-08 is the latest completed NYSE session.
NOW = datetime(2026, 9, 8, 20, 30, tzinfo=UTC)

FRESH_EQUITY = pd.Timestamp("2026-09-08 00:00", tz=NYSE_TZ).tz_convert("UTC")
STALE_EQUITY = pd.Timestamp("2024-02-26 00:00", tz=NYSE_TZ).tz_convert("UTC")
FRESH_REGIME = FRESH_EQUITY
STALE_REGIME = pd.Timestamp("2026-06-01 00:00", tz=NYSE_TZ).tz_convert("UTC")
FRESH_CRYPTO = pd.Timestamp("2026-09-08 00:00", tz="UTC")
STALE_CRYPTO = pd.Timestamp("2026-09-01 00:00", tz="UTC")


BROKER_CONFIG = {
    "broker": {
        "limit_order_offset_pct": 0.001,
        "order_timeout_seconds": 1,
        "default_rr_ratio": 2.0,
        "retry_as_market": True,
    }
}


def _broker_client():
    client = MagicMock(name="AlpacaClient")
    client._api_key = "PKTESTPAPERKEY000000"
    client._secret_key = "TESTSECRETNOTREAL000"
    trading = MagicMock(name="TradingClient")
    order = MagicMock()
    order.id = "33333333-4444-4555-8666-777777777777"
    order.status = "filled"
    order.filled_qty = "10"
    order.filled_avg_price = "100"
    order.qty = "10"
    trading.submit_order.return_value = order
    trading.get_order_by_id.return_value = order
    trading.cancel_order_by_id.return_value = None
    trading.replace_order_by_id.return_value = order
    client._trading = trading
    client._with_retry.side_effect = lambda fn, *a, **kw: fn(*a, **kw)
    client._mutate_once.side_effect = lambda fn, *a, **kw: fn(*a, **kw)

    # F17-6. Two facts the protected initial submit needs from a broker
    # double: the client must be able to answer the PUBLIC resolved-mode
    # accessor, and the venue must echo the submitted client_order_id --
    # SubmissionBoundary records ACKNOWLEDGED only when the returned
    # identity matches the one it stamped.
    client.is_paper = True

    def _echo_submit(order_data=None, **kwargs):
        order.client_order_id = getattr(order_data, "client_order_id", None)
        return order

    trading.submit_order.side_effect = _echo_submit
    client.cancel_all_orders.return_value = 0
    client.liquidate_all.return_value = []
    client.get_positions.return_value = []
    pos = MagicMock(name="Position")
    pos.qty = 10.0
    pos.side = "long"
    pos.market_value = "1000.0"
    client.get_position.return_value = pos
    return client


def _b3b_risk_manager():
    """
    Real RiskManager, for the two things R2-B3b's bounded retry needs from
    it: the resolved quote-age bounds and the B2 spread policy. A MagicMock
    would return truthy nonsense from check_spread and make a spread refusal
    unobservable.
    """
    from core.risk_manager import RiskManager
    return RiskManager({
        "broker": {"crypto_symbols": ["BTC/USD"]},
        "risk": {"equity_max_spread_bps": 100,
                 "crypto_max_spread_bps": {"BTC/USD": 15},
                 "equity_quote_max_age_seconds": 15,
                 "crypto_quote_max_age_seconds": 300},
    })


def _b3b_quote(symbol="SPY", bid=99.95, ask=100.05, age_seconds=1.0,
               now=None):
    """Structurally valid, fresh, 10 bps execution-time quote."""
    from core.market_data import Quote
    base = now if now is not None else NOW
    mid = (ask + bid) / 2.0
    return Quote(symbol=symbol, bid=bid, ask=ask, mid=mid, spread=ask - bid,
                 spread_pct=(ask - bid) / mid,
                 quote_asof=pd.Timestamp(base) - pd.Timedelta(
                     seconds=age_seconds))


def _b3c_quantity_rules(symbol):
    """
    Venue quantity rules for the R2-B3c admissibility check. Minimums are
    the values measured read-only on 2026-09-08, used here as FIXTURES --
    production always resolves them from broker metadata.
    """
    from core.quantity_policy import QuantityRules
    minimums = {"BTC/USD": 1.2593e-05, "ETH/USD": 4.00272e-04,
                "SOL/USD": 9.594166e-03}
    m = minimums.get(symbol)
    return None if m is None else QuantityRules(
        symbol=symbol, min_order_size=m, min_trade_increment=1e-09)


def _executor(client=None, *, now=NOW, dry_run=False, logger=None,
              quote_fetcher=None, risk_manager=None,
              quantity_rules_resolver=None):
    boundary, lease_manager, cancel_bnd = mutation_capabilities()
    return OrderExecutor(
        client if client is not None else _broker_client(),
        risk_manager if risk_manager is not None else _b3b_risk_manager(),
        config=BROKER_CONFIG,
        logger=logger if logger is not None else MagicMock(name="TradeLogger"),
        dry_run=dry_run,
        now_fn=lambda: now,
        quote_fetcher=(quote_fetcher if quote_fetcher is not None
                       else (lambda sym: _b3b_quote(sym, now=now))),
        quantity_rules_resolver=(quantity_rules_resolver
                                 if quantity_rules_resolver is not None
                                 else _b3c_quantity_rules),
        submission_boundary=boundary,
        mutation_lease_manager=lease_manager,
        cancel_boundary=cancel_bnd,
    )


def _trade_signal(symbol="SPY", side="buy",
                  market_data_asof=FRESH_EQUITY, regime_asof=FRESH_REGIME):
    """A real TradeSignal, so the dataclass contract is exercised."""
    from core.risk_manager import TradeSignal
    return TradeSignal(
        symbol=symbol,
        side=side,
        entry_price=100.0,
        stop_loss=95.0,
        proposed_weight=0.1,
        bid=99.95,
        ask=100.05,
        market_data_asof=market_data_asof,
        regime_asof=regime_asof,
        regime_name="NEUTRAL",
        confidence=0.8,
        leverage=1.0,
    )


def _decision(approved=True):
    from core.risk_manager import DecisionAction
    d = MagicMock(name="RiskDecision")
    d.approved = approved
    d.action = DecisionAction.ENTRY      # F12 S4: exact ENTRY is required
    d.adjusted_size = 10.0
    d.proposed_weight = 0.1
    d.reason = MagicMock()
    d.reason.value = "approved"
    return d


def _record(symbol="SPY", status=OrderStatus.SUBMITTED):
    from datetime import datetime as _dt
    from core.order_executor import OrderRecord
    return OrderRecord(
        trade_id="t1", symbol=symbol, side="buy", order_type="limit", qty=10.0,
        limit_price=100.0, stop_loss=95.0, take_profit=None,
        submitted_at=_dt(2026, 9, 8, 12, 0), filled_at=None, filled_qty=0.0,
        filled_avg_price=0.0, status=status, alpaca_order_id="33333333-4444-4555-8666-777777777777",
        regime_at_entry="NEUTRAL", confidence_at_entry=0.8,
        risk_decision_id="rd1", modifications=[],
    )


def _mutations(client):
    """Every broker-mutating call recorded at either layer."""
    t = client._trading
    out = []
    for n in ("submit_order", "cancel_order_by_id", "cancel_orders",
              "close_position", "close_all_positions", "replace_order_by_id"):
        mk = getattr(t, n, None)
        if mk is not None and mk.called:
            out.append(f"_trading.{n}")
    for n in ("cancel_all_orders", "liquidate_all"):
        mk = getattr(client, n, None)
        if mk is not None and mk.called:
            out.append(f"client.{n}")
    return out


#: Entry boundaries — the five that can INCREASE exposure.
#: R2-B3b: `_submit_market_retry` is SELL-only now, so it can no longer
#: increase exposure. `_submit_bounded_retry` took over that role and
#: inherits the A3 retry-time provenance check with it.
#: Canonical parent trade ids for the direct retry-helper calls below.
#: A protected retry derives its client_order_id through
#: `encode_client_order_id`, which refuses non-canonical text, so the
#: synthetic "t1"/"t2" labels these tests used are canonicalised once
#: here rather than relaxing the identity rule (audit F17-7).
T1 = canonical_trade_id("t1")
T2 = canonical_trade_id("t2")

ENTRY_METHODS = ("submit_order", "_submit_bounded_retry")

#: F17 LEGACY-SUBMISSION CONTAINMENT retired these entry routes: each now
#: refuses unconditionally at entry, before any freshness check, client or
#: SDK contact -- strictly stronger than the per-call freshness gate they
#: carried, which therefore no longer applies to them. `TestRetiredEntry`
#: below pins that they refuse under fresh, stale and unknown provenance.
RETIRED_ENTRY_METHODS = ("submit_bracket_order", "submit_market_order",
                         "submit_limit_order", "execute_rebalance")


def _invoke_entry(ex, name, signal):
    """Call an entry boundary with *signal*'s provenance, BUY side."""
    from alpaca.trading.enums import OrderSide as AlpacaSide
    if name == "submit_order":
        # F17-5: identity is the caller's, so this dispatcher supplies one.
        return ex.submit_order(signal, _decision(), intent=entry_intent())
    if name == "submit_bracket_order":
        return ex.submit_bracket_order(signal, _decision())
    if name == "_submit_bounded_retry":
        return ex._submit_bounded_retry(signal, _record(), 10.0, T1,
            intent=retry_intent(T1, IntentKind.BOUNDED_BUY_RETRY))
    if name == "submit_market_order":
        return ex.submit_market_order(
            signal.symbol, 10.0, OrderSide.BUY,
            market_data_asof=signal.market_data_asof,
            regime_asof=signal.regime_asof)
    if name == "submit_limit_order":
        return ex.submit_limit_order(
            signal.symbol, 10.0, OrderSide.BUY, 100.0,
            market_data_asof=signal.market_data_asof,
            regime_asof=signal.regime_asof)
    raise AssertionError(name)


# ---------------------------------------------------------------------------
# 1-8  PROVENANCE CONSTRUCTION
# ---------------------------------------------------------------------------

def _orc():
    from core.orchestrator import Orchestrator
    orc = object.__new__(Orchestrator)
    orc._current_regime_asof = FRESH_REGIME
    return orc


class TestProvenanceConstruction:

    @staticmethod
    def _signal(ts, symbol="SPY"):
        from core.regime_strategies import Direction, Signal
        return Signal(
            symbol=symbol, direction=Direction.LONG, confidence=0.8,
            entry_price=100.0, stop_loss=95.0, take_profit=None,
            position_size_pct=0.1, leverage=1.0, regime_id=0,
            regime_name="NEUTRAL", regime_probability=0.8, timestamp=ts,
            reasoning="", strategy_name="s",
        )

    def test_1_equity_market_data_asof_equals_signal_timestamp(self):
        sig = self._signal(FRESH_EQUITY)
        ts = _orc()._signal_to_trade_signal(sig)
        assert ts.market_data_asof == FRESH_EQUITY == sig.timestamp

    def test_2_equity_regime_asof_equals_stored_regime_asof(self):
        ts = _orc()._signal_to_trade_signal(self._signal(FRESH_EQUITY))
        assert ts.regime_asof == FRESH_REGIME

    def test_3_neither_field_is_local_now(self):
        ts = _orc()._signal_to_trade_signal(self._signal(STALE_EQUITY))
        now = pd.Timestamp.now(tz="UTC")
        assert abs((ts.market_data_asof - now).total_seconds()) > 3600
        assert ts.market_data_asof.date().year == 2024, (
            "the conversion substituted a current timestamp"
        )

    def test_conversion_no_longer_drops_the_venue_timestamp(self):
        """The specific loss Step 30 identified."""
        src = inspect.getsource(
            __import__("core.orchestrator", fromlist=["x"])
            .Orchestrator._signal_to_trade_signal)
        # Strip the docstring: it NAMES time.time() to explain the default
        # that used to mask the loss, so a raw substring check would match
        # prose rather than code.
        TQ = chr(34) * 3
        code = re.sub(TQ + ".*?" + TQ, "", src, flags=re.S)
        code = "\n".join(l for l in code.splitlines()
                         if not l.strip().startswith("#"))
        assert "market_data_asof=asof" in code
        assert "regime_asof=self._current_regime_asof" in code
        assert "time.time" not in code
        assert "Timestamp.now" not in code

    def test_8_tradesignal_timestamp_semantics_unchanged(self):
        """
        `timestamp` stays a local float consumed by is_duplicate as a dedup
        window. Overloading it with provenance meaning would create one
        ambiguous clock; the new fields are authoritative for freshness.
        """
        from core.risk_manager import TradeSignal
        f = TradeSignal.__dataclass_fields__["timestamp"]
        assert f.type is float or f.type == "float"
        assert f.default_factory.__name__ == "time"
        ts = _trade_signal()
        assert isinstance(ts.timestamp, float)

    def test_provenance_fields_default_to_none_not_now(self):
        from core.risk_manager import TradeSignal
        f = TradeSignal.__dataclass_fields__
        assert f["market_data_asof"].default is None
        assert f["regime_asof"].default is None

    def test_a_signal_built_without_provenance_is_refused_at_entry(self):
        """
        The realistic omission: a future caller constructs a TradeSignal and
        simply does not pass the provenance fields. If they defaulted to the
        current time the signal would look fresh forever and the backstop
        would be decorative, so this asserts the DEFAULT path fails closed --
        not just an explicitly-None one.
        """
        from core.risk_manager import TradeSignal
        bare = TradeSignal(
            symbol="SPY", side="buy", entry_price=100.0, stop_loss=95.0,
            proposed_weight=0.1,
        )
        assert bare.market_data_asof is None
        assert bare.regime_asof is None
        client = _broker_client()
        ex = _executor(client)
        with pytest.raises(StaleMarketDataError):
            ex.submit_order(bare, _decision(), intent=entry_intent())
        assert _mutations(client) == []

    @pytest.mark.parametrize("method", ENTRY_METHODS)
    def test_bare_signal_refused_at_every_entry_boundary(self, method):
        from core.risk_manager import TradeSignal
        bare = TradeSignal(symbol="SPY", side="buy", entry_price=100.0,
                           stop_loss=95.0, proposed_weight=0.1)
        client = _broker_client()
        ex = _executor(client)
        with pytest.raises((StaleMarketDataError, StaleRegimeError)):
            _invoke_entry(ex, method, bare)
        assert _mutations(client) == [], method

    def test_is_duplicate_still_uses_timestamp(self):
        """The pre-existing consumer must be untouched."""
        import core.risk_manager as rm
        src = inspect.getsource(rm.RiskManager.is_duplicate)
        assert "signal.timestamp" in inspect.getsource(rm.RiskManager.validate_signal) \
            or "signal.timestamp" in src or "recent_signals" in src


class TestCryptoProvenanceConstruction:
    """
    4-7. Crypto carries TWO different clocks on purpose: its own 24/7 market
    feed, and the borrowed equity daily regime.
    """

    @staticmethod
    def _crypto_orc(bars_last="2026-09-08"):
        from core.orchestrator import Orchestrator
        orc = object.__new__(Orchestrator)
        orc._current_regime_asof = FRESH_REGIME
        orc._current_regime_label = "NEUTRAL"
        orc._current_regime_confidence = 0.8
        orc._crypto_symbols = ["BTC/USD"]
        orc._crypto_allocation_scale = 0.5
        orc._equity_bar_max_age_days = 7
        orc._crypto_bar_max_age = timedelta(hours=26)
        orc._dry_run = True
        orc._trades_this_session = 0
        orc._trade_logger = MagicMock()
        orc.config = {"strategy": {"rebalance_threshold": 0.03}}
        idx = pd.date_range(end=pd.Timestamp(f"{bars_last} 00:00", tz="UTC"),
                            periods=60, freq="D")
        orc.market_data = MagicMock()
        orc.market_data.get_latest_bars.return_value = pd.DataFrame(
            {"open": 1.0, "high": 1.0, "low": 1.0, "close": 60000.0,
             "volume": 1.0}, index=idx)
        orc.tracker = MagicMock()
        orc.tracker.get_portfolio_value.return_value = 100_000.0
        orc.tracker.get_weights.return_value = {}
        orc.circuit_breaker = MagicMock()
        orc.circuit_breaker.is_halted.return_value = False
        orc.strategy = MagicMock()
        orc.strategy.compute_allocation.return_value = MagicMock(
            symbol_weights={"SPY": 0.8})
        orc.risk_manager = MagicMock()
        orc.risk_manager.validate_signal.return_value = MagicMock(
            approved=False, reason=MagicMock(value="rejected"))
        orc.order_executor = MagicMock()
        return orc

    def _captured_trade_signal(self, orc):
        """
        Freeze the Orchestrator clock. A2's regime gate reads
        datetime.now(timezone.utc), so against the real clock a 2026-09-08
        regime looks like the FUTURE and the cycle is refused before a signal
        is built -- the test would then measure nothing.
        """
        from unittest.mock import patch
        with patch("core.orchestrator.datetime") as m:
            m.now.return_value = NOW
            m.side_effect = lambda *a, **kw: datetime(*a, **kw)
            orc._on_crypto_bar("BTC/USD", {"close": 60000.0})
        assert orc.risk_manager.validate_signal.called, "no signal was built"
        return orc.risk_manager.validate_signal.call_args[0][0]

    def test_4_crypto_signal_timestamp_is_the_crypto_bar(self):
        """A2 deliberately left this as pd.Timestamp.now(); A3 fixes it."""
        orc = self._crypto_orc("2026-09-08")
        ts = self._captured_trade_signal(orc)
        assert ts.market_data_asof == pd.Timestamp("2026-09-08 00:00", tz="UTC")

    def test_5_crypto_market_data_asof_is_the_crypto_bar_timestamp(self):
        """
        Asserted against the actual bar the mock returned, not a hardcoded
        date, so it proves the value TRACKS the data rather than happening to
        match a constant. (A 2026-09-07 bar would be 44h old at the frozen
        now and correctly refused by A1's 26-hour crypto rule first.)
        """
        orc = self._crypto_orc("2026-09-08")
        expected = orc.market_data.get_latest_bars.return_value.index[-1]
        ts = self._captured_trade_signal(orc)
        assert ts.market_data_asof == pd.Timestamp(expected).tz_convert("UTC")
        now = pd.Timestamp.now(tz="UTC")
        assert abs((ts.market_data_asof - now).total_seconds()) > 3600

    def test_6_crypto_regime_asof_is_the_borrowed_equity_observation(self):
        orc = self._crypto_orc("2026-09-08")
        ts = self._captured_trade_signal(orc)
        assert ts.regime_asof == FRESH_REGIME

    def test_7_the_two_clocks_are_preserved_separately(self):
        """
        Crypto trades on 2026-09-08 UTC while the regime came from the
        2026-09-08 equity session at midnight ET -- different instants, kept
        as different values rather than collapsed into one field.
        """
        orc = self._crypto_orc("2026-09-08")
        ts = self._captured_trade_signal(orc)
        assert ts.market_data_asof != ts.regime_asof, (
            "the crypto market clock and the equity regime clock were conflated"
        )
        assert ts.market_data_asof == pd.Timestamp("2026-09-08 00:00", tz="UTC")
        assert ts.regime_asof == FRESH_REGIME

    def test_crypto_source_no_longer_stamps_local_now(self):
        from core.orchestrator import Orchestrator
        src = inspect.getsource(Orchestrator._on_crypto_bar)
        i = src.index("sig = Signal(")
        block = src[i:src.index("strategy_name", i)]
        assert "timestamp=crypto_bar_asof" in block
        assert "pd.Timestamp.now()" not in block


# ---------------------------------------------------------------------------
# 9-22  MISSING / MALFORMED / STALE at the executor boundary
# ---------------------------------------------------------------------------

class TestUnknownProvenanceRefusesEntry:

    @pytest.mark.parametrize("method", ENTRY_METHODS)
    def test_9_missing_market_data_asof_refuses(self, method):
        client = _broker_client()
        ex = _executor(client)
        with pytest.raises(StaleMarketDataError):
            _invoke_entry(ex, method, _trade_signal(market_data_asof=None))
        assert _mutations(client) == []

    @pytest.mark.parametrize("method", ENTRY_METHODS)
    def test_10_missing_regime_asof_refuses(self, method):
        client = _broker_client()
        ex = _executor(client)
        with pytest.raises(StaleRegimeError):
            _invoke_entry(ex, method, _trade_signal(regime_asof=None))
        assert _mutations(client) == []

    def test_11_naive_market_data_asof_refuses(self):
        client = _broker_client()
        ex = _executor(client)
        with pytest.raises(StaleMarketDataError, match="naive"):
            ex.submit_order(_trade_signal(
                market_data_asof=pd.Timestamp("2026-09-08 04:00")), _decision(),
                intent=entry_intent(),
            )
        assert _mutations(client) == []

    def test_12_naive_regime_asof_refuses(self):
        client = _broker_client()
        ex = _executor(client)
        with pytest.raises(StaleRegimeError, match="naive"):
            ex.submit_order(_trade_signal(
                regime_asof=pd.Timestamp("2026-09-08 04:00")), _decision(),
                intent=entry_intent(),
            )
        assert _mutations(client) == []

    def test_13_nat_market_data_asof_refuses(self):
        client = _broker_client()
        ex = _executor(client)
        with pytest.raises(StaleMarketDataError, match="NaT"):
            ex.submit_order(_trade_signal(market_data_asof=pd.NaT), _decision(), intent=entry_intent())
        assert _mutations(client) == []

    def test_14_nat_regime_asof_refuses(self):
        client = _broker_client()
        ex = _executor(client)
        with pytest.raises(StaleRegimeError, match="NaT"):
            ex.submit_order(_trade_signal(regime_asof=pd.NaT), _decision(),
                intent=entry_intent())
        assert _mutations(client) == []

    def test_15_future_market_data_asof_refuses(self):
        client = _broker_client()
        ex = _executor(client)
        future = pd.Timestamp("2026-09-11 00:00", tz="UTC")
        with pytest.raises(StaleMarketDataError):
            ex.submit_order(_trade_signal(market_data_asof=future), _decision(), intent=entry_intent())
        assert _mutations(client) == []

    def test_16_future_regime_asof_refuses(self):
        client = _broker_client()
        ex = _executor(client)
        future = pd.Timestamp("2026-09-11 00:00", tz="UTC")
        with pytest.raises(StaleRegimeError):
            ex.submit_order(_trade_signal(regime_asof=future), _decision(),
                intent=entry_intent())
        assert _mutations(client) == []


class TestStaleProvenanceRefusesEntry:

    @pytest.mark.parametrize("method", ENTRY_METHODS)
    def test_17_stale_equity_market_data_refuses(self, method):
        client = _broker_client()
        ex = _executor(client)
        with pytest.raises(StaleMarketDataError):
            _invoke_entry(ex, method,
                          _trade_signal(market_data_asof=STALE_EQUITY))
        assert _mutations(client) == []

    @pytest.mark.parametrize("method", ENTRY_METHODS)
    def test_18_stale_equity_regime_refuses(self, method):
        client = _broker_client()
        ex = _executor(client)
        with pytest.raises(StaleRegimeError):
            _invoke_entry(ex, method, _trade_signal(regime_asof=STALE_REGIME))
        assert _mutations(client) == []

    def test_19_stale_crypto_market_data_refuses(self):
        client = _broker_client()
        ex = _executor(client)
        with pytest.raises(StaleMarketDataError):
            ex.submit_order(_trade_signal(symbol="BTC/USD",
                                          market_data_asof=STALE_CRYPTO,
                                          regime_asof=FRESH_REGIME), _decision(),
                intent=entry_intent(),
            )
        assert _mutations(client) == []

    def test_19b_fresh_crypto_market_data_accepted(self):
        """Positive control: crypto is judged by its own 26-hour clock."""
        client = _broker_client()
        ex = _executor(client)
        ex.submit_order(_trade_signal(symbol="BTC/USD",
                                      market_data_asof=FRESH_CRYPTO,
                                      regime_asof=FRESH_REGIME), _decision(),
            intent=entry_intent(),
        )
        assert client._trading.submit_order.called

    def test_20_stale_borrowed_equity_regime_refuses_crypto_entry(self):
        client = _broker_client()
        ex = _executor(client)
        with pytest.raises(StaleRegimeError):
            ex.submit_order(_trade_signal(symbol="BTC/USD",
                                          market_data_asof=FRESH_CRYPTO,
                                          regime_asof=STALE_REGIME), _decision(),
                intent=entry_intent(),
            )
        assert _mutations(client) == []

    def test_regime_is_always_judged_by_equity_semantics(self):
        """
        A crypto symbol does not change how the regime is judged. A regime
        7 days old would pass a 26-hour-free crypto rule only if the wrong
        clock were applied; under equity semantics it is stale.
        """
        client = _broker_client()
        ex = _executor(client)
        week_old = pd.Timestamp("2026-09-01 00:00", tz=NYSE_TZ).tz_convert("UTC")
        with pytest.raises(StaleRegimeError):
            ex.submit_order(_trade_signal(symbol="BTC/USD",
                                          market_data_asof=FRESH_CRYPTO,
                                          regime_asof=week_old), _decision(),
                intent=entry_intent(),
            )

    def test_21_step_25_market_data_incident_refused_at_the_backstop(self):
        """bar 2024-02-26 judged in September 2026."""
        client = _broker_client()
        ex = _executor(client)
        with pytest.raises(StaleMarketDataError) as exc:
            ex.submit_order(_trade_signal(market_data_asof=STALE_EQUITY),
                            _decision(),
                intent=entry_intent(),
            )
        assert "2024-02-26" in str(exc.value)
        assert _mutations(client) == []

    def test_22_step_27_regime_incident_refused_at_the_backstop(self):
        """regime observation 2026-06-01 judged in September 2026."""
        client = _broker_client()
        ex = _executor(client)
        with pytest.raises(StaleRegimeError) as exc:
            ex.submit_order(_trade_signal(regime_asof=STALE_REGIME), _decision(), intent=entry_intent())
        assert "2026-06-01" in str(exc.value)
        assert _mutations(client) == []


class TestExecutorRefusalObservability:

    def test_critical_logged_before_raising(self):
        order = []
        log = MagicMock(name="TradeLogger")
        log.critical.side_effect = lambda *a, **kw: order.append("critical")
        ex = _executor(logger=log)
        try:
            ex.submit_order(_trade_signal(market_data_asof=STALE_EQUITY),
                            _decision(),
                intent=entry_intent(),
            )
        except StaleMarketDataError:
            order.append("raise")
        assert order == ["critical", "raise"], order

    def test_message_names_the_anomaly_and_carries_no_secrets(self, caplog):
        import logging
        ex = _executor(logger=None)
        with caplog.at_level(logging.CRITICAL, logger="core.order_executor"):
            with pytest.raises(StaleMarketDataError):
                ex.submit_order(_trade_signal(market_data_asof=STALE_EQUITY),
                                _decision(),
                    intent=entry_intent(),
                )
        t = caplog.text
        assert "STALE PROVENANCE" in t
        assert "submit_order" in t and "SPY" in t
        assert "no broker call was made" in t
        assert "bypass" in t
        assert "PKTESTPAPERKEY000000" not in t
        assert "TESTSECRETNOTREAL000" not in t

    def test_a_broken_logger_does_not_swallow_the_refusal(self):
        log = MagicMock(name="TradeLogger")
        log.critical.side_effect = RuntimeError("logger exploded")
        ex = _executor(logger=log)
        with pytest.raises(StaleMarketDataError):
            ex.submit_order(_trade_signal(market_data_asof=STALE_EQUITY),
                            _decision(),
                intent=entry_intent(),
            )

    def test_fresh_entry_emits_no_refusal_record(self):
        log = MagicMock(name="TradeLogger")
        ex = _executor(logger=log)
        ex.submit_order(_trade_signal(), _decision(), intent=entry_intent())
        assert not log.critical.called


# ---------------------------------------------------------------------------
# 23-26  DELAY / RETRY
# ---------------------------------------------------------------------------

class TestDelayedSignalAndRetry:

    def test_23_fresh_at_creation_but_stale_at_execution_refuses(self):
        """
        The decision was built from the 2026-09-08 session. Execution happens
        days later, by which time that session is no longer acceptable.
        """
        sig = _trade_signal(market_data_asof=FRESH_EQUITY)
        client = _broker_client()
        much_later = datetime(2026, 9, 14, 20, 30, tzinfo=UTC)
        ex = _executor(client, now=much_later)
        with pytest.raises(StaleMarketDataError):
            ex.submit_order(sig, _decision(), intent=entry_intent())
        assert _mutations(client) == []

    def test_23b_the_same_signal_is_accepted_at_its_own_time(self):
        """Positive control: the signal itself is not defective."""
        client = _broker_client()
        ex = _executor(client, now=NOW)
        ex.submit_order(_trade_signal(market_data_asof=FRESH_EQUITY), _decision(), intent=entry_intent())
        assert client._trading.submit_order.called

    def test_24_retry_re_checks_freshness_at_retry_time(self):
        """
        A signal fresh at first submission can age out during the limit-order
        timeout. The retry must judge freshness when IT runs, not rely on the
        original check.
        """
        from alpaca.trading.enums import OrderSide as AlpacaSide
        client = _broker_client()
        aged_out = datetime(2026, 9, 14, 20, 30, tzinfo=UTC)
        ex = _executor(client, now=aged_out)
        with pytest.raises(StaleMarketDataError):
            ex._submit_bounded_retry(
                _trade_signal(market_data_asof=FRESH_EQUITY),
                _record(), 10.0, T1,
                intent=retry_intent(T1, IntentKind.BOUNDED_BUY_RETRY),
            )
        assert _mutations(client) == []

    def test_25_aged_out_retry_causes_zero_broker_mutations(self):
        from alpaca.trading.enums import OrderSide as AlpacaSide
        client = _broker_client()
        ex = _executor(client, now=datetime(2026, 9, 20, 20, 30, tzinfo=UTC))
        try:
            ex._submit_bounded_retry(_trade_signal(), _record(), 10.0, T1,
                intent=retry_intent(T1, IntentKind.BOUNDED_BUY_RETRY))
        except (StaleMarketDataError, StaleRegimeError):
            pass
        assert client._trading.submit_order.call_count == 0

    def test_26_fresh_retry_still_reaches_the_broker(self):
        from alpaca.trading.enums import OrderSide as AlpacaSide
        client = _broker_client()
        ex = _executor(client, now=NOW)
        ex._submit_bounded_retry(_trade_signal(), _record(), 10.0, T1,
            intent=retry_intent(T1, IntentKind.BOUNDED_BUY_RETRY))
        assert client._trading.submit_order.called

    def test_24b_retry_recheck_is_not_cached_from_the_first_submit(self):
        """
        The delayed-retry hole, exercised end to end on ONE executor: the
        first submit passes freshness, the limit order times out, and by the
        time _submit_market_retry runs the decision has aged out. A backstop
        that cached the earlier verdict would let the retry through.
        """
        from alpaca.trading.enums import OrderSide as AlpacaSide
        client = _broker_client()
        # Unfilled, so submit_order falls through to the market retry.
        pending = MagicMock()
        pending.id = "33333333-4444-4555-8666-777777777777"
        pending.status = "new"
        pending.filled_qty = "0"
        pending.filled_avg_price = "0"
        pending.qty = "10"
        client._trading.submit_order.return_value = pending
        client._trading.get_order_by_id.return_value = pending

        # `_refuse_if_stale_for_new_exposure` reads the clock exactly once per
        # invocation, so call 1 is submit_order's gate and call 2 is the
        # retry's. The clock advances a week in between.
        aged = datetime(2026, 9, 16, 20, 30, tzinfo=UTC)
        times = iter([NOW, aged])
        last = {"t": NOW}

        def clock():
            try:
                last["t"] = next(times)
            except StopIteration:
                pass
            return last["t"]

        ex = _executor(client, now=NOW)
        ex._now_fn = clock

        first_calls = None
        try:
            ex.submit_order(_trade_signal(), _decision(),
                intent=entry_intent())
        except (StaleMarketDataError, StaleRegimeError):
            pass
        finally:
            first_calls = client._trading.submit_order.call_count

        # The limit order was submitted (it was fresh then); the aged-out
        # market retry must NOT have added a second submission.
        assert first_calls == 1, (
            f"expected exactly the initial limit order, got {first_calls} "
            f"submissions — the retry bypassed the re-check"
        )

    def test_24c_retry_reevaluates_the_clock_each_call(self):
        """
        Two direct retry calls on one executor: fresh, then aged out.

        R2-B3b's bounded retry reads the clock TWICE per call -- once for the
        A3 provenance check and once for the execution-time quote's freshness
        -- so the schedule below is per-call rather than per-read. The
        invariant is unchanged: the clock is consulted at retry time, not at
        signal-build time.
        """
        client = _broker_client()
        aged_out = datetime(2026, 9, 20, 20, 30, tzinfo=UTC)
        clock = {"call": 0}

        def _now():
            clock["call"] += 1
            return NOW if clock["call"] <= 2 else aged_out

        ex = _executor(client, now=NOW)
        ex._now_fn = _now

        ex._submit_bounded_retry(_trade_signal(), _record(), 10.0, T1,
            intent=retry_intent(T1, IntentKind.BOUNDED_BUY_RETRY))
        assert client._trading.submit_order.call_count == 1

        with pytest.raises(StaleMarketDataError):
            ex._submit_bounded_retry(_trade_signal(), _record(), 10.0, T2,
                intent=retry_intent(T2, IntentKind.BOUNDED_BUY_RETRY))
        assert client._trading.submit_order.call_count == 1, (
            "the second, aged-out retry reached the broker"
        )

    def test_retry_gate_is_independent_of_its_caller(self):
        src = inspect.getsource(OrderExecutor._submit_bounded_retry)
        assert "_refuse_if_stale_for_new_exposure" in src

    def test_clock_is_injected_not_read_inline(self):
        """
        A pd.Timestamp.now() buried in each mutation method could not be
        frozen, and an untestable time source is how a delayed-signal check
        quietly stops working.
        """
        sig = inspect.signature(OrderExecutor.__init__)
        p = sig.parameters["now_fn"]
        assert p.kind is inspect.Parameter.KEYWORD_ONLY
        assert p.default is None
        body = inspect.getsource(OrderExecutor._refuse_if_stale_for_new_exposure)
        assert "self._now_fn()" in body

    def test_default_clock_is_utc_aware(self):
        ex = OrderExecutor(_broker_client(), MagicMock(), config=BROKER_CONFIG)
        now = ex._now_fn()
        assert now.tzinfo is not None


# ---------------------------------------------------------------------------
# 27-31  ENTRY METHODS PROTECTED
# ---------------------------------------------------------------------------

class TestEntryMethodsProtected:

    @pytest.mark.parametrize("method", ENTRY_METHODS)
    def test_entry_method_is_gated(self, method):
        src = inspect.getsource(getattr(OrderExecutor, method))
        assert "_refuse_if_stale_for_new_exposure" in src, method

    @pytest.mark.parametrize("method", ENTRY_METHODS)
    def test_entry_method_reaches_broker_when_fresh(self, method):
        """Positive control for each gate."""
        client = _broker_client()
        ex = _executor(client)
        _invoke_entry(ex, method, _trade_signal())
        assert client._trading.submit_order.called, method

    def test_source_derived_entry_surface_is_complete(self):
        """
        Derived from the source: any method that submits a BUY-capable order
        and lacks the gate fails here, so a new entry path cannot slip in.
        """
        import ast
        import core.order_executor as mod
        tree = ast.parse(inspect.getsource(mod))
        k = next(n for n in tree.body
                 if isinstance(n, ast.ClassDef) and n.name == "OrderExecutor")
        # Match the actual broker call `self._client._trading.submit_order`,
        # not any mention of the string: the dry-run and freshness helpers
        # name methods in their diagnostics, which a loose filter picks up.
        def submits(fn):
            for node in ast.walk(fn):
                if (isinstance(node, ast.Attribute) and node.attr == "submit_order"
                        and isinstance(node.value, ast.Attribute)
                        and node.value.attr == "_trading"):
                    return True
            return False
        submitters = {f.name for f in k.body
                      if isinstance(f, ast.FunctionDef) and submits(f)}
        # R2-B3b: `_submit_market_retry` still submits, but SELL-only, so
        # it is a risk-REDUCING submitter and carries no A3 check -- the same
        # category as close_position.
        # F17-7: `_protected_submit` is the one place any protected send --
        # initial entry, bounded BUY retry, market SELL retry -- names the
        # broker mutator, so the sweep finds it here. It is NOT an entry gate
        # and must not carry an A3 freshness check: it is request-agnostic by
        # construction, it has no signal to judge, and each of its three
        # callers already made that decision against the signal before
        # building a request. Categorised with the reducing submitters for
        # the same reason `_protected_initial_submit` is, below.
        # F17 CLOSE-POSITION CONTAINMENT: `close_position` LEFT this set.
        # It refuses unconditionally and no longer names the SDK send, so it
        # is no longer an allowed submitter; a restored raw close now fails
        # the subset check below instead of being absorbed here.
        reducing = {"_submit_market_retry", "_protected_submit"}
        assert "close_position" not in submitters, (
            "close_position names _trading.submit_order again -- the retired "
            "raw per-position close has come back")
        # F17-6. `_protected_initial_submit` is where `submit_order`'s initial
        # send now names the broker mutator, so the sweep finds it. It is NOT
        # an entry gate: it carries no A3 freshness check and must not, because
        # `submit_order` already performed that check on the signal before any
        # request was built, and re-checking against a request object -- which
        # carries no provenance -- would be a weaker test wearing the same
        # name. It is listed as delegated rather than exempted.
        delegated = {"_protected_initial_submit"}
        expected = set(ENTRY_METHODS) | reducing | delegated
        assert submitters <= expected, sorted(submitters - expected)
        for name in submitters - reducing - delegated:
            assert "_refuse_if_stale_for_new_exposure" in inspect.getsource(
                getattr(OrderExecutor, name)), name
        # The delegation itself is pinned, so the freshness gate cannot be
        # sidestepped by moving a send into the protected helper's caller.
        assert "_refuse_if_stale_for_new_exposure" in inspect.getsource(
            OrderExecutor.submit_order)


# ---------------------------------------------------------------------------
# 32-39  RISK REDUCTION MUST REMAIN AVAILABLE
# ---------------------------------------------------------------------------

class TestRiskReductionUnblocked:
    """
    Stale data must never trap the bot in exposure. These all run with the
    most hostile provenance available -- None -- and must still reach the
    broker (or, for the local-only `modify_stop`, must still be accepted).
    """

    def test_32_modify_stop_available(self):
        """
        Still AVAILABLE under hostile provenance, but no longer a broker
        call: the entry-order PATCH was retired and `modify_stop` tightens
        the local record only. Availability is what this class pins.
        """
        client = _broker_client()
        ex = _executor(client)
        record = _record()
        ex._order_log["t1"] = record
        assert ex.modify_stop("SPY", 99.0) is True
        assert record.stop_loss == 99.0
        assert not client._trading.replace_order_by_id.called

    def test_33_cancel_order_available(self):
        """
        MOVED (F17 raw-cancel containment), as test_37 moved for bulk
        liquidation. The raw `cancel_order` wrapper is retired and refuses
        with zero client contact. Individual cancellation's only route is
        the protected `_protected_cancel` -- whose availability under stale
        provenance is what this class cares about, pinned in test_34.
        """
        from core.order_executor import LegacyCancellationRefused
        client = _broker_client()
        ex = _executor(client)
        ex._order_log["t1"] = _record()
        with pytest.raises(LegacyCancellationRefused):
            ex.cancel_order("t1")
        assert not client._trading.cancel_order_by_id.called
        assert not client.cancel_order.called

    def test_34_cancel_order_by_id_available(self):
        """
        MOVED (F17 raw-cancel containment). The raw `cancel_order_by_id`
        refuses with zero client contact. THE INTENT IS KEPT ON THE
        PROTECTED ROUTE: stale market data must never block an individual
        cancellation, so `_protected_cancel` must consult no provenance,
        freshness or quote gate -- pinned structurally, the way test_38 pins
        it for bulk liquidation.
        """
        from core.order_executor import LegacyCancellationRefused
        client = _broker_client()
        ex = _executor(client)
        with pytest.raises(LegacyCancellationRefused):
            ex.cancel_order_by_id("33333333-4444-4555-8666-777777777777")
        assert not client._trading.cancel_order_by_id.called
        assert not client.cancel_order.called

        import ast
        import core.order_executor as mod
        tree = ast.parse(inspect.getsource(mod))
        klass = next(n for n in tree.body if isinstance(n, ast.ClassDef)
                     and n.name == "OrderExecutor")
        fn = next(f for f in klass.body if isinstance(f, ast.FunctionDef)
                  and f.name == "_protected_cancel")
        names = ({n.id for n in ast.walk(fn) if isinstance(n, ast.Name)}
                 | {n.attr for n in ast.walk(fn)
                    if isinstance(n, ast.Attribute)})
        for forbidden in ("_refuse_if_stale_for_new_exposure",
                          "require_fresh", "is_stale", "get_latest_quote",
                          "quote_fetcher", "market_data_asof",
                          "regime_asof"):
            assert forbidden not in names, forbidden

    def test_35_cancel_all_orders_available(self):
        """
        RETIRED (D8-A containment). The unjournalled bulk cancel refuses with
        zero client contact, regardless of provenance -- it is not BLOCKED by
        stale data, it is gone. There is no protected bulk replacement yet
        (D8 remains OPEN); individual cancellation stays available through
        `_protected_cancel` (test_34).
        """
        from core.order_executor import LegacyBulkCancellationRefused
        client = _broker_client()
        client.cancel_all_orders.return_value = 3
        ex = _executor(client)
        for route in ("cancel_all_orders", "cancel_all"):
            with pytest.raises(LegacyBulkCancellationRefused):
                getattr(ex, route)()
        assert not client.cancel_all_orders.called

    def test_36_close_position_available(self):
        """
        RETIRED (F17 close-position containment). INVERTED, NOT DELETED.
        The raw per-position close refuses with zero client contact,
        regardless of provenance -- it is not BLOCKED by stale data, it is
        gone. There is no protected per-position close yet; positions are
        not closed automatically.
        """
        from core.order_executor import LegacySubmissionRefused
        client = _broker_client()
        ex = _executor(client)
        with pytest.raises(LegacySubmissionRefused):
            ex.close_position("SPY", reason="manual")
        assert not client._trading.submit_order.called
        assert not client._mutate_once.called
        assert not client.get_position.called

    def test_37_close_all_positions_available(self):
        """
        MOVED (circuit-breaker L2-D2B). The executor wrapper is retired and
        refuses with zero client contact; bulk liquidation's only route is
        the runtime's protected `LiquidationBoundary`.
        """
        from core.order_executor import LegacyLiquidationRefused
        client = _broker_client()
        ex = _executor(client)
        with pytest.raises(LegacyLiquidationRefused):
            ex.close_all_positions(reason="circuit_breaker")
        assert not client.liquidate_all.called

    def test_38_circuit_breaker_liquidation_available(self):
        """
        THE INTENT IS KEPT ON THE NEW ROUTE: stale market data must never
        block the emergency liquidation. The protected boundary consults no
        quote, freshness or market-data gate -- pinned structurally, since
        it has no production caller yet.
        """
        import ast
        import core.liquidation_boundary as LB
        tree = ast.parse(inspect.getsource(LB))
        names = ({n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
                 | {n.attr for n in ast.walk(tree)
                    if isinstance(n, ast.Attribute)})
        modules = {n.module for n in ast.walk(tree)
                   if isinstance(n, ast.ImportFrom)}
        for forbidden in ("market_data", "data_freshness", "quote_gate"):
            assert not any(forbidden in (m or "") for m in modules), forbidden
        for forbidden in ("get_latest_quote", "quote_fetcher",
                          "require_fresh", "is_stale", "freshness"):
            assert forbidden not in names, forbidden

    def test_39_shutdown_cancellation_available(self):
        """
        INVERTED FOR D8-A. Shutdown cancellation is deliberately NOT
        available any more -- not because provenance blocks it, but because
        the unjournalled route is retired. Even with arbitrarily stale data
        the route refuses identically, so staleness cannot be what decides.
        """
        from core.order_executor import LegacyBulkCancellationRefused
        client = _broker_client()
        client.cancel_all_orders.return_value = 2
        ex = _executor(client, now=datetime(2030, 1, 1, tzinfo=UTC))
        with pytest.raises(LegacyBulkCancellationRefused):
            ex.cancel_all_orders()
        assert not client.cancel_all_orders.called

    def test_sell_side_trade_signal_is_not_gated(self):
        """
        `_signal_to_trade_signal` emits side="sell" for Direction.FLAT, which
        the crypto exit path uses. Gating by method name alone would block it.
        """
        client = _broker_client()
        ex = _executor(client)
        ex.submit_order(_trade_signal(side="sell", market_data_asof=None,
                                      regime_asof=None), _decision(),
            intent=entry_intent(),
        )
        assert client._trading.submit_order.called

    def test_sell_side_market_order_is_not_gated(self):
        """
        INVERTED (F17 legacy-submission containment). The backward-compat
        market order is retired: a SELL is not freshness-gated, it is
        REFUSED like every other call of the route, and nothing is sent.
        Exposure-reducing exits remain available through `submit_order`
        (SELL side, test above) and `close_position`.
        """
        from core.order_executor import LegacySubmissionRefused
        client = _broker_client()
        ex = _executor(client)
        with pytest.raises(LegacySubmissionRefused):
            ex.submit_market_order("SPY", 10.0, OrderSide.SELL)
        assert _mutations(client) == []

    def test_exit_methods_carry_no_freshness_gate(self):
        for name in ("modify_stop", "cancel_order", "cancel_order_by_id",
                     "cancel_all_orders", "close_position",
                     "close_all_positions", "cancel_all"):
            src = inspect.getsource(getattr(OrderExecutor, name))
            assert "_refuse_if_stale_for_new_exposure" not in src, name


# ---------------------------------------------------------------------------
# 40-42  REBALANCE
# ---------------------------------------------------------------------------

class TestRebalanceSemantics:
    """
    RETIRED ROUTE (F17 legacy-submission containment). `execute_rebalance`
    used to drop buy legs and keep sell legs on stale provenance. The whole
    route now refuses unconditionally at entry, so the per-leg policy no
    longer has anything to apply to: under fresh, stale or unknown
    provenance it sends NOTHING -- neither leg -- and reads nothing. Each
    original case is kept, inverted to that contract.
    """

    CURRENT = {"SPY": 0.50, "QQQ": 0.10}
    TARGET = {"SPY": 0.20, "QQQ": 0.40}      # SPY sells, QQQ buys

    def _refused(self, **provenance):
        from core.order_executor import LegacySubmissionRefused
        client = _broker_client()
        ex = _executor(client)
        with pytest.raises(LegacySubmissionRefused):
            ex.execute_rebalance(self.CURRENT, self.TARGET, 100_000.0,
                                 **provenance)
        assert _mutations(client) == []
        assert not client._trading.submit_order.called
        assert not client.get_positions.called

    def test_40_stale_provenance_drops_the_buy_legs(self):
        self._refused(market_data_asof=STALE_EQUITY,
                      regime_asof=FRESH_REGIME)

    def test_41_stale_provenance_keeps_the_sell_legs(self):
        """No sell leg either: the route is retired, not degraded."""
        self._refused(market_data_asof=STALE_EQUITY,
                      regime_asof=FRESH_REGIME)

    def test_41b_unknown_provenance_also_keeps_the_sell_legs(self):
        self._refused()

    def test_42_fresh_rebalance_submits_both_legs(self):
        """Fresh provenance does not reopen the retired route."""
        self._refused(market_data_asof=FRESH_EQUITY,
                      regime_asof=FRESH_REGIME)

    def test_rebalance_sell_first_ordering_preserved(self):
        self._refused(market_data_asof=FRESH_EQUITY,
                      regime_asof=FRESH_REGIME)

    def test_rebalance_does_not_raise_on_stale_provenance(self):
        """It now raises the refusal under every provenance -- by design."""
        self._refused(market_data_asof=STALE_EQUITY,
                      regime_asof=STALE_REGIME)


class TestRetiredEntry:
    """Replacement coverage for the retired entry routes' freshness cases."""

    @pytest.mark.parametrize("method", RETIRED_ENTRY_METHODS)
    @pytest.mark.parametrize("provenance", ["fresh", "stale", "unknown"])
    def test_retired_entry_refuses_under_any_provenance(self, method,
                                                        provenance):
        from core.order_executor import LegacySubmissionRefused
        asof = {"fresh": (FRESH_EQUITY, FRESH_REGIME),
                "stale": (STALE_EQUITY, STALE_REGIME),
                "unknown": (None, None)}[provenance]
        client = _broker_client()
        ex = _executor(client)
        signal = _trade_signal(market_data_asof=asof[0], regime_asof=asof[1])
        with pytest.raises(LegacySubmissionRefused):
            if method == "execute_rebalance":
                ex.execute_rebalance({"SPY": 0.5}, {"SPY": 0.2}, 100_000.0,
                                     market_data_asof=asof[0],
                                     regime_asof=asof[1])
            else:
                _invoke_entry(ex, method, signal)
        assert _mutations(client) == []

    @pytest.mark.parametrize("method", RETIRED_ENTRY_METHODS)
    def test_retired_entry_carries_no_gate_to_bypass(self, method):
        import ast
        import textwrap
        fn = ast.parse(textwrap.dedent(inspect.getsource(
            getattr(OrderExecutor, method)))).body[0]
        # The executable body only -- the docstring describes history.
        assert len(fn.body) == 2 and isinstance(fn.body[1], ast.Raise)
        assert ast.unparse(fn.body[1].exc).startswith(
            "LegacySubmissionRefused(")
        names = {n.attr for n in ast.walk(fn.body[1])
                 if isinstance(n, ast.Attribute)}
        names |= {n.id for n in ast.walk(fn.body[1])
                  if isinstance(n, ast.Name)}
        for gate in ("_refuse_if_dry_run", "_refuse_if_stale_for_new_exposure",
                     "_mutate_once", "_trading", "submit_order"):
            assert gate not in names, (method, gate)


# ---------------------------------------------------------------------------
# 43-45  DRY-RUN INTERACTION
# ---------------------------------------------------------------------------

class TestDryRunInteraction:
    """
    Pinned ordering: dry-run is checked FIRST. If the executor is in dry-run
    no mutation is authorised whatever the provenance, and a dry-run session
    should not emit spurious staleness CRITICALs.
    """

    def test_43_dry_run_still_refuses_before_broker_mutation(self):
        client = _broker_client()
        ex = _executor(client, dry_run=True)
        with pytest.raises(DryRunMutationError):
            ex.submit_order(_trade_signal(), _decision(),
                intent=entry_intent())
        assert _mutations(client) == []

    def test_44_stale_plus_dry_run_raises_dry_run_first(self):
        client = _broker_client()
        ex = _executor(client, dry_run=True)
        with pytest.raises(DryRunMutationError):
            ex.submit_order(_trade_signal(market_data_asof=STALE_EQUITY,
                                          regime_asof=STALE_REGIME), _decision(),
                intent=entry_intent(),
            )
        assert _mutations(client) == []

    def test_44b_dry_run_precedes_freshness_in_source(self):
        for name in ENTRY_METHODS:
            src = inspect.getsource(getattr(OrderExecutor, name))
            assert (src.index("_refuse_if_dry_run")
                    < src.index("_refuse_if_stale_for_new_exposure")), name

    def test_44c_dry_run_emits_no_stale_provenance_record(self):
        log = MagicMock(name="TradeLogger")
        ex = _executor(dry_run=True, logger=log)
        with pytest.raises(DryRunMutationError):
            ex.submit_order(_trade_signal(market_data_asof=STALE_EQUITY),
                            _decision(),
                intent=entry_intent(),
            )
        msgs = [c.args[0] for c in log.critical.call_args_list if c.args]
        assert not any("STALE PROVENANCE" in m for m in msgs), msgs

    def test_45_dry_run_ring_still_covers_every_boundary(self):
        """
        Step 29's 12 gates must all survive. R2-B3a adds a 13th:
        `_reconcile_for_retry` requests a cancellation during post-timeout
        reconciliation, so it is a mutation boundary and carries the gate.
        """
        import ast
        import core.order_executor as mod
        tree = ast.parse(inspect.getsource(mod))
        k = next(n for n in tree.body
                 if isinstance(n, ast.ClassDef) and n.name == "OrderExecutor")
        gated = {f.name for f in k.body if isinstance(f, ast.FunctionDef)
                 and "_refuse_if_dry_run" in ast.dump(f)
                 and f.name != "_refuse_if_dry_run"}
        # F17-6 added a 15th, `_protected_initial_submit`; F17-7 adds a 16th,
        # the shared `_protected_submit` that all three protected sends now
        # route through. Every one of the four keeps its OWN gate: the ring
        # must not thin out just because the sends converged, or a future
        # caller of the core would inherit only one check instead of two.
        # F17 Slice B adds a 17th, `_protected_cancel`. It keeps its OWN
        # gate even though `_reconcile_for_retry` already carries one, for
        # the reason the four below do: a future caller reaching the helper
        # directly must inherit two checks, not one.
        # SIXTEEN SINCE CIRCUIT-BREAKER L2-D2B: `close_all_positions` left
        # the ring because it no longer reaches the broker in ANY mode -- it
        # refuses unconditionally, which is stronger than a dry-run gate.
        # FOURTEEN SINCE F17 RAW-CANCEL CONTAINMENT: `cancel_order` and
        # `cancel_order_by_id` left the ring for the same reason -- they
        # refuse unconditionally, in every mode, before any contact.
        # THIRTEEN SINCE D8-A: `cancel_all_orders` left the ring too -- it
        # refuses unconditionally, in every mode, before any contact.
        # NINE SINCE F17 LEGACY-SUBMISSION CONTAINMENT: `submit_bracket_order`,
        # `submit_market_order`, `submit_limit_order` and `execute_rebalance`
        # left the ring -- each refuses unconditionally, before any contact.
        # EIGHT SINCE F17 CLOSE-POSITION CONTAINMENT: `close_position` left
        # the ring -- it refuses unconditionally, before the gate or any
        # contact.
        # NINE SINCE FULL D8: `run_d8_attempt` carries its own gate.
        # TEN SINCE F12 S4: `submit_reduction` (inactive; no production
        # caller) refuses dry-run first, before flow admission.
        assert len(gated) == 10, sorted(gated)
        assert "run_d8_attempt" in gated, sorted(gated)
        assert "submit_reduction" in gated, sorted(gated)
        assert "close_position" not in gated, sorted(gated)
        for retired in RETIRED_ENTRY_METHODS:
            assert retired not in gated, (retired, sorted(gated))
        assert "cancel_all_orders" not in gated, sorted(gated)
        assert "close_all_positions" not in gated, sorted(gated)
        assert "cancel_order" not in gated, sorted(gated)
        assert "cancel_order_by_id" not in gated, sorted(gated)
        for name in ("_protected_initial_submit", "_protected_submit",
                     "_protected_cancel",
                     "_submit_bounded_retry", "_submit_market_retry"):
            assert name in gated, (
                "%s reaches or causes a broker mutation and must be gated"
                % name)
        assert "_reconcile_for_retry" in gated, (
            "R2-B3a's reconciliation cancels orders and must be gated"
        )
        assert "_submit_bounded_retry" in gated, (
            "R2-B3b's bounded BUY retry submits an order and must be gated"
        )


# ---------------------------------------------------------------------------
# 46-48  BYPASS
# ---------------------------------------------------------------------------

class TestBypassIsStillBlocked:
    """
    The scenario the backstop exists for: a caller that skips the Orchestrator
    gates entirely.
    """

    def test_46_direct_stale_entry_call_is_blocked(self):
        client = _broker_client()
        ex = _executor(client)
        try:
            ex.submit_order(_trade_signal(market_data_asof=STALE_EQUITY),
                            _decision(),
                intent=entry_intent(),
            )
        except StaleMarketDataError:
            pass
        assert _mutations(client) == [], (
            "a bypassing caller reached the broker with stale provenance"
        )

    def test_47_direct_fresh_entry_call_works(self):
        client = _broker_client()
        ex = _executor(client)
        ex.submit_order(_trade_signal(), _decision(), intent=entry_intent())
        assert client._trading.submit_order.called

    def test_48_orchestrator_gates_remain_the_primary_mechanism(self):
        from core.orchestrator import Orchestrator
        src = inspect.getsource(Orchestrator)
        assert "_bars_are_fresh" in src, "A1 gate removed"
        assert "_regime_is_fresh_for_new_exposure" in src, "A2 gate removed"
        assert src.count("if not self._dry_run:") >= 4

    def test_48b_every_boundary_blocked_for_a_bypassing_caller(self):
        for method in ENTRY_METHODS:
            client = _broker_client()
            ex = _executor(client)
            try:
                _invoke_entry(ex, method,
                              _trade_signal(market_data_asof=None,
                                            regime_asof=None))
            except (StaleMarketDataError, StaleRegimeError):
                pass
            assert _mutations(client) == [], method


# ---------------------------------------------------------------------------
# Boundary: nothing else changed
# ---------------------------------------------------------------------------

class TestBoundary:

    def test_one_shared_market_data_rule(self):
        import core.data_freshness as mod
        assert "assert_market_data_asof_fresh" in inspect.getsource(
            mod.assert_bars_fresh), "A1 no longer delegates to the shared rule"
        assert "assert_market_data_asof_fresh" in inspect.getsource(
            OrderExecutor._refuse_if_stale_for_new_exposure)

    def test_one_shared_regime_rule(self):
        assert "assert_regime_fresh" in inspect.getsource(
            OrderExecutor._refuse_if_stale_for_new_exposure)

    def test_no_third_freshness_rule_in_the_executor(self):
        src = inspect.getsource(OrderExecutor)
        assert "latest_completed_nyse_session" not in src
        assert "timedelta(hours=26)" not in src
        assert "EQUITY_PUBLICATION_GRACE" not in src

    def test_risk_manager_has_no_new_freshness_stage(self):
        import core.risk_manager as mod
        src = inspect.getsource(mod)
        assert "assert_market_data_asof_fresh" not in src
        assert "assert_regime_fresh" not in src
        assert "StaleMarketDataError" not in src
        assert "StaleRegimeError" not in src

    def test_max_bars_without_data_does_not_gate_execution(self):
        """
        A3 asserted this control was inert. R2-A4 gave it real semantics, but
        purely as feed-health observability: it must not appear anywhere in
        the executor, or a degraded feed could block an exit.
        """
        from core.order_executor import OrderExecutor
        src = inspect.getsource(OrderExecutor)
        for token in ("_max_missed_bars", "_missed_bars", "_feed_degraded"):
            assert token not in src, token

    def test_quote_spread_and_sector_unchanged(self):
        from core.orchestrator import Orchestrator
        from core.risk_manager import RiskManager
        assert "sector_exposure={}" in inspect.getsource(
            Orchestrator._build_portfolio_state)
        # R2-B2b replaced check_spread's fail-open guard with a fail-closed
        # gate that consumes a QuoteVerdict. The boundary this test defends
        # is that THIS step did not touch it, so pin the post-B2b shape.
        assert "assess_spread" in inspect.getsource(RiskManager.check_spread)
        assert "if signal.ask <= 0 or signal.bid <= 0" not in \
            inspect.getsource(RiskManager.check_spread)

    def test_crypto_partial_bar_policy_unchanged(self):
        from core.orchestrator import Orchestrator
        src = inspect.getsource(Orchestrator._on_crypto_bar)
        assert 'sym_bars["close"].iloc[-1]' in src

    def test_batch_predict_still_deferred(self):
        from core.hmm_engine import HMMEngine
        assert "pd.Timestamp.now()" in inspect.getsource(HMMEngine.batch_predict)


# ---------------------------------------------------------------------------
# F12 S4 (A3)  Strict ENTRY action precedes freshness and every read
# ---------------------------------------------------------------------------

class _ForeignAction(__import__("enum").Enum):
    ENTRY = "entry"


def _malformed_actions():
    from core.risk_manager import DecisionAction
    return {
        "reduce": DecisionAction.REDUCE,
        "missing": _MISSING_ACTION,
        "none": None,
        "str_entry": "entry",
        "str_reduce": "reduce",
        "foreign_enum_entry": _ForeignAction.ENTRY,
        "magicmock": MagicMock(name="action"),
    }


_MISSING_ACTION = object()


def _decision_with(action, *, approved=True):
    from types import SimpleNamespace
    d = SimpleNamespace(approved=approved, adjusted_size=10.0,
                        proposed_weight=0.1,
                        reason=SimpleNamespace(value="approved"))
    if action is not _MISSING_ACTION:
        d.action = action
    return d


class _SpyClock:
    def __init__(self, now=NOW):
        self.calls = 0
        self._now = now

    def __call__(self):
        self.calls += 1
        return self._now


class TestStrictActionPrecedesFreshness:
    """A3: a stale BUY carrying anything but the exact ENTRY member is
    refused for the ACTION, before the clock, the freshness backstop, the
    quote, the client and the journal are touched."""

    def _ex(self):
        client = _broker_client()
        log = MagicMock(name="TradeLogger")
        quotes = []
        ex = _executor(client, logger=log,
                       quote_fetcher=lambda s: quotes.append(s))
        clock = _SpyClock()
        ex._now_fn = clock
        journal = []
        real_submit = ex._submission_boundary.submit

        def submit(*a, **k):
            journal.append(a)
            return real_submit(*a, **k)
        ex._submission_boundary.submit = submit
        return ex, client, log, quotes, clock, journal

    @pytest.mark.parametrize("stale", ["market_data", "regime"])
    @pytest.mark.parametrize("case", sorted(_malformed_actions()))
    def test_a3_malformed_action_refused_before_freshness(self, case, stale):
        ex, client, log, quotes, clock, journal = self._ex()
        sig = (_trade_signal(market_data_asof=STALE_EQUITY)
               if stale == "market_data"
               else _trade_signal(regime_asof=STALE_REGIME))
        intent = entry_intent()
        with pytest.raises(ValueError, match="DecisionAction.ENTRY"):
            ex.submit_order(sig, _decision_with(_malformed_actions()[case]),
                            intent=intent)
        assert clock.calls == 0
        assert not log.critical.called          # no STALE PROVENANCE record
        assert quotes == []
        assert _mutations(client) == []
        assert client._trading.submit_order.call_count == 0
        assert client.get_position.call_count == 0
        assert journal == []

    def test_a3_valid_entry_with_a_stale_buy_still_refuses_for_staleness(self):
        from core.risk_manager import DecisionAction
        ex, client, log, quotes, clock, _ = self._ex()
        with pytest.raises(StaleMarketDataError):
            ex.submit_order(_trade_signal(market_data_asof=STALE_EQUITY),
                            _decision_with(DecisionAction.ENTRY),
                            intent=entry_intent())
        assert clock.calls >= 1 and log.critical.called
        assert _mutations(client) == []

    def test_a3_valid_entry_with_a_fresh_buy_reaches_the_send(self):
        from core.risk_manager import DecisionAction
        ex, client, *_ = self._ex()
        ex._quote_fetcher = lambda sym: _b3b_quote(sym, now=NOW)
        ex.submit_order(_trade_signal(), _decision_with(DecisionAction.ENTRY),
                        intent=entry_intent())
        assert client._trading.submit_order.call_count == 1

    def test_a3_unapproved_stale_buy_is_not_approved(self):
        ex, client, log, quotes, clock, _ = self._ex()
        with pytest.raises(ValueError, match="not approved"):
            ex.submit_order(_trade_signal(market_data_asof=STALE_EQUITY),
                            _decision_with(_MISSING_ACTION, approved=False),
                            intent=entry_intent())
        assert clock.calls == 0 and _mutations(client) == []
