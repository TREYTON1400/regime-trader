"""
tests/test_quantity_policy.py -- R2-B3c venue quantity admissibility.

Offline only. The pure policy needs nothing; the executor and boundary
tests use in-process fakes, and the autouse guard hard-fails any socket.

WHAT B3c CLOSES. R2-B3a made the retry quantity the broker-confirmed
remainder -- correct, but unbounded below. A near-complete fill leaves a
remainder that can fall under the venue minimum, and the broker would reject
it at submission. The INITIAL order was protected only INCIDENTALLY, by
`min_position_dollars: 100` giving ~100x quantity headroom, which is a
dollar constraint that shrinks as price rises (1x for SOL/USD around
$10,400). B3c replaces that coincidence with the venue's own rule, applied
at one shared boundary covering both the initial crypto BUY and the bounded
crypto BUY retry.

MEASURED FIXTURES, NOT PRODUCTION CONSTANTS. The minimums observed
read-only on 2026-09-08 --

    BTC/USD  ~1.2593e-05
    ETH/USD  ~4.00272e-04
    SOL/USD  ~9.594166e-03

-- appear in this repository only as test fixtures and documentation.
`test_enforcement_is_metadata_derived` asserts none of them is hardcoded in
production code.

THE FLOAT TRAP, which is why no increment check exists.
`min_order_size / min_trade_increment` is an exact integer in DECIMAL for
all three pairs, but `float.is_integer()` returns False for BTC/USD and
SOL/USD. A naive increment check would refuse the very quantity the venue
defines as its minimum. Pinned below so nobody adds one.
"""

import inspect
import math
import re
import socket
import time
import uuid
from datetime import datetime, timezone
from decimal import Decimal

import pandas as pd
import pytest

from core.market_data import Quote
from core.order_executor import OrderExecutor, OrderStatus
from core.quantity_policy import (
    QuantityAssessment,
    QuantityPolicyError,
    QuantityRules,
    assess_quantity,
    quantity_rules_from_asset,
    validate_min_order_size,
)
from core.risk_manager import (
    CircuitBreakerStatus,
    RejectionReason,
    RiskDecision,
    RiskManager,
    TradeSignal,
)
from tests.conftest import entry_intent, mutation_capabilities, protected_capabilities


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


#: Measured read-only on 2026-09-08. FIXTURES ONLY.
MEASURED = {"BTC/USD": 1.2593e-05, "ETH/USD": 4.00272e-04,
            "SOL/USD": 9.594166e-03}
INCREMENT = 1e-09


def rules(symbol="SOL/USD", minimum=None, increment=INCREMENT):
    return QuantityRules(
        symbol=symbol,
        min_order_size=MEASURED[symbol] if minimum is None else minimum,
        min_trade_increment=increment)


_TQ = '"""'


def _code_only(src):
    src = (src if isinstance(src, str) else inspect.getsource(src))
    src = re.sub(_TQ + ".*?" + _TQ, "", src, flags=re.S)
    src = re.sub("'''.*?'''", "", src, flags=re.S)
    return "\n".join(
        l for l in src.splitlines() if not l.strip().startswith("#"))


def _read(path):
    import pathlib
    return (pathlib.Path(__file__).resolve().parent.parent / path).read_text()


# ===========================================================================
# 1-13  PURE QUANTITY POLICY
# ===========================================================================

class TestPurePolicy:

    @pytest.mark.parametrize("pair", sorted(MEASURED))
    def test_01_03_05_below_minimum_refuses(self, pair):
        m = MEASURED[pair]
        for qty in (m * 0.5, m * 0.99, m / 10):
            a = assess_quantity(qty, symbol=pair, rules=rules(pair))
            assert a.admissible is False, f"{pair} {qty}"

    @pytest.mark.parametrize("pair", sorted(MEASURED))
    def test_02_04_06_exact_minimum_accepts(self, pair):
        """
        INCLUSIVE boundary: the minimum is the smallest quantity the venue
        accepts, not the largest it refuses.
        """
        m = MEASURED[pair]
        a = assess_quantity(m, symbol=pair, rules=rules(pair))
        assert a.admissible is True
        assert a.qty == m and a.min_order_size == m

    def test_05b_the_motivating_sol_case(self):
        """0.005 SOL is the remainder that motivated B3c."""
        a = assess_quantity(0.005, symbol="SOL/USD", rules=rules("SOL/USD"))
        assert a.admissible is False
        assert 0.005 < MEASURED["SOL/USD"]

    @pytest.mark.parametrize("pair", sorted(MEASURED))
    def test_07_one_representable_step_below_refuses(self, pair):
        m = MEASURED[pair]
        below = math.nextafter(m, 0.0)
        assert below < m
        assert assess_quantity(below, symbol=pair,
                               rules=rules(pair)).admissible is False
        # ...and one step above accepts, so the boundary is not vacuous.
        assert assess_quantity(math.nextafter(m, math.inf), symbol=pair,
                               rules=rules(pair)).admissible is True

    def test_08_admissible_quantity_is_unchanged(self):
        """The policy judges; it never adjusts."""
        for qty in (6.0, 0.5, 0.009594166, 0.1919, 1.2593e-05):
            pair = "SOL/USD" if qty >= MEASURED["SOL/USD"] else "BTC/USD"
            a = assess_quantity(qty, symbol=pair, rules=rules(pair))
            if a.admissible:
                assert a.qty == qty, "quantity must pass through unchanged"

    @pytest.mark.parametrize("bad", [0, 0.0, -1, -0.001, True, False,
                                     "0.01", "", None, float("nan"),
                                     float("inf"), float("-inf"), b"0.01"])
    def test_09_bad_minimum_refuses(self, bad):
        with pytest.raises(QuantityPolicyError):
            validate_min_order_size(bad, key="k")

    def test_09b_good_minimums_accepted_including_fractional(self):
        for good in (1.2593e-05, 4.00272e-04, 9.594166e-03, 1, 1.0, 1e-9):
            assert validate_min_order_size(good, key="k") == float(good)

    def test_09c_message_names_the_key(self):
        with pytest.raises(QuantityPolicyError) as exc:
            validate_min_order_size(-1, key="SOL/USD.min_order_size")
        assert "SOL/USD.min_order_size" in str(exc.value)

    def test_10_no_epsilon_on_the_comparison(self):
        """
        Exact inclusive comparison. Every measured minimum round-trips
        through repr, so equality is well-behaved at the boundary and a
        tolerance would either admit dust or refuse the exact minimum.
        """
        code = _code_only(assess_quantity)
        for forbidden in ("1e-9 +", "+ 1e-", "epsilon", "isclose",
                          "- 1e-", "tol"):
            assert forbidden not in code, f"{forbidden} in assess_quantity"
        assert "qty >= " in code or "quantity >= rules.min_order_size" in code
        for pair, m in MEASURED.items():
            assert float(str(m)) == m, f"{pair} does not round-trip"

    def test_11_no_quantity_rounding_anywhere(self):
        code = _code_only(_read("core/quantity_policy.py"))
        for forbidden in ("round(", "floor", "ceil", "quantize"):
            assert forbidden not in code, f"{forbidden} in quantity_policy"

    def test_12_min_trade_increment_is_not_enforced(self):
        """
        It is carried for provenance and never consulted. A quantity that is
        NOT a multiple of the increment is still admissible if it reaches the
        minimum.
        """
        code = _code_only(assess_quantity)
        assert "min_trade_increment" not in code, (
            "assess_quantity must not consult the increment"
        )
        weird = MEASURED["SOL/USD"] + 1.5e-10   # sub-increment offset
        assert assess_quantity(weird, symbol="SOL/USD",
                               rules=rules("SOL/USD")).admissible is True

    def test_13_the_float_trap_would_have_broken_a_naive_check(self):
        """
        THE reason no increment check exists. All three minimums are exact
        integer multiples of the increment in DECIMAL, but float disagrees
        for BTC and SOL -- so `(qty/incr).is_integer()` would refuse the very
        quantity the venue calls its minimum.
        """
        for pair, m in MEASURED.items():
            assert (Decimal(str(m)) / Decimal("1e-9")) % 1 == 0, (
                f"{pair} is an exact multiple in decimal"
            )
        assert not (MEASURED["BTC/USD"] / INCREMENT).is_integer()
        assert not (MEASURED["SOL/USD"] / INCREMENT).is_integer()
        assert (MEASURED["ETH/USD"] / INCREMENT).is_integer()
        # ...and the trap is documented where an implementer will meet it.
        assert "float trap" in _read("core/quantity_policy.py").lower()

    def test_13b_no_float_based_increment_check_was_introduced(self):
        """Regression marker demanded by the B3c brief."""
        for path in ("core/quantity_policy.py", "core/order_executor.py",
                     "core/orchestrator.py"):
            code = _code_only(_read(path))
            for forbidden in ("is_integer()", "% incr", "% increment",
                              "/ increment", "% self._min_trade"):
                assert forbidden not in code, f"{forbidden} in {path}"

    def test_13c_missing_rules_raise_rather_than_return(self):
        """Absent rules is a metadata fault, not a quantity outcome."""
        with pytest.raises(QuantityPolicyError, match="admissibility"):
            assess_quantity(1.0, symbol="SOL/USD", rules=None)

    @pytest.mark.parametrize("qty", [0.0, -1.0, float("nan"),
                                     float("inf"), None, "0.5", True])
    def test_13d_unusable_quantity_is_inadmissible_not_an_error(self, qty):
        """Fail closed at an order boundary rather than raise past a caller
        that may swallow it."""
        a = assess_quantity(qty, symbol="SOL/USD", rules=rules("SOL/USD"))
        assert a.admissible is False

    def test_13e_rules_from_asset_metadata(self):
        r = quantity_rules_from_asset(
            {"symbol": "SOL/USD", "min_order_size": 9.594166e-03,
             "min_trade_increment": 1e-09}, symbol="SOL/USD")
        assert isinstance(r, QuantityRules)
        assert r.min_order_size == 9.594166e-03
        assert r.min_trade_increment == 1e-09

    @pytest.mark.parametrize("asset", [
        {}, {"min_order_size": None}, {"min_order_size": 0},
        {"min_order_size": "x"}, {"min_order_size": float("nan")},
        {"min_order_size": True},
    ])
    def test_13f_malformed_asset_metadata_raises(self, asset):
        with pytest.raises(QuantityPolicyError):
            quantity_rules_from_asset(asset, symbol="SOL/USD")

    def test_13g_malformed_increment_does_not_disable_a_good_minimum(self):
        """The increment is provenance only, so a bad one must not refuse an
        otherwise usable minimum."""
        r = quantity_rules_from_asset(
            {"min_order_size": 9.594166e-03, "min_trade_increment": "junk"},
            symbol="SOL/USD")
        assert r.min_order_size == 9.594166e-03
        assert r.min_trade_increment is None

    def test_13h_non_mapping_and_empty_symbol_raise(self):
        with pytest.raises(QuantityPolicyError):
            quantity_rules_from_asset(["min_order_size", 1.0], symbol="X")
        with pytest.raises(QuantityPolicyError):
            quantity_rules_from_asset({"min_order_size": 1.0}, symbol="  ")

    def test_13i_module_is_independent_of_the_other_policies(self):
        """
        Executable code only. The docstring NAMES the sibling modules in
        order to state the separation, so a raw-text scan would fail on the
        very prose that documents the boundary.
        """
        code = _code_only(_read("core/quantity_policy.py"))
        for forbidden in ("spread_policy", "data_freshness", "risk_manager",
                          "import alpaca", "from alpaca", "AlpacaClient",
                          "TradingClient", "order_executor"):
            assert forbidden not in code, f"{forbidden} in quantity_policy"
        # ...and it imports nothing from the repository at all.
        src = _read("core/quantity_policy.py")
        assert "from core." not in src and "import core" not in src


# ===========================================================================
# 14-18  METADATA BOUNDARY
# ===========================================================================

class TestMetadataBoundary:

    def test_14_wrapper_is_read_only(self):
        from core.alpaca_client import AlpacaClient
        code = _code_only(AlpacaClient.get_asset_quantity_rules)
        assert "get_asset" in code
        for mutating in ("submit_order", "cancel_order", "close_position",
                         "close_all_positions", "replace_order"):
            assert mutating not in code, f"{mutating} in a read-only wrapper"

    def test_15_wrapper_returns_narrow_raw_rules(self):
        """
        Two quantity fields, raw. Not the whole Asset -- nothing downstream
        should start depending on tradable/marginable/price_increment
        through this door -- and unvalidated, because validation is the pure
        module's job.
        """
        from core.alpaca_client import AlpacaClient

        class _Asset:
            symbol = "SOL/USD"
            min_order_size = 9.594166e-03
            min_trade_increment = 1e-09
            price_increment = 1e-09
            tradable = True

        class _Client(AlpacaClient):
            def __init__(self):
                self._trading = type("T", (), {
                    "get_asset": staticmethod(lambda s: _Asset())})()

            def _rate_limit(self):
                pass

            def _with_retry(self, fn, *a, **k):
                return fn(*a, **k)

        out = _Client().get_asset_quantity_rules("SOL/USD")
        assert set(out) == {"symbol", "min_order_size", "min_trade_increment"}
        assert out["min_order_size"] == 9.594166e-03
        assert "price_increment" not in out and "tradable" not in out

    def test_16_successful_rules_are_cached(self):
        from core.orchestrator import Orchestrator
        o = object.__new__(Orchestrator)
        o._quantity_rules_cache = {}
        calls = []

        class _C:
            def get_asset_quantity_rules(self, sym):
                calls.append(sym)
                return {"symbol": sym, "min_order_size": 9.594166e-03,
                        "min_trade_increment": 1e-09}

        o.client = _C()
        r1 = o._resolve_quantity_rules("SOL/USD")
        r2 = o._resolve_quantity_rules("SOL/USD")
        assert r1 is r2
        assert calls == ["SOL/USD"], "the second call must hit the cache"

    def test_17_transient_failure_is_not_cached_as_valid(self):
        """
        A network hiccup must not disable crypto BUYs for the process
        lifetime -- a later cycle may resolve.
        """
        from core.orchestrator import Orchestrator
        o = object.__new__(Orchestrator)
        o._quantity_rules_cache = {}
        state = {"fail": True}

        class _C:
            def get_asset_quantity_rules(self, sym):
                if state["fail"]:
                    raise RuntimeError("network")
                return {"symbol": sym, "min_order_size": 9.594166e-03}

        o.client = _C()
        assert o._resolve_quantity_rules("SOL/USD") is None
        assert o._quantity_rules_cache == {}, "failure must not be cached"
        state["fail"] = False
        r = o._resolve_quantity_rules("SOL/USD")
        assert r is not None and r.min_order_size == 9.594166e-03

    def test_17b_malformed_metadata_propagates_and_is_not_cached(self):
        """
        Distinguished from transient: the broker sent something impossible,
        which needs investigation rather than a retry.
        """
        from core.orchestrator import Orchestrator
        o = object.__new__(Orchestrator)
        o._quantity_rules_cache = {}

        class _C:
            def get_asset_quantity_rules(self, sym):
                return {"symbol": sym, "min_order_size": -1}

        o.client = _C()
        with pytest.raises(QuantityPolicyError):
            o._resolve_quantity_rules("SOL/USD")
        assert o._quantity_rules_cache == {}

    def test_17c_prefetch_is_best_effort_and_never_raises(self):
        """
        A metadata failure must not stop startup: equities and every
        risk-reducing path stay available, and a crypto BUY refuses on its
        own at the boundary.
        """
        from core.orchestrator import Orchestrator
        o = object.__new__(Orchestrator)
        o._quantity_rules_cache = {}
        o._crypto_symbols = ["BTC/USD", "ETH/USD"]

        class _C:
            def get_asset_quantity_rules(self, sym):
                raise RuntimeError("down")

        o.client = _C()
        o._prefetch_quantity_rules()          # must not raise
        assert o._quantity_rules_cache == {}

        class _Bad:
            def get_asset_quantity_rules(self, sym):
                return {"symbol": sym, "min_order_size": "junk"}

        o.client = _Bad()
        o._prefetch_quantity_rules()          # must not raise either

    def test_18_executor_builds_no_trading_client(self):
        code = _code_only(_read("core/order_executor.py"))
        for forbidden in ("TradingClient", "AlpacaClient(", "get_asset",
                          "get_all_assets", "GetAssetsRequest"):
            assert forbidden not in code, f"{forbidden} in the executor"
        assert "_quantity_rules_resolver" in code


# ===========================================================================
# 19-35  EXECUTOR INTEGRATION
# ===========================================================================

NOW = datetime(2026, 9, 14, 17, 30, 0, tzinfo=timezone.utc)
FRIDAY = pd.Timestamp("2026-09-11 20:00:00+00:00")
CRYPTO_BAR = pd.Timestamp(NOW) - pd.Timedelta(hours=1)

POLICY = {
    "broker": {"crypto_symbols": ["BTC/USD", "ETH/USD", "SOL/USD"]},
    "risk": {"equity_max_spread_bps": 100,
             "crypto_max_spread_bps": {"BTC/USD": 15, "ETH/USD": 15,
                                       "SOL/USD": 25},
             "equity_quote_max_age_seconds": 15,
             "crypto_quote_max_age_seconds": 300},
}
EXEC_CFG = {"broker": {"order_timeout_seconds": 0, "retry_as_market": True,
                       "limit_order_offset_pct": 0.001}}


def _quote(symbol="SPY", bid=99.95, ask=100.05, age=1.0):
    mid = (ask + bid) / 2.0
    return Quote(symbol=symbol, bid=bid, ask=ask, mid=mid, spread=ask - bid,
                 spread_pct=float("nan"),
                 quote_asof=pd.Timestamp(NOW) - pd.Timedelta(seconds=age))


class _Order:
    def __init__(self, oid, status, qty, filled):
        self.id = oid
        self.status = status
        self.qty = qty
        self.filled_qty = filled
        self.filled_avg_price = 100.0


class _Trading:
    def __init__(self, reads=(("new", "10", "0"), ("canceled", "10", "0"))):
        self.reads = list(reads)
        self.submitted = []
        self.cancels = []
        self.n = 0
        self._retry = None

    def submit_order(self, order_data=None):
        self.submitted.append(order_data)
        k = len(self.submitted)
        # F17 Slice B: broker order ids must be canonical uuids --
        # the protected cancellation refuses anything else, and a
        # real Alpaca order id has always been one.
        oid = str(uuid.uuid4())
        if k > 1:
            q = float(getattr(order_data, "qty", 0) or 0)
            self._retry = _Order(oid, "new", q, 0.0)
        order = _Order(oid, "new", getattr(order_data, "qty", 0), 0.0)
        # F17-6: a real broker echoes the submitted client_order_id, and
        # SubmissionBoundary requires that echo to record ACKNOWLEDGED.
        order.client_order_id = getattr(order_data, "client_order_id", None)
        return order

    def get_order_by_id(self, oid):
        if self._retry is not None and oid == self._retry.id:
            return self._retry
        self.n += 1
        st = self.reads[min(self.n - 1, len(self.reads) - 1)]
        return _Order(oid, st[0], st[1], st[2])

    def cancel_order_by_id(self, oid):
        self.cancels.append(oid)


class _Position:
    def __init__(self, qty):
        self.qty = qty


class _Client:
    #: F17-6. The protected initial submit refuses unless the client
    #: resolved to PAPER. These suites are offline and paper by
    #: construction, so the fake answers the public accessor directly.
    is_paper = True

    def __init__(self, trading, position=None):
        self._trading = trading
        self._api_key = "PKTESTONLY"
        self._secret_key = "x"
        self._position = position

    def _with_retry(self, fn, *a, **k):
        return fn(*a, **k)

    def _mutate_once(self, fn, *a, **k):
        # F17-5: broker mutations take the single-attempt path. The fake
        # relays it exactly as it relays `_with_retry`, so these tests keep
        # observing the same seam and assert the same things.
        return fn(*a, **k)

    def _rate_limit(self):
        pass

    def cancel_order(self, order_id):
        """F17 Slice B: the PUBLIC wrapper the protected cancel uses."""
        return self._mutate_once(self._trading.cancel_order_by_id, order_id)

    def lookup_order_by_broker_order_id(self, order_id):
        """
        The exact by-id read, answered from the same scripted state. It
        PEEKS where the fake supports it: this is a different endpoint from
        `get_order_by_id`, so it must not advance a script written for that
        one.
        """
        from core.alpaca_client import (BrokerOrderLookupResult,
                                        OrderLookupOutcome)
        canonical = str(order_id)
        try:
            peek = getattr(self._trading, "peek_order", None)
            order = (peek(order_id) if peek is not None
                     else self._trading.get_order_by_id(order_id))
        except Exception as exc:
            return BrokerOrderLookupResult(
                outcome=OrderLookupOutcome.INCONCLUSIVE,
                broker_order_id=canonical,
                exception_type=type(exc).__name__)
        if order is None:
            return BrokerOrderLookupResult(
                outcome=OrderLookupOutcome.ABSENT,
                broker_order_id=canonical)
        status = getattr(order, "status", None)
        return BrokerOrderLookupResult(
            outcome=OrderLookupOutcome.FOUND,
            broker_order_id=canonical,
            order={"id": canonical,
                   "status": getattr(status, "value", status)})

    def get_position(self, symbol):
        return self._position


class _Alerts:
    def __init__(self):
        self.calls = []

    def system_error(self, error, context="", traceback_str=""):
        self.calls.append(str(error))


class _Resolver:
    def __init__(self, minimums=None, raises=None, none=False):
        self.calls = []
        self._m = MEASURED if minimums is None else minimums
        self._raises = raises
        self._none = none

    def __call__(self, symbol):
        self.calls.append(symbol)
        if self._raises is not None:
            raise self._raises
        if self._none:
            return None
        m = self._m.get(symbol)
        return None if m is None else rules(symbol, m)


_MISS = object()


def _exec(trading=None, *, resolver=_MISS, position=None, quote_obj=None):
    trading = trading or _Trading()
    boundary, lease_manager, cancel_bnd = mutation_capabilities()
    ex = OrderExecutor(
        _Client(trading, position), RiskManager(POLICY), config=EXEC_CFG,
        dry_run=False, now_fn=lambda: NOW, alert_manager=_Alerts(),
        quote_fetcher=(lambda s: quote_obj if quote_obj is not None
                       else _quote(s)),
        quantity_rules_resolver=(_Resolver() if resolver is _MISS
                                 else resolver),
        submission_boundary=boundary,
        mutation_lease_manager=lease_manager,
        cancel_boundary=cancel_bnd)
    return ex, trading


def _signal(symbol="SOL/USD", side="buy", entry=100.0, bid=None, ask=None):
    return TradeSignal(
        symbol=symbol, side=side, entry_price=entry,
        stop_loss=entry * 0.9 if side == "buy" else entry * 1.1,
        proposed_weight=0.1,
        bid=bid if bid is not None else entry * 0.9995,
        ask=ask if ask is not None else entry * 1.0005,
        market_data_asof=(CRYPTO_BAR if "/" in symbol else FRIDAY),
        regime_asof=FRIDAY, regime_name="lv")


def _decision(qty):
    return RiskDecision(approved=True, reason=RejectionReason.APPROVED,
                        adjusted_size=qty,
                        cb_status=CircuitBreakerStatus.CLEAR)


class TestInitialCryptoBuy:

    @pytest.mark.parametrize("pair", sorted(MEASURED))
    def test_19_below_minimum_submits_nothing(self, pair):
        ex, t = _exec(quote_obj=_quote(pair, 99.95, 100.05))
        res = ex.submit_order(_signal(pair), _decision(MEASURED[pair] * 0.5),
            intent=entry_intent())
        assert t.submitted == [], "refused BEFORE the broker sees it"
        assert "quantity_below_minimum" in res.message
        assert res.order_record.status is OrderStatus.FAILED

    @pytest.mark.parametrize("pair", sorted(MEASURED))
    def test_20_exact_minimum_is_submitted(self, pair):
        ex, t = _exec(quote_obj=_quote(pair, 99.95, 100.05))
        ex.submit_order(_signal(pair), _decision(MEASURED[pair]),
            intent=entry_intent())
        assert len(t.submitted) >= 1
        assert float(t.submitted[0].qty) == MEASURED[pair], (
            "an admissible quantity passes through unchanged"
        )

    def test_21_resolver_unavailable_submits_nothing(self):
        for resolver in (None, _Resolver(none=True),
                         _Resolver(raises=RuntimeError("down"))):
            ex, t = _exec(resolver=resolver,
                          quote_obj=_quote("SOL/USD", 99.95, 100.05))
            res = ex.submit_order(_signal("SOL/USD"), _decision(1.0),
                intent=entry_intent())
            assert t.submitted == []
            assert "quantity_rules_unavailable" in res.message

    def test_22_malformed_rules_submit_nothing(self):
        ex, t = _exec(resolver=_Resolver(
            raises=QuantityPolicyError("min_order_size must be > 0")),
            quote_obj=_quote("SOL/USD", 99.95, 100.05))
        res = ex.submit_order(_signal("SOL/USD"), _decision(1.0),
            intent=entry_intent())
        assert t.submitted == []
        assert "quantity_rules_invalid" in res.message, (
            "malformed metadata is a distinct operator action from transient"
        )

    def test_23_equity_initial_buy_is_unaffected(self):
        """No authoritative equity minimum exists, so none is invented."""
        r = _Resolver()
        ex, t = _exec(resolver=r, quote_obj=_quote("SPY", 767.86, 767.89))
        ex.submit_order(_signal("SPY", entry=767.0), _decision(1e-09),
            intent=entry_intent())
        assert len(t.submitted) >= 1, "a tiny equity qty must still submit"
        assert r.calls == [], "equities must not consult venue rules at all"

    def test_23b_no_quantity_is_ever_rounded_up(self):
        code = _code_only(OrderExecutor._crypto_quantity_refusal)
        for forbidden in ("round(", "max(", "ceil", "= min_order_size",
                          "qty =", "shares ="):
            assert forbidden not in code, f"{forbidden} adjusts quantity"


class TestBoundedRetryAdmissibility:

    def test_24_sub_minimum_sol_remainder_blocks_the_retry(self):
        t = _Trading([("partially_filled", "0.105", "0.1"),
                      ("canceled", "0.105", "0.1")])
        ex, t = _exec(t, quote_obj=_quote("SOL/USD", 99.95, 100.05))
        res = ex.submit_order(_signal("SOL/USD"), _decision(0.105),
            intent=entry_intent())
        assert len(t.submitted) == 1, "no retry for a 0.005 remainder"
        assert "quantity_below_minimum" in res.message

    @pytest.mark.parametrize("pair", sorted(MEASURED))
    def test_25_26_exact_minimum_remainder_permits_the_retry(self, pair):
        m = MEASURED[pair]
        total, filled = m * 2, m
        t = _Trading([("partially_filled", repr(total), repr(filled)),
                      ("canceled", repr(total), repr(filled))])
        ex, t = _exec(t, quote_obj=_quote(pair, 99.95, 100.05))
        ex.submit_order(_signal(pair), _decision(total), intent=entry_intent())
        assert len(t.submitted) == 2, f"{pair} remainder {m} is admissible"
        assert float(t.submitted[1].qty) == pytest.approx(m, rel=1e-12)

    def test_27_b3a_remaining_quantity_remains_authoritative(self):
        t = _Trading([("partially_filled", "10", "4"),
                      ("canceled", "10", "4")])
        ex, t = _exec(t, quote_obj=_quote("SOL/USD", 99.95, 100.05))
        ex.submit_order(_signal("SOL/USD"), _decision(10.0),
            intent=entry_intent())
        assert float(t.submitted[1].qty) == 6.0

    def test_28_b3b_exact_ask_price_unchanged(self):
        t = _Trading()
        ex, t = _exec(t, quote_obj=_quote("SOL/USD", 103.500, 103.534))
        ex.submit_order(_signal("SOL/USD", entry=103.5), _decision(10.0),
            intent=entry_intent())
        assert float(t.submitted[1].limit_price) == 103.534

    def test_29_one_quote_fetch_invariant_preserved(self):
        calls = []
        t = _Trading()
        boundary, lease_manager, cancel_bnd = mutation_capabilities()
        ex = OrderExecutor(
            _Client(t), RiskManager(POLICY), config=EXEC_CFG, dry_run=False,
            now_fn=lambda: NOW, alert_manager=_Alerts(),
            quote_fetcher=lambda s: (calls.append(s),
                                     _quote(s, 99.95, 100.05))[1],
            quantity_rules_resolver=_Resolver(),
            submission_boundary=boundary,
            mutation_lease_manager=lease_manager,
            cancel_boundary=cancel_bnd)
        ex.submit_order(_signal("SOL/USD"), _decision(10.0),
            intent=entry_intent())
        assert len(calls) == 1

    def test_30_no_market_order_for_a_crypto_buy(self):
        from alpaca.trading.requests import (LimitOrderRequest,
                                             MarketOrderRequest)
        t = _Trading()
        ex, t = _exec(t, quote_obj=_quote("SOL/USD", 99.95, 100.05))
        ex.submit_order(_signal("SOL/USD"), _decision(10.0),
            intent=entry_intent())
        for req in t.submitted:
            assert isinstance(req, LimitOrderRequest)
            assert not isinstance(req, MarketOrderRequest)

    def test_30b_admissibility_precedes_submission_not_the_broker(self):
        code = _code_only(OrderExecutor._submit_bounded_retry)
        assert code.index("_crypto_quantity_refusal") < \
            code.index("LimitOrderRequest(")


class TestSellDust:

    def test_31_sub_minimum_crypto_sell_still_attempts(self):
        """Refusing a reduction guarantees residual exposure."""
        t = _Trading([("partially_filled", "0.105", "0.1"),
                      ("canceled", "0.105", "0.1")])
        ex, t = _exec(t, position=_Position("1.0"),
                      quote_obj=_quote("SOL/USD", 99.95, 100.05))
        ex.submit_order(_signal("SOL/USD", side="sell"), _decision(0.105),
            intent=entry_intent())
        assert len(t.submitted) == 2, "the dust SELL must be attempted"
        assert float(t.submitted[1].qty) == pytest.approx(0.005)

    def test_32_dust_warning_is_emitted(self, caplog):
        import logging
        t = _Trading([("partially_filled", "0.105", "0.1"),
                      ("canceled", "0.105", "0.1")])
        ex, t = _exec(t, position=_Position("1.0"),
                      quote_obj=_quote("SOL/USD", 99.95, 100.05))
        with caplog.at_level(logging.WARNING, logger="core.order_executor"):
            ex.submit_order(_signal("SOL/USD", side="sell"), _decision(0.105),
                intent=entry_intent())
        assert any("CRYPTO DUST" in r.message or "CRYPTO DUST" in r.getMessage()
                   for r in caplog.records), caplog.text

    def test_33_sell_qty_remains_clamped_to_the_position(self):
        t = _Trading([("partially_filled", "10", "4"),
                      ("canceled", "10", "4")])
        ex, t = _exec(t, position=_Position("5"),
                      quote_obj=_quote("SOL/USD", 99.95, 100.05))
        ex.submit_order(_signal("SOL/USD", side="sell"), _decision(10.0),
            intent=entry_intent())
        assert float(t.submitted[1].qty) == 5.0

    def test_34_no_automatic_liquidation_endpoint(self):
        code = _code_only(_read("core/order_executor.py"))
        retry = _code_only(OrderExecutor._submit_market_retry)
        for forbidden in ("ClosePositionRequest", "percentage",
                          "liquidate_all", "close_all_positions("):
            assert forbidden not in retry, (
                f"{forbidden} in the SELL retry: dust cleanup must be a "
                f"deliberate operator action, not smuggled into a retry"
            )
        assert "ClosePositionRequest" not in code

    def test_35_dead_quote_feed_still_permits_the_sell_retry(self):
        t = _Trading()
        boundary, lease_manager, cancel_bnd = mutation_capabilities()
        ex = OrderExecutor(
            _Client(t, _Position("10")), RiskManager(POLICY),
            config=EXEC_CFG, dry_run=False, now_fn=lambda: NOW,
            alert_manager=_Alerts(),
            quote_fetcher=lambda s: (_ for _ in ()).throw(
                RuntimeError("feed dead")),
            quantity_rules_resolver=_Resolver(),
            submission_boundary=boundary,
            mutation_lease_manager=lease_manager,
            cancel_boundary=cancel_bnd)
        ex.submit_order(_signal("SOL/USD", side="sell"), _decision(10.0),
            intent=entry_intent())
        assert len(t.submitted) == 2

    def test_35b_sell_survives_unresolvable_rules(self):
        """Metadata unavailability must not disable a reduction."""
        for resolver in (None, _Resolver(none=True),
                         _Resolver(raises=RuntimeError("down")),
                         _Resolver(raises=QuantityPolicyError("bad"))):
            t = _Trading()
            ex, t = _exec(t, resolver=resolver, position=_Position("10"),
                          quote_obj=_quote("SOL/USD", 99.95, 100.05))
            ex.submit_order(_signal("SOL/USD", side="sell"), _decision(10.0),
                intent=entry_intent())
            assert len(t.submitted) == 2, f"SELL blocked by {resolver!r}"


# ===========================================================================
# 36-45  PRESERVATION
# ===========================================================================

class TestPreservation:

    def test_36_37_b1_and_b2_policy_unchanged(self):
        import subprocess, pathlib
        root = str(pathlib.Path(__file__).resolve().parent.parent)
        for path in ("core/spread_policy.py", "core/data_freshness.py",
                     "config/settings.yaml"):
            out = subprocess.run(
                ["git", "diff", "--name-only", "HEAD", "--", path],
                capture_output=True, text=True, cwd=root)
            assert out.stdout.strip() == "", f"{path} changed in B3c"

    def test_38_a3_unchanged(self):
        bounded = _code_only(OrderExecutor._submit_bounded_retry)
        assert "_refuse_if_stale_for_new_exposure" in bounded
        assert bounded.index("_refuse_if_stale_for_new_exposure") < \
            bounded.index("_crypto_quantity_refusal"), (
                "A3 needs no network and refuses an aged-out decision "
                "regardless of quantity, so it must come first"
            )
        market = _code_only(OrderExecutor._submit_market_retry)
        assert "_refuse_if_stale_for_new_exposure" not in market

    def test_39_initial_price_formula_unchanged(self):
        code = _code_only(OrderExecutor._compute_limit_price)
        assert "current_price * (1.0 + self._offset_pct)" in code
        for token in ("bid", "ask", "mid", "quote"):
            assert token not in code

    def test_40_trade_signal_quote_asof_absent(self):
        from dataclasses import fields
        assert "quote_asof" not in {f.name for f in fields(TradeSignal)}

    def test_41_b3a_reconciliation_intact(self):
        code = _code_only(_read("core/order_executor.py"))
        for token in ("_reconcile_for_retry", "_clamp_sell_retry_qty",
                      "_TERMINAL_DEAD_STATUSES", "prior_filled"):
            assert token in code

    def test_42_b3b_bounded_retry_intact(self):
        code = _code_only(OrderExecutor._submit_bounded_retry)
        assert "limit_price = verdict.ask" in code
        assert "assert_quote_usable(" in code
        assert "check_spread(verdict)" in code

    def test_43_sizing_and_min_position_dollars_unchanged(self):
        rm = _code_only(_read("core/risk_manager.py"))
        assert "min_position_dollars" in rm
        assert "self.calculate_position_size(signal, portfolio.equity" in rm
        resolve = _code_only(OrderExecutor._resolve_shares)
        assert "max(1.0, float(signal.proposed_weight))" in resolve

    def test_44_no_live_network(self):
        """Enforced by the autouse guard; pinned so it cannot be dropped."""
        src = _read("tests/test_quantity_policy.py")
        assert "network access attempted in an offline test" in src
        for path in ("core/quantity_policy.py",):
            assert "import alpaca" not in _read(path)

    def test_45_no_stale_deferred_language_remains(self):
        """Once enforcement is real, the deferred markers must be gone."""
        for path in ("core/order_executor.py", "docs/ARCHITECTURE.md",
                     "docs/RUNBOOK.md"):
            text = _read(path)
            for stale in ("STILL DEFERRED: crypto `min_order_size`",
                          "is not yet checked",
                          "quantity ADMISSIBILITY is not",
                          "quantity *admissibility* is not"):
                assert stale not in text, f"{stale!r} still in {path}"

    def test_45b_min_trade_increment_is_not_claimed_as_enforced(self):
        for path in ("docs/ARCHITECTURE.md", "docs/RUNBOOK.md",
                     "core/quantity_policy.py"):
            text = _read(path).lower()
            if "min_trade_increment" in text:
                assert ("not enforced" in text or "unenforced" in text
                        or "provenance" in text), (
                    f"{path} mentions min_trade_increment without saying it "
                    f"is unenforced"
                )


# ===========================================================================
# POSITIVE CONTROLS
# ===========================================================================

class TestPositiveControls:

    def test_realistic_crypto_orders_all_pass(self):
        """A $100-notional order is ~100x every venue minimum, so ordinary
        trading must be entirely unaffected."""
        for pair, price in (("BTC/USD", 78800.0), ("ETH/USD", 2496.0),
                            ("SOL/USD", 104.0)):
            qty = 100.0 / price
            a = assess_quantity(qty, symbol=pair, rules=rules(pair))
            assert a.admissible is True, f"{pair} ${100} order refused"
            assert qty / MEASURED[pair] > 50

    def test_the_policy_can_actually_refuse(self):
        a = assess_quantity(1e-12, symbol="SOL/USD", rules=rules("SOL/USD"))
        assert a.admissible is False

    def test_end_to_end_admissible_crypto_buy_reaches_the_broker(self):
        t = _Trading()
        ex, t = _exec(t, quote_obj=_quote("SOL/USD", 99.95, 100.05))
        ex.submit_order(_signal("SOL/USD"), _decision(1.0),
            intent=entry_intent())
        assert len(t.submitted) >= 1
        assert float(t.submitted[0].qty) == 1.0
