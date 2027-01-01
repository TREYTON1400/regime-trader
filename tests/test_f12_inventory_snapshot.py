"""
F12 slice S3 -- inventory read, classification and bracketed snapshot.

Offline only. Every broker interaction is a STRICT fake: it records each
call and raises on any method it was not scripted for. No client is
constructed through `__init__`, no environment or credential is read, and
no network is touched.

The completeness policy `_TEST_ONLY_SyntheticD2Evidence` below is
SYNTHETIC, TEST-ONLY evidence used to exercise the PROVEN path on
controlled fixtures. It is not D2 evidence and is never importable from
production code.
"""
import ast
import collections
import logging
import pathlib
from decimal import Decimal
from types import SimpleNamespace

import pytest
from alpaca.common.exceptions import APIError

from core import portfolio_decision as pdc
from core import portfolio_snapshot as ps
from core.alpaca_client import (
    AccountInfo, AlpacaClient, BrokerPosition, ConnectionStatus,
    InventoryProvenanceError, InventoryReadError, PositionsReadError,
    RawOpenOrdersRead,
)
from core.journal_identity import JournalProvenanceBinding, fingerprint_digest
from core.mutation_journal import JournalMode, account_fingerprint
from core.symbol_policy import canonical_symbol_map

ROOT = pathlib.Path(__file__).resolve().parents[1]
ACCOUNT = "00000000-0000-4000-8000-000000000001"
OTHER_ACCOUNT = "00000000-0000-4000-8000-000000000002"
FP = account_fingerprint(JournalMode.PAPER, ACCOUNT)
QUERY = (("direction", "desc"), ("limit", 500), ("nested", True), ("status", "open"))
P = ps.InventoryCompleteness.PROVEN
U = ps.InventoryCompleteness.UNPROVEN
K = ps.OrderKind
R = ps.SnapshotRefusal


class _TEST_ONLY_SyntheticD2Evidence:
    """TEST-ONLY synthetic completeness evidence. NOT D2. Says PROVEN for any
    count it is asked about; the module's wrapper still enforces the exact
    query and count < 500."""

    def __init__(self):
        self.calls = []

    def assess(self, query, count):
        self.calls.append((query, count))
        return ps.InventoryCompleteness.PROVEN


# ---------------------------------------------------------------------------
# Raw order fixtures (string numerics, as the REST API returns them)
# ---------------------------------------------------------------------------

def raw(**over):
    o = {
        "id": "b-1", "client_order_id": "c-1", "symbol": "SPY", "side": "buy",
        "type": "limit", "order_class": "simple", "legs": None,
        "replaces": None, "replaced_by": None, "qty": "10", "filled_qty": "0",
        "limit_price": "500.25", "stop_price": None, "status": "new",
        "notional": None, "filled_avg_price": None,
    }
    for k, v in over.items():
        if v is _DEL:
            o.pop(k, None)
        else:
            o[k] = v
    return o


_DEL = object()


def classify(**over):
    return ps.classify_order(raw(**over), {})


# ---------------------------------------------------------------------------
# Strict fakes
# ---------------------------------------------------------------------------

class StrictTrading:
    """Only `get` exists. Any other attribute access fails the test."""

    def __init__(self, response=_DEL, exc=None):
        self.calls = []
        self._response = [] if response is _DEL else response
        self._exc = exc

    def get(self, path, data=None, **kw):
        self.calls.append((path, data, kw))
        if self._exc is not None:
            raise self._exc
        return self._response

    def __getattr__(self, name):
        raise AssertionError(f"unexpected trading call: {name}")


def make_client(monkeypatch, trading, *, paper=True, account=ACCOUNT):
    c = AlpacaClient.__new__(AlpacaClient)
    c._logger = logging.getLogger("test_f12_inventory_snapshot")
    c._reconnect_attempts = 1
    c._reconnect_base_delay = 0.0
    c._status = ConnectionStatus.CONNECTED
    c._request_times = collections.deque()
    c._max_rpm = 10_000
    c._trading = trading
    if paper is not None:
        c._paper = paper
    if account is not None:
        c._account_id = account
    monkeypatch.setattr("core.alpaca_client.time.sleep", lambda s: None)
    return c


def binding(fp=FP, mode=JournalMode.PAPER):
    """A REAL scalar binding (F12 S4). In production it is derived only by
    `SubmissionBoundary.provenance_binding()`; these S3 unit tests build one
    directly because they exercise the source, not the derivation path."""
    return JournalProvenanceBinding(writer_mode=mode, writer_fingerprint=fp,
                                    replay_mode=mode, replay_account_fingerprint=fp)


def source(client, b=None, expected=FP):
    return ps.ClientSnapshotSource(client, binding() if b is None else b,
                                   expected_account_fingerprint=expected)


def acct(equity=100_000.0, cash=50_000.0, trading_blocked=False, account_blocked=False):
    return AccountInfo(equity=equity, cash=cash, buying_power=cash, portfolio_value=equity,
                       daytrade_count=0, pattern_day_trader=False,
                       trading_blocked=trading_blocked, account_blocked=account_blocked,
                       status="ACTIVE")


def pos(symbol="SPY", qty=5.0, side="long"):
    return BrokerPosition(symbol=symbol, qty=qty, side=side, market_value=0.0,
                          avg_entry_price=0.0, unrealized_pnl=0.0,
                          unrealized_pnl_pct=0.0, current_price=0.0)


def read_of(orders, query=QUERY, count=None):
    orders = tuple(orders)
    return RawOpenOrdersRead(orders=orders, query=query,
                             count=len(orders) if count is None else count)


class ScriptedSource:
    """Strict scripted bracket source. Each step is a value or an exception;
    an unscripted call fails the test."""

    def __init__(self, inventories, positions=None, accounts=None):
        self.inventories = list(inventories)
        self.positions = list(positions if positions is not None else [[pos()]] * 4)
        self.accounts = list(accounts if accounts is not None else [acct()] * 4)
        self.log = []

    def _next(self, q, name):
        self.log.append(name)
        if not q:
            raise AssertionError(f"unscripted {name} call")
        v = q.pop(0)
        if isinstance(v, BaseException):
            raise v
        return v

    def read_inventory(self):
        return self._next(self.inventories, "I")

    def read_positions(self):
        return self._next(self.positions, "P")

    def read_account(self):
        return self._next(self.accounts, "A")


def snap(source, policy=None, **kw):
    return ps.take_bracketed_snapshot(
        source, completeness_policy=policy or _TEST_ONLY_SyntheticD2Evidence(), **kw)


# ===========================================================================
# 1. Client method: provenance before read, exact raw request
# ===========================================================================

class TestClientInventoryRead:
    def test_c01_positive_exact_request_and_raw_fields_preserved(self, monkeypatch):
        rows = [raw(), raw(id="b-2", client_order_id="c-2", side="sell", type="market",
                           limit_price=None)]
        rows[1].pop("stop_price")                     # absence must survive
        t = StrictTrading(response=rows)
        c = make_client(monkeypatch, t)
        out = c.get_open_orders_complete(expected_account_fingerprint=FP)
        assert len(t.calls) == 1
        path, params, kw = t.calls[0]
        assert path == "/orders" and kw == {}
        assert {k: getattr(v, "value", v) for k, v in params.items()} == dict(QUERY)
        assert isinstance(out, RawOpenOrdersRead)
        assert out.query == QUERY and out.count == 2
        assert out.orders[0]["qty"] == "10" and out.orders[0]["limit_price"] == "500.25"
        assert "stop_price" not in out.orders[1] and "stop_price" in out.orders[0]
        assert out.orders[0] is not rows[0]           # copied, not aliased

    def test_c02_fingerprint_mismatch_refuses_before_read(self, monkeypatch):
        t = StrictTrading(response=[raw()])
        c = make_client(monkeypatch, t, account=OTHER_ACCOUNT)
        with pytest.raises(InventoryProvenanceError):
            c.get_open_orders_complete(expected_account_fingerprint=FP)
        assert t.calls == []

    def test_c03_not_paper_refuses_before_read(self, monkeypatch):
        t = StrictTrading(response=[raw()])
        c = make_client(monkeypatch, t, paper=False)
        with pytest.raises(InventoryProvenanceError):
            c.get_open_orders_complete(expected_account_fingerprint=FP)
        assert t.calls == []

    def test_c04_unresolved_mode_or_account_refuses_before_read(self, monkeypatch):
        t = StrictTrading(response=[raw()])
        with pytest.raises(RuntimeError):
            make_client(monkeypatch, t, paper=None).get_open_orders_complete(
                expected_account_fingerprint=FP)
        with pytest.raises(RuntimeError):
            make_client(monkeypatch, t, account=None).get_open_orders_complete(
                expected_account_fingerprint=FP)
        assert t.calls == []

    @pytest.mark.parametrize("expected", ["", "   ", None, 123])
    def test_c05_missing_expected_fingerprint_refuses_before_read(self, monkeypatch, expected):
        t = StrictTrading(response=[raw()])
        c = make_client(monkeypatch, t)
        with pytest.raises(InventoryProvenanceError):
            c.get_open_orders_complete(expected_account_fingerprint=expected)
        assert t.calls == []

    def test_c06_live_fingerprint_is_not_paper_fingerprint(self, monkeypatch):
        t = StrictTrading(response=[raw()])
        c = make_client(monkeypatch, t)
        live_fp = account_fingerprint(JournalMode.LIVE, ACCOUNT)
        with pytest.raises(InventoryProvenanceError):
            c.get_open_orders_complete(expected_account_fingerprint=live_fp)
        assert t.calls == []

    @pytest.mark.parametrize("response", [{"orders": []}, None, "x", [raw(), "not-an-object"]])
    def test_c07_non_list_response_refused(self, monkeypatch, response):
        t = StrictTrading(response=response)
        c = make_client(monkeypatch, t)
        with pytest.raises(InventoryReadError):
            c.get_open_orders_complete(expected_account_fingerprint=FP)
        assert len(t.calls) == 1

    def test_c08_empty_response_is_returned_but_not_complete(self, monkeypatch):
        t = StrictTrading(response=[])
        out = make_client(monkeypatch, t).get_open_orders_complete(
            expected_account_fingerprint=FP)
        assert out.count == 0 and out.orders == ()
        assert not hasattr(out, "complete")
        assert ps.assess_completeness(ps.PRODUCTION_COMPLETENESS, out.query, out.count) is U

    def test_c09_read_failure_propagates(self, monkeypatch):
        t = StrictTrading(exc=ConnectionError("down"))
        c = make_client(monkeypatch, t)
        with pytest.raises(ConnectionError):
            c.get_open_orders_complete(expected_account_fingerprint=FP)

    def test_c10_existing_get_open_orders_untouched_by_new_method(self):
        src = (ROOT / "core" / "alpaca_client.py").read_text()
        tree = ast.parse(src)
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "AlpacaClient")
        meth = next(n for n in cls.body if isinstance(n, ast.FunctionDef)
                    and n.name == "get_open_orders_complete")
        called = {n.attr for n in ast.walk(meth) if isinstance(n, ast.Attribute)}
        assert "get_open_orders" not in called and "get_orders" not in called
        assert "submit_order" not in called and "cancel_order_by_id" not in called


# ===========================================================================
# 2. Completeness: default UNPROVEN, test-only synthetic PROVEN
# ===========================================================================

class TestCompleteness:
    @pytest.mark.parametrize("count", [0, 1, 7, 499, 500, 501])
    def test_k01_production_default_never_proven(self, count):
        assert ps.PRODUCTION_COMPLETENESS.assess(QUERY, count) is U
        assert ps.assess_completeness(ps.PRODUCTION_COMPLETENESS, QUERY, count) is U

    @pytest.mark.parametrize("count", [0, 1, 499])
    def test_k02_synthetic_proven_below_limit(self, count):
        assert ps.assess_completeness(_TEST_ONLY_SyntheticD2Evidence(), QUERY, count) is P

    @pytest.mark.parametrize("count", [500, 501, -1, True, 3.0, None])
    def test_k03_limit_or_bad_count_unproven_even_with_synthetic(self, count):
        pol = _TEST_ONLY_SyntheticD2Evidence()
        assert ps.assess_completeness(pol, QUERY, count) is U
        assert pol.calls == []

    def test_k04_wrong_query_unproven(self):
        bad = (("direction", "asc"),) + QUERY[1:]
        assert ps.assess_completeness(_TEST_ONLY_SyntheticD2Evidence(), bad, 3) is U
        assert ps.assess_completeness(_TEST_ONLY_SyntheticD2Evidence(), QUERY[:3], 3) is U

    @pytest.mark.parametrize("answer", [True, "proven", 1, None, "PROVEN"])
    def test_k05_non_enum_answer_unproven(self, answer):
        pol = SimpleNamespace(assess=lambda q, c: answer)
        assert ps.assess_completeness(pol, QUERY, 3) is U

    def test_k06_policy_exception_unproven(self):
        def boom(q, c):
            raise RuntimeError("evidence store unavailable")
        assert ps.assess_completeness(SimpleNamespace(assess=boom), QUERY, 3) is U
        assert ps.assess_completeness(object(), QUERY, 3) is U

    def test_k07_module_has_single_proven_return_inside_wrapper(self):
        tree = ast.parse((ROOT / "core" / "portfolio_snapshot.py").read_text())
        hits = []
        for fn in ast.walk(tree):
            if isinstance(fn, (ast.FunctionDef, ast.ClassDef)):
                for n in ast.walk(fn):
                    if isinstance(n, ast.Return) and isinstance(n.value, ast.Attribute) \
                            and n.value.attr == "PROVEN":
                        hits.append(fn.name)
        assert sorted(set(hits)) == ["assess_completeness"], hits
        assert hits.count("assess_completeness") == 1
        assert "_TEST_ONLY" not in (ROOT / "core" / "portfolio_snapshot.py").read_text()

    def test_k08_default_snapshot_policy_is_production(self):
        import inspect
        sig = inspect.signature(ps.take_bracketed_snapshot)
        assert sig.parameters["completeness_policy"].default is ps.PRODUCTION_COMPLETENESS


# ===========================================================================
# 3. Classification with concrete expected kinds
# ===========================================================================

class TestClassification:
    @pytest.mark.parametrize("over,kind", [
        ({}, K.PRICED_BUY),
        ({"type": "stop_limit", "stop_price": "499"}, K.PRICED_BUY),
        ({"type": "market", "limit_price": None}, K.UNPRICEABLE_BUY),
        ({"limit_price": None}, K.UNPRICEABLE_BUY),
        ({"limit_price": _DEL}, K.UNPRICEABLE_BUY),
        ({"limit_price": "0"}, K.UNPRICEABLE_BUY),
        ({"type": "stop", "limit_price": None, "stop_price": "490"}, K.UNPRICEABLE_BUY),
        ({"type": "trailing_stop", "limit_price": None}, K.UNPRICEABLE_BUY),
        ({"side": "sell"}, K.PENDING_SELL),
        ({"side": "sell", "type": "market", "limit_price": None}, K.PENDING_SELL),
        ({"side": "SELL"}, K.PENDING_SELL),
    ])
    def test_q01_concrete_kinds(self, over, kind):
        c = classify(**over)
        assert c.kind is kind, c.reason
        assert c.projection is not None

    def test_q02_priced_buy_projection_exact(self):
        c = classify(filled_qty="3", status="partially_filled", filled_avg_price="500.10")
        p = c.projection
        assert c.kind is K.PRICED_BUY
        assert (p.qty, p.filled_qty, p.remaining) == (Decimal("10"), Decimal("3"), Decimal("7"))
        assert p.limit_price == Decimal("500.25") and p.filled_avg_price == Decimal("500.10")
        assert p.order_class == "simple" and p.leg_ids == () and not p.notional_present

    def test_q03_sell_remainder(self):
        c = classify(side="sell", qty="8", filled_qty="2.5", status="partially_filled")
        assert c.kind is K.PENDING_SELL and c.projection.remaining == Decimal("5.5")

    @pytest.mark.parametrize("status", sorted(ps.OPEN_STATUSES))
    def test_q04_every_open_status_accepted(self, status):
        assert classify(status=status).kind is K.PRICED_BUY

    @pytest.mark.parametrize("status", ["filled", "canceled", "expired", "replaced",
                                        "done_for_day", "mystery"])
    def test_q05_non_open_status_unknown(self, status):
        assert classify(status=status).kind is K.UNKNOWN_STATUS

    @pytest.mark.parametrize("field", list(ps.REQUIRED_FIELDS))
    @pytest.mark.parametrize("value", [_DEL, None, ""])
    def test_q06_missing_or_empty_required_field_malformed(self, field, value):
        c = classify(**{field: value})
        assert c.kind is K.MALFORMED and c.projection is None

    @pytest.mark.parametrize("over", [
        {"qty": "NaN"}, {"qty": "Infinity"}, {"qty": "-inf"}, {"qty": "abc"},
        {"qty": True}, {"qty": float("nan")}, {"filled_qty": "nan"},
        {"limit_price": "inf"}, {"limit_price": "NaN"}, {"stop_price": "sNaN"},
        {"filled_avg_price": "nan"},
    ])
    def test_q07_non_finite_or_non_numeric_malformed(self, over):
        assert classify(**over).kind is K.MALFORMED

    @pytest.mark.parametrize("over", [
        {"qty": "0"}, {"qty": "-1"}, {"filled_qty": "-1"},
        {"filled_qty": "10"}, {"filled_qty": "11"},
        {"side": "short"}, {"type": "bogus"}, {"notional": "1000"},
        {"order_class": _DEL}, {"legs": "x"}, {"symbol": "   "},
    ])
    def test_q08_invalid_shapes_malformed(self, over):
        assert classify(**over).kind is K.MALFORMED

    @pytest.mark.parametrize("over", [
        {"order_class": "bracket"}, {"order_class": "oco"}, {"order_class": "oto"},
        {"order_class": "mleg"}, {"order_class": None},
        {"legs": [{"id": "leg-1"}]},
    ])
    def test_q09_unsupported_multileg(self, over):
        c = classify(**over)
        assert c.kind is K.UNSUPPORTED_MULTILEG

    def test_q10_non_mapping_record_malformed(self):
        assert ps.classify_order(["id"], {}).kind is K.MALFORMED

    def test_q11_replacement_fields_preserved_with_presence(self):
        a = classify(replaces="b-0", replaced_by=None, status="pending_replace").projection
        b = classify(replaces=_DEL, replaced_by=_DEL).projection
        assert a.replaces == "b-0" and a.replaced_by is None
        assert b.replaces is ps.MISSING and b.replaced_by is ps.MISSING
        assert a.key() != b.key()

    def test_q12_symbol_canonicalised(self):
        m = canonical_symbol_map(["BTC/USD"])
        c = ps.classify_order(raw(symbol="BTCUSD"), m)
        assert c.kind is K.PRICED_BUY and c.projection.symbol == "BTC/USD"

    def test_q13_notional_null_is_not_notional(self):
        assert classify(notional=None).kind is K.PRICED_BUY
        assert classify(notional=_DEL).kind is K.PRICED_BUY

    @pytest.mark.parametrize("legs", [None, [], _DEL])
    @pytest.mark.parametrize("side,kind", [("buy", K.PRICED_BUY), ("sell", K.PENDING_SELL)])
    def test_q14_empty_order_class_is_the_simple_alias(self, legs, side, kind):
        """alpaca-py 0.43.4 documents `simple (or "")`. The raw "" is kept."""
        c = classify(order_class="", legs=legs, side=side)
        assert c.kind is kind, c.reason
        assert c.projection.order_class == ""
        assert c.projection.leg_ids == ()

    def test_q15_empty_alias_does_not_widen_anything_else(self):
        assert classify(order_class="", legs=[{"id": "leg-1"}]).kind is K.UNSUPPORTED_MULTILEG
        assert classify(order_class=_DEL).kind is K.MALFORMED          # absence still refused
        assert classify(order_class=" ").kind is K.UNSUPPORTED_MULTILEG
        assert classify(order_class="SIMPLE").kind is K.UNSUPPORTED_MULTILEG
        assert classify(order_class=["simple"]).kind is K.UNSUPPORTED_MULTILEG  # unhashable
        assert classify(order_class={"c": "simple"}).kind is K.UNSUPPORTED_MULTILEG
        assert classify(order_class="", type="bogus").kind is K.MALFORMED
        assert classify(order_class="", qty="nan").kind is K.MALFORMED
        assert classify(order_class="", status="filled").kind is K.UNKNOWN_STATUS


# ===========================================================================
# 4. Bracketed snapshot
# ===========================================================================

ORDERS = [raw(), raw(id="b-2", client_order_id="c-2", side="sell", qty="3",
                     filled_qty="1", status="partially_filled")]


class TestBracket:
    def test_b01_positive_stable_proven_accepts_first_attempt(self):
        src = ScriptedSource([read_of(ORDERS), read_of(ORDERS)])
        out = snap(src)
        assert out.is_accepted and out.refusal is None and out.attempts == 1
        assert src.log == ["I", "P", "A", "I"]
        s = out.accepted
        assert s.completeness is P and s.attempts == 1
        assert [o.kind for o in s.orders] == [K.PRICED_BUY, K.PENDING_SELL]
        assert s.positions == {"SPY": Decimal("5.0")}
        assert (s.equity, s.cash) == (Decimal("100000.0"), Decimal("50000.0"))
        assert s.guarantee == ps.CROSS_READ_GUARANTEE and "NOT a broker-atomic" in s.guarantee
        assert s.unpriceable_buy_present is False
        assert ps.inventory_complete_evidence(out) is True

    @pytest.mark.parametrize("orders", [[], ORDERS[:1], ORDERS])
    def test_b02_default_policy_refuses_after_one_reread(self, orders):
        src = ScriptedSource([read_of(orders)] * 4)
        out = ps.take_bracketed_snapshot(src)
        assert not out.is_accepted and out.refusal is R.INVENTORY_UNPROVEN
        assert out.attempts == 2 and src.log == ["I", "P", "A", "I"] * 2
        assert ps.inventory_complete_evidence(out) is False

    def test_b03_changed_then_stable_accepts_second_attempt(self):
        moved = [raw(filled_qty="4", status="partially_filled"), ORDERS[1]]
        src = ScriptedSource([read_of(ORDERS), read_of(moved), read_of(moved), read_of(moved)])
        out = snap(src)
        assert out.is_accepted and out.attempts == 2
        assert out.accepted.orders[0].projection.filled_qty == Decimal("4")
        assert src.log == ["I", "P", "A", "I"] * 2

    @pytest.mark.parametrize("second", [
        [raw(filled_qty="4", status="partially_filled"), ORDERS[1]],   # fill moved
        [raw(replaced_by="b-9", status="pending_replace"), ORDERS[1]],  # replacement
        [raw(limit_price="501"), ORDERS[1]],                            # price changed
        ORDERS[:1],                                                     # order disappeared
        ORDERS + [raw(id="b-3", client_order_id="c-3")],                # order appeared
    ])
    def test_b04_changing_bracket_exhausts_and_refuses(self, second):
        src = ScriptedSource([read_of(ORDERS), read_of(second)] * 2)
        out = snap(src)
        assert out.refusal is R.BRACKET_MISMATCH and out.attempts == 2
        assert src.log == ["I", "P", "A", "I"] * 2          # bounded: no third attempt
        assert not out.is_accepted

    @pytest.mark.parametrize("script,refusal,log", [
        ([ConnectionError("x")], R.INVENTORY_READ_FAILED, ["I"]),
        ([read_of(ORDERS), TimeoutError("x")], R.INVENTORY_READ_FAILED, ["I", "P", "A", "I"]),
    ])
    def test_b05_inventory_read_failure_refuses_without_retry(self, script, refusal, log):
        src = ScriptedSource(script)
        out = snap(src)
        assert out.refusal is refusal and out.attempts == 1 and src.log == log

    def test_b06_refresh_failure_on_second_attempt(self):
        moved = [raw(filled_qty="4", status="partially_filled"), ORDERS[1]]
        src = ScriptedSource([read_of(ORDERS), read_of(moved), RuntimeError("refresh")])
        out = snap(src)
        assert out.refusal is R.INVENTORY_READ_FAILED and out.attempts == 2
        assert src.log == ["I", "P", "A", "I", "I"]

    def test_b07_positions_and_account_failures(self):
        src = ScriptedSource([read_of(ORDERS)], positions=[OSError("p")])
        assert snap(src).refusal is R.POSITIONS_READ_FAILED and src.log == ["I", "P"]
        src = ScriptedSource([read_of(ORDERS)], accounts=[OSError("a")])
        assert snap(src).refusal is R.ACCOUNT_READ_FAILED and src.log == ["I", "P", "A"]

    @pytest.mark.parametrize("positions,refusal", [
        ([pos(qty=-1.0, side="short")], R.SHORT_POSITION),
        ([pos(side="short")], R.SHORT_POSITION),
        ([pos(qty=float("nan"))], R.POSITIONS_INVALID),
        ([pos(side="")], R.POSITIONS_INVALID),
        ([pos(), pos()], R.POSITIONS_INVALID),
        ([pos(symbol=None)], R.POSITIONS_INVALID),
    ])
    def test_b08_invalid_positions(self, positions, refusal):
        src = ScriptedSource([read_of(ORDERS)], positions=[positions])
        assert snap(src).refusal is refusal

    @pytest.mark.parametrize("account,refusal", [
        (acct(equity=0.0), R.ACCOUNT_INVALID),
        (acct(equity=-5.0), R.ACCOUNT_INVALID),
        (acct(equity=float("inf")), R.ACCOUNT_INVALID),
        (acct(cash=float("nan")), R.ACCOUNT_INVALID),
        (acct(trading_blocked=True), R.TRADING_BLOCKED),
        (acct(account_blocked=True), R.TRADING_BLOCKED),
        (SimpleNamespace(equity=1.0, cash=1.0), R.TRADING_BLOCKED),
    ])
    def test_b09_invalid_or_blocked_account(self, account, refusal):
        src = ScriptedSource([read_of(ORDERS)], accounts=[account])
        assert snap(src).refusal is refusal

    @pytest.mark.parametrize("bad,refusal", [
        (raw(qty="nan"), R.INVENTORY_MALFORMED),
        (raw(order_class="bracket"), R.INVENTORY_UNSUPPORTED_MULTILEG),
        (raw(status="filled"), R.INVENTORY_UNKNOWN_STATUS),
    ])
    def test_b10_cycle_refusing_order_in_either_read(self, bad, refusal):
        src = ScriptedSource([read_of([bad])])
        assert snap(src).refusal is refusal and src.log == ["I"]
        src = ScriptedSource([read_of(ORDERS), read_of([bad])])
        assert snap(src).refusal is refusal and src.log == ["I", "P", "A", "I"]

    def test_b11_query_count_and_duplicate_refusals(self):
        bad_q = (("direction", "desc"), ("limit", 50), ("nested", True), ("status", "open"))
        assert snap(ScriptedSource([read_of(ORDERS, query=bad_q)])).refusal \
            is R.INVENTORY_QUERY_MISMATCH
        assert snap(ScriptedSource([read_of(ORDERS, count=5)])).refusal \
            is R.INVENTORY_READ_FAILED
        assert snap(ScriptedSource([read_of([raw(), raw()])])).refusal \
            is R.DUPLICATE_ORDER_ID

    def test_b12_full_limit_read_is_never_proven(self):
        many = [raw(id=f"b-{i}", client_order_id=f"c-{i}") for i in range(500)]
        src = ScriptedSource([read_of(many)] * 4)
        out = snap(src)
        assert out.refusal is R.INVENTORY_UNPROVEN and out.attempts == 2

    def test_b13_unpriceable_buy_flagged_not_refused(self):
        rows = [raw(type="market", limit_price=None)]
        out = snap(ScriptedSource([read_of(rows)] * 2))
        assert out.is_accepted and out.accepted.unpriceable_buy_present is True
        assert out.accepted.orders[0].kind is K.UNPRICEABLE_BUY

    @pytest.mark.parametrize("n", [0, 3, True, "2"])
    def test_b14_max_attempts_bounded(self, n):
        with pytest.raises(ValueError):
            snap(ScriptedSource([]), max_attempts=n)

    def test_b16_empty_alias_preserved_in_bracket_comparison(self):
        alias = [raw(order_class=""), ORDERS[1]]
        src = ScriptedSource([read_of(ORDERS), read_of(alias)] * 2)
        assert snap(src).refusal is R.BRACKET_MISMATCH
        out = snap(ScriptedSource([read_of(alias)] * 2))
        assert out.is_accepted and out.accepted.orders[0].projection.order_class == ""

    def test_b17_empty_alias_short_response_is_not_complete(self):
        src = ScriptedSource([read_of([raw(order_class="")])] * 4)
        out = ps.take_bracketed_snapshot(src)
        assert out.refusal is R.INVENTORY_UNPROVEN and out.attempts == 2

    def test_b15_single_attempt_mode(self):
        src = ScriptedSource([read_of(ORDERS)] * 2)
        out = ps.take_bracketed_snapshot(src, max_attempts=1)
        assert out.refusal is R.INVENTORY_UNPROVEN and src.log == ["I", "P", "A", "I"]


# ===========================================================================
# 5. Client-bound source: provenance checked before every inventory read
# ===========================================================================

class TestClientSource:
    def _client(self, monkeypatch, response, **kw):
        t = StrictTrading(response=response)
        c = make_client(monkeypatch, t, **kw)
        monkeypatch.setattr(c, "get_positions", lambda: [pos()], raising=False)
        monkeypatch.setattr(c, "get_account", lambda: acct(), raising=False)
        return c, t

    def test_s01_positive_client_bound_bracket(self, monkeypatch):
        c, t = self._client(monkeypatch, ORDERS)
        out = snap(source(c))
        assert out.is_accepted and out.attempts == 1 and len(t.calls) == 2

    def test_s02_default_policy_through_client_refuses(self, monkeypatch):
        c, t = self._client(monkeypatch, ORDERS)
        out = ps.take_bracketed_snapshot(source(c))
        assert out.refusal is R.INVENTORY_UNPROVEN and len(t.calls) == 4

    @pytest.mark.parametrize("bkw,ckw,expected", [
        ({"fp": account_fingerprint(JournalMode.PAPER, OTHER_ACCOUNT)}, {}, FP),
        ({"mode": JournalMode.LIVE, "fp": account_fingerprint(JournalMode.LIVE, ACCOUNT)},
         {}, FP),
        ({}, {"paper": False}, FP),
        ({}, {"account": OTHER_ACCOUNT}, FP),
        # F12 S4: the caller's cross-check can only refuse.
        ({}, {}, account_fingerprint(JournalMode.PAPER, OTHER_ACCOUNT)),
        ({}, {}, None),
    ])
    def test_s03_provenance_mismatch_refuses_before_any_read(self, monkeypatch, bkw, ckw,
                                                             expected):
        c, t = self._client(monkeypatch, ORDERS, **ckw)
        out = snap(source(c, binding(**bkw), expected=expected))
        assert out.refusal is R.PROVENANCE_MISMATCH and out.attempts == 1
        assert t.calls == []

    def test_s04_verify_inventory_provenance_positive(self, monkeypatch):
        c, _ = self._client(monkeypatch, [])
        assert ps.verify_inventory_provenance(
            binding(), c, expected_account_fingerprint=FP) is None

    # -- F12 S4: binding-only provenance -------------------------------
    @pytest.mark.parametrize("bad", [
        None, (JournalMode.PAPER, FP),
        SimpleNamespace(writer_mode=JournalMode.PAPER, writer_fingerprint=FP,
                        replay_mode=JournalMode.PAPER, replay_account_fingerprint=FP),
    ])
    def test_s05_only_an_exact_binding_is_accepted(self, monkeypatch, bad):
        c, t = self._client(monkeypatch, ORDERS)
        with pytest.raises(ps.SnapshotProvenanceMismatch, match="binding unsupported"):
            ps.verify_inventory_provenance(bad, c, expected_account_fingerprint=FP)
        with pytest.raises(TypeError, match="JournalProvenanceBinding"):
            ps.ClientSnapshotSource(c, bad, expected_account_fingerprint=FP)
        assert t.calls == []

    def test_s06_writer_and_replay_objects_are_no_longer_accepted(self, monkeypatch):
        """The S3 (client, writer, replay) shape is gone: a writer/replay pair
        cannot stand in for a binding."""
        c, t = self._client(monkeypatch, ORDERS)
        writer = SimpleNamespace(mode=JournalMode.PAPER, fingerprint=FP)
        replay = SimpleNamespace(mode=JournalMode.PAPER, account_fingerprint=FP)
        with pytest.raises(TypeError):
            ps.ClientSnapshotSource(c, writer, replay)
        with pytest.raises(TypeError):
            ps.ClientSnapshotSource(c, writer, expected_account_fingerprint=FP)
        assert t.calls == []

    @pytest.mark.parametrize("kw", [
        {"replay_account_fingerprint": "0" * 16},
        {"replay_mode": JournalMode.LIVE},
    ])
    def test_s07_disagreeing_writer_and_replay_cannot_form_a_binding(self, kw):
        base = dict(writer_mode=JournalMode.PAPER, writer_fingerprint=FP,
                    replay_mode=JournalMode.PAPER, replay_account_fingerprint=FP)
        base.update(kw)
        with pytest.raises(ValueError):
            JournalProvenanceBinding(**base)

    @pytest.mark.parametrize("flip_at,reads_before", [
        ("P", ["I"]), ("A", ["I", "P"]), ("I2", ["I", "P", "A"])])
    def test_s08_every_read_reverifies_provenance(self, monkeypatch, flip_at,
                                                  reads_before):
        """A client whose account changes mid-bracket is refused at the NEXT
        read, never trusted for the rest of the bracket."""
        c, t = self._client(monkeypatch, ORDERS)
        reads = []
        monkeypatch.setattr(c, "get_positions",
                            lambda: reads.append("P") or [pos()], raising=False)
        monkeypatch.setattr(c, "get_account",
                            lambda: reads.append("A") or acct(), raising=False)
        src = source(c)
        real_verify = src._verify
        flip_on = {"P": 2, "A": 3, "I2": 4}[flip_at]     # I1, P, A, I2
        n = {"verify": 0}

        def verify():
            n["verify"] += 1
            if n["verify"] == 1 and t.calls:
                raise AssertionError("an inventory read preceded verification")
            if n["verify"] == flip_on:
                c._account_id = OTHER_ACCOUNT
            real_verify()

        monkeypatch.setattr(src, "_verify", verify)
        out = snap(src)
        assert out.refusal is R.PROVENANCE_MISMATCH
        assert len(t.calls) == 1, "the refused read must not reach the venue"
        assert ["I"] + reads == reads_before

    def test_s09_by_id_read_verifies_first_and_interprets_nothing(self, monkeypatch):
        c, t = self._client(monkeypatch, ORDERS)
        seen = []
        sentinel = object()
        monkeypatch.setattr(c, "lookup_order_by_broker_order_id",
                            lambda oid: seen.append(oid) or sentinel, raising=False)
        src = source(c)
        assert src.read_order_by_broker_id("b-9") is sentinel and seen == ["b-9"]
        c._account_id = OTHER_ACCOUNT
        with pytest.raises(ps.SnapshotProvenanceMismatch):
            src.read_order_by_broker_id("b-9")
        assert seen == ["b-9"]

    # -- F12 S4 correction: explicit writer-LIVE / replay-PAPER coverage ---
    def test_s10_writer_live_replay_paper_cannot_form_a_binding(self, monkeypatch):
        """The S3 malformed pair `journal(mode=LIVE)`: the writer says LIVE
        while the replay says PAPER (s07[kw1] covers only the inverse pair).

        Every field is individually valid -- both modes are JournalMode
        members and both fingerprints are the same well-formed FP, as in the
        S3 case -- and each consistent pair forms a binding, so the ONLY
        possible refusal is the constructor's mode-disagreement check. The
        refusal happens before any snapshot source exists, so no client
        read can occur."""
        c, t = self._client(monkeypatch, ORDERS)
        same_fp = dict(writer_fingerprint=FP, replay_account_fingerprint=FP)
        for mode in (JournalMode.LIVE, JournalMode.PAPER):
            JournalProvenanceBinding(writer_mode=mode, replay_mode=mode, **same_fp)
        with pytest.raises(ValueError,
                           match=r"^writer and replay disagree on journal mode$"):
            JournalProvenanceBinding(writer_mode=JournalMode.LIVE,
                                     replay_mode=JournalMode.PAPER, **same_fp)
        assert t.calls == []

    # -- F12 S4 correction: explicit writer/replay fingerprint disagreement ---
    def test_s11_writer_and_replay_fingerprint_disagreement_cannot_form_a_binding(
            self, monkeypatch):
        """The S3 case `journal(replay_fp=...)`: writer and replay disagree on
        the account fingerprint (s07[kw0] uses a malformed 16-character value,
        which the format check rejects first; it is kept unchanged).

        Both fingerprints here are real, distinct, well-formed fingerprints
        (32 lowercase hex, from account_fingerprint) and both modes are PAPER.
        Each fingerprint forms a binding when paired with itself, so neither
        is invalid input; the format and mode checks run before the
        fingerprint comparison, so the ONLY possible refusal of a mixed pair
        is the constructor's fingerprint-disagreement check. The refusal
        happens before any snapshot source exists, so no client read can
        occur."""
        c, t = self._client(monkeypatch, ORDERS)
        other_fp = account_fingerprint(JournalMode.PAPER, OTHER_ACCOUNT)
        assert other_fp != FP
        for fp in (FP, other_fp):
            JournalProvenanceBinding(writer_mode=JournalMode.PAPER, writer_fingerprint=fp,
                                     replay_mode=JournalMode.PAPER,
                                     replay_account_fingerprint=fp)
        for wfp, rfp in ((FP, other_fp), (other_fp, FP)):
            with pytest.raises(
                    ValueError,
                    match=r"^writer and replay disagree on account fingerprint$"):
                JournalProvenanceBinding(writer_mode=JournalMode.PAPER,
                                         writer_fingerprint=wfp,
                                         replay_mode=JournalMode.PAPER,
                                         replay_account_fingerprint=rfp)
        assert t.calls == []


# ===========================================================================
# 6. Ledger merge: absence is not completion; no adoption
# ===========================================================================

def accepted(orders):
    out = snap(ScriptedSource([read_of(orders)] * 2))
    assert out.is_accepted
    return out.accepted


def view(coid="c-1", broker_id="b-1", symbol="SPY", side="buy", f="0", rem="10", lim=None):
    return ps.LedgerOrderView(coid, broker_id, symbol, side, f, rem, lim)


class TestMerge:
    def test_m01_listed_ledger_order_counted_once(self):
        s = accepted(ORDERS)
        m = ps.merge_with_ledger(s, [view(lim="500.00")])
        assert m.ok and len(m.orders) == 2
        a, b = m.orders
        assert a.state is ps.ObservationState.LISTED and a.broker_id == "b-1"
        assert a.limit_price == Decimal("500.00")      # ledger reservation kept
        assert b.state is ps.ObservationState.UNTRACKED_OBSERVED and b.client_order_id == "c-2"

    def test_m02_match_by_client_order_id_before_ack(self):
        m = ps.merge_with_ledger(accepted(ORDERS), [view(broker_id=None)])
        assert m.ok and m.orders[0].state is ps.ObservationState.LISTED
        assert m.orders[0].broker_id == "b-1"

    def test_m03_absent_in_both_reads_stays_reserved(self):
        s = accepted(ORDERS[1:])                       # ledger's c-1 not listed at all
        m = ps.merge_with_ledger(s, [view(f="2", rem="8", lim="500")])
        assert m.ok
        absent = [o for o in m.orders if o.client_order_id == "c-1"][0]
        assert absent.state is ps.ObservationState.ABSENT_UNRESOLVED
        assert (absent.filled_qty, absent.remaining_qty) == (Decimal("2"), Decimal("8"))
        t = ps.to_tracked_order(absent, baseline_class=pdc.BaselineClass.P)
        assert t.state is pdc.OrderState.ABSENT_UNRESOLVED
        assert t.fill_for_upper == Decimal("10")       # S1 absence rule keeps the BUY
        assert t.open_remaining == Decimal("0")

    def test_m04_absent_from_one_read_never_reaches_merge(self):
        src = ScriptedSource([read_of(ORDERS), read_of(ORDERS[1:])] * 2)
        out = snap(src)
        assert out.refusal is R.BRACKET_MISMATCH and out.accepted is None

    def test_m05_fill_regression_refuses(self):
        m = ps.merge_with_ledger(accepted(ORDERS), [view(f="5", rem="5")])
        assert m.refusal is ps.MergeRefusal.FILL_REGRESSION and m.orders == ()

    def test_m06_fill_takes_max(self):
        rows = [raw(filled_qty="6", status="partially_filled")]
        m = ps.merge_with_ledger(accepted(rows), [view(f="4", rem="6")])
        assert m.ok and m.orders[0].filled_qty == Decimal("6")
        assert m.orders[0].remaining_qty == Decimal("4")

    def test_m07_ambiguous_and_inconsistent(self):
        s = accepted(ORDERS)
        assert ps.merge_with_ledger(s, [view(coid="c-2", broker_id="b-1", side="sell")]).refusal \
            is ps.MergeRefusal.AMBIGUOUS_MATCH
        assert ps.merge_with_ledger(s, [view(side="sell")]).refusal \
            is ps.MergeRefusal.LEDGER_INCONSISTENT
        assert ps.merge_with_ledger(s, [view(), view()]).refusal \
            is ps.MergeRefusal.LEDGER_INCONSISTENT
        assert ps.merge_with_ledger(s, ["c-1"]).refusal is ps.MergeRefusal.LEDGER_INCONSISTENT

    def test_m08_merge_is_pure(self):
        s = accepted(ORDERS)
        ledger = (view(),)
        before = (s, ledger)
        ps.merge_with_ledger(s, ledger)
        assert (s, ledger) == before

    def test_m09_untracked_order_is_observed_not_adopted(self):
        m = ps.merge_with_ledger(accepted(ORDERS), [])
        assert {o.state for o in m.orders} == {ps.ObservationState.UNTRACKED_OBSERVED}
        t = ps.to_tracked_order(m.orders[0], baseline_class=pdc.BaselineClass.P)
        assert t.budget_id is None and t.state is pdc.OrderState.OPEN

    def test_m10_never_resolved_from_observation(self):
        m = ps.merge_with_ledger(accepted(ORDERS[1:]), [view()])
        for o in m.orders:
            t = ps.to_tracked_order(o, baseline_class=pdc.BaselineClass.P)
            assert t.state is not pdc.OrderState.RESOLVED


# ===========================================================================
# 7. S1 interface
# ===========================================================================

class TestS1Interface:
    def test_i01_baseline_classes(self):
        assert ps.baseline_class_for("b-1", ["b-1"], False) is pdc.BaselineClass.U
        assert ps.baseline_class_for("b-2", ["b-1"], False) is pdc.BaselineClass.P
        assert ps.baseline_class_for("b-2", [], True) is pdc.BaselineClass.P
        with pytest.raises(ValueError):
            ps.baseline_class_for("b-1", ["b-1"], True)

    def test_i02_tracked_order_values(self):
        m = ps.merge_with_ledger(accepted([raw(filled_qty="3", status="partially_filled",
                                               filled_avg_price="500")]), [])
        t = ps.to_tracked_order(m.orders[0], baseline_class=pdc.BaselineClass.U,
                                baseline_fill="3")
        assert isinstance(t, pdc.TrackedOrder)
        assert (t.side, t.filled_qty, t.remaining_qty, t.limit_price, t.avg_fill_price) == (
            pdc.OrderSide.BUY, Decimal("3"), Decimal("7"), Decimal("500.25"), Decimal("500"))
        assert t.base_lower == Decimal("3") and t.open_remaining == Decimal("7")

    def test_i03_unpriceable_buy_reaches_s1_as_open(self):
        m = ps.merge_with_ledger(accepted([raw(type="market", limit_price=None)]), [])
        t = ps.to_tracked_order(m.orders[0], baseline_class=pdc.BaselineClass.P)
        assert t.limit_price is None and t.state is pdc.OrderState.OPEN

    def test_i04_snapshot_sets_only_the_d2_flag(self):
        out = snap(ScriptedSource([read_of(ORDERS)] * 2))
        ev = pdc.ActivationEvidence(inventory_complete=ps.inventory_complete_evidence(out))
        assert ev.inventory_complete is True
        assert ev.restart_inclusion_proven is False
        assert ev.external_activity_controlled is False
        assert ev.reductions_enabled is False
        assert ev.missing_for_admission() == ("G_RESTART_unproven",
                                              "external_activity_uncontrolled")

    def test_i05_refusal_never_sets_flag(self):
        out = ps.take_bracketed_snapshot(ScriptedSource([read_of([])] * 4))
        assert ps.inventory_complete_evidence(out) is False


# ===========================================================================
# 8. Boundaries: no adoption, debt clearance, authority, or production caller
# ===========================================================================

def _production_callers(sources):
    """(file, kind) for every import of portfolio_snapshot and every
    attribute use of its entry points / the raw inventory read."""
    hits = []
    for name, text in sorted(sources.items()):
        for n in ast.walk(ast.parse(text)):
            if isinstance(n, ast.ImportFrom) and (
                    (n.module or "").endswith("portfolio_snapshot")
                    or any(a.name == "portfolio_snapshot" for a in n.names)):
                hits.append((name, "import"))
            elif isinstance(n, ast.Import) and any(
                    a.name.endswith("portfolio_snapshot") for a in n.names):
                hits.append((name, "import"))
            elif isinstance(n, ast.Attribute) and n.attr in (
                    "get_open_orders_complete", "ClientSnapshotSource",
                    "take_bracketed_snapshot"):
                hits.append((name, n.attr))
    return hits


class TestBoundaries:
    SRC = ROOT / "core" / "portfolio_snapshot.py"

    def test_x01_imports_are_pure(self):
        tree = ast.parse(self.SRC.read_text())
        mods = set()
        for n in ast.walk(tree):
            if isinstance(n, ast.Import):
                mods |= {a.name for a in n.names}
            elif isinstance(n, ast.ImportFrom):
                mods.add(n.module)
        assert mods <= {"__future__", "dataclasses", "decimal", "enum", "typing", "core",
                        "core.symbol_policy", "core.journal_identity"}, mods

    def test_x02_client_calls_are_read_only(self):
        tree = ast.parse(self.SRC.read_text())
        calls = set()
        for n in ast.walk(tree):
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) \
                    and isinstance(n.func.value, ast.Attribute) \
                    and n.func.value.attr == "_client":
                calls.add(n.func.attr)
        # F12 S4: plus the by-id observation, still a read.
        assert calls == {"get_open_orders_complete", "get_positions", "get_account",
                         "lookup_order_by_broker_order_id"}

    def test_x03_no_mutation_authority_or_debt_vocabulary(self):
        tree = ast.parse(self.SRC.read_text())
        names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)} | \
                {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
        forbidden = {"submit_order", "cancel_order", "cancel_order_by_id", "replace_order",
                     "close_position", "MutationAuthority", "decision_lock", "acquire",
                     "restore", "adopt", "clear_debt",
                     "discharge", "RESOLVED"}
        assert names & forbidden == set(), names & forbidden

    #: F12 S4: the executor's in-lease reduction factory is the ONE user --
    #: its import, its single source construction and its single bracket.
    #: No other module, and no `get_open_orders_complete` outside the module.
    #: (Order is the detector's `ast.walk` order, breadth-first.)
    EXECUTOR_HITS = [("core/order_executor.py", "import"),
                     ("core/order_executor.py", "take_bracketed_snapshot"),
                     ("core/order_executor.py", "ClientSnapshotSource")]

    def test_x04_no_production_caller(self):
        """AST, not text: a docstring naming the module is not a caller."""
        sources = {str(p.relative_to(ROOT)): p.read_text()
                   for p in list((ROOT / "core").rglob("*.py")) + [ROOT / "main.py"]
                   if p.name != "portfolio_snapshot.py"}
        assert _production_callers(sources) == self.EXECUTOR_HITS

    @pytest.mark.parametrize("probe,expected", [
        ("from core import portfolio_snapshot as ps\n", [("probe.py", "import")]),
        ("from core.portfolio_snapshot import take_bracketed_snapshot\n",
         [("probe.py", "import")]),
        ("import core.portfolio_snapshot\n", [("probe.py", "import")]),
        ("def f(c):\n    return c.get_open_orders_complete(expected_account_fingerprint='x')\n",
         [("probe.py", "get_open_orders_complete")]),
        ("def f(m, c, w, r):\n    return m.ClientSnapshotSource(c, w, r)\n",
         [("probe.py", "ClientSnapshotSource")]),
        ('"""mentions portfolio_snapshot and get_open_orders_complete in prose"""\n', []),
    ])
    def test_x04b_detector_positive_and_negative_controls(self, probe, expected):
        """The SAME detector the census uses, fed an injected production
        probe beside the real sources: it must flag the probe exactly."""
        sources = {str(p.relative_to(ROOT)): p.read_text()
                   for p in list((ROOT / "core").rglob("*.py")) + [ROOT / "main.py"]
                   if p.name != "portfolio_snapshot.py"}
        sources["probe.py"] = probe
        assert _production_callers(sources) == self.EXECUTOR_HITS + expected

    def test_x05_merge_result_carries_no_authority(self):
        m = ps.merge_with_ledger(accepted(ORDERS), [view()])
        fields = set(ps.MergeResult.__dataclass_fields__) | set(ps.MergedOrder.__dataclass_fields__)
        assert not {f for f in fields if "authority" in f or "debt" in f or "adopt" in f}
        assert m.ok


# ===========================================================================
# 9. Transport retry (one logical read) vs bracket re-read (two observations)
# ===========================================================================

def api_error(status):
    """A real alpaca-py APIError carrying a controllable HTTP status."""
    class _Resp:
        def __init__(self, code):
            self.status_code = code
            self.headers = {}

    class _HTTPErr(Exception):
        def __init__(self, code):
            self.response = _Resp(code)
            self.request = None

    return APIError('{"message": "x"}', _HTTPErr(status))


class SequenceTrading:
    """Strict: only `get`; each call consumes one scripted outcome."""

    def __init__(self, outcomes, log=None):
        self.outcomes = list(outcomes)
        self.calls = []
        self.log = log

    def get(self, path, data=None, **kw):
        self.calls.append((path, {k: getattr(v, "value", v) for k, v in data.items()}))
        if self.log is not None:
            self.log.append("get")
        if not self.outcomes:
            raise AssertionError("unscripted trading.get")
        v = self.outcomes.pop(0)
        if isinstance(v, BaseException):
            raise v
        return v

    def __getattr__(self, name):
        raise AssertionError(f"unexpected trading call: {name}")


class TestClientTransport:
    def _c(self, monkeypatch, outcomes, attempts=3, log=None):
        t = SequenceTrading(outcomes, log)
        c = make_client(monkeypatch, t)
        c._reconnect_attempts = attempts
        return c, t

    def test_t01_transient_get_then_success(self, monkeypatch):
        c, t = self._c(monkeypatch, [ConnectionError("reset"), [raw()]])
        out = c.get_open_orders_complete(expected_account_fingerprint=FP)
        assert out.count == 1 and len(t.calls) == 2
        assert t.calls[0] == t.calls[1] == ("/orders", dict(QUERY))   # request unchanged

    @pytest.mark.parametrize("status", [400, 401, 403, 404, 422])
    def test_t02_permanent_status_fails_fast(self, monkeypatch, status):
        err = api_error(status)
        c, t = self._c(monkeypatch, [err, [raw()]])
        with pytest.raises(APIError) as ei:
            c.get_open_orders_complete(expected_account_fingerprint=FP)
        assert ei.value is err and len(t.calls) == 1

    def test_t03_bounded_exhaustion_propagates(self, monkeypatch):
        c, t = self._c(monkeypatch, [ConnectionError("a"), TimeoutError("b"),
                                     ConnectionError("c"), [raw()]], attempts=3)
        with pytest.raises(ConnectionError, match="c"):
            c.get_open_orders_complete(expected_account_fingerprint=FP)
        assert len(t.calls) == 3                                 # bound, not 4
        assert c._status is ConnectionStatus.DEGRADED

    def test_t04_exhausted_read_gets_no_extra_bracket_attempt(self, monkeypatch):
        c, t = self._c(monkeypatch, [ConnectionError("x")] * 6, attempts=3)
        side = []
        monkeypatch.setattr(c, "get_positions", lambda: side.append("P") or [pos()],
                            raising=False)
        monkeypatch.setattr(c, "get_account", lambda: side.append("A") or acct(),
                            raising=False)
        out = snap(source(c))
        assert out.refusal is R.INVENTORY_READ_FAILED and out.attempts == 1
        assert len(t.calls) == 3 and side == []                  # 3 transport attempts, 1 observation

    def test_t05_bracket_reread_is_observations_not_transport(self, monkeypatch):
        # Default policy: 2 bracket passes x 2 logical reads = 4 GETs, each first-try.
        c, t = self._c(monkeypatch, [[raw()]] * 4)
        monkeypatch.setattr(c, "get_positions", lambda: [pos()], raising=False)
        monkeypatch.setattr(c, "get_account", lambda: acct(), raising=False)
        out = ps.take_bracketed_snapshot(source(c))
        assert out.refusal is R.INVENTORY_UNPROVEN and len(t.calls) == 4

    def test_t06_provenance_then_rate_limit_then_get(self, monkeypatch):
        log = []
        c, t = self._c(monkeypatch, [[raw()]], log=log)
        real_identity = c.account_identity
        monkeypatch.setattr(c, "account_identity",
                            lambda: log.append("identity") or real_identity(), raising=False)
        monkeypatch.setattr(c, "_rate_limit", lambda: log.append("rate_limit"), raising=False)
        c.get_open_orders_complete(expected_account_fingerprint=FP)
        assert log == ["identity", "rate_limit", "get"]

    def test_t07_mismatch_stops_before_rate_limit(self, monkeypatch):
        log = []
        c, t = self._c(monkeypatch, [[raw()]], log=log)
        monkeypatch.setattr(c, "_rate_limit", lambda: log.append("rate_limit"), raising=False)
        other = account_fingerprint(JournalMode.PAPER, OTHER_ACCOUNT)
        with pytest.raises(InventoryProvenanceError):
            c.get_open_orders_complete(expected_account_fingerprint=other)
        assert log == [] and t.calls == []

    def test_t08_leaf_digest_equals_public_fingerprint(self):
        assert fingerprint_digest(JournalMode.PAPER, ACCOUNT) == FP


# ===========================================================================
# 10. Strict import boundary: no journal layer reachable from S3 modules
# ===========================================================================

def _core_graph():
    graph = {}
    for path in sorted((ROOT / "core").glob("*.py")):
        deps = set()
        for n in ast.walk(ast.parse(path.read_text())):
            if isinstance(n, ast.Import):
                deps |= {a.name.split(".", 1)[1] for a in n.names
                         if a.name.startswith("core.")}
            elif isinstance(n, ast.ImportFrom) and n.module:
                if n.module == "core":
                    deps |= {a.name for a in n.names}
                elif n.module.startswith("core."):
                    deps.add(n.module.split(".", 1)[1])
        graph[path.stem] = deps
    return graph


def _reach(graph, start):
    seen, todo = set(), [start]
    while todo:
        for d in graph.get(todo.pop(), ()):
            if d not in seen:
                seen.add(d)
                todo.append(d)
    return seen


JOURNAL_LAYER = {"mutation_journal", "mutation_journal_record", "order_intent",
                 "mutation_journal_replay", "mutation_journal_session"}


class TestImportBoundary:
    def test_g01_leaf_is_standard_library_only(self):
        tree = ast.parse((ROOT / "core" / "journal_identity.py").read_text())
        mods = set()
        for n in ast.walk(tree):
            if isinstance(n, ast.Import):
                mods |= {a.name for a in n.names}
            elif isinstance(n, ast.ImportFrom):
                mods.add(n.module)
        assert mods == {"__future__", "hashlib", "enum"}, mods
        assert _core_graph()["journal_identity"] == set()

    @pytest.mark.parametrize("module", ["alpaca_client", "portfolio_snapshot",
                                        "journal_identity"])
    def test_g02_no_transitive_journal_layer(self, module):
        reach = _reach(_core_graph(), module)
        assert reach & JOURNAL_LAYER == set(), sorted(reach)

    def test_g03_journal_still_uses_the_leaf(self):
        g = _core_graph()
        assert "journal_identity" in g["mutation_journal"]
        assert "journal_identity" in g["mutation_journal_record"]

    def test_g04_positive_control_detects_journal_reach(self):
        g = dict(_core_graph())
        g["probe"] = {"mutation_journal"}
        assert {"mutation_journal", "mutation_journal_record", "order_intent"} <= _reach(g, "probe")


# ===========================================================================
# 11. Collection validation: malformed/missing never becomes valid empty
# ===========================================================================

class _Row:
    """An SDK-Position-shaped row (attribute access, enum side)."""
    def __init__(self, symbol="SPY", qty="5", side="long"):
        self.symbol = symbol
        self.qty = qty
        self.side = SimpleNamespace(value=side)
        self.market_value = self.avg_entry_price = self.unrealized_pl = "0"
        self.unrealized_plpc = self.current_price = "0"


class PositionsTrading:
    """Strict: only get_all_positions."""
    def __init__(self, result):
        self.result = result
        self.calls = 0

    def get_all_positions(self):
        self.calls += 1
        return self.result

    def __getattr__(self, name):
        raise AssertionError(f"unexpected trading call: {name}")


class TestClientPositionsCollection:
    def test_v01_genuine_empty_list_is_empty(self, monkeypatch):
        c = make_client(monkeypatch, PositionsTrading([]))
        assert c.get_positions() == []

    def test_v02_valid_rows_serialise_unchanged(self, monkeypatch):
        c = make_client(monkeypatch, PositionsTrading([_Row()]))
        out = c.get_positions()
        assert out == [BrokerPosition(symbol="SPY", qty=5.0, side="long", market_value=0.0,
                                      avg_entry_price=0.0, unrealized_pnl=0.0,
                                      unrealized_pnl_pct=0.0, current_price=0.0)]

    @pytest.mark.parametrize("bad", [None, 0, False, "", {}, (), b"", "x", 7,
                                     {"SPY": 5}, (_Row(),)])
    def test_v03_malformed_collection_raises_not_empty(self, monkeypatch, bad):
        t = PositionsTrading(bad)
        c = make_client(monkeypatch, t)
        with pytest.raises(PositionsReadError, match="not a list"):
            c.get_positions()
        assert t.calls == 1                      # read once; not retried as transport
        assert issubclass(PositionsReadError, InventoryReadError)

    @pytest.mark.parametrize("row", [None, {"symbol": "SPY"}, "SPY", b"SPY"])
    def test_v04_malformed_row_raises(self, monkeypatch, row):
        c = make_client(monkeypatch, PositionsTrading([_Row(), row]))
        with pytest.raises(PositionsReadError, match="not a position object"):
            c.get_positions()

    def test_v05_through_client_source_refuses_positions_read(self, monkeypatch):
        t = SequenceTrading([[raw()]] * 2)
        c = make_client(monkeypatch, t)
        c._trading = _Combined(t, PositionsTrading(None))
        monkeypatch.setattr(c, "get_account", lambda: acct(), raising=False)
        out = snap(source(c))
        assert out.refusal is R.POSITIONS_READ_FAILED and not out.is_accepted
        assert "PositionsReadError" in out.detail


class _Combined:
    """Strict trading fake exposing exactly `get` and `get_all_positions`."""
    def __init__(self, orders, positions):
        self._o, self._p = orders, positions

    def get(self, *a, **k):
        return self._o.get(*a, **k)

    def get_all_positions(self):
        return self._p.get_all_positions()

    def __getattr__(self, name):
        raise AssertionError(f"unexpected trading call: {name}")


class _Read:
    """A read object with only the fields given (absence is real absence)."""
    def __init__(self, **fields):
        self.__dict__.update(fields)


class TestSnapshotCollections:
    """Synthetic PROVEN evidence is used so the default UNPROVEN refusal
    cannot mask a malformed-collection acceptance."""

    def test_w01_genuine_empty_account_and_inventory_accepted(self):
        src = ScriptedSource([read_of([])] * 2, positions=[[]])
        out = snap(src)
        assert out.is_accepted and out.accepted.positions == {} and out.accepted.orders == ()
        assert ps.inventory_complete_evidence(out) is True

    @pytest.mark.parametrize("rows", [None, 0, False, "", (), {}, "SPY", 3,
                                      (pos(),), {"SPY": pos()}])
    def test_w02_malformed_positions_collection_refused(self, rows):
        src = ScriptedSource([read_of([])] * 2, positions=[rows])
        out = snap(src)
        assert out.refusal is R.POSITIONS_COLLECTION_INVALID and not out.is_accepted
        assert src.log == ["I", "P"]

    def test_w03_missing_orders_field_refused_but_empty_tuple_accepted(self):
        missing = _Read(query=QUERY, count=0)
        out = snap(ScriptedSource([missing]))
        assert out.refusal is R.INVENTORY_COLLECTION_INVALID and "absent" in out.detail
        ok = snap(ScriptedSource([_Read(query=QUERY, count=0, orders=())] * 2))
        assert ok.is_accepted and ok.accepted.orders == ()

    @pytest.mark.parametrize("orders", [None, [], [raw()], {}, "x", 0, False,
                                        {"b-1": raw()}, (o for o in ())])
    def test_w04_malformed_orders_collection_refused(self, orders):
        src = ScriptedSource([_Read(query=QUERY, count=0, orders=orders)])
        out = snap(src)
        assert out.refusal is R.INVENTORY_COLLECTION_INVALID, out
        assert src.log == ["I"]

    @pytest.mark.parametrize("fields,refusal", [
        ({"orders": (), "count": 0}, R.INVENTORY_COLLECTION_INVALID),            # no query
        ({"orders": (), "count": 0, "query": None}, R.INVENTORY_COLLECTION_INVALID),
        ({"orders": (), "count": 0, "query": list(QUERY)}, R.INVENTORY_COLLECTION_INVALID),
        ({"orders": (), "query": QUERY}, R.INVENTORY_COLLECTION_INVALID),        # no count
        ({"orders": (), "query": QUERY, "count": None}, R.INVENTORY_COLLECTION_INVALID),
        ({"orders": (), "query": QUERY, "count": False}, R.INVENTORY_COLLECTION_INVALID),
        ({"orders": (raw(),), "query": QUERY, "count": True}, R.INVENTORY_COLLECTION_INVALID),
        ({"orders": (), "query": QUERY, "count": 0.0}, R.INVENTORY_COLLECTION_INVALID),
    ])
    def test_w05_query_and_count_shape(self, fields, refusal):
        assert snap(ScriptedSource([_Read(**fields)])).refusal is refusal

    def test_w06_none_read_refused(self):
        assert snap(ScriptedSource([None])).refusal is R.INVENTORY_COLLECTION_INVALID

    def test_w07_stable_malformed_bracket_never_accepted(self):
        bad = _Read(query=QUERY, count=0)
        src = ScriptedSource([bad] * 4, positions=[None] * 4)
        out = snap(src)
        assert not out.is_accepted and out.refusal is R.INVENTORY_COLLECTION_INVALID
        assert out.attempts == 1 and src.log == ["I"]

    @pytest.mark.parametrize("which", ["I1", "I2"])
    def test_w08_either_bracket_read_malformed_fails_closed(self, which):
        bad = _Read(query=QUERY, count=0)
        good = read_of([])
        seq = [bad] if which == "I1" else [good, bad]
        src = ScriptedSource(seq, positions=[[]])
        out = snap(src)
        assert out.refusal is R.INVENTORY_COLLECTION_INVALID and not out.is_accepted
        assert src.log == (["I"] if which == "I1" else ["I", "P", "A", "I"])

    @pytest.mark.parametrize("ledger", [None, {}, "c-1", 0, iter(())])
    def test_w09_malformed_ledger_collection_refused(self, ledger):
        m = ps.merge_with_ledger(accepted(ORDERS), ledger)
        assert m.refusal is ps.MergeRefusal.LEDGER_INCONSISTENT and m.orders == ()

    def test_w10_empty_ledger_tuple_and_list_are_valid(self):
        for ledger in ([], ()):
            m = ps.merge_with_ledger(accepted(ORDERS), ledger)
            assert m.ok and len(m.orders) == 2


# ===========================================================================
# 12. Real S3 -> S1 forwarding: retained notional, budgets, lifecycle
# ===========================================================================

def _s1_snapshot(orders, budgets=(), cash="100000", cash_baseline="100000"):
    return pdc.PortfolioSnapshot(
        equity=Decimal("100000"), cash=Decimal(cash), cash_baseline=Decimal(cash_baseline),
        positions=(pdc.SymbolPosition("SPY", Decimal("0"), Decimal("0"), Decimal("100"),
                                      tuple(orders)),),
        budgets=tuple(budgets))


class TestS1Forwarding:
    def _listed(self, **over):
        snap_ = accepted([raw(**over)])
        m = ps.merge_with_ledger(snap_, [view(f="0", rem="10")])
        assert m.ok and m.orders[0].state is ps.ObservationState.LISTED
        return m.orders[0]

    def test_f01_retained_notional_survives_lower_average(self):
        # Observation 1: 4 filled, no average yet -> fallback F x limit = 4 x 100.
        o1 = self._listed(limit_price="100", filled_qty="4", status="partially_filled",
                          filled_avg_price=None)
        t1 = ps.to_tracked_order(o1, baseline_class=pdc.BaselineClass.P)
        assert t1.retained_notional == Decimal("400.00")
        # Observation 2: same fill, now a LOWER valid average of 90.
        o2 = self._listed(limit_price="100", filled_qty="4", status="partially_filled",
                          filled_avg_price="90")
        forwarded = ps.to_tracked_order(o2, baseline_class=pdc.BaselineClass.P,
                                        retained_notional=t1.retained_notional)
        dropped = ps.to_tracked_order(o2, baseline_class=pdc.BaselineClass.P)
        assert pdc.buy_consumed_notional(forwarded) == Decimal("400.00")
        assert pdc.buy_consumed_notional(dropped) == Decimal("360.00")
        # Effect on S1 cash accounting: headroom = C0 - consumed - rem x limit.
        assert pdc.cash_headroom(_s1_snapshot([forwarded])) == \
            Decimal("100000") - Decimal("400.00") - Decimal("6") * Decimal("100")
        assert pdc.cash_headroom(_s1_snapshot([dropped])) - \
            pdc.cash_headroom(_s1_snapshot([forwarded])) == Decimal("40.00")

    def _budget_orders(self):
        # ENTRY member b-1 listed (3 filled @100 of 10); BOUNDED_BUY_RETRY member
        # c-r sent but absent from this inventory -> stays ABSENT_UNRESOLVED.
        snap_ = accepted([raw(filled_qty="3", status="partially_filled",
                              filled_avg_price="100", limit_price="100")])
        m = ps.merge_with_ledger(snap_, [view(f="0", rem="10", lim="100"),
                                         view(coid="c-r", broker_id="b-r", f="0",
                                              rem="5", lim="100")])
        assert m.ok
        by = {o.client_order_id: o for o in m.orders}
        assert by["c-1"].state is ps.ObservationState.LISTED
        assert by["c-r"].state is ps.ObservationState.ABSENT_UNRESOLVED
        return by

    def _budget(self, status, states):
        return pdc.BudgetHold("T1", "SPY", pdc.OrderSide.BUY, Decimal("10"), status,
                              Decimal("1000"),
                              (pdc.BudgetMember("b-1", states[0]),
                               pdc.BudgetMember("b-r", states[1])))

    def test_f02_budget_members_forwarded_drive_s1_holds(self):
        by = self._budget_orders()
        ts = [ps.to_tracked_order(by[k], baseline_class=pdc.BaselineClass.P, budget_id="T1")
              for k in ("c-1", "c-r")]
        assert [t.order_id for t in ts] == ["b-1", "b-r"]
        assert ts[1].state is pdc.OrderState.ABSENT_UNRESOLVED
        b = self._budget(pdc.BudgetStatus.ACTIVE,
                         (pdc.MemberState.PARTIAL, pdc.MemberState.ACCEPTED))
        s = _s1_snapshot(ts, [b])
        c = pdc.symbol_commitments(s, "SPY")
        assert c.open_buy == Decimal("7")              # Q_T - member fills, not order remainders
        # consumed: b-1 3 x 100 = 300; b-r absent bounded as (0+5) x 100 = 500
        assert pdc.cash_headroom(s) == Decimal("100000") - Decimal("800") - Decimal("200")
        assert c.upper_held == Decimal("8")            # 3 filled + absent BUY 5 (S1 absence rule)

    def test_f03_uncertain_budget_holds_full_reservation(self):
        by = self._budget_orders()
        ts = [ps.to_tracked_order(by[k], baseline_class=pdc.BaselineClass.P, budget_id="T1")
              for k in ("c-1", "c-r")]
        b = self._budget(pdc.BudgetStatus.UNCERTAIN,
                         (pdc.MemberState.PARTIAL, pdc.MemberState.UNCERTAIN))
        s = _s1_snapshot(ts, [b])
        assert pdc.symbol_commitments(s, "SPY").open_buy == Decimal("10")

    def test_f04_dropping_budget_id_is_refused_by_s1(self):
        by = self._budget_orders()
        ts = [ps.to_tracked_order(by[k], baseline_class=pdc.BaselineClass.P)
              for k in ("c-1", "c-r")]
        b = self._budget(pdc.BudgetStatus.ACTIVE,
                         (pdc.MemberState.PARTIAL, pdc.MemberState.ACCEPTED))
        with pytest.raises(pdc.DecisionInputError, match="was sent but is not tracked"):
            _s1_snapshot(ts, [b])

    def test_f05_released_budget_with_s3_observations_is_refused(self):
        by = self._budget_orders()
        ts = [ps.to_tracked_order(by[k], baseline_class=pdc.BaselineClass.P, budget_id="T1")
              for k in ("c-1", "c-r")]
        b = self._budget(pdc.BudgetStatus.RELEASED,
                         (pdc.MemberState.TERMINAL_PROVEN, pdc.MemberState.TERMINAL_PROVEN))
        with pytest.raises(pdc.DecisionInputError, match="unresolved linked order"):
            _s1_snapshot(ts, [b])


# ===========================================================================
# 13. Type-exact query validation (both query paths)
# ===========================================================================

def _q(**over):
    d = dict(QUERY)
    d.update(over)
    return tuple(sorted(d.items()))


TYPE_SUBSTITUTIONS = [
    pytest.param(_q(nested=1), id="nested-int-1-for-True"),
    pytest.param(_q(limit=500.0), id="limit-float-500.0"),
    pytest.param(_q(limit=True), id="limit-bool-True"),
    pytest.param(_q(nested=1.0), id="nested-float-1.0"),
    pytest.param(_q(limit=Decimal(500)), id="limit-Decimal"),
]
STRUCTURAL = [
    pytest.param(QUERY[:3], id="missing-key"),
    pytest.param(QUERY + (("status", "open"),), id="duplicate-key"),
    pytest.param(QUERY + (("side", "buy"),), id="unknown-key"),
    pytest.param(tuple(reversed(QUERY)), id="reordered"),
    pytest.param((("direction", "desc", "x"),) + QUERY[1:], id="three-item-pair"),
    pytest.param((["direction", "desc"],) + QUERY[1:], id="list-pair"),
    pytest.param(((b"direction", "desc"),) + QUERY[1:], id="bytes-key"),
    pytest.param(_q(direction="DESC"), id="wrong-case-value"),
]


class TestExactQueryTypes:
    def test_e01_exact_query_positive_control(self):
        assert ps.query_is_exact(QUERY) is True
        assert ps.assess_completeness(_TEST_ONLY_SyntheticD2Evidence(), QUERY, 0) is P
        out = snap(ScriptedSource([read_of([], query=QUERY)] * 2, positions=[[]]))
        assert out.is_accepted

    def test_e02_python_equality_would_have_accepted_them(self):
        """Documents why tuple equality is not enough (positive control
        for the substitution cases below)."""
        assert _q(nested=1) == QUERY and _q(limit=500.0) == QUERY

    @pytest.mark.parametrize("query", TYPE_SUBSTITUTIONS + STRUCTURAL)
    def test_e03_assess_completeness_rejects(self, query):
        pol = _TEST_ONLY_SyntheticD2Evidence()
        assert ps.query_is_exact(query) is False
        assert ps.assess_completeness(pol, query, 0) is U
        assert pol.calls == []                      # the policy is never consulted

    @pytest.mark.parametrize("query", TYPE_SUBSTITUTIONS + STRUCTURAL)
    def test_e04_bracket_read_rejects(self, query):
        src = ScriptedSource([read_of([], query=query)] * 2, positions=[[]])
        out = snap(src)
        assert out.refusal is R.INVENTORY_QUERY_MISMATCH and not out.is_accepted
        assert src.log == ["I"]

    def test_e05_valid_query_is_not_completeness(self):
        assert ps.query_is_exact(QUERY)
        assert ps.assess_completeness(ps.PRODUCTION_COMPLETENESS, QUERY, 0) is U

    def test_e06_client_query_is_type_exact(self, monkeypatch):
        """The real client's normalised query passes the strict check."""
        c = make_client(monkeypatch, StrictTrading(response=[]))
        out = c.get_open_orders_complete(expected_account_fingerprint=FP)
        assert ps.query_is_exact(out.query)
        assert [type(v) for _, v in out.query] == [str, int, bool, str]
