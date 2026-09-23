"""
tests/test_trailing_stop_local_only.py

TRAILING-STOP LOCAL UPDATE == ZERO BROKER MUTATIONS.

`OrderExecutor.modify_stop` used to PATCH `record.alpaca_order_id` through
`TradingClient.replace_order_by_id(..., ReplaceOrderRequest(stop_price=...))`.
That id is the ENTRY order: production places no protective stop leg, so
there was never a broker stop to move. An accepted PATCH would have created a
successor order under a new UUID that the process discarded, outside every
F17 control. The mutation was RETIRED, not protected.

WHAT THIS FILE PINS, AND WHAT IT DOES NOT CLAIM. It pins that the trailing
stop is LOCAL bookkeeping and that no broker mutator is reachable from it.
It makes no claim that the stop is broker-enforced, durable, survives process
death, or guarantees liquidation -- none of that is true. Broker-side
protective stops are a separate, unbuilt feature.

THE BROKER FIREWALL. Every public method of `TradingClient` and every public
or mutation-helper method of `AlpacaClient` raises if called, so a mutation
routed through ANY spelling -- raw SDK, `_mutate_once`, `_with_retry`, a
client wrapper -- fails the test at the call rather than being counted
afterwards. `mock_calls` is then asserted empty as a second, independent
check. Mocked clients only: no credentials, no network.
"""
import ast
import inspect
import pathlib
import threading
from datetime import datetime
from unittest.mock import MagicMock

import pandas as pd
import pytest
from alpaca.trading.client import TradingClient

from core.alpaca_client import AlpacaClient
from core.mutation_authority import MutationAuthorityState, MutationHaltError
from core.orchestrator import Orchestrator
from core.order_executor import (
    DryRunMutationError,
    OrderExecutor,
    OrderRecord,
    OrderStatus,
)
from tests.conftest import protected_capabilities

REPO = pathlib.Path(__file__).resolve().parent.parent

BROKER_CONFIG = {
    "broker": {
        "limit_order_offset_pct": 0.001,
        "order_timeout_seconds": 1,
        "default_rr_ratio": 2.0,
        "retry_as_market": True,
    }
}

ENTRY_ID = "33333333-4444-4555-8666-777777777777"


# ---------------------------------------------------------------------------
# Firewall
# ---------------------------------------------------------------------------

def _trip(name):
    def _raise(*args, **kwargs):
        raise AssertionError(f"broker firewall: {name} was called")
    return _raise


#: AlpacaClient private helpers that route or perform a broker call.
_CLIENT_PRIVATE_ROUTES = ("_mutate_once", "_with_retry", "_rate_limit")


def _firewalled_client():
    """An AlpacaClient double on which ANY broker call raises."""
    trading = MagicMock(spec=TradingClient, name="TradingClient")
    for name in dir(TradingClient):
        if not name.startswith("_") and callable(getattr(TradingClient, name)):
            getattr(trading, name).side_effect = _trip(f"_trading.{name}")

    client = MagicMock(spec=AlpacaClient, name="AlpacaClient")
    for name in dir(AlpacaClient):
        if name.startswith("_"):
            continue
        attr = inspect.getattr_static(AlpacaClient, name)
        if isinstance(attr, property):
            continue
        if callable(getattr(AlpacaClient, name)):
            getattr(client, name).side_effect = _trip(f"client.{name}")
    for name in _CLIENT_PRIVATE_ROUTES:
        getattr(client, name).side_effect = _trip(f"client.{name}")
    client._trading = trading
    client.is_paper = True
    return client


def _assert_no_broker_contact(client):
    assert client._trading.mock_calls == [], client._trading.mock_calls
    assert client.mock_calls == [], client.mock_calls


def _executor(client, *, dry_run=False):
    boundary, lease_manager = protected_capabilities()
    ex = OrderExecutor(
        client,
        MagicMock(name="RiskManager"),
        config=BROKER_CONFIG,
        logger=MagicMock(name="TradeLogger"),
        dry_run=dry_run,
        submission_boundary=boundary,
        mutation_lease_manager=lease_manager,
    )
    return ex, lease_manager


def _record(*, side="buy", stop=95.0, status=OrderStatus.FILLED,
            symbol="SPY", trade_id="t1"):
    return OrderRecord(
        trade_id=trade_id, symbol=symbol, side=side, order_type="limit",
        qty=10.0, limit_price=100.0, stop_loss=stop, take_profit=None,
        submitted_at=datetime(2026, 9, 6, 12, 0, 0),
        filled_at=None, filled_qty=0.0, filled_avg_price=0.0,
        status=status, alpaca_order_id=ENTRY_ID,
        regime_at_entry="NEUTRAL", confidence_at_entry=0.8,
        risk_decision_id="rd1", modifications=[],
    )


# ---------------------------------------------------------------------------
# A, F, G, H -- accepted local tightening, for every active record status
# ---------------------------------------------------------------------------

class TestAcceptedTighteningIsLocalOnly:

    @pytest.mark.parametrize("status", [OrderStatus.FILLED,
                                        OrderStatus.SUBMITTED,
                                        OrderStatus.PARTIALLY_FILLED])
    def test_buy_tightening_updates_record_and_contacts_no_broker(self, status):
        client = _firewalled_client()
        ex, _ = _executor(client)
        rec = _record(side="buy", stop=95.0, status=status)
        ex._order_log["t1"] = rec

        assert ex.modify_stop("SPY", 97.5) is True

        assert rec.stop_loss == 97.5
        assert len(rec.modifications) == 1
        mod = rec.modifications[0]
        assert mod["field"] == "stop_loss"
        assert mod["old"] == 95.0
        assert mod["new"] == 97.5
        assert isinstance(mod["ts"], str) and mod["ts"]
        # No successor exists, because nothing was replaced.
        assert rec.alpaca_order_id == ENTRY_ID
        assert rec.status is status
        _assert_no_broker_contact(client)

    def test_sell_tightening_updates_record_and_contacts_no_broker(self):
        client = _firewalled_client()
        ex, _ = _executor(client)
        rec = _record(side="sell", stop=105.0)
        ex._order_log["t1"] = rec

        assert ex.modify_stop("SPY", 103.0) is True

        assert rec.stop_loss == 103.0
        assert [m["new"] for m in rec.modifications] == [103.0]
        _assert_no_broker_contact(client)

    def test_successive_tightenings_append_history_in_order(self):
        client = _firewalled_client()
        ex, _ = _executor(client)
        rec = _record(side="buy", stop=95.0)
        ex._order_log["t1"] = rec

        assert ex.modify_stop("SPY", 96.0) is True
        assert ex.modify_stop("SPY", 97.0) is True

        assert [(m["old"], m["new"]) for m in rec.modifications] == [
            (95.0, 96.0), (96.0, 97.0)]
        assert rec.stop_loss == 97.0
        _assert_no_broker_contact(client)

    def test_most_recent_active_record_is_the_one_tightened(self):
        client = _firewalled_client()
        ex, _ = _executor(client)
        older = _record(trade_id="t-old", stop=90.0)
        newer = _record(trade_id="t-new", stop=95.0)
        newer.submitted_at = datetime(2026, 9, 7, 12, 0, 0)
        ex._order_log["t-old"] = older
        ex._order_log["t-new"] = newer

        assert ex.modify_stop("SPY", 96.0) is True

        assert newer.stop_loss == 96.0
        assert older.stop_loss == 90.0 and older.modifications == []
        _assert_no_broker_contact(client)


# ---------------------------------------------------------------------------
# B, C, D, K -- refusals
# ---------------------------------------------------------------------------

class TestRefusals:

    def test_no_active_record_returns_false(self):
        client = _firewalled_client()
        ex, _ = _executor(client)
        assert ex.modify_stop("SPY", 97.0) is False
        assert ex._order_log == {}
        _assert_no_broker_contact(client)

    @pytest.mark.parametrize("status", [OrderStatus.CANCELLED,
                                        OrderStatus.FAILED])
    def test_inactive_record_is_ignored(self, status):
        client = _firewalled_client()
        ex, _ = _executor(client)
        rec = _record(status=status)
        ex._order_log["t1"] = rec
        assert ex.modify_stop("SPY", 97.0) is False
        assert rec.stop_loss == 95.0 and rec.modifications == []
        _assert_no_broker_contact(client)

    def test_other_symbol_record_is_ignored(self):
        client = _firewalled_client()
        ex, _ = _executor(client)
        rec = _record(symbol="QQQ")
        ex._order_log["t1"] = rec
        assert ex.modify_stop("SPY", 97.0) is False
        assert rec.stop_loss == 95.0 and rec.modifications == []
        _assert_no_broker_contact(client)

    @pytest.mark.parametrize("new_stop", [94.0, 95.0])
    def test_buy_widen_or_equal_is_refused(self, new_stop):
        client = _firewalled_client()
        ex, _ = _executor(client)
        rec = _record(side="buy", stop=95.0)
        ex._order_log["t1"] = rec
        assert ex.modify_stop("SPY", new_stop) is False
        assert rec.stop_loss == 95.0 and rec.modifications == []
        _assert_no_broker_contact(client)

    @pytest.mark.parametrize("new_stop", [106.0, 105.0])
    def test_sell_widen_or_equal_is_refused(self, new_stop):
        client = _firewalled_client()
        ex, _ = _executor(client)
        rec = _record(side="sell", stop=105.0)
        ex._order_log["t1"] = rec
        assert ex.modify_stop("SPY", new_stop) is False
        assert rec.stop_loss == 105.0 and rec.modifications == []
        _assert_no_broker_contact(client)

    def test_restart_with_empty_order_log_is_a_quiet_false(self):
        """After a restart `_order_log` is empty: the old no-record path."""
        client = _firewalled_client()
        ex, _ = _executor(client)
        for symbol in ("SPY", "BTC/USD"):
            assert ex.modify_stop(symbol, 1.0) is False
        _assert_no_broker_contact(client)


# ---------------------------------------------------------------------------
# E -- dry-run refusal preserved
# ---------------------------------------------------------------------------

class TestDryRun:

    def test_dry_run_still_raises_before_any_local_change(self):
        client = _firewalled_client()
        ex, _ = _executor(client, dry_run=True)
        rec = _record(side="buy", stop=95.0)
        ex._order_log["t1"] = rec

        with pytest.raises(DryRunMutationError):
            ex.modify_stop("SPY", 97.0)

        assert rec.stop_loss == 95.0 and rec.modifications == []
        _assert_no_broker_contact(client)

    def test_dry_run_refusal_precedes_the_record_lookup(self):
        client = _firewalled_client()
        ex, _ = _executor(client, dry_run=True)
        ex._find_active_record = MagicMock(
            side_effect=AssertionError("lookup ran before the dry-run gate"))
        with pytest.raises(DryRunMutationError):
            ex.modify_stop("SPY", 97.0)

    def test_gate_is_still_the_first_statement(self):
        tree = ast.parse(inspect.getsource(OrderExecutor.modify_stop).lstrip())
        fn = tree.body[0]
        body = [n for n in fn.body
                if not (isinstance(n, ast.Expr)
                        and isinstance(n.value, ast.Constant))]
        first = body[0]
        assert (isinstance(first, ast.Expr)
                and isinstance(first.value, ast.Call)
                and isinstance(first.value.func, ast.Attribute)
                and first.value.func.attr == "_refuse_if_dry_run")


# ---------------------------------------------------------------------------
# I, J -- authority and lease are neither needed nor disturbed
# ---------------------------------------------------------------------------

class TestAuthorityAndLeaseIndependence:

    def test_allowed_authority_stays_allowed_after_local_tightening(self):
        """
        ALLOWED -> ALLOWED. The revoked case below only proves a revoked
        authority is not restored; this pins the other direction, so a
        local-only path that revoked (or replaced) authority on success
        fails here rather than silently halting all later mutation.
        """
        client = _firewalled_client()
        ex, lease_manager = _executor(client)
        authority = lease_manager.authority
        assert authority.state is MutationAuthorityState.ALLOWED
        rec = _record(side="buy", stop=95.0)
        ex._order_log["t1"] = rec

        assert ex.modify_stop("SPY", 97.0) is True

        assert rec.stop_loss == 97.0
        assert [m["new"] for m in rec.modifications] == [97.0]
        _assert_no_broker_contact(client)
        assert lease_manager.authority is authority
        assert authority.state is MutationAuthorityState.ALLOWED
        authority.require_allowed()

    def test_revoked_authority_does_not_create_broker_contact(self):
        client = _firewalled_client()
        ex, lease_manager = _executor(client)
        lease_manager.authority.revoke(reason="test: revoked before trail")
        rec = _record(side="buy", stop=95.0)
        ex._order_log["t1"] = rec

        assert ex.modify_stop("SPY", 97.0) is True

        assert rec.stop_loss == 97.0
        _assert_no_broker_contact(client)
        # Local bookkeeping neither needs nor restores authority.
        with pytest.raises(MutationHaltError):
            lease_manager.authority.require_allowed()

    def test_lease_held_elsewhere_neither_blocks_nor_mutates(self):
        client = _firewalled_client()
        ex, lease_manager = _executor(client)
        rec = _record(side="buy", stop=95.0)
        ex._order_log["t1"] = rec

        held = threading.Event()
        release = threading.Event()

        def _holder():
            with lease_manager.acquire():
                held.set()
                release.wait(10)

        holder = threading.Thread(target=_holder, daemon=True)
        holder.start()
        assert held.wait(5), "holder never acquired the lease"

        result = {}

        def _trail():
            result["value"] = ex.modify_stop("SPY", 97.0)

        worker = threading.Thread(target=_trail, daemon=True)
        worker.start()
        worker.join(5)
        try:
            assert not worker.is_alive(), (
                "modify_stop blocked on a lease held by another thread")
            assert result["value"] is True
            assert lease_manager.active is True
        finally:
            release.set()
            holder.join(5)

        assert rec.stop_loss == 97.0
        _assert_no_broker_contact(client)

    def test_modify_stop_does_not_touch_the_lease(self):
        client = _firewalled_client()
        ex, lease_manager = _executor(client)
        ex._order_log["t1"] = _record(side="buy", stop=95.0)
        spy = MagicMock(side_effect=AssertionError("lease acquired"))
        lease_manager.acquire = spy
        assert ex.modify_stop("SPY", 97.0) is True
        assert not spy.called


# ---------------------------------------------------------------------------
# L -- the orchestrator trailing loop, end to end, against a real executor
# ---------------------------------------------------------------------------

def _bars_forcing_tighter_stop():
    n = 30
    return pd.DataFrame({
        "open": [500.0] * n, "high": [501.0] * n, "low": [499.0] * n,
        "close": [500.0] * n, "volume": [1_000_000] * n,
    })


class TestOrchestratorTrailingLoop:

    def _orchestrator(self, executor):
        orc = object.__new__(Orchestrator)
        orc._dry_run = False
        orc.order_executor = executor
        orc.tracker = MagicMock(name="PositionTracker")
        orc.market_data = MagicMock(name="MarketData")
        orc._bar_timeframe = "1Day"
        return orc

    def _regime(self):
        regime = MagicMock()
        regime.label = "low volatility"
        regime.is_confirmed = True
        return regime

    def test_loop_tightens_local_state_and_reaches_no_broker_mutator(self):
        client = _firewalled_client()
        ex, _ = _executor(client)
        rec = _record(side="buy", stop=100.0)
        ex._order_log["t1"] = rec

        orc = self._orchestrator(ex)
        pos = MagicMock()
        pos.symbol = "SPY"
        pos.stop_loss = 100.0
        orc.tracker.get_all_positions.return_value = [pos]
        orc.market_data.get_latest_bars.return_value = _bars_forcing_tighter_stop()

        orc._update_trailing_stops(self._regime())

        # Positive control: the tightening branch ran.
        assert pos.stop_loss > 100.0
        assert rec.stop_loss == pos.stop_loss
        assert len(rec.modifications) == 1
        assert rec.alpaca_order_id == ENTRY_ID
        _assert_no_broker_contact(client)

    def test_loop_with_no_record_still_reaches_no_broker(self):
        client = _firewalled_client()
        ex, _ = _executor(client)
        orc = self._orchestrator(ex)
        pos = MagicMock()
        pos.symbol = "SPY"
        pos.stop_loss = 100.0
        orc.tracker.get_all_positions.return_value = [pos]
        orc.market_data.get_latest_bars.return_value = _bars_forcing_tighter_stop()

        orc._update_trailing_stops(self._regime())

        assert pos.stop_loss > 100.0
        _assert_no_broker_contact(client)


# ---------------------------------------------------------------------------
# M -- executable replacement census
# ---------------------------------------------------------------------------

def _core_trees():
    for path in sorted((REPO / "core").rglob("*.py")):
        yield path, ast.parse(path.read_text())


def _docstring_nodes(tree):
    """Docstring constants: prose, never executable, so excluded."""
    ids = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef,
                             ast.AsyncFunctionDef)):
            body = node.body
            if (body and isinstance(body[0], ast.Expr)
                    and isinstance(body[0].value, ast.Constant)
                    and isinstance(body[0].value.value, str)):
                ids.add(id(body[0].value))
    return ids


class TestReplacementCensus:

    def test_no_replace_order_name_anywhere_in_core(self):
        """Any attribute, name, alias or non-docstring string naming one."""
        hits = []
        for path, tree in _core_trees():
            docstrings = _docstring_nodes(tree)
            for node in ast.walk(tree):
                if id(node) in docstrings:
                    continue
                text = None
                if isinstance(node, ast.Attribute):
                    text = node.attr
                elif isinstance(node, ast.Name):
                    text = node.id
                elif isinstance(node, ast.alias):
                    text = node.name
                elif (isinstance(node, ast.Constant)
                      and isinstance(node.value, str)):
                    text = node.value
                if text is not None and "replace_order" in text:
                    hits.append(f"{path.name}:{node.lineno}")
        assert hits == [], f"executable replace_order reference: {hits}"

    def test_replace_order_request_is_not_imported_or_built_in_core(self):
        hits = []
        for path, tree in _core_trees():
            for node in ast.walk(tree):
                if isinstance(node, ast.alias) and node.name == "ReplaceOrderRequest":
                    hits.append(f"{path.name}:{node.lineno} import")
                if isinstance(node, ast.Name) and node.id == "ReplaceOrderRequest":
                    hits.append(f"{path.name}:{node.lineno} use")
        assert hits == [], hits

    def test_no_string_built_replace_in_core(self):
        """Fragments a string-built `replace_` + `order...` lookup would use."""
        hits = []
        for path, tree in _core_trees():
            for node in ast.walk(tree):
                if (isinstance(node, ast.Constant)
                        and isinstance(node.value, str)
                        and node.value.strip() in ("replace_",
                                                   "replace_order",
                                                   "order_by_id",
                                                   "_order_by_id")):
                    hits.append(f"{path.name}:{node.lineno} {node.value!r}")
        assert hits == [], hits

    def test_modify_stop_body_reaches_no_client_or_dynamic_lookup(self):
        """
        Stronger than name absence: the method touches neither the client
        nor the SDK in any spelling, and performs no dynamic attribute
        lookup through which a mutator could be reached.
        """
        tree = ast.parse(inspect.getsource(OrderExecutor.modify_stop).lstrip())
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute):
                assert node.attr not in ("_client", "_trading",
                                         "_mutate_once", "_with_retry"), (
                    f"modify_stop references {node.attr}")
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                assert node.func.id not in ("getattr", "eval", "exec",
                                            "__import__"), node.func.id

    def test_census_detector_is_not_vacuous(self):
        """The detector must find a replace name when one is present."""
        probe = ast.parse("self._client._trading.replace_order_by_id(x)")
        assert any(isinstance(n, ast.Attribute)
                   and "replace_order" in n.attr for n in ast.walk(probe))
        assert list(_core_trees()), "no core modules were scanned"
        # And the docstring exclusion must not swallow executable strings.
        mod = ast.parse('"""doc"""\nx = "replace_order_by_id"\n')
        docs = _docstring_nodes(mod)
        live = [n for n in ast.walk(mod) if isinstance(n, ast.Constant)
                and id(n) not in docs and "replace_order" in str(n.value)]
        assert len(live) == 1
