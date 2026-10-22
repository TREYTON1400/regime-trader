"""
tests/test_d8a_shutdown_containment.py -- D8-A shutdown containment.

The owner-approved containment for D8: ordinary shutdown no longer issues
the unjournalled bulk cancel, and the executor's bulk routes are retired.

  * shutdown performs ZERO broker cancellation or liquidation -- normal,
    revoked authority, unresolved in-process debt, dry-run, PAPER and LIVE
    configuration -- and touches neither the executor nor the client;
  * it says so: one WARNING for a non-dry-run session (orders may remain
    and may fill, positions were not closed, check the broker), an accurate
    INFO for dry-run, and never a cancellation count;
  * `cancel_all_orders` and `cancel_all` refuse with
    `LegacyBulkCancellationRefused` before touching the client or order
    state; the alias refuses on its own;
  * the lifecycle is unchanged: a non-quiescent worker or an active
    protected liquidation still keeps the runtime, and a quiescent shutdown
    still completes its local cleanup, snapshot and summary.

NOTHING HERE SAYS THE ACCOUNT IS FLAT OR THAT ANY ORDER WAS CANCELLED.
D8 remains OPEN until a protected replacement is designed and certified.
"""
import ast
import inspect
import pathlib
from unittest.mock import MagicMock

import pytest

import core.orchestrator as ORC
import core.order_executor as OE
from core.liquidation_boundary import LiquidationRuntimeBusyError
from core.mutation_authority import MutationAuthorityState
from core.mutation_journal import JournalMode
from core.mutation_journal_replay import resume_journal
from core.orchestrator import Orchestrator, WorkerNotQuiescentError
from core.order_executor import LegacyBulkCancellationRefused, OrderExecutor
from tests.test_in_process_outstanding_target import (
    ACCOUNT,
    _client,
    _executor,
    _reconcile,
    runtime,  # noqa: F401 -- pytest fixture
)

REPO = pathlib.Path(__file__).resolve().parent.parent
WARNING_HEAD = "SHUTDOWN: automatic broker cancellation was NOT performed"
BROKER_CALLS = []


@pytest.fixture(autouse=True)
def _trap_real_broker(monkeypatch):
    import socket

    import core.alpaca_client as AC

    BROKER_CALLS.clear()

    def bomb(name):
        def _boom(*a, **k):
            BROKER_CALLS.append(name)
            raise AssertionError("real broker access attempted: %s" % name)
        return _boom

    monkeypatch.setattr(socket, "create_connection",
                        bomb("socket.create_connection"))
    for name in ("cancel_all_orders", "cancel_order", "liquidate_all",
                 "_mutate_once", "_with_retry",
                 "lookup_order_by_broker_order_id"):
        if hasattr(AC.AlpacaClient, name):
            monkeypatch.setattr(AC.AlpacaClient, name, bomb("client." + name))
    from alpaca.trading.client import TradingClient
    for name in ("submit_order", "cancel_order_by_id", "cancel_orders",
                 "replace_order_by_id", "close_all_positions",
                 "close_position", "get_order_by_id", "get_orders"):
        if hasattr(TradingClient, name):
            monkeypatch.setattr(TradingClient, name, bomb("sdk." + name))
    yield
    assert BROKER_CALLS == [], BROKER_CALLS


class _Tripwire:
    """Any attribute access at all is recorded and fails."""

    def __init__(self, label):
        object.__setattr__(self, "_label", label)
        object.__setattr__(self, "touched", [])

    def __getattribute__(self, name):
        if name in ("_label", "touched", "__class__"):
            return object.__getattribute__(self, name)
        object.__getattribute__(self, "touched").append(name)
        raise AssertionError("%s touched: %s"
                             % (object.__getattribute__(self, "_label"), name))


def _orc(*, dry_run=False, executor=None, runtime=None, worker=None,
         events=None):
    """A bare Orchestrator holding only what shutdown reads."""
    events = events if events is not None else []
    orc = Orchestrator.__new__(Orchestrator)
    orc._shutdown_requested = False
    orc._dry_run = dry_run
    orc.session_id = "d8a"
    orc.dashboard = None
    orc.market_data = None
    orc.tracker = None
    orc.client = _Tripwire("client")
    orc.order_executor = (executor if executor is not None
                          else _Tripwire("executor"))
    orc._mutation_runtime = runtime
    if worker is not None:
        orc._risk_worker = worker
    orc._save_snapshot = lambda: events.append("snapshot")
    orc._print_session_summary = lambda: events.append("summary")
    return orc, events


class _Worker:
    def __init__(self, result):
        self.result = result
        self.stops = 0

    def stop(self, timeout):
        self.stops += 1
        return self.result


# ===========================================================================
# 1. Shutdown sends nothing and touches neither executor nor client
# ===========================================================================

class TestShutdownSendsNothing:

    @pytest.mark.parametrize("dry_run", [False, True])
    def test_01_shutdown_touches_no_executor_or_client(self, dry_run,
                                                       caplog):
        orc, events = _orc(dry_run=dry_run)
        with caplog.at_level("INFO"):
            orc.shutdown()
        assert orc.order_executor.touched == []
        assert orc.client.touched == []
        assert events == ["snapshot", "summary"]
        assert "System offline" in caplog.text

    @pytest.mark.parametrize("paper", [True, False], ids=["paper", "live"])
    def test_02_paper_and_live_configuration_send_nothing(self, paper,
                                                          caplog):
        """
        Mode is configuration here, not a broker: a real `OrderExecutor`
        over a counting fake client, configured each way. Shutdown must
        not reach it, and if anything did, the executor would refuse.
        """
        client = _client(answer=None)
        client.is_paper = paper
        ex = OrderExecutor(client, object(),
                           config={"broker": {"paper_trading": paper}},
                           dry_run=False)
        orc, events = _orc(executor=ex)
        with caplog.at_level("WARNING"):
            orc.shutdown()
        assert (client.cancel_calls, client.mutate_calls,
                client.lookup_calls) == (0, 0, 0)
        assert WARNING_HEAD in caplog.text
        assert events == ["snapshot", "summary"]

    def test_03_revoked_authority_and_unresolved_debt_send_nothing(
            self, runtime, tmp_path, caplog):
        """
        The hardest case: one protected cancellation is outstanding (debt)
        and authority is REVOKED. Shutdown sends no cancel, no liquidation,
        reaches no client, still releases the runtime -- and the debt is
        still on disk afterwards, unresolved.
        """
        class _Ambiguous(Exception):
            pass

        client = _client(answer=_Ambiguous("reset"))
        ex = _executor(runtime, client)
        _reconcile(ex)
        assert runtime.mutation_authority.state is (
            MutationAuthorityState.REVOKED)
        before = (client.cancel_calls, client.mutate_calls,
                  client.lookup_calls)
        orc, events = _orc(executor=ex, runtime=runtime)
        with caplog.at_level("WARNING"):
            orc.shutdown()
        assert (client.cancel_calls, client.mutate_calls,
                client.lookup_calls) == before
        assert orc._mutation_runtime is None
        assert WARNING_HEAD in caplog.text
        journal = tmp_path / "mj" / "paper" / "journal.jsonl"
        resumed = resume_journal(path=str(journal), mode=JournalMode.PAPER,
                                 account_id=ACCOUNT)
        try:
            assert len(resumed.result.cancel_reconciliation) == 1
            assert resumed.result.mutation_reconciliation_required is True
        finally:
            resumed.writer.close()

    def test_04_shutdown_names_no_broker_mutator(self):
        """
        Narrow, alias-aware structure of `shutdown` and its warning helper:
        no executor or client reference at all, no mutator name, no
        binding that could alias one. Not a claim about reflection
        elsewhere.
        """
        tree = ast.parse(inspect.getsource(ORC))
        klass = next(n for n in tree.body if isinstance(n, ast.ClassDef)
                     and n.name == "Orchestrator")
        for name in ("shutdown", "_warn_no_shutdown_cancellation"):
            fn = next(f for f in klass.body if isinstance(f, ast.FunctionDef)
                      and f.name == name)
            nodes = [n for stmt in fn.body for n in ast.walk(stmt)]
            attrs = {n.attr for n in nodes if isinstance(n, ast.Attribute)}
            strings = {n.value for n in nodes if isinstance(n, ast.Constant)
                       and isinstance(n.value, str)}
            for banned in ("order_executor", "client", "_client", "_trading",
                           "cancel_all_orders", "cancel_all", "cancel_order",
                           "cancel_order_by_id", "cancel_orders",
                           "close_all_positions", "close_position",
                           "liquidate_all", "liquidation_boundary",
                           "_mutate_once", "get_orders"):
                assert banned not in attrs, (name, banned)
            assert not any(s in ("cancel_all_orders", "cancel_all")
                           for s in strings), name
            # `getattr` is allowed only with a LITERAL name from this
            # closed set of shutdown/state fields -- never a computed name
            # and never anything that could reach a broker.
            for call in nodes:
                if isinstance(call, ast.Call) and getattr(
                        call.func, "id", None) == "getattr":
                    assert isinstance(call.args[1], ast.Constant), name
                    assert call.args[1].value in (
                        "session_id", "_shutdown_complete",
                        "_shutdown_last_refusal", "_dry_run"), (
                        name, call.args[1].value)


# ===========================================================================
# 2. Operator-visible behavior
# ===========================================================================

class TestOperatorWarning:

    def test_10_non_dry_run_warns_once_without_a_count(self, caplog):
        orc, _ = _orc(dry_run=False)
        with caplog.at_level("DEBUG"):
            orc.shutdown()
        hits = [r for r in caplog.records if WARNING_HEAD in r.getMessage()]
        assert len(hits) == 1 and hits[0].levelname == "WARNING"
        text = hits[0].getMessage()
        for phrase in ("Working orders may remain at the broker",
                       "may fill after shutdown",
                       "Existing positions were not closed",
                       "Check broker orders and positions separately",
                       "D8-A containment", "D8 remains OPEN"):
            assert phrase in text, phrase
        # No count, no success, and no claim that orders exist.
        assert not any(ch.isdigit() for ch in text.replace("D8-A", "")
                       .replace("D8", ""))
        for forbidden in ("Cancelled", "cancelled", "flat", "no open orders",
                          "orders remain"):
            assert forbidden not in text, forbidden
        assert "pending orders on shutdown" not in caplog.text

    def test_11_dry_run_is_described_as_non_mutating_only(self, caplog):
        orc, _ = _orc(dry_run=True)
        with caplog.at_level("DEBUG"):
            orc.shutdown()
        assert WARNING_HEAD not in caplog.text
        hits = [r for r in caplog.records if "[DRY RUN] Shutdown" in
                r.getMessage()]
        assert len(hits) == 1 and hits[0].levelname == "INFO"
        text = hits[0].getMessage()
        assert "never mutates the broker" in text
        assert "Live broker state was not checked" in text
        assert "verified" not in text

    def test_12_the_warning_is_not_buried_at_debug(self, caplog):
        orc, _ = _orc(dry_run=False)
        with caplog.at_level("WARNING"):
            orc.shutdown()
        assert WARNING_HEAD in caplog.text

    def test_13_runbook_and_faq_describe_the_containment(self):
        runbook = (REPO / "docs" / "RUNBOOK.md").read_text()
        faq = (REPO / "docs" / "FAQ.md").read_text()
        assert "Shutdown does NOT cancel orders or close positions" in runbook
        assert WARNING_HEAD in runbook
        assert "D8 remains **OPEN**" in runbook
        assert "open orders cancelled" not in runbook
        assert "triggers snapshot save + order cleanup" not in runbook
        assert "is called during graceful shutdown" not in faq
        assert "D8 remains OPEN" in faq


# ===========================================================================
# 3. Executor bulk routes refuse before any contact
# ===========================================================================

class TestExecutorRoutes:

    @pytest.mark.parametrize("route", ["cancel_all_orders", "cancel_all"])
    def test_20_the_route_touches_nothing_on_self(self, route):
        me = _Tripwire("executor")
        with pytest.raises(LegacyBulkCancellationRefused, match="D8-A"):
            getattr(OrderExecutor, route)(me)
        assert me.touched == []

    @pytest.mark.parametrize("route", ["cancel_all_orders", "cancel_all"])
    @pytest.mark.parametrize("dry_run", [False, True],
                             ids=["armed", "dry_run"])
    @pytest.mark.parametrize("paper", [True, False], ids=["paper", "live"])
    def test_21_every_mode_refuses_with_no_client_or_state_change(
            self, route, dry_run, paper):
        client = _client(answer=None)
        client.is_paper = paper
        ex = OrderExecutor(client, object(),
                           config={"broker": {"paper_trading": paper}},
                           dry_run=dry_run)
        ex._client = _Tripwire("client")
        sentinel = {"t1": "untouched"}
        ex._order_log = sentinel
        with pytest.raises(LegacyBulkCancellationRefused):
            getattr(ex, route)()
        assert ex._client.touched == []
        assert ex._order_log is sentinel and sentinel == {"t1": "untouched"}

    @pytest.mark.parametrize("route", ["cancel_all_orders", "cancel_all"])
    def test_22_revoked_authority_still_refuses(self, runtime, route):
        client = _client(answer=None)
        ex = _executor(runtime, client)
        _reconcile(ex)
        assert runtime.mutation_authority.state is (
            MutationAuthorityState.REVOKED)
        before = (client.cancel_calls, client.mutate_calls)
        with pytest.raises(LegacyBulkCancellationRefused):
            getattr(ex, route)()
        assert (client.cancel_calls, client.mutate_calls) == before

    @pytest.mark.parametrize("route", ["cancel_all_orders", "cancel_all"])
    def test_23_each_body_is_a_docstring_and_one_raise(self, route):
        tree = ast.parse(inspect.getsource(OE))
        klass = next(n for n in tree.body if isinstance(n, ast.ClassDef)
                     and n.name == "OrderExecutor")
        fn = next(f for f in klass.body if isinstance(f, ast.FunctionDef)
                  and f.name == route)
        assert len(fn.body) == 2
        assert isinstance(fn.body[1], ast.Raise)
        assert ast.unparse(fn.body[1].exc).startswith(
            "LegacyBulkCancellationRefused(")
        nodes = [n for stmt in fn.body for n in ast.walk(stmt)]
        assert {n.id for n in nodes if isinstance(n, ast.Name)} == {
            "LegacyBulkCancellationRefused"}
        assert not {n.attr for n in nodes if isinstance(n, ast.Attribute)}

    def test_24_the_refusal_is_its_own_type(self):
        assert issubclass(LegacyBulkCancellationRefused, RuntimeError)
        assert LegacyBulkCancellationRefused not in (
            OE.LegacyCancellationRefused, OE.LegacyLiquidationRefused,
            OE.DryRunMutationError)

    def test_25_no_production_caller_and_the_client_adapter_remains(self):
        found = []
        for f in sorted((REPO / "core").glob("*.py")) + [
                REPO / "main.py", REPO / "streamlit_app.py"]:
            if not f.exists() or f.name == "alpaca_client.py":
                continue
            for n in ast.walk(ast.parse(f.read_text())):
                if isinstance(n, ast.Attribute) and n.attr in (
                        "cancel_all_orders", "cancel_all"):
                    found.append((f.name, n.lineno, ast.unparse(n)))
        assert found == [], found
        from core.alpaca_client import AlpacaClient
        assert "cancel_all_orders" in vars(AlpacaClient)


# ===========================================================================
# 4. Lifecycle preserved
# ===========================================================================

class TestLifecyclePreserved:

    def test_30_a_non_quiescent_worker_still_keeps_the_runtime(self, caplog):
        from core.risk_off_worker import WorkerStopResult
        rt = MagicMock(name="runtime")
        orc, events = _orc(runtime=rt,
                           worker=_Worker(WorkerStopResult.NOT_QUIESCENT))
        with caplog.at_level("WARNING"), \
                pytest.raises(WorkerNotQuiescentError):
            orc.shutdown()
        assert not rt.close.called
        assert orc._mutation_runtime is rt
        assert orc.order_executor.touched == [] and orc.client.touched == []
        assert WARNING_HEAD in caplog.text
        assert "System offline" not in caplog.text

    def test_31_an_active_liquidation_still_prevents_release(self, caplog):
        rt = MagicMock(name="runtime")
        rt.close.side_effect = LiquidationRuntimeBusyError("in flight")
        orc, events = _orc(runtime=rt)
        with caplog.at_level("WARNING"), \
                pytest.raises(LiquidationRuntimeBusyError):
            orc.shutdown()
        assert rt.close.call_count == 1
        assert orc._mutation_runtime is rt, "the busy runtime was forgotten"
        assert orc.order_executor.touched == [] and orc.client.touched == []
        assert events == []          # snapshot/summary not reached
        assert "System offline" not in caplog.text

    def test_32_quiescent_shutdown_completes_local_cleanup(self, runtime,
                                                           caplog):
        from core.risk_off_worker import WorkerStopResult
        worker = _Worker(WorkerStopResult.QUIESCENT)
        orc, events = _orc(runtime=runtime, worker=worker)
        with caplog.at_level("WARNING"):
            orc.shutdown()
        assert worker.stops >= 1
        assert orc._mutation_runtime is None
        assert events == ["snapshot", "summary"]
        assert caplog.text.index(WARNING_HEAD) < caplog.text.index(
            "System offline")
        assert orc._shutdown_requested is True

    def test_33_double_shutdown_is_still_a_no_op(self, caplog):
        orc, events = _orc()
        orc.shutdown()
        caplog.clear()
        with caplog.at_level("WARNING"):
            orc.shutdown()
        assert events == ["snapshot", "summary"]
        assert WARNING_HEAD not in caplog.text
