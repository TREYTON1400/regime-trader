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


class _AdmissionOnlyExecutor:
    """
    Like `_Tripwire`, EVERY attribute access is recorded
    and fails -- EXCEPT the three non-mutating admission calls shutdown is
    designed to make. Those are recorded in `admission_calls`; the double
    reports a successful close, zero active flows and a completed drain.
    Broker mutators, `_client`, `submit_order` etc. still fail and are
    recorded in `touched`.
    """

    _ALLOWED = ("close_ordinary_admission", "ordinary_flows_active",
                "wait_ordinary_flows_drained")

    def __init__(self, label):
        object.__setattr__(self, "_label", label)
        object.__setattr__(self, "touched", [])
        object.__setattr__(self, "admission_calls", [])

    def __getattribute__(self, name):
        if name in ("_label", "touched", "admission_calls", "__class__",
                    "_ALLOWED"):
            return object.__getattribute__(self, name)
        if name in object.__getattribute__(self, "_ALLOWED"):
            calls = object.__getattribute__(self, "admission_calls")

            def call(*a):
                calls.append(name)
                if name == "ordinary_flows_active":
                    return 0
                if name == "wait_ordinary_flows_drained":
                    return True
                return None
            return call
        object.__getattribute__(self, "touched").append(name)
        raise AssertionError("%s touched: %s"
                             % (object.__getattribute__(self, "_label"), name))


def _admission_calls_ok(executor):
    """close at most once ever, first; nothing but the 3 calls."""
    calls = getattr(executor, "admission_calls", [])
    return (calls.count("close_ordinary_admission") <= 1
            and set(calls) <= {"close_ordinary_admission",
                               "ordinary_flows_active",
                               "wait_ordinary_flows_drained"}
            and (not calls or calls[0] == "close_ordinary_admission"))


def _count_warning_path(orc):
    """count REAL executions of the warning path (observer: record,
    then call the real bound method)."""
    calls = []
    real = orc._warn_no_shutdown_cancellation

    def counted():
        calls.append(1)
        return real()
    orc._warn_no_shutdown_cancellation = counted
    return calls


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
                          else _AdmissionOnlyExecutor("executor"))
    orc._mutation_runtime = runtime
    if worker is not None:
        orc._risk_worker = worker
    orc._save_snapshot = lambda: events.append("snapshot")
    orc._print_session_summary = lambda: events.append("summary")
    return orc, events


# ===========================================================================
# Row 21 / test_04 (owner-authorized exact amendment): the shutdown closure's
# executor census. Derived from the AST -- no hand-listed reader set.
# ===========================================================================

#: method -> EXACT set of executor attributes it may load (call OR reference).
EXECUTOR_READER_MAP = {
    "_close_ordinary_admission_step1": frozenset({"close_ordinary_admission"}),
    "_d8_capable": frozenset(),
    "_d8_run_targets": frozenset({"run_d8_attempt"}),
    "_operator_hold_reason": frozenset({"ordinary_flows_active",
                                        "wait_ordinary_flows_drained"}),
    "_run_d8_pass_once": frozenset({"ordinary_flows_active"}),
    "operator_hold_report": frozenset({"ordinary_flows_active"}),
}


def _shutdown_reach(klass):
    methods = {f.name: f for f in klass.body if isinstance(f, ast.FunctionDef)}
    reach, todo = set(), ["shutdown", "complete_shutdown"]
    while todo:
        m = todo.pop()
        if m in reach or m not in methods:
            continue
        reach.add(m)
        for node in ast.walk(methods[m]):
            if (isinstance(node, ast.Attribute)
                    and isinstance(node.value, ast.Name)
                    and node.value.id == "self" and node.attr in methods):
                todo.append(node.attr)
    return methods, reach


def _executor_uses(fn):
    """(is_reader, loaded executor attributes) for one method. A reader names
    `order_executor` or holds an `executor` parameter; executor-bound names
    propagate through aliases, so `x = executor; x.m()` is still seen."""
    params = {a.arg for a in fn.args.args + fn.args.kwonlyargs}
    names_it = any((isinstance(n, ast.Constant) and n.value == "order_executor")
                   or (isinstance(n, ast.Attribute) and n.attr == "order_executor")
                   for n in ast.walk(fn))
    bound = {p for p in params if p == "executor"}
    changed = True
    while changed:
        changed = False
        for n in ast.walk(fn):
            if isinstance(n, ast.Assign):
                v = n.value
                hit = ("'order_executor'" in ast.unparse(v)
                       and not isinstance(v, ast.Attribute)) or (
                    isinstance(v, ast.Name) and v.id in bound)
                if hit:
                    for t in n.targets:
                        if isinstance(t, ast.Name) and t.id not in bound:
                            bound.add(t.id)
                            changed = True

    def is_executor(expr):
        if isinstance(expr, ast.Name):
            return expr.id in bound
        return (isinstance(expr, ast.Call)
                and "'order_executor'" in ast.unparse(expr))
    uses = {n.attr for n in ast.walk(fn)
            if isinstance(n, ast.Attribute) and isinstance(n.ctx, ast.Load)
            and is_executor(n.value)}
    return (names_it or bool(bound)), frozenset(uses)


def _executor_census_violations(tree):
    klass = next(n for n in tree.body if isinstance(n, ast.ClassDef)
                 and n.name == "Orchestrator")
    methods, reach = _shutdown_reach(klass)
    readers = {}
    for name in sorted(reach):
        is_reader, uses = _executor_uses(methods[name])
        if is_reader or uses:
            readers[name] = uses
    violations = []
    if readers != EXECUTOR_READER_MAP:
        violations.append(("reader map", sorted(
            (k, sorted(v)) for k, v in readers.items())))
    missing = set(EXECUTOR_READER_MAP) - reach
    if missing:
        violations.append(("reachability miss", sorted(missing)))
    for name in sorted(reach):
        if name != "_d8_run_targets" and any(
                isinstance(n, ast.Attribute) and n.attr == "run_d8_attempt"
                for n in ast.walk(methods[name])):
            violations.append(("run_d8_attempt outside _d8_run_targets", name))
    return violations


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
        # exactly one close, then one quiescence read.
        assert orc.order_executor.admission_calls == [
            "close_ordinary_admission", "ordinary_flows_active"]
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
        # D-8A REPLACEMENT (decision report): this runtime is D8-capable, so
        # the legacy warning is suppressed and the D8 report states the
        # facts -- refused (authority revoked) and, here, no epoch -- with
        # no examination, no broker observation and no success claim.
        assert WARNING_HEAD not in caplog.text
        d8 = [r.getMessage() for r in caplog.records
              if r.getMessage().startswith("D8 SHUTDOWN REPORT:")]
        assert len(d8) == 1, d8
        assert "state=P7 ABORTED" in d8[0]
        assert "D8 not run: authority_revoked_before_pass" in d8[0]
        assert "no order examined; broker state not observed" in d8[0]
        for claim in ("Cancelled", "cancelled", "termination cancels",
                      "restart cancels", "debt discharged"):
            assert claim not in caplog.text, claim
        journal = tmp_path / "mj" / "paper" / "journal.jsonl"
        resumed = resume_journal(path=str(journal), mode=JournalMode.PAPER,
                                 account_id=ACCOUNT)
        try:
            assert len(resumed.result.cancel_reconciliation) == 1
            assert resumed.result.mutation_reconciliation_required is True
        finally:
            resumed.writer.close()

    @staticmethod
    def _mutated(prepend, method):
        """The REAL orchestrator AST with `prepend` statements inserted at
        the top of `method` (a scratch tree, never written to disk)."""
        tree = ast.parse(inspect.getsource(ORC))
        klass = next(n for n in tree.body if isinstance(n, ast.ClassDef)
                     and n.name == "Orchestrator")
        fn = next(f for f in klass.body if isinstance(f, ast.FunctionDef)
                  and f.name == method)
        fn.body[0:0] = ast.parse(prepend).body
        return tree

    @pytest.mark.parametrize("case,method,prepend,expect", [
        ("extra reader", "_log_d8_report",
         "_x = self.__dict__.get('order_executor')", "reader map"),
        ("extra mutator call", "_operator_hold_reason",
         "self.__dict__.get('order_executor').submit_order(None)",
         "reader map"),
        ("call from _d8_capable", "_d8_capable",
         "self.__dict__.get('order_executor').ordinary_flows_active()",
         "reader map"),
        ("run_d8_attempt in an ordinary flow", "_run_d8_pass_once",
         "self.__dict__.get('order_executor').run_d8_attempt(1, 2, 3)",
         "run_d8_attempt outside _d8_run_targets"),
        ("run_d8_attempt via a non-executor name", "_d8_stop",
         "coord.run_d8_attempt(1, 2, 3)",
         "run_d8_attempt outside _d8_run_targets"),
        ("alias laundering", "_d8_run_targets",
         "ex2 = executor\nex2.ordinary_flows_active()", "reader map"),
        ("extra use in _d8_run_targets", "_d8_run_targets",
         "executor.wait_ordinary_flows_drained(1)", "reader map"),
    ])
    def test_04b_executor_census_negative_controls(self, case, method,
                                                   prepend, expect):
        # passing control: the unmodified source is exact
        assert _executor_census_violations(
            ast.parse(inspect.getsource(ORC))) == []
        found = [v[0] for v in _executor_census_violations(
            self._mutated(prepend, method))]
        assert expect in found, (case, found)

    def test_04c_a_new_reachable_reader_is_detected_not_hand_listed(self):
        tree = ast.parse(inspect.getsource(ORC))
        klass = next(n for n in tree.body if isinstance(n, ast.ClassDef)
                     and n.name == "Orchestrator")
        klass.body.append(ast.parse(
            "def _rogue(self):\n"
            "    return self.__dict__.get('order_executor')\n").body[0])
        assert _executor_census_violations(tree) == []   # unreachable: out
        shutdown = next(f for f in klass.body if isinstance(f, ast.FunctionDef)
                        and f.name == "shutdown")
        shutdown.body[0:0] = ast.parse("self._rogue()").body
        assert [v[0] for v in _executor_census_violations(tree)] == [
            "reader map"]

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
        # EFFECTIVE coverage. Every Orchestrator method
        # reachable from shutdown/complete_shutdown through `self.<method>`
        # (call, bound reference or lambda) is inspected -- not a hand list.
        methods = {f.name: f for f in klass.body
                   if isinstance(f, ast.FunctionDef)}
        reach, todo = set(), ["shutdown", "complete_shutdown"]
        while todo:
            m = todo.pop()
            if m in reach or m not in methods:
                continue
            reach.add(m)
            for node in ast.walk(methods[m]):
                if (isinstance(node, ast.Attribute)
                        and isinstance(node.value, ast.Name)
                        and node.value.id == "self"
                        and node.attr in methods):
                    todo.append(node.attr)
        assert {"shutdown", "_warn_no_shutdown_cancellation"} <= reach
        # ROW 21 (owner-authorized exact amendment): the executor reader set
        # and per-method use map are EXACT (call or reference), derived from
        # the AST over the reachable closure -- see EXECUTOR_READER_MAP and
        # test_04b for the negative controls.
        assert _executor_census_violations(tree) == [], \
            _executor_census_violations(tree)
        executor_calls = set().union(*EXECUTOR_READER_MAP.values())
        assert executor_calls == {"close_ordinary_admission",
                                  "ordinary_flows_active",
                                  "wait_ordinary_flows_drained",
                                  "run_d8_attempt"}
        for name in sorted(reach):
            fn = methods[name]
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
                        "_shutdown_last_refusal", "_dry_run",
                        # HEAD helpers now inspected (local state):
                        "_mutation_runtime", "_risk_worker",
                        "weekly_start_equity",
                        # authority capability/state reads only:
                        "mutation_authority", "state", "value",
                        # FULL D8 (row 21): the exact-type coordinator read.
                        "d8_coordinator"), (
                        name, call.args[1].value)
            # No reachable method names an executor MUTATOR at all (the
            # exact map above already confines run_d8_attempt to
            # _d8_run_targets and every other executor use).
            assert not (attrs & {"submit_order", "_protected_cancel",
                                 "_protected_submit",
                                 "_protected_initial_submit",
                                 # F12 S4: the inactive reduction route.
                                 "submit_reduction"}), (name, attrs)


# ===========================================================================
# 2. Operator-visible behavior
# ===========================================================================

class TestOperatorWarning:

    def test_10_non_dry_run_warns_once_without_a_count(self, caplog):
        orc, _ = _orc(dry_run=False)
        warned = _count_warning_path(orc)
        with caplog.at_level("DEBUG"):
            state = orc.shutdown()
        # the warning path RAN once, in a shutdown that COMPLETED
        # (a hold that merely logged it no longer passes).
        assert warned == [1]
        assert state is ORC.ShutdownState.COMPLETE
        assert orc.operator_hold_report() is None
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
        warned = _count_warning_path(orc)
        with caplog.at_level("DEBUG"):
            state = orc.shutdown()
        assert warned == [1]
        assert state is ORC.ShutdownState.COMPLETE
        assert orc.operator_hold_report() is None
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
        warned = _count_warning_path(orc)
        with caplog.at_level("WARNING"):
            state = orc.shutdown()
        assert warned == [1]
        assert state is ORC.ShutdownState.COMPLETE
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
        # PROPOSAL PR-6: the MagicMock runtime is not D8-capable (exact
        # coordinator type), so the legacy warning is the accurate one.
        from core.d8_shutdown import D8PassPhase
        assert orc.__dict__.get("_d8_pass_state") in (
            None, D8PassPhase.P6_NOT_APPLICABLE)
        assert "D8 deferred" not in caplog.text
        assert WARNING_HEAD in caplog.text
        assert "System offline" not in caplog.text

    def test_31_an_active_liquidation_still_prevents_release(
            self, tmp_path, caplog, monkeypatch):
        # REPLACEMENT (owner-approved test contract). HEAD used a MagicMock
        # runtime whose close() raised busy -- under the approved drain that
        # never exercises an active scope. Here: a REAL runtime with a REAL
        # admitted liquidation in flight; release is prevented WITHOUT even
        # attempting close(), and the hold is asserted directly.
        import threading
        import core.mutation_journal as J
        from core.liquidation_boundary import LiquidationAdmissionClosedError
        from tests.test_liquidation_boundary import FakeClient, build, cap
        monkeypatch.setattr(ORC, "SHUTDOWN_DRAIN_BUDGET_SECONDS", 0.3)
        entered, release = threading.Event(), threading.Event()

        def on_call():
            entered.set()
            assert release.wait(10.0)
        client = FakeClient(on_call=on_call)
        rt, _ = build(tmp_path, client=client)
        real_close = rt.close
        closes = []

        def close():
            closes.append(1)
            return real_close()
        rt.close = close
        c = cap(rt)
        t = threading.Thread(
            target=lambda: rt.liquidation_boundary.execute(capability=c))
        t.start()
        try:
            assert entered.wait(10.0)
            assert rt.liquidation_scopes_active() == 1
            orc, events = _orc(runtime=rt)
            with caplog.at_level("WARNING"):
                state = orc.shutdown()
            assert state is ORC.ShutdownState.OPERATOR_HOLD     # DIRECT
            rep = orc.operator_hold_report()
            assert rep["reason"] == "liquidation_drain_budget_expired"
            assert rep["liquidation_active_at_expiry"] == 1
            assert rep["runtime_owned"] is True
            assert closes == []          # release not even attempted
            assert orc._mutation_runtime is rt, "the busy runtime was forgotten"
            assert rt.session.writer.state is J.WriterState.READY
            assert orc.order_executor.touched == [] and orc.client.touched == []
            assert events == []          # snapshot/summary not reached
            assert "System offline" not in caplog.text
            with pytest.raises(LiquidationAdmissionClosedError):
                rt.liquidation_boundary.execute(capability=cap(rt))
            assert client.calls == 1
        finally:
            release.set()
            t.join(10.0)
            if not rt._closed:
                real_close()             # test cleanup only, after asserts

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
        # D-8A REPLACEMENT: a REAL D8-capable runtime -> the D8 report
        # (here P7, no epoch opened) precedes "System offline"; the legacy
        # warning is suppressed; zero mutation (the executor double only
        # admits/drains and trips on anything else).
        from core.d8_shutdown import D8PassPhase
        assert WARNING_HEAD not in caplog.text
        assert orc._d8_pass_state is D8PassPhase.P7_ABORTED
        assert caplog.text.index("D8 SHUTDOWN REPORT: state=P7 ABORTED") < \
            caplog.text.index("System offline")
        assert "no order examined; broker state not observed" in caplog.text
        assert orc._shutdown_requested is True
        # ...and the NON-D8 path (no runtime) keeps the warning, only.
        caplog.clear()
        worker2 = _Worker(WorkerStopResult.QUIESCENT)
        orc2, _ = _orc(runtime=None, worker=worker2)
        with caplog.at_level("WARNING"):
            orc2.shutdown()
        assert caplog.text.index(WARNING_HEAD) < caplog.text.index(
            "System offline")
        assert "D8 SHUTDOWN REPORT: state=P3" not in caplog.text
        assert orc2._d8_pass_state is D8PassPhase.P6_NOT_APPLICABLE

    def test_33_double_shutdown_is_still_a_no_op(self, caplog):
        orc, events = _orc()
        orc.shutdown()
        caplog.clear()
        with caplog.at_level("WARNING"):
            orc.shutdown()
        assert events == ["snapshot", "summary"]
        assert WARNING_HEAD not in caplog.text


# ===========================================================================
# Owner-approved test contract: the hold is asserted DIRECTLY, and the
# hold text states the ACTUAL local ownership.
# ===========================================================================

def _hold_messages(caplog):
    return [r.getMessage() for r in caplog.records
            if r.getMessage().startswith("SHUTDOWN OPERATOR HOLD")]


class TestHoldAssertedDirectly:

    def test_40_head_tripwire_executor_holds_directly_without_a_runtime(
            self, caplog):
        orc, events = _orc(dry_run=False, executor=_Tripwire("executor"))
        warned = _count_warning_path(orc)
        with caplog.at_level("WARNING"):
            state = orc.shutdown()
        touched_by_shutdown = list(orc.order_executor.touched)
        assert state is ORC.ShutdownState.OPERATOR_HOLD
        assert orc.shutdown_state is ORC.ShutdownState.OPERATOR_HOLD
        assert touched_by_shutdown == ["close_ordinary_admission"]
        assert orc.client.touched == []
        rep = orc.operator_hold_report()
        assert rep["reason"] == "closure_unproven"
        assert rep["closure"]["phase"] == "access"
        assert rep["closure"]["exception"] == "AssertionError"
        assert rep["closure"]["authority"] == "no_runtime_authority"
        assert rep["runtime_owned"] is False
        assert warned == [1]          # local teardown ran once, then HOLD
        assert events == []
        assert "System offline" not in caplog.text
        assert orc.cleanup_confirmed() is False
        assert orc.shutdown() is ORC.ShutdownState.OPERATOR_HOLD  # terminal
        assert warned == [1]          # the held process re-attempts nothing
        msgs = _hold_messages(caplog)
        assert len(msgs) == 1
        assert ORC.Orchestrator.HOLD_OWNERSHIP_ABSENT in msgs[0]
        assert "remain OWNED" not in msgs[0]

    def test_41_hold_with_a_runtime_states_retained_ownership(
            self, runtime, caplog):
        orc, events = _orc(dry_run=False, executor=_Tripwire("executor"),
                           runtime=runtime)
        with caplog.at_level("WARNING"):
            state = orc.shutdown()
        assert state is ORC.ShutdownState.OPERATOR_HOLD
        rep = orc.operator_hold_report()
        assert rep["reason"] == "closure_unproven"
        assert rep["runtime_owned"] is True and rep["runtime_retained"] is True
        assert rep["closure"]["authority"] == "revoked"
        assert orc._mutation_runtime is runtime and runtime._closed is False
        assert events == []
        msgs = _hold_messages(caplog)
        assert len(msgs) == 1
        assert ORC.Orchestrator.HOLD_OWNERSHIP_RETAINED in msgs[0]
        assert ORC.Orchestrator.HOLD_OWNERSHIP_ABSENT not in msgs[0]
