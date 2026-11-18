"""
tests/test_risk_off_integration.py -- circuit-breaker L1 production wiring.

Pins, offline and without starting the full live loop:

  * the Orchestrator builds exactly ONE RiskOffWorker, over the SAME verified
    journal session the mutation runtime owns, with a NARROW exact-equity
    reader (never the client's bound `get_account`);
  * the worker is the SOLE production CircuitBreaker evaluator -- neither
    the Orchestrator bar path nor the PositionTracker fill path evaluates;
  * a fill nudges the worker once, never evaluates, and a failing nudge is
    contained;
  * start/stop ordering: built before the tracker stream starts, started
    last, stopped before the mutation runtime (journal) closes;
  * a breaker trip halts the SHARED breaker and triggers NO liquidation --
    the retired bar-thread `close_all_positions` has no replacement yet.

L1 IS AN INTERMEDIATE, UNSHIPPABLE SLICE: a trip halts new strategy
exposure but nothing liquidates until the protected liquidation path lands.
"""
import ast
import asyncio
import datetime as dt
import inspect
import os
import pathlib
import threading
import time
import types
from unittest.mock import MagicMock

import pytest

import core.mutation_journal as J
from core.mutation_journal_session import open_journal_session
from core.orchestrator import (
    Orchestrator,
    ShutdownState,
    WorkerNotQuiescentError,
    _AccountEquity,
    _exact_equity_reader,
    _risk_nudge_for,
)
from core.position_tracker import PositionTracker
from core.risk_manager import CircuitBreaker, CircuitBreakerStatus
from core.risk_off_worker import (
    EphemeralBaselineStore,
    JournalBaselineStore,
    RiskEvaluationOutcome,
    RiskOffWorker,
    WorkerStopResult,
    baseline_store_for,
)

from core.risk_trip_coordinator import (
    EphemeralTripStore,
    RiskTripCoordinator,
    trip_store_for,
)

REPO = pathlib.Path(__file__).resolve().parent.parent
TEST_FINGERPRINT = "0123456789abcdef0123456789abcdef"


def acceptor_for(cb):
    """A narrow trip acceptor over an in-memory coordinator for *cb*."""
    coordinator = RiskTripCoordinator(
        circuit_breaker=cb,
        store=EphemeralTripStore(fingerprint=TEST_FINGERPRINT,
                                 mode=J.JournalMode.PAPER))
    return lambda: coordinator.accept_pending_trip()
ACCOUNT = "acct-risk-integration-0001"
WED_10ET = dt.datetime(2026, 9, 23, 14, 0, tzinfo=dt.timezone.utc)
RISK_CFG = {"risk": {"daily_dd_reduce": 0.02, "daily_dd_halt": 0.03,
                     "weekly_dd_reduce": 0.05, "weekly_dd_halt": 0.07,
                     "max_dd_from_peak": 0.10}}


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    import socket

    def _boom(*a, **k):
        raise AssertionError("network access attempted")
    monkeypatch.setattr(socket, "create_connection", _boom)


@pytest.fixture(autouse=True)
def _reap_worker_threads(monkeypatch):
    """
    TEST HYGIENE, NOT A CONTRACT. A worker whose loop fails to exit after
    stop() -- a mutant, or a broken test -- would otherwise keep spinning for
    the rest of the session and starve every later test into a timeout. The
    stop contract itself is asserted by the lifecycle tests; this only reaps
    leftovers so a failure stays a bounded failure.
    """
    started = []
    real_start = RiskOffWorker.start

    def start(self):
        started.append(self)
        return real_start(self)
    monkeypatch.setattr(RiskOffWorker, "start", start)
    yield
    for w in started:
        w._stop.set()
        w._wake.set()
        if w._thread is not None:
            w._thread.join(2)


@pytest.fixture
def session(tmp_path):
    s = open_journal_session(
        mode=J.JournalMode.PAPER, account_id=ACCOUNT, base=str(tmp_path),
        path=os.path.join(str(tmp_path), "mj", "paper", "journal.jsonl"),
        allow_create=True)
    yield s
    s.close()


class FakeClient:
    """Only a read. Any other attribute access is a firewall breach."""

    def __init__(self, *equities):
        self._equities = list(equities)
        self.reads = 0

    def get_account(self):
        self.reads += 1
        value = self._equities.pop(0) if len(self._equities) > 1 \
            else self._equities[0]
        return types.SimpleNamespace(equity=value)


def bare_orchestrator(tmp_path, session, *, client=None, dry_run=False):
    orc = object.__new__(Orchestrator)
    orc._dry_run = dry_run
    orc._mutation_runtime = types.SimpleNamespace(session=session,
                                                  close=MagicMock())
    orc.client = client if client is not None else FakeClient(100.0)
    orc.circuit_breaker = CircuitBreaker(
        RISK_CFG, lock_file_path=str(tmp_path / "lock"))
    orc._regime_label_cell = [""]
    orc._risk_worker = None
    orc._risk_trip_coordinator = orc._build_risk_trip_coordinator(
        RiskTripCoordinator, trip_store_for)
    return orc


def _orchestrator_tree():
    return ast.parse((REPO / "core" / "orchestrator.py").read_text())


def _method(tree, name):
    klass = next(n for n in tree.body if isinstance(n, ast.ClassDef)
                 and n.name == "Orchestrator")
    return next(f for f in klass.body if isinstance(f, ast.FunctionDef)
                and f.name == name)


# ---------------------------------------------------------------------------
# Construction and the narrow reader
# ---------------------------------------------------------------------------

class TestWorkerConstruction:

    def test_builds_one_worker_over_the_runtime_session(self, tmp_path,
                                                        session):
        orc = bare_orchestrator(tmp_path, session)
        w = orc._build_risk_worker(RiskOffWorker, baseline_store_for)
        assert isinstance(w, RiskOffWorker)
        assert isinstance(w._store, JournalBaselineStore)
        assert w._store._writer is session.writer, "same journal writer"
        assert w._breaker is orc.circuit_breaker, "the SHARED breaker"

    def test_dry_run_uses_ephemeral_store(self, tmp_path, session):
        orc = bare_orchestrator(tmp_path, session, dry_run=True)
        w = orc._build_risk_worker(RiskOffWorker, baseline_store_for)
        assert isinstance(w._store, EphemeralBaselineStore)

    def test_worker_gets_a_narrow_reader_not_a_bound_method(self, tmp_path,
                                                            session):
        client = FakeClient(123.0)
        orc = bare_orchestrator(tmp_path, session, client=client)
        w = orc._build_risk_worker(RiskOffWorker, baseline_store_for)
        reader = w._read_account
        assert getattr(reader, "__self__", None) is None
        value = reader()
        assert isinstance(value, _AccountEquity) and value.equity == 123.0
        assert client.reads == 1

    def test_worker_holds_no_client_executor_or_orchestrator(self, tmp_path,
                                                             session):
        client = FakeClient(100.0)
        orc = bare_orchestrator(tmp_path, session, client=client)
        orc.order_executor = MagicMock(name="OrderExecutor")
        w = orc._build_risk_worker(RiskOffWorker, baseline_store_for)
        for value in vars(w).values():
            assert value is not client
            assert value is not orc
            assert value is not orc.order_executor
            assert getattr(value, "__self__", None) not in (client, orc)

    def test_reader_uses_exact_account_equity_not_tracker_cache(self):
        client = FakeClient(97.5)
        read = _exact_equity_reader(client)
        assert read() == _AccountEquity(97.5)
        tree = ast.parse(inspect.getsource(_exact_equity_reader))
        attrs = {n.attr for n in ast.walk(tree)
                 if isinstance(n, ast.Attribute)}
        assert "get_account" in attrs
        assert not attrs & {"get_portfolio_value", "tracker", "_equity",
                            "snapshot", "get_snapshot"}

    def test_orchestrator_passes_the_narrow_reader(self):
        fn = _method(_orchestrator_tree(), "_build_risk_worker")
        call = next(n for n in ast.walk(fn) if isinstance(n, ast.Call)
                    and any(k.arg == "account_reader" for k in n.keywords))
        reader = next(k.value for k in call.keywords
                      if k.arg == "account_reader")
        assert isinstance(reader, ast.Call) and \
            ast.unparse(reader.func) == "_exact_equity_reader"

    def test_no_runtime_fails_closed(self, tmp_path, session):
        orc = bare_orchestrator(tmp_path, session)
        orc._mutation_runtime = None
        with pytest.raises(RuntimeError, match="no mutation runtime"):
            orc._build_risk_worker(RiskOffWorker, baseline_store_for)

    def test_construction_failure_fails_closed(self, tmp_path, session):
        orc = bare_orchestrator(tmp_path, session)

        def boom(*_a, **_k):
            raise OSError("no store")
        with pytest.raises(RuntimeError, match="could not be constructed"):
            orc._build_risk_worker(RiskOffWorker, boom)


# ---------------------------------------------------------------------------
# Lifecycle ordering
# ---------------------------------------------------------------------------

def _stmt_index(fn, predicate):
    for i, node in enumerate(ast.walk(fn)):
        if predicate(node):
            return getattr(node, "lineno", i)
    return None


class TestLifecycleOrdering:

    def test_exactly_one_build_and_one_start_in_production(self):
        tree = _orchestrator_tree()
        builds = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
                  and isinstance(n.func, ast.Attribute)
                  and n.func.attr == "_build_risk_worker"]
        starts = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
                  and ast.unparse(n.func) == "self._risk_worker.start"]
        assert len(builds) == 1 and len(starts) == 1
        ctor = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
                and ast.unparse(n.func) in ("RiskOffWorker", "worker_cls")]
        assert len(ctor) == 1, "one construction site"

    def test_built_before_tracker_stream_started_last(self):
        fn = _method(_orchestrator_tree(), "_startup_components")
        src_lines = ast.unparse(fn).splitlines()

        def line_of(text):
            return next(i for i, l in enumerate(src_lines) if text in l)
        i_cb = line_of("self.circuit_breaker = CircuitBreaker(")
        i_build = line_of("self._build_risk_worker(")
        i_tracker = line_of("self.tracker = PositionTracker(")
        i_tstart = line_of("self.tracker.start()")
        i_restore = line_of("self._restore_snapshot()")
        i_wstart = line_of("self._risk_worker.start()")
        assert i_cb < i_build < i_tracker < i_tstart < i_restore < i_wstart

    def test_start_failure_is_a_startup_failure(self):
        fn = _method(_orchestrator_tree(), "_startup_components")
        tries = [n for n in ast.walk(fn) if isinstance(n, ast.Try)
                 and "self._risk_worker.start()" in ast.unparse(n.body)]
        assert len(tries) == 1
        handler = tries[0].handlers[0]
        assert any(isinstance(n, ast.Raise) and "RuntimeError" in
                   ast.unparse(n) for n in ast.walk(handler))

    def test_worker_stops_before_the_journal_closes(self, tmp_path, session):
        orc = bare_orchestrator(tmp_path, session)
        order = []
        orc._risk_worker = MagicMock()
        orc._risk_worker.stop.side_effect = \
            lambda timeout: (order.append("stop"),
                             WorkerStopResult.QUIESCENT)[1]
        orc._mutation_runtime.close.side_effect = \
            lambda: order.append("close")
        orc._release_mutation_runtime()
        assert order == ["stop", "close"]

    def test_shutdown_stops_worker_after_tracker_before_runtime(self):
        """
        G2-L C2 (owner-authorized). BEHAVIOURAL, through the REAL
        `Orchestrator.shutdown()` and its helpers (`_local_teardown`,
        `_stop_risk_worker`, `_release_mutation_runtime`), not a source-text
        pin: the tracker stops, then the risk-off worker, then the runtime
        closes -- exactly once -- and shutdown completes. Live-worker and
        busy-liquidation release refusals stay covered by their own nodes.
        """
        order = []
        orc = object.__new__(Orchestrator)
        orc._shutdown_requested = False
        orc._dry_run = False
        orc.session_id = "ordering"
        orc.dashboard = None
        orc.market_data = None
        orc.client = None
        orc.tracker = types.SimpleNamespace(
            stop=lambda: order.append("tracker.stop"))

        class _Worker:
            def stop(self_inner, timeout):
                order.append("worker.stop")
                return WorkerStopResult.QUIESCENT

        class _Exec:
            def close_ordinary_admission(self_inner):
                order.append("ordinary_admission.close")

            def ordinary_flows_active(self_inner):
                return 0

        class _Runtime:
            def close_liquidation_admission_for_shutdown(self_inner):
                order.append("liquidation_admission.close")
                return 0

            def liquidation_scopes_active(self_inner):
                return 0

            def close(self_inner):
                order.append("runtime.close")

        orc._risk_worker = _Worker()
        orc.order_executor = _Exec()
        orc._mutation_runtime = _Runtime()
        orc._save_snapshot = lambda: order.append("snapshot")
        orc._print_session_summary = lambda: order.append("summary")
        assert orc.shutdown() is ShutdownState.COMPLETE
        assert order.index("tracker.stop") < order.index("worker.stop") \
            < order.index("runtime.close")
        assert order.count("tracker.stop") == 1
        assert order.count("runtime.close") == 1
        assert order.index("runtime.close") < order.index("snapshot")
        assert orc._mutation_runtime is None

    def test_stop_is_safe_before_build_and_repeatable(self, tmp_path,
                                                      session):
        orc = bare_orchestrator(tmp_path, session)
        orc._stop_risk_worker()                       # nothing built
        orc._risk_worker = orc._build_risk_worker(RiskOffWorker,
                                                  baseline_store_for)
        orc._risk_worker.start()
        orc._stop_risk_worker()
        orc._stop_risk_worker()
        assert not orc._risk_worker.is_running

    def test_real_worker_lifecycle_no_thread_leak(self, tmp_path, session):
        orc = bare_orchestrator(tmp_path, session)
        w = orc._build_risk_worker(RiskOffWorker, baseline_store_for)
        before = threading.active_count()
        w.start()
        assert w.is_running
        orc._risk_worker = w
        orc._release_mutation_runtime()
        assert not w.is_running
        assert threading.active_count() <= before


# ---------------------------------------------------------------------------
# Sole evaluator
# ---------------------------------------------------------------------------

class TestSoleEvaluator:

    def _evaluate_callers(self):
        callers = {}
        for f in sorted((REPO / "core").glob("*.py")):
            tree = ast.parse(f.read_text())
            for n in ast.walk(tree):
                if isinstance(n, ast.Call) and isinstance(
                        n.func, ast.Attribute) and n.func.attr == "evaluate":
                    callers.setdefault(f.name, []).append(
                        ast.unparse(n.func))
        return callers

    def test_only_the_risk_off_worker_evaluates_the_breaker(self):
        callers = self._evaluate_callers()
        assert set(callers) == {"risk_off_worker.py"}, callers
        assert callers["risk_off_worker.py"] == ["self._breaker.evaluate"]

    def test_orchestrator_and_tracker_do_not_evaluate(self):
        for name in ("orchestrator.py", "position_tracker.py"):
            tree = ast.parse((REPO / "core" / name).read_text())
            assert not [n for n in ast.walk(tree)
                        if isinstance(n, ast.Call)
                        and isinstance(n.func, ast.Attribute)
                        and n.func.attr == "evaluate"], name

    def test_census_is_not_vacuous(self):
        probe = ast.parse("self.circuit_breaker.evaluate(1, 2, 3)")
        assert [n for n in ast.walk(probe) if isinstance(n, ast.Call)
                and n.func.attr == "evaluate"]


# ---------------------------------------------------------------------------
# Tracker fill nudge
# ---------------------------------------------------------------------------

def _fill(symbol="SPY"):
    order = types.SimpleNamespace(symbol=symbol, side="buy", id="o-1",
                                  client_order_id="c-1", qty="10")
    return types.SimpleNamespace(event="fill", order=order, price="100",
                                 position_qty="10", qty="10")


class TestTrackerNudge:

    def _tracker(self, nudge):
        return PositionTracker(MagicMock(name="client"), risk_nudge=nudge,
                               logger=MagicMock())

    def test_one_fill_one_nudge(self):
        calls = []
        t = self._tracker(lambda: calls.append(1))
        asyncio.run(t._on_trade_update(_fill()))
        assert calls == [1]

    def test_non_fill_events_do_not_nudge(self):
        calls = []
        t = self._tracker(lambda: calls.append(1))
        asyncio.run(t._on_trade_update(types.SimpleNamespace(event="new")))
        assert calls == []

    def test_failing_nudge_is_contained(self):
        def boom():
            raise RuntimeError("worker gone")
        t = self._tracker(boom)
        asyncio.run(t._on_trade_update(_fill()))   # must not raise

    def test_tracker_holds_only_the_nudge_callable(self):
        worker = MagicMock(name="worker")
        nudge = _risk_nudge_for(worker)
        assert getattr(nudge, "__self__", None) is None
        nudge()
        worker.nudge.assert_called_once_with()
        assert worker.method_calls == [("nudge", (), {})]

    def test_tracker_has_no_breaker_or_worker_reference(self):
        src = (REPO / "core" / "position_tracker.py").read_text()
        tree = ast.parse(src)
        names = {n.attr for n in ast.walk(tree)
                 if isinstance(n, ast.Attribute)}
        assert "_circuit_breaker" not in names
        assert "evaluate" not in names
        assert not any(isinstance(n, ast.ImportFrom) and n.module
                       and "risk_off_worker" in n.module
                       for n in ast.walk(tree))

    def test_nudge_is_non_blocking_during_evaluation(self, tmp_path):
        entered, release = threading.Event(), threading.Event()

        def slow_read():
            entered.set()
            release.wait(5)
            return _AccountEquity(100.0)

        cb = CircuitBreaker(RISK_CFG, lock_file_path=str(tmp_path / "lock"))
        w = RiskOffWorker(
            account_reader=slow_read,
            baseline_store=EphemeralBaselineStore(),
            circuit_breaker=cb, trip_acceptor=acceptor_for(cb),
            clock=lambda: WED_10ET)
        t = PositionTracker(MagicMock(), risk_nudge=_risk_nudge_for(w),
                            logger=MagicMock())
        runner = threading.Thread(target=w.run_once)
        runner.start()
        try:
            assert entered.wait(5)
            started = time.monotonic()
            asyncio.run(t._on_trade_update(_fill()))
            assert time.monotonic() - started < 0.5
            assert w.nudge_pending
        finally:
            release.set()
            runner.join(5)

    def test_late_nudge_after_stop_does_not_resurrect(self, tmp_path):
        cb = CircuitBreaker(RISK_CFG, lock_file_path=str(tmp_path / "lock"))
        w = RiskOffWorker(
            account_reader=lambda: _AccountEquity(100.0),
            baseline_store=EphemeralBaselineStore(),
            circuit_breaker=cb, trip_acceptor=acceptor_for(cb),
            clock=lambda: WED_10ET, interval=0.05, nudge_min_spacing=0.01)
        w.start()
        w.stop()
        t = PositionTracker(MagicMock(), risk_nudge=_risk_nudge_for(w),
                            logger=MagicMock())
        for _ in range(100):
            asyncio.run(t._on_trade_update(_fill()))
        assert not w.is_running
        assert isinstance(w._nudge_pending, bool)


# ---------------------------------------------------------------------------
# Trip semantics in L1
# ---------------------------------------------------------------------------

class TestL1Trip:

    def test_worker_trip_halts_the_shared_breaker_and_liquidates_nothing(
            self, tmp_path):
        client = FakeClient(100.0, 96.0)
        cb = CircuitBreaker(RISK_CFG, lock_file_path=str(tmp_path / "lock"))
        executor = MagicMock(name="OrderExecutor")
        w = RiskOffWorker(account_reader=_exact_equity_reader(client),
                          baseline_store=EphemeralBaselineStore(),
                          circuit_breaker=cb, trip_acceptor=acceptor_for(cb),
                          clock=lambda: WED_10ET)
        assert w.run_once().outcome is RiskEvaluationOutcome.EVALUATED
        r = w.run_once()
        assert r.status is CircuitBreakerStatus.HALTED_DAILY
        assert r.trip is not None, "the worker REPORTS the trip"
        assert cb.is_halted(), "the shared breaker stays halted"
        assert executor.mock_calls == []
        # The L0 worker takes the latch into its result; nothing in L1
        # consumes it a second time or acts on it.
        assert cb.consume_trip() is None

    def test_no_production_trip_consumer_outside_the_coordinator(self):
        users = {}
        for f in sorted((REPO / "core").glob("*.py")):
            tree = ast.parse(f.read_text())
            for n in ast.walk(tree):
                if isinstance(n, ast.Attribute) and n.attr in (
                        "consume_trip", "peek_trip"):
                    users.setdefault(f.name, set()).add(n.attr)
        # L2-B: the coordinator is the ONE owner of both latch operations.
        assert users == {"risk_trip_coordinator.py": {"consume_trip",
                                                      "peek_trip"}}, users

    def test_bar_path_no_longer_liquidates_or_evaluates(self):
        code = ast.unparse(_method(_orchestrator_tree(), "_on_bar"))
        assert "close_all_positions" not in code
        assert "liquidate_all" not in code
        assert ".evaluate(" not in code

    def test_no_production_caller_of_bulk_liquidation(self):
        callers = set()
        for f in sorted((REPO / "core").glob("*.py")):
            tree = ast.parse(f.read_text())
            for n in ast.walk(tree):
                # Any attribute REFERENCE, not only a call: the SDK method is
                # passed to `_mutate_once` rather than called directly.
                if isinstance(n, ast.Attribute) and n.attr in (
                        "close_all_positions", "liquidate_all"):
                    callers.add((f.name, n.attr))
        # L2-D2B: the protected boundary's bound adapter -> client
        # primitive -> SDK chain is the only one left; the executor wrapper
        # no longer names it. The boundary has no production caller.
        assert callers == {("liquidation_boundary.py", "liquidate_all"),
                           ("alpaca_client.py", "close_all_positions")}, \
            callers


# ---------------------------------------------------------------------------
# Halted strategy behaviour (existing checks, re-pinned)
# ---------------------------------------------------------------------------

class TestHaltedStrategyBehaviour:

    def test_crypto_path_returns_when_halted(self):
        code = ast.unparse(_method(_orchestrator_tree(), "_on_crypto_bar"))
        assert "if self.circuit_breaker.is_halted():\n            return" in \
            code or "if self.circuit_breaker.is_halted():" in code

    def test_signal_validation_rejects_when_halted(self):
        from core.risk_manager import RiskManager
        code = inspect.getsource(RiskManager.validate_signal)
        assert "cb.is_halted()" in code
        assert "CIRCUIT_BREAKER_HALTED" in code


# ===========================================================================
# L1 independent-review corrections: W17 / W08 / W12 / T03
# ===========================================================================
#
# These drive the REAL `_startup_components` prefix -- the exact production
# wiring -- up to the point just after the PositionTracker is built, then
# stop it with a sentinel raised by a patched AlertManager. MarketData,
# FeatureEngineer and RegimeStrategy are stubbed; CircuitBreaker, RiskManager,
# RiskOffWorker and PositionTracker are the real classes. Nothing is started,
# no thread runs, no network is touched.

class _StopAfterTracker(Exception):
    """Raised by the patched AlertManager: the prefix under test is done."""


class _FixedDatetime(dt.datetime):
    @classmethod
    def now(cls, tz=None):
        return WED_10ET if tz is not None else WED_10ET.replace(tzinfo=None)


def _production_prefix(tmp_path, session, monkeypatch, *, client=None):
    import core.alerts as alerts
    import core.feature_engineering as fe
    import core.market_data as md
    import core.orchestrator as orch_mod
    import core.regime_strategies as rs

    monkeypatch.setattr(md, "MarketData", MagicMock(name="MarketData"))
    monkeypatch.setattr(fe, "FeatureEngineer", MagicMock(name="FE"))
    monkeypatch.setattr(rs, "RegimeStrategy", MagicMock(name="Strategy"))

    def _halt(*_a, **_k):
        raise _StopAfterTracker()
    monkeypatch.setattr(alerts, "AlertManager", _halt)
    # The worker's clock is `datetime.now(timezone.utc)` in the orchestrator
    # module; pin it inside the NYSE regular session.
    monkeypatch.setattr(orch_mod, "datetime", _FixedDatetime)
    # CircuitBreaker's default lock file is relative to the CWD; keep any
    # HALTED_PEAK write out of the repository.
    monkeypatch.chdir(tmp_path)

    orc = object.__new__(Orchestrator)
    orc.config = {**RISK_CFG, "broker": {}}
    orc.client = client if client is not None else FakeClient(100.0, 96.0)
    orc._trade_logger = None
    orc._symbols = ["SPY"]
    orc._dry_run = False
    orc._mutation_runtime = types.SimpleNamespace(session=session,
                                                  close=MagicMock())
    orc._regime_label_cell = [""]
    orc._risk_worker = None
    with pytest.raises(_StopAfterTracker):
        orc._startup_components()
    return orc


class TestW17SharedBreakerIdentity:

    def test_one_breaker_object_shared_by_orchestrator_risk_manager_worker(
            self, tmp_path, session, monkeypatch):
        orc = _production_prefix(tmp_path, session, monkeypatch)
        shared = orc.circuit_breaker
        assert orc.risk_manager.circuit_breaker is shared
        assert orc._risk_worker._breaker is shared

    def test_worker_halt_is_seen_by_risk_manager_and_blocks_new_exposure(
            self, tmp_path, session, monkeypatch):
        from core.risk_manager import RejectionReason
        orc = _production_prefix(tmp_path, session, monkeypatch,
                                 client=FakeClient(100.0, 96.0))
        w = orc._risk_worker
        assert w.run_once().outcome is RiskEvaluationOutcome.EVALUATED
        tripped = w.run_once()                       # 100 -> 96: -4% daily
        assert tripped.status is CircuitBreakerStatus.HALTED_DAILY
        assert orc.risk_manager.circuit_breaker.is_halted()
        decision = orc.risk_manager.validate_signal(MagicMock(), MagicMock())
        assert decision.approved is False
        assert decision.reason is RejectionReason.CIRCUIT_BREAKER_HALTED


class TestW08TrackerCallbackOnly:

    def test_tracker_holds_the_narrow_factory_callback(self, tmp_path,
                                                       session, monkeypatch):
        orc = _production_prefix(tmp_path, session, monkeypatch)
        nudge = orc.tracker._risk_nudge
        assert nudge is not None
        assert nudge is not orc._risk_worker
        assert not isinstance(nudge, RiskOffWorker)
        assert getattr(nudge, "__self__", None) is None, \
            "not a bound method such as worker.nudge"
        # It is exactly a `_risk_nudge_for(worker)` closure over THIS worker.
        assert nudge.__code__ is _risk_nudge_for(None).__code__
        assert [c.cell_contents for c in nudge.__closure__] == \
            [orc._risk_worker]

    def test_tracker_retains_no_worker_breaker_or_orchestrator(
            self, tmp_path, session, monkeypatch):
        orc = _production_prefix(tmp_path, session, monkeypatch)
        for name, value in vars(orc.tracker).items():
            assert value is not orc._risk_worker, name
            assert value is not orc.circuit_breaker, name
            assert value is not orc, name
            assert not isinstance(value, (RiskOffWorker, CircuitBreaker)), \
                name
        # The tracker's own client is its pre-existing READ dependency
        # (sync/reconcile); it gains no new capability here.


class TestW12ProductionFillNudge:

    def _drive(self, orc, event):
        asyncio.run(orc.tracker._on_trade_update(event))

    def test_fill_partial_fill_and_non_fill_through_production_wiring(
            self, tmp_path, session, monkeypatch):
        client = FakeClient(100.0)
        orc = _production_prefix(tmp_path, session, monkeypatch,
                                 client=client)
        w = orc._risk_worker
        seq_before = session.writer.next_seq
        status_before = orc.circuit_breaker.status
        history_before = list(orc.circuit_breaker.get_history())

        assert w.nudges_received == 0
        self._drive(orc, _fill("SPY"))
        assert w.nudges_received == 1
        partial = _fill("QQQ")
        partial.event = "partial_fill"
        self._drive(orc, partial)
        assert w.nudges_received == 2
        self._drive(orc, types.SimpleNamespace(event="new"))
        self._drive(orc, types.SimpleNamespace(event="canceled"))
        assert w.nudges_received == 2, "non-fill events do not nudge"

        # Nothing inline: no account read, no journal write, no evaluation.
        assert client.reads == 0
        assert session.writer.next_seq == seq_before
        assert orc.circuit_breaker.status is status_before
        assert orc.circuit_breaker.get_history() == history_before
        assert w.nudge_pending is True

    def test_production_wiring_passes_a_real_nudge(self, tmp_path, session,
                                                   monkeypatch):
        orc = _production_prefix(tmp_path, session, monkeypatch)
        assert callable(orc.tracker._risk_nudge)
        orc.tracker._risk_nudge()
        assert orc._risk_worker.nudges_received == 1


def _trip_consumer_sites(sources):
    """(file, attr) for every CALL of consume_trip / peek_trip."""
    sites = []
    for name, src in sources:
        for n in ast.walk(ast.parse(src)):
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) \
                    and n.func.attr in ("consume_trip", "peek_trip"):
                sites.append((name, n.func.attr))
    return sorted(sites)


class TestT03SingleTripConsumer:

    def _core_sources(self):
        return [(f.name, f.read_text())
                for f in sorted((REPO / "core").glob("*.py"))]

    def test_exactly_one_consume_and_one_peek_both_in_the_coordinator(self):
        assert _trip_consumer_sites(self._core_sources()) == [
            ("risk_trip_coordinator.py", "consume_trip"),
            ("risk_trip_coordinator.py", "peek_trip")]

    @pytest.mark.parametrize("module", ["risk_off_worker.py",
                                        "orchestrator.py",
                                        "position_tracker.py",
                                        "order_executor.py",
                                        "risk_manager.py"])
    def test_named_modules_have_no_trip_consumer(self, module):
        src = (REPO / "core" / module).read_text()
        assert _trip_consumer_sites([(module, src)]) == []

    def test_census_catches_a_second_consumer(self):
        sources = self._core_sources() + [(
            "orchestrator.py",
            "def f(self):\n    self.circuit_breaker.consume_trip()\n")]
        assert ("orchestrator.py", "consume_trip") in \
            _trip_consumer_sites(sources)
        assert len(_trip_consumer_sites(sources)) == \
            len(_trip_consumer_sites(self._core_sources())) + 1
        assert _trip_consumer_sites([("x.py", "cb.peek_trip()")]) == [
            ("x.py", "peek_trip")]


# ---------------------------------------------------------------------------
# L2-A: the runtime never closes under a live worker
# ---------------------------------------------------------------------------

class _BlockingClient(FakeClient):
    def __init__(self, equity):
        super().__init__(equity)
        self.entered = threading.Event()
        self.release = threading.Event()

    def get_account(self):
        self.entered.set()
        assert self.release.wait(10), "test never released the read"
        return super().get_account()


class TestL2aRuntimeCloseBarrier:

    def test_live_real_worker_keeps_the_journal_open(self, tmp_path, session,
                                                     monkeypatch):
        import core.orchestrator as orch_mod
        monkeypatch.setattr(orch_mod, "datetime", _FixedDatetime)
        monkeypatch.setattr(orch_mod, "RISK_WORKER_STOP_TIMEOUT_SECONDS", 0.05)
        client = _BlockingClient(96.0)
        orc = bare_orchestrator(tmp_path, session, client=client)
        w = orc._build_risk_worker(RiskOffWorker, baseline_store_for)
        orc._risk_worker = w
        runtime = orc._mutation_runtime
        w.start()
        assert client.entered.wait(5)
        try:
            with pytest.raises(WorkerNotQuiescentError):
                orc._release_mutation_runtime()
            assert runtime.close.call_count == 0
            assert orc._mutation_runtime is runtime, "runtime kept, not lost"
            assert w.is_running
            with pytest.raises(WorkerNotQuiescentError):
                orc._release_mutation_runtime()
            assert runtime.close.call_count == 0
        finally:
            client.release.set()
        w._thread.join(5)
        assert not w.is_running
        # the late reading was discarded: nothing reached the journal
        assert w._store.current().session is None
        journal = tmp_path / "mj" / "paper" / "journal.jsonl"
        assert "risk_baseline" not in journal.read_text()
        orc._release_mutation_runtime()
        assert runtime.close.call_count == 1
        assert orc._mutation_runtime is None

    def test_journal_positive_control(self, tmp_path, session, monkeypatch):
        """The journal check above would see a baseline if one were written."""
        import core.orchestrator as orch_mod
        monkeypatch.setattr(orch_mod, "datetime", _FixedDatetime)
        orc = bare_orchestrator(tmp_path, session)
        w = orc._build_risk_worker(RiskOffWorker, baseline_store_for)
        assert w.run_once().outcome is RiskEvaluationOutcome.EVALUATED
        journal = tmp_path / "mj" / "paper" / "journal.jsonl"
        assert "risk_baseline" in journal.read_text()

    def test_late_fill_after_release_cannot_reopen(self, tmp_path, session,
                                                   monkeypatch):
        import core.orchestrator as orch_mod
        monkeypatch.setattr(orch_mod, "datetime", _FixedDatetime)
        orc = bare_orchestrator(tmp_path, session)
        w = orc._build_risk_worker(RiskOffWorker, baseline_store_for)
        orc._risk_worker = w
        w.start()
        orc._release_mutation_runtime()
        reads = orc.client.reads
        t = PositionTracker(MagicMock(), risk_nudge=_risk_nudge_for(w),
                            logger=MagicMock())
        for _ in range(50):
            asyncio.run(t._on_trade_update(_fill()))
        assert w.nudge_pending is False and not w.is_running
        assert orc.client.reads == reads
        with pytest.raises(RuntimeError):
            w.start()

    def test_never_started_worker_does_not_fail_release(self, tmp_path,
                                                        session):
        orc = bare_orchestrator(tmp_path, session)
        orc._risk_worker = orc._build_risk_worker(RiskOffWorker,
                                                  baseline_store_for)
        runtime = orc._mutation_runtime
        orc._release_mutation_runtime()
        assert runtime.close.call_count == 1
        assert orc._risk_worker.nudge() is False

    def test_the_only_close_call_is_the_guarded_release(self):
        """Every `.close()` in the orchestrator is the one guarded site."""
        tree = _orchestrator_tree()
        sites = []
        klass = next(n for n in tree.body if isinstance(n, ast.ClassDef)
                     and n.name == "Orchestrator")
        for fn in klass.body:
            if not isinstance(fn, ast.FunctionDef):
                continue
            for n in ast.walk(fn):
                if isinstance(n, ast.Call) and isinstance(
                        n.func, ast.Attribute) and n.func.attr == "close":
                    sites.append((fn.name, ast.unparse(n)))
        assert sites == [("_release_mutation_runtime", "runtime.close()")]
        release = ast.unparse(_method(tree, "_release_mutation_runtime"))
        assert release.index("if not self._stop_risk_worker():") < \
            release.index("raise WorkerNotQuiescentError(") < \
            release.index("runtime.close()")


# ---------------------------------------------------------------------------
# L2-B: one trip coordinator, the durable halt, and the narrow acceptor
# ---------------------------------------------------------------------------

def _journal(tmp_path):
    return os.path.join(str(tmp_path), "mj", "paper", "journal.jsonl")


def _open(tmp_path, create):
    return open_journal_session(
        mode=J.JournalMode.PAPER, account_id=ACCOUNT, base=str(tmp_path),
        path=_journal(tmp_path), allow_create=create)


def _accepted_rows(tmp_path):
    return pathlib.Path(_journal(tmp_path)).read_text().count(
        '"record_type":"risk_trip_accepted"')


def _durably_halted_session(tmp_path):
    """A RESUMED session whose journal holds one accepted HALTED_WEEKLY trip."""
    s = _open(tmp_path, True)
    cb = CircuitBreaker(RISK_CFG, lock_file_path=str(tmp_path / "seed-lock"))
    cb.evaluate(-0.01, -0.08, -0.08)
    RiskTripCoordinator(circuit_breaker=cb,
                        store=trip_store_for(s, dry_run=False)
                        ).accept_pending_trip()
    s.close()
    return _open(tmp_path, False)


class TestL2bComposition:

    def test_one_coordinator_one_breaker_one_journal(self, tmp_path, session,
                                                     monkeypatch):
        orc = _production_prefix(tmp_path, session, monkeypatch)
        coord = orc._risk_trip_coordinator
        assert isinstance(coord, RiskTripCoordinator)
        shared = orc.circuit_breaker
        assert coord._breaker is shared
        assert orc.risk_manager.circuit_breaker is shared
        assert orc._risk_worker._breaker is shared
        assert coord._store._writer is session.writer

    def test_worker_acceptor_is_narrow(self, tmp_path, session, monkeypatch):
        orc = _production_prefix(tmp_path, session, monkeypatch)
        acceptor = orc._risk_worker._accept_trip
        assert acceptor is not orc._risk_trip_coordinator
        assert getattr(acceptor, "__self__", None) is None
        assert not isinstance(acceptor, RiskTripCoordinator)

    def test_production_trip_is_durably_accepted_end_to_end(
            self, tmp_path, session, monkeypatch):
        orc = _production_prefix(tmp_path, session, monkeypatch,
                                 client=FakeClient(100.0, 96.0))
        w = orc._risk_worker
        assert w.run_once().trip is None
        r = w.run_once()
        assert r.outcome is RiskEvaluationOutcome.EVALUATED
        assert r.status is CircuitBreakerStatus.HALTED_DAILY
        assert r.trip is not None
        accepted = orc._risk_trip_coordinator.accepted_trip
        assert accepted is not None and accepted.trip_seq == r.trip.trip_seq
        assert orc.circuit_breaker.peek_trip() is None
        assert _accepted_rows(tmp_path) == 1
        assert w.run_once().trip is None          # no second acceptance
        assert _accepted_rows(tmp_path) == 1

    def test_replayed_trip_halts_before_the_worker_starts(self, tmp_path,
                                                          monkeypatch):
        from core.risk_manager import RejectionReason
        s = _durably_halted_session(tmp_path)
        try:
            assert s.replay.accepted_risk_trip is not None
            orc = _production_prefix(tmp_path, s, monkeypatch)
            cb = orc.circuit_breaker
            assert cb.status is CircuitBreakerStatus.HALTED_WEEKLY
            assert cb.peek_trip() is None, "no phantom trip"
            assert not orc._risk_worker.is_running, "halt precedes start"
            decision = orc.risk_manager.validate_signal(MagicMock(),
                                                        MagicMock())
            assert decision.approved is False
            assert decision.reason is RejectionReason.CIRCUIT_BREAKER_HALTED
            assert orc._risk_trip_coordinator.accepted_trip == \
                s.replay.accepted_risk_trip
            assert orc._risk_trip_coordinator.accept_pending_trip() is None
        finally:
            s.close()
        assert _accepted_rows(tmp_path) == 1

    def test_dry_run_coordinator_writes_nothing(self, tmp_path, session,
                                                monkeypatch):
        import core.orchestrator as orch_mod
        monkeypatch.setattr(orch_mod, "datetime", _FixedDatetime)
        orc = bare_orchestrator(tmp_path, session,
                                client=FakeClient(100.0, 96.0), dry_run=True)
        assert isinstance(orc._risk_trip_coordinator._store,
                          EphemeralTripStore)
        w = orc._build_risk_worker(RiskOffWorker, baseline_store_for)
        w.run_once()
        assert w.run_once().trip is not None
        assert _accepted_rows(tmp_path) == 0

    def test_worker_refused_without_a_coordinator(self, tmp_path, session):
        orc = bare_orchestrator(tmp_path, session)
        orc._risk_trip_coordinator = None
        with pytest.raises(RuntimeError, match="coordinator"):
            orc._build_risk_worker(RiskOffWorker, baseline_store_for)

    def test_failing_coordinator_build_or_restore_refuses_start(
            self, tmp_path, session):
        orc = bare_orchestrator(tmp_path, session)

        def boom(*_a, **_k):
            raise OSError("no store")
        with pytest.raises(RuntimeError, match="coordinator"):
            orc._build_risk_trip_coordinator(RiskTripCoordinator, boom)

        class Conflicted(RiskTripCoordinator):
            def restore_durable_halt(self):
                raise ValueError("conflicting halt")
        with pytest.raises(RuntimeError, match="restore"):
            orc._build_risk_trip_coordinator(Conflicted, trip_store_for)

    def test_one_build_site_built_before_the_worker(self):
        tree = _orchestrator_tree()
        calls = [ast.unparse(n.func) for n in ast.walk(tree)
                 if isinstance(n, ast.Call)]
        assert calls.count("self._build_risk_trip_coordinator") == 1
        assert calls.count("coordinator_cls") == 1
        fn = ast.unparse(_method(tree, "_startup_components")).splitlines()

        def line_of(text):
            return next(i for i, l in enumerate(fn) if text in l)
        assert line_of("self.circuit_breaker = CircuitBreaker(") < \
            line_of("self._build_risk_trip_coordinator(") < \
            line_of("self._build_risk_worker(") < \
            line_of("self.risk_manager = RiskManager(")
        build = ast.unparse(_method(tree, "_build_risk_worker"))
        assert "trip_acceptor=_trip_acceptor_for(coordinator)" in build
