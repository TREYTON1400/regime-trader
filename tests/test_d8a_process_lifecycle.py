"""
tests/test_d8a_process_lifecycle.py -- D8-A process shutdown ownership.

One process-level cleanup owner, request-only signals, per-component
teardown progress, paced retry until cleanup completes, and PID release
tied to confirmed completion and verified ownership.

  * signals only REQUEST shutdown: no cleanup, no exit, no PID work;
    a second signal during cleanup changes nothing;
  * `run_live`'s `finally` is the one owner (`complete_shutdown`): it
    retries refused/incomplete cleanup with paced waits and returns only
    when cleanup is COMPLETE; a fatal error is re-raised after cleanup;
  * a component whose stop fails stays incomplete and blocks release and
    finalization; stopped components are never stopped twice;
  * the PID marker is released only after confirmed cleanup and only if it
    still names this process; a stale marker after forced termination is
    detected as stale.

Subprocess tests exercise REAL signal delivery to a child running the real
`main.register_signal_handlers` -> `run_live_process` -> `run_live` ->
`complete_shutdown` chain over fake components. Signals go only to that
child; there is no network, no broker and no production journal.
"""
import ast
import os
import pathlib
import signal
import subprocess
import sys
import textwrap
import threading
import time

import pytest

import core.orchestrator as ORC
import main
from core.liquidation_boundary import LiquidationRuntimeBusyError
from core.orchestrator import (
    Orchestrator,
    ShutdownIncompleteError,
    ShutdownState,
    WorkerNotQuiescentError,
)
from core.risk_off_worker import WorkerStopResult
from tests.test_d8a_shutdown_containment import (
    WARNING_HEAD,
    _AdmissionOnlyExecutor,
    _admission_calls_ok,
    _Tripwire,
    _trap_real_broker,  # noqa: F401 -- autouse fixture, re-armed here
)
from tests.test_in_process_outstanding_target import runtime  # noqa: F401

REPO = pathlib.Path(__file__).resolve().parent.parent
JOIN = 10.0
NOT_Q = WorkerStopResult.NOT_QUIESCENT
QUIESCENT = WorkerStopResult.QUIESCENT


class _Worker:
    def __init__(self, answer):
        self.answer = answer
        self.stops = 0

    def stop(self, timeout):
        self.stops += 1
        return self.answer


class _Component:
    """Counts stops; raises the next `fail` times it is stopped."""

    def __init__(self, name, events, fail=0, exc=RuntimeError):
        self.name, self.events, self.fail, self.exc = name, events, fail, exc
        self.calls = 0

    def _stop(self):
        self.calls += 1
        if self.fail:
            self.fail -= 1
            raise self.exc("%s stop failed" % self.name)
        self.events.append(self.name)

    stop = unsubscribe_all = _stop


def _orc(*, runtime=None, worker=None, dry_run=True, fail=None):
    fail = fail or {}
    events = []
    orc = Orchestrator.__new__(Orchestrator)
    orc._shutdown_requested = False
    orc._shutdown_stopped_components = set()
    orc._shutdown_last_refusal = None
    orc._shutdown_complete = False
    orc._shutdown_lock = threading.Lock()
    orc._dry_run = dry_run
    orc.session_id = "d8a-process"
    orc.dashboard = _Component("dashboard", events, fail.get("dashboard", 0))
    orc.market_data = _Component("market_data", events,
                                 fail.get("market_data", 0))
    orc.tracker = _Component("tracker", events, fail.get("tracker", 0))
    orc.client = _Tripwire("client")
    orc.order_executor = _AdmissionOnlyExecutor("executor")
    orc._mutation_runtime = runtime
    if worker is not None:
        orc._risk_worker = worker
    orc._save_snapshot = lambda: events.append("snapshot")
    orc._print_session_summary = lambda: events.append("summary")
    return orc, events


def _no_broker(orc):
    assert orc.order_executor.touched == []
    assert orc.client.touched == []
    assert _admission_calls_ok(orc.order_executor)


# ===========================================================================
# 1. Signals only request shutdown
# ===========================================================================

class TestSignals:

    def _handler(self, monkeypatch, orc):
        installed = {}
        monkeypatch.setattr(main.signal, "signal",
                            lambda sig, fn: installed.__setitem__(sig, fn))
        main.register_signal_handlers(orc)
        assert set(installed) == {signal.SIGINT, signal.SIGTERM}
        return installed[signal.SIGTERM]

    def test_01_a_signal_only_requests(self, monkeypatch):
        orc, events = _orc()
        handler = self._handler(monkeypatch, orc)
        handler(signal.SIGTERM, None)          # no SystemExit
        assert orc._shutdown_requested is True
        assert orc.shutdown_state is ShutdownState.REQUESTED
        assert events == [] and not orc._shutdown_lock.locked()
        _no_broker(orc)

    def test_02_a_second_signal_during_cleanup_changes_nothing(
            self, monkeypatch, tmp_path):
        """A signal arriving INSIDE the owner's cleanup: no exit, no PID
        deletion, no early completion -- the owner finishes normally."""
        orc, events = _orc()
        handler = self._handler(monkeypatch, orc)
        pid = tmp_path / "pid"
        pid.write_text(str(os.getpid()))
        seen = []

        def stop_with_signal():
            handler(signal.SIGINT, None)
            handler(signal.SIGTERM, None)
            seen.append((orc.shutdown_state, pid.exists()))
            events.append("dashboard")
        orc.dashboard.stop = stop_with_signal
        orc.request_shutdown()
        assert orc.complete_shutdown(sleep=lambda s: None) is (
            ShutdownState.COMPLETE)
        assert seen == [(ShutdownState.IN_PROGRESS, True)]
        assert events.count("snapshot") == 1

    def test_03_handlers_do_nothing_but_request(self):
        tree = ast.parse((REPO / "main.py").read_text())
        reg = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                   and n.name == "register_signal_handlers")
        handler = next(n for n in ast.walk(reg)
                       if isinstance(n, ast.FunctionDef)
                       and n.name == "_handler")
        calls = [ast.unparse(n.func) for n in ast.walk(handler)
                 if isinstance(n, ast.Call)]
        assert calls == ["orchestrator.request_shutdown"], calls

    def test_04_handlers_are_installed_only_for_live_and_dry_run(self):
        tree = ast.parse((REPO / "main.py").read_text())
        main_if = next(n for n in tree.body if isinstance(n, ast.If))
        branches = {}
        node = next(n for n in main_if.body if isinstance(n, ast.If)
                    and isinstance(n.test, ast.Compare)
                    and ast.unparse(n.test.left) == "args.mode")
        while isinstance(node, ast.If):
            mode = node.test.comparators[0].value
            branches[mode] = any(
                isinstance(c, ast.Call)
                and getattr(c.func, "id", None) == "register_signal_handlers"
                for c in ast.walk(ast.Module(body=node.body,
                                             type_ignores=[])))
            node = node.orelse[0] if node.orelse else None
        assert {m for m, on in branches.items() if on} == {"live",
                                                           "dry-run"}
        top = [n for n in main_if.body if isinstance(n, ast.Expr)
               and isinstance(n.value, ast.Call)
               and getattr(n.value.func, "id", None)
               == "register_signal_handlers"]
        assert top == []


# ===========================================================================
# 2. Observable state and component progress
# ===========================================================================

class TestStateAndComponents:

    def test_10_state_transitions(self, runtime):
        worker = _Worker(NOT_Q)
        orc, _ = _orc(runtime=runtime, worker=worker)
        assert orc.shutdown_state is ShutdownState.RUNNING
        orc.request_shutdown()
        assert orc.shutdown_state is ShutdownState.REQUESTED
        assert orc.cleanup_confirmed() is False
        with pytest.raises(WorkerNotQuiescentError):
            orc.shutdown()
        assert orc.shutdown_state is ShutdownState.INCOMPLETE
        assert orc.cleanup_confirmed() is False
        worker.answer = QUIESCENT
        assert orc.shutdown() is ShutdownState.COMPLETE
        assert orc.shutdown_state is ShutdownState.COMPLETE
        assert orc.cleanup_confirmed() is True

    @pytest.mark.parametrize("failing", ["dashboard", "market_data",
                                         "tracker"])
    def test_11_a_failed_stop_stays_incomplete_and_blocks_release(
            self, runtime, caplog, failing):
        orc, events = _orc(runtime=runtime, fail={failing: 1})
        with caplog.at_level("WARNING"), \
                pytest.raises(ShutdownIncompleteError, match=failing):
            orc.shutdown()
        # The others stopped; the failing one did not; nothing released or
        # finalized; no success claim.
        assert failing not in orc._shutdown_stopped_components
        assert set(events) == {"dashboard", "market_data", "tracker"} - {
            failing}
        assert orc._mutation_runtime is runtime
        assert runtime.session.writer.state.value == "ready"
        assert "System offline" not in caplog.text
        assert orc.shutdown_state is ShutdownState.INCOMPLETE
        # Retry: only the failing component is stopped again.
        calls = {c.name: c.calls for c in (orc.dashboard, orc.market_data,
                                           orc.tracker)}
        assert orc.shutdown() is ShutdownState.COMPLETE
        for c in (orc.dashboard, orc.market_data, orc.tracker):
            expected = calls[c.name] + (1 if c.name == failing else 0)
            assert c.calls == expected, c.name
        assert events.count(failing) == 1
        assert events[-2:] == ["snapshot", "summary"]
        assert orc._mutation_runtime is None

    def test_12_a_component_failing_repeatedly_keeps_cleanup_waiting(
            self, runtime, caplog):
        orc, events = _orc(runtime=runtime, fail={"tracker": 3})
        sleeps = []
        orc.request_shutdown()
        with caplog.at_level("CRITICAL"):
            assert orc.complete_shutdown(sleep=sleeps.append,
                                         retry_interval=0.25) is (
                ShutdownState.COMPLETE)
        assert sleeps == [0.25, 0.25, 0.25]
        assert orc.tracker.calls == 4
        assert events.count("snapshot") == 1
        assert "ShutdownIncompleteError" in caplog.text

    def test_13_interrupt_during_a_component_stop_is_not_completion(
            self, runtime):
        orc, events = _orc(runtime=runtime)

        def interrupted():
            raise KeyboardInterrupt
        orc.tracker.stop = interrupted
        with pytest.raises(KeyboardInterrupt):
            orc.shutdown()
        assert "tracker" not in orc._shutdown_stopped_components
        assert orc._mutation_runtime is runtime
        assert orc.cleanup_confirmed() is False


# ===========================================================================
# 3. The owner: paced retry until complete
# ===========================================================================

class TestOwner:

    def test_20_paced_retry_through_worker_refusals_with_a_real_drain(
            self, tmp_path, caplog, monkeypatch):
        # REPLACEMENT (owner-approved test contract). HEAD simulated busy
        # ONLY at close() with no active gate scope -- it never exercised an
        # admitted liquidation. Here a REAL admitted scope is in flight at
        # step 1, is drained INSIDE the first attempt within the ONE budget,
        # and the worker refusals are retried with paced waits. Under the
        # approved drain the release is never met with a busy runtime.
        from tests.test_liquidation_boundary import FakeClient as LiqClient
        from tests.test_liquidation_boundary import build, cap
        monkeypatch.setattr(ORC, "SHUTDOWN_DRAIN_BUDGET_SECONDS", 5.0)
        entered, release = threading.Event(), threading.Event()

        def on_call():
            entered.set()
            assert release.wait(JOIN)
        client = LiqClient(on_call=on_call)
        rt, _ = build(tmp_path, client=client)
        c = cap(rt)
        t = threading.Thread(
            target=lambda: rt.liquidation_boundary.execute(capability=c))
        t.start()
        assert entered.wait(JOIN)
        worker = _Worker(NOT_Q)
        orc, events = _orc(runtime=rt, worker=worker)
        real_close = rt.close
        closes = []

        def close():
            closes.append(rt.liquidation_scopes_active())
            return real_close()
        rt.close = close
        waits = []
        real_wait = rt.wait_liquidation_drained

        def observed_wait(timeout, *a, **k):
            waits.append(timeout)
            threading.Timer(0.2, release.set).start()
            return real_wait(timeout, *a, **k)
        rt.wait_liquidation_drained = observed_wait
        sleeps = []

        def sleep(seconds):
            sleeps.append(seconds)
            if len(sleeps) == 2:
                worker.answer = QUIESCENT   # the worker drains

        try:
            orc.request_shutdown()
            with caplog.at_level("WARNING"):
                assert orc.complete_shutdown(sleep=sleep,
                                             retry_interval=1.5) is (
                    ShutdownState.COMPLETE)
            # Two worker refusals, one paced wait each, none after completion.
            assert sleeps == [1.5, 1.5]
            # The admitted liquidation was ACTIVE at step 1 and drained once.
            assert orc._shutdown_admission_closure["liquidation_active"] == 1
            assert len(waits) == 1 and 0.0 < waits[0] <= 5.0
            t.join(JOIN)
            assert not t.is_alive() and client.calls == 1
            assert closes == [0]          # released once, no scope active
            assert orc._mutation_runtime is None
            assert events.count("snapshot") == 1
            assert caplog.text.count("System offline") == 1
            assert "WorkerNotQuiescentError" in caplog.text
            assert "LiquidationRuntimeBusyError" not in caplog.text
            assert "may wait indefinitely" not in caplog.text  # wording check
            assert "can wait indefinitely" in caplog.text
            _no_broker(orc)
        finally:
            release.set()
            t.join(JOIN)

    def test_21_status_logging_is_throttled_not_silenced(self, caplog):
        orc, _ = _orc(worker=_Worker(NOT_Q))
        orc._mutation_runtime = None
        ticks = iter([0.0, 10.0, 20.0, 61.0, 70.0])
        count = [0]

        def sleep(_):
            count[0] += 1
            if count[0] == 5:
                orc._risk_worker.answer = QUIESCENT
        orc.request_shutdown()
        with caplog.at_level("CRITICAL"):
            orc.complete_shutdown(sleep=sleep, retry_interval=1.0,
                                  clock=lambda: next(ticks))
        status = [r for r in caplog.records
                  if r.getMessage().startswith("SHUTDOWN INCOMPLETE")]
        # Same reason five times: logged at t=0 and again at t=61 only.
        assert len(status) == 2

    def test_22_run_live_finally_is_the_one_owner(self, runtime, monkeypatch,
                                                  caplog):
        """
        The real `run_live`: startup stubbed, bars subscribed to a fake,
        shutdown requested from another thread. The `finally` owns
        cleanup, retries the worker refusal with paced waits, and returns
        only after completion -- one finalization, no second owner.
        """
        worker = _Worker(NOT_Q)
        orc, events = _orc(runtime=runtime, worker=worker)
        orc.config = {"system": {"dry_run": True}}
        orc._symbols, orc._bar_timeframe, orc._crypto_symbols = (
            ["SPY"], "1Day", [])
        subscribed = threading.Event()
        orc.market_data.subscribe_bars = lambda *a: subscribed.set()
        monkeypatch.setattr(Orchestrator, "_startup", lambda self: None)
        monkeypatch.setattr(ORC, "SHUTDOWN_RETRY_INTERVAL_SECONDS", 0.01)
        attempts = []
        real_shutdown = Orchestrator.shutdown

        def counting(self):
            attempts.append(1)
            if len(attempts) == 3:
                worker.answer = QUIESCENT
            return real_shutdown(self)
        monkeypatch.setattr(Orchestrator, "shutdown", counting)

        def requester():
            assert subscribed.wait(JOIN)
            orc.request_shutdown()
        t = threading.Thread(target=requester)
        t.start()
        with caplog.at_level("WARNING"):
            orc.run_live(dry_run=True, show_dashboard=False)
        t.join(JOIN)
        assert len(attempts) == 3
        assert orc.shutdown_state is ShutdownState.COMPLETE
        assert events.count("snapshot") == 1
        assert caplog.text.count("System offline") == 1
        _no_broker(orc)

    def test_23_a_fatal_error_is_reraised_after_cleanup(self, runtime,
                                                        monkeypatch):
        orc, events = _orc(runtime=runtime)
        orc.config = {"system": {"dry_run": True}}
        orc._symbols, orc._bar_timeframe, orc._crypto_symbols = (
            ["SPY"], "1Day", [])

        def boom(*a):
            raise ConnectionError("stream refused")
        orc.market_data.subscribe_bars = boom
        monkeypatch.setattr(Orchestrator, "_startup", lambda self: None)
        with pytest.raises(RuntimeError, match="failed to subscribe") as info:
            orc.run_live(dry_run=True, show_dashboard=False)
        assert isinstance(info.value.__cause__, ConnectionError)
        assert orc.shutdown_state is ShutdownState.COMPLETE
        assert events.count("snapshot") == 1

    def test_24_concurrent_owner_calls_cannot_double_finalize(self, runtime):
        worker = _Worker(QUIESCENT)
        gate, release = threading.Event(), threading.Event()
        orc, events = _orc(runtime=runtime, worker=worker)

        def slow_stop():
            gate.set()
            assert release.wait(JOIN)
            events.append("dashboard")
        orc.dashboard.stop = slow_stop
        orc.request_shutdown()
        results = []
        a = threading.Thread(target=lambda: results.append(
            orc.complete_shutdown(sleep=lambda s: None)))
        a.start()
        assert gate.wait(JOIN)
        b_sleeps = []

        def b_sleep(s):
            b_sleeps.append(s)
            release.set()               # let A finish while B waits
        results.append(orc.complete_shutdown(sleep=b_sleep))
        a.join(JOIN)
        assert not a.is_alive()
        assert results == [ShutdownState.COMPLETE, ShutdownState.COMPLETE]
        assert events.count("snapshot") == 1 and events.count(
            "summary") == 1
        assert len(b_sleeps) >= 1, "B saw IN_PROGRESS and waited"


# ===========================================================================
# 4. PID ownership and process exit
# ===========================================================================

class _FakeOrc:
    def __init__(self, *, state, runtime_held=False, raise_exc=None):
        self.state = state
        self.runtime_held = runtime_held
        self.raise_exc = raise_exc

    def run_live(self, **kw):
        if self.raise_exc is not None:
            raise self.raise_exc

    @property
    def shutdown_state(self):
        return self.state

    def cleanup_confirmed(self):
        return Orchestrator.cleanup_confirmed(self)

    @property
    def _mutation_runtime(self):
        return object() if self.runtime_held else None


class TestPidAndExit:

    def _pid(self, tmp_path, pid=None):
        p = tmp_path / "regime_trader.pid"
        p.write_text(str(os.getpid() if pid is None else pid))
        return p

    def test_30_complete_cleanup_releases_our_marker(self, tmp_path):
        p = self._pid(tmp_path)
        main.run_live_process(_FakeOrc(state=ShutdownState.COMPLETE),
                              dry_run=True, show_dashboard=False,
                              pid_file=str(p))
        assert not p.exists()

    @pytest.mark.parametrize("state", [ShutdownState.INCOMPLETE,
                                       ShutdownState.REQUESTED,
                                       ShutdownState.IN_PROGRESS])
    def test_31_incomplete_cleanup_retains_the_marker(self, tmp_path,
                                                      capsys, state):
        p = self._pid(tmp_path)
        with pytest.raises(KeyboardInterrupt):
            main.run_live_process(
                _FakeOrc(state=state, raise_exc=KeyboardInterrupt()),
                dry_run=True, show_dashboard=False, pid_file=str(p))
        assert p.exists() and p.read_text() == str(os.getpid())
        assert "PID file %s retained" % p in capsys.readouterr().err

    def test_32_fatal_error_after_complete_cleanup_stays_fatal(
            self, tmp_path):
        p = self._pid(tmp_path)
        with pytest.raises(RuntimeError, match="original fatal"):
            main.run_live_process(
                _FakeOrc(state=ShutdownState.COMPLETE,
                         raise_exc=RuntimeError("original fatal")),
                dry_run=True, show_dashboard=False, pid_file=str(p))
        assert not p.exists()          # cleanup WAS confirmed

    def test_33_startup_failure_after_pid_creation(self, tmp_path):
        """Startup released its own runtime and re-raised: the marker is
        released and the startup error still propagates."""
        p = self._pid(tmp_path)
        with pytest.raises(RuntimeError, match="startup refused"):
            main.run_live_process(
                _FakeOrc(state=ShutdownState.RUNNING,
                         raise_exc=RuntimeError("startup refused")),
                dry_run=True, show_dashboard=False, pid_file=str(p))
        assert not p.exists()

    def test_34_startup_failure_that_kept_a_runtime_keeps_the_marker(
            self, tmp_path):
        p = self._pid(tmp_path)
        with pytest.raises(WorkerNotQuiescentError):
            main.run_live_process(
                _FakeOrc(state=ShutdownState.RUNNING, runtime_held=True,
                         raise_exc=WorkerNotQuiescentError("kept")),
                dry_run=True, show_dashboard=False, pid_file=str(p))
        assert p.exists()

    def test_35_another_process_marker_is_never_deleted(self, tmp_path):
        other = os.getpid() + 100000
        p = self._pid(tmp_path, pid=other)
        main.run_live_process(_FakeOrc(state=ShutdownState.COMPLETE),
                              dry_run=True, show_dashboard=False,
                              pid_file=str(p))
        assert p.read_text() == str(other)
        for content in ("garbage", "", "-1"):
            p.write_text(content)
            assert main.release_pid_file(str(p)) is False
            assert p.exists()
        p.unlink()
        assert main.release_pid_file(str(p)) is False

    def test_36_no_blind_pid_delete_remains(self):
        tree = ast.parse((REPO / "main.py").read_text())
        names = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
        assert "delete_pid_file" not in names
        unlinks = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
                   and getattr(n.func, "attr", None) == "unlink"]
        assert len(unlinks) == 1        # inside release_pid_file only


# ===========================================================================
# 5. Real signals in a child process
# ===========================================================================

CHILD = textwrap.dedent('''
    import os, sys, socket, pathlib, threading, time
    sys.path.insert(0, sys.argv[3])
    def _no_net(*a, **k):
        raise AssertionError("network access attempted")
    socket.create_connection = _no_net
    import main
    import core.orchestrator as ORC
    from core.orchestrator import Orchestrator
    from core.risk_off_worker import WorkerStopResult

    ORC.SHUTDOWN_RETRY_INTERVAL_SECONDS = 0.05
    work = pathlib.Path(sys.argv[1]); scenario = sys.argv[2]

    def mark(name):
        with open(work / name, "a") as fh:
            fh.write("x")

    class Worker:
        def stop(self, timeout):
            mark("worker-stop")
            if (work / "quiesce").exists():
                return WorkerStopResult.QUIESCENT
            return WorkerStopResult.NOT_QUIESCENT

    class MarketData:
        def subscribe_bars(self, *a):
            if scenario == "fatal":
                raise ConnectionError("stream refused")
            mark("ready")
        def unsubscribe_all(self):
            mark("md-stopped")

    class Blocked:
        def __getattr__(self, name):
            raise AssertionError("touched " + name)

    orc = Orchestrator.__new__(Orchestrator)
    orc.config = {"system": {"dry_run": True}}
    orc._shutdown_requested = False
    orc._shutdown_stopped_components = set()
    orc._shutdown_last_refusal = None
    orc._shutdown_complete = False
    orc._shutdown_lock = threading.Lock()
    orc.session_id = "child"
    orc.dashboard = None
    orc.tracker = None
    orc.market_data = MarketData()
    class AdmissionOnly(Blocked):          # only the 3 calls
        def close_ordinary_admission(self):
            mark("close")
        def ordinary_flows_active(self):
            return 0
        def wait_ordinary_flows_drained(self, timeout):
            return True

    orc.client = Blocked()
    orc.order_executor = AdmissionOnly()
    orc._symbols, orc._bar_timeframe, orc._crypto_symbols = ["SPY"], "1Day", []
    orc._mutation_runtime = None
    orc._risk_worker = Worker()
    orc._startup = lambda: None
    orc._save_snapshot = lambda: mark("snapshot")
    orc._print_session_summary = lambda: mark("summary")

    pid_file = str(work / "pid")
    main.register_signal_handlers(orc)
    main.write_pid_file(pid_file)
    main.run_live_process(orc, dry_run=True, show_dashboard=False,
                          pid_file=pid_file)
    mark("returned")
''')


def _wait_for(path, *, count=1, timeout=JOIN):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if path.exists() and len(path.read_text()) >= count:
            return True
        time.sleep(0.02)
    return False


def _child(tmp_path, scenario):
    script = tmp_path / "child.py"
    script.write_text(CHILD)
    work = tmp_path / "work"
    work.mkdir()
    proc = subprocess.Popen(
        [sys.executable, str(script), str(work), scenario, str(REPO)],
        cwd=str(tmp_path), stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
    return proc, work


class TestRealSignals:

    def test_40_repeated_signals_during_refused_cleanup(self, tmp_path):
        proc, work = _child(tmp_path, "normal")
        try:
            assert _wait_for(work / "ready"), proc.stderr.read()
            assert (work / "pid").read_text() == str(proc.pid)
            os.kill(proc.pid, signal.SIGTERM)
            assert _wait_for(work / "worker-stop", count=2)
            # Cleanup is refused and retrying. More signals change nothing.
            os.kill(proc.pid, signal.SIGTERM)
            os.kill(proc.pid, signal.SIGINT)
            seen = len((work / "worker-stop").read_text())
            assert _wait_for(work / "worker-stop", count=seen + 4)
            assert proc.poll() is None, "a signal ended cleanup early"
            assert (work / "pid").read_text() == str(proc.pid)
            assert not (work / "snapshot").exists()
            (work / "quiesce").write_text("")
            out, err = proc.communicate(timeout=JOIN * 3)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(JOIN)
        assert proc.returncode == 0, err
        assert not (work / "pid").exists()
        assert (work / "snapshot").read_text() == "x"
        assert (work / "summary").read_text() == "x"
        assert (work / "md-stopped").read_text() == "x"
        assert (work / "returned").read_text() == "x"
        assert err.count("System offline") == 1
        assert "SHUTDOWN INCOMPLETE" in err
        assert "Traceback" not in err

    def test_41_fatal_error_after_cleanup_exits_nonzero(self, tmp_path):
        proc, work = _child(tmp_path, "fatal")
        (work / "quiesce").write_text("")
        try:
            out, err = proc.communicate(timeout=JOIN * 3)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(JOIN)
        assert proc.returncode != 0
        assert "failed to subscribe" in err and "stream refused" in err
        assert (work / "snapshot").read_text() == "x"
        assert not (work / "pid").exists()      # cleanup was confirmed
        assert not (work / "returned").exists()

    def test_42_forced_termination_leaves_a_detectably_stale_marker(
            self, tmp_path):
        proc, work = _child(tmp_path, "normal")
        try:
            assert _wait_for(work / "ready"), proc.stderr.read()
            os.kill(proc.pid, signal.SIGTERM)
            assert _wait_for(work / "worker-stop", count=2)
            proc.kill()                          # SIGKILL: no cleanup runs
            proc.wait(JOIN)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(JOIN)
        marker = work / "pid"
        assert marker.read_text() == str(proc.pid)
        assert not (work / "snapshot").exists()
        assert main.check_running_instance(str(marker)) == (False, 0)


# ===========================================================================
# D-2 (owner-approved): repeated unexpected exceptions never deliberately
# escape the terminal hold; KeyboardInterrupt/SystemExit likewise.
# ===========================================================================

class _Unexpected(BaseException):
    """An unexpected, non-Exception interruption."""


class _ScriptedHoldEvent:
    """Stands in for the hold's Event: raises the scripted exceptions on
    successive wait() calls, then blocks for real (never returns), so the
    hold is observably parked in its wait and not spinning."""

    def __init__(self, script):
        self.script = list(script)
        self.calls = 0
        self.parked = threading.Event()
        self._never = threading.Event()

    def wait(self, timeout=None):
        self.calls += 1
        if self.script:
            raise self.script.pop(0)
        self.parked.set()
        self._never.wait()


class TestHoldKeepsPriority:

    def _held(self, runtime, script):
        orc, events = _orc(runtime=runtime)
        orc.order_executor = _Tripwire("executor")   # unproven -> HOLD
        ev = _ScriptedHoldEvent(script)
        orc._shutdown_hold_event = ev
        box = {}

        def owner():
            try:
                box["returned"] = orc.complete_shutdown(
                    sleep=lambda s: None, retry_interval=0.01)
            except BaseException as exc:      # an ESCAPE is the failure
                box["escaped"] = type(exc).__name__
        orc.request_shutdown()
        t = threading.Thread(target=owner, daemon=True)
        t.start()
        return orc, events, ev, t, box

    def test_50_repeated_unexpected_exceptions_never_escape_the_hold(
            self, runtime, caplog):
        script = [_Unexpected("1"), _Unexpected("2"), _Unexpected("3")]
        with caplog.at_level("WARNING"):
            orc, events, ev, t, box = self._held(runtime, script)
            assert ev.parked.wait(JOIN)        # all 3 raised; parked again
        assert t.is_alive() and box == {}
        touched = list(orc.order_executor.touched)
        hold = orc.operator_hold_report()
        assert hold["absorbed_in_hold"] == ["_Unexpected"] * 3
        assert "absorbed_by_cleanup_owner" not in hold
        assert ev.calls == 4
        assert hold["reason"] == "closure_unproven"
        assert hold["closure"]["authority"] == "revoked"
        assert orc.shutdown_state is ShutdownState.OPERATOR_HOLD
        assert orc._mutation_runtime is runtime and runtime._closed is False
        assert touched == ["close_ordinary_admission"]   # no new mutation
        assert orc.client.touched == []
        assert events == ["dashboard", "market_data", "tracker"]  # once
        assert "snapshot" not in events
        assert caplog.text.count("interrupt received in OPERATOR HOLD") == 3

    def test_51_keyboardinterrupt_and_systemexit_are_absorbed_too(
            self, runtime):
        script = [KeyboardInterrupt(), SystemExit(3), _Unexpected("x"),
                  KeyboardInterrupt()]
        orc, events, ev, t, box = self._held(runtime, script)
        assert ev.parked.wait(JOIN)
        assert t.is_alive() and box == {}
        hold = orc.operator_hold_report()
        assert hold["absorbed_in_hold"] == [
            "KeyboardInterrupt", "SystemExit", "_Unexpected",
            "KeyboardInterrupt"]
        assert orc._mutation_runtime is runtime and runtime._closed is False
        assert events == ["dashboard", "market_data", "tracker"]

    def test_52_repeated_shutdown_while_held_retries_nothing(self, runtime):
        orc, events, ev, t, box = self._held(runtime, [_Unexpected("1")])
        assert ev.parked.wait(JOIN)
        before = list(orc.order_executor.touched)
        for _ in range(3):
            assert orc.shutdown() is ShutdownState.OPERATOR_HOLD
        assert orc.order_executor.touched == before   # nothing re-attempted
        assert events == ["dashboard", "market_data", "tracker"]
        assert orc._mutation_runtime is runtime and runtime._closed is False
        assert t.is_alive() and box == {}

    def test_53_the_real_hold_wait_is_paced_not_spinning(
            self, runtime, caplog, monkeypatch):
        monkeypatch.setattr(ORC, "SHUTDOWN_HOLD_STATUS_LOG_INTERVAL_SECONDS",
                            0.05)
        orc, events = _orc(runtime=runtime)
        orc.order_executor = _Tripwire("executor")
        assert orc.shutdown() is ShutdownState.OPERATOR_HOLD
        with caplog.at_level("CRITICAL"):
            t = threading.Thread(target=orc._operator_hold_wait, daemon=True)
            t.start()
            time.sleep(0.5)
            n = caplog.text.count("OPERATOR HOLD continues")
        assert t.is_alive()
        assert 3 <= n <= 15, n          # paced by the real Event.wait
