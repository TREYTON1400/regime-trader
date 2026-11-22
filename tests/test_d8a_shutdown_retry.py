"""
tests/test_d8a_shutdown_retry.py -- D8-A retryable shutdown cleanup.

Shutdown separates ADMISSION (`_shutdown_requested`, closed by the first
call and never reopened) from COMPLETION (`_shutdown_complete`, recorded
only after finalization). A release refused under a live risk worker or an
in-flight protected liquidation propagates, keeps the exact runtime, and
can be RETRIED; the retry finishes and finalizes once; a completed
shutdown is a no-op; overlapping calls never run teardown twice.

Real runtime composition throughout (real journals, a real
`MutationRuntime`, a real protected liquidation held in flight), with
controlled workers and strict fakes. Synchronization is by events and
bounded joins, never by sleeping. No attempt contacts a broker.
"""
import threading
import time
from types import SimpleNamespace

import pytest

import core.mutation_journal as J
import core.orchestrator as ORC
from core.liquidation_boundary import (
    LiquidationAdmissionClosedError,
)
from core.liquidation_boundary import LiquidationRuntimeBusyError
from core.orchestrator import Orchestrator, ShutdownState
from core.orchestrator import WorkerNotQuiescentError
from core.risk_off_worker import WorkerStopResult
from tests.test_d8a_shutdown_containment import (
    WARNING_HEAD,
    _AdmissionOnlyExecutor,
    _admission_calls_ok,
    _Tripwire,
    _trap_real_broker,  # noqa: F401 -- autouse fixture, re-armed here
)
from tests.test_in_process_outstanding_target import runtime  # noqa: F401
from tests.test_liquidation_boundary import FakeClient, build, cap

JOIN = 10.0
NOT_Q = WorkerStopResult.NOT_QUIESCENT
QUIESCENT = WorkerStopResult.QUIESCENT


class _Worker:
    """
    A risk-off worker double. `answer` is what EVERY stop() returns until
    the test changes it -- one attempt calls stop() more than once (step 4b
    and again inside the release), so a per-call script would be fragile.
    """

    def __init__(self, answer, *, entered=None, release=None):
        self.answer = answer
        self.stops = 0
        self.entered = entered
        self.release = release

    def stop(self, timeout):
        self.stops += 1
        if self.entered is not None:
            self.entered.set()
            assert self.release.wait(JOIN)
        return self.answer


class _Component:
    """A component whose stop must run exactly once."""

    def __init__(self, name, events, on_stop=None):
        self.name, self.events, self.on_stop = name, events, on_stop

    def _stop(self):
        self.events.append(self.name)
        if self.on_stop is not None:
            self.on_stop()

    stop = unsubscribe_all = _stop


def _orc(*, runtime=None, worker=None, dry_run=False):
    events = []
    orc = Orchestrator.__new__(Orchestrator)
    # The shutdown state `__init__` creates.
    orc._shutdown_requested = False
    orc._shutdown_stopped_components = set()
    orc._shutdown_last_refusal = None
    orc._shutdown_complete = False
    orc._dry_run = dry_run
    orc.session_id = "d8a-retry"
    orc.dashboard = _Component("dashboard.stop", events)
    orc.market_data = _Component("market_data.unsubscribe_all", events)
    orc.tracker = _Component("tracker.stop", events)
    orc.client = _Tripwire("client")
    orc.order_executor = _AdmissionOnlyExecutor("executor")
    orc._mutation_runtime = runtime
    if worker is not None:
        orc._risk_worker = worker
    orc._save_snapshot = lambda: events.append("snapshot")
    orc._print_session_summary = lambda: events.append("summary")
    return orc, events


def _count_closes(rt):
    calls = []
    real = rt.close

    def close():
        calls.append(1)
        return real()
    rt.close = close
    return calls


def _offline(caplog):
    return [r for r in caplog.records
            if r.getMessage().startswith("System offline")]


def _no_broker(orc):
    assert orc.order_executor.touched == []
    assert orc.client.touched == []
    assert _admission_calls_ok(orc.order_executor)


COMPONENTS = ["dashboard.stop", "market_data.unsubscribe_all",
              "tracker.stop"]


# ===========================================================================
# A. Worker non-quiescent: refuse, retry completes, third is a no-op
# ===========================================================================

class TestWorkerRetry:

    def test_a1_refuse_then_retry_then_no_op(self, runtime, caplog):
        writer = runtime.session.writer
        closes = _count_closes(runtime)
        worker = _Worker(NOT_Q)
        orc, events = _orc(runtime=runtime, worker=worker)

        with caplog.at_level("WARNING"):
            with pytest.raises(WorkerNotQuiescentError):
                orc.shutdown()
        # Refused: the exact runtime is retained and still open; nothing
        # was finalized and nothing claimed to be offline.
        assert orc._mutation_runtime is runtime
        assert writer.state is J.WriterState.READY
        assert closes == []
        assert events == COMPONENTS
        assert _offline(caplog) == []
        assert orc._shutdown_requested is True
        assert orc._shutdown_complete is False

        # The worker becomes quiescent; the retry completes.
        worker.answer = QUIESCENT
        caplog.clear()
        with caplog.at_level("WARNING"):
            orc.shutdown()
        assert orc._mutation_runtime is None
        assert writer.state is J.WriterState.CLOSED
        assert closes == [1]
        # Component teardown was NOT re-run; finalization ran once.
        assert events == COMPONENTS + ["snapshot", "summary"]
        assert len(_offline(caplog)) == 1
        assert "Retrying shutdown cleanup" in caplog.text
        assert orc._shutdown_complete is True

        # Third call: a no-op.
        caplog.clear()
        stops_before = worker.stops
        with caplog.at_level("WARNING"):
            orc.shutdown()
        assert events == COMPONENTS + ["snapshot", "summary"]
        assert closes == [1] and worker.stops == stops_before
        assert caplog.text == ""
        _no_broker(orc)

    def test_a2_repeated_refusals_stay_refused_and_retained(self, runtime):
        worker = _Worker(NOT_Q)
        orc, events = _orc(runtime=runtime, worker=worker)
        for _ in range(3):
            with pytest.raises(WorkerNotQuiescentError):
                orc.shutdown()
            assert orc._mutation_runtime is runtime
            assert runtime.session.writer.state is J.WriterState.READY
        assert events == COMPONENTS
        assert orc._shutdown_complete is False
        _no_broker(orc)
        worker.answer = QUIESCENT
        orc.shutdown()
        assert orc._mutation_runtime is None


# ===========================================================================
# B. Active protected liquidation: refuse, finish, retry closes the SAME one
# ===========================================================================

class TestLiquidationRetry:

    # REPLACEMENT of HEAD test_b1 (owner-approved test contract). The HEAD test
    # expected an immediate LiquidationRuntimeBusyError and a busy-retry.
    # The OWNER-APPROVED drain supersedes that: an ADMITTED liquidation may
    # finish inside the ONE original shutdown budget; still active at
    # expiry -> terminal OPERATOR_HOLD, runtime/journal retained; a late
    # completion never releases the hold. Every original assertion is kept
    # or mapped to a stronger one (see REPORT mapping). A REAL admitted scope
    # (real runtime, boundary, journal, authorizer, accepted trip); the
    # adapter is HEAD's strict FakeClient parked on an Event that THIS test
    # controls -- never the fake's own join timeout.

    def _start(self, tmp_path, monkeypatch, budget):
        monkeypatch.setattr(ORC, "SHUTDOWN_DRAIN_BUDGET_SECONDS", budget)
        entered, release = threading.Event(), threading.Event()

        def on_call():
            entered.set()
            assert release.wait(JOIN)

        client = FakeClient(on_call=on_call)
        rt, _ = build(tmp_path, client=client)
        writer = rt.session.writer
        real_close = rt.close
        closes = _count_closes(rt)
        c = cap(rt)
        done = []
        t = threading.Thread(target=lambda: done.append(
            rt.liquidation_boundary.execute(capability=c)))
        t.start()
        assert entered.wait(JOIN)
        assert rt.liquidation_scopes_active() == 1   # a REAL admitted scope
        return SimpleNamespace(rt=rt, client=client, writer=writer,
                               closes=closes, done=done, t=t,
                               release=release, real_close=real_close)

    def _finish(self, s):
        s.release.set()
        s.t.join(JOIN)
        if not s.rt._closed:
            s.real_close()                 # test cleanup only, after asserts

    def test_b1a_admitted_liquidation_completes_before_expiry_then_one_release(
            self, tmp_path, caplog, monkeypatch):
        s = self._start(tmp_path, monkeypatch, 5.0)
        waits = []
        real_wait = s.rt.wait_liquidation_drained

        def observed_wait(timeout, *a, **k):
            waits.append(timeout)
            threading.Timer(0.2, s.release.set).start()  # finishes DURING drain
            return real_wait(timeout, *a, **k)
        s.rt.wait_liquidation_drained = observed_wait
        orc, events = _orc(runtime=s.rt)
        try:
            t0 = time.monotonic()
            with caplog.at_level("WARNING"):
                state = orc.shutdown()
            elapsed = time.monotonic() - t0
            assert state is ShutdownState.COMPLETE
            assert len(waits) == 1 and 0.0 < waits[0] <= 5.0   # ONE budget
            assert 0.15 <= elapsed < 5.0
            assert orc._shutdown_admission_closure["liquidation_active"] == 1
            s.t.join(JOIN)
            assert not s.t.is_alive() and len(s.done) == 1
            assert s.client.calls == 1            # exactly one liquidation
            assert orc._mutation_runtime is None
            assert s.writer.state is J.WriterState.CLOSED
            assert s.closes == [1]                # the same runtime, once
            assert events == COMPONENTS + ["snapshot", "summary"]
            assert len(_offline(caplog)) == 1
            assert orc.shutdown() is ShutdownState.COMPLETE    # no-op
            assert s.closes == [1]
            assert events == COMPONENTS + ["snapshot", "summary"]
            _no_broker(orc)
        finally:
            self._finish(s)

    def test_b1b_still_active_at_expiry_holds_with_the_same_runtime(
            self, tmp_path, caplog, monkeypatch):
        s = self._start(tmp_path, monkeypatch, 0.3)
        orc, events = _orc(runtime=s.rt)
        try:
            t0 = time.monotonic()
            with caplog.at_level("WARNING"):
                state = orc.shutdown()
            elapsed = time.monotonic() - t0
            assert state is ShutdownState.OPERATOR_HOLD        # DIRECT
            assert orc.shutdown_state is ShutdownState.OPERATOR_HOLD
            rep = orc.operator_hold_report()
            assert rep["reason"] == "liquidation_drain_budget_expired"
            assert rep["liquidation_active_at_entry"] == 1
            assert rep["liquidation_active_at_expiry"] == 1
            assert rep["budget_seconds"] == 0.3
            assert rep["runtime_owned"] is True
            assert 0.25 <= elapsed < 3.0          # bounded by the ONE budget
            assert orc._mutation_runtime is s.rt
            assert s.writer.state is J.WriterState.READY
            assert s.closes == []                 # release never attempted
            assert _offline(caplog) == []
            assert events == COMPONENTS           # no snapshot/summary
            assert orc.cleanup_confirmed() is False
            assert s.client.calls == 1
            _no_broker(orc)
        finally:
            self._finish(s)

    def test_b1c_late_completion_neither_releases_nor_resets_the_deadline(
            self, tmp_path, caplog, monkeypatch):
        s = self._start(tmp_path, monkeypatch, 0.3)
        orc, events = _orc(runtime=s.rt)
        try:
            with caplog.at_level("WARNING"):
                assert orc.shutdown() is ShutdownState.OPERATOR_HOLD
                deadline = orc._shutdown_deadline
                s.release.set()
                s.t.join(JOIN)
                assert not s.t.is_alive() and len(s.done) == 1
                assert s.client.calls == 1
                assert s.rt.liquidation_scopes_active() == 0
                for _ in range(3):
                    t0 = time.monotonic()
                    assert orc.shutdown() is ShutdownState.OPERATOR_HOLD
                    assert time.monotonic() - t0 < 0.1     # no re-drain
            assert orc._shutdown_deadline == deadline      # never reset
            assert orc._mutation_runtime is s.rt
            assert s.writer.state is J.WriterState.READY
            assert s.closes == []                  # no automatic release
            assert events == COMPONENTS
            assert _offline(caplog) == []
            assert orc.cleanup_confirmed() is False
            assert orc.operator_hold_report()["runtime_owned"] is True
            _no_broker(orc)
        finally:
            self._finish(s)

    def test_b1d_no_new_liquidation_while_held_before_or_after_completion(
            self, tmp_path, caplog, monkeypatch):
        s = self._start(tmp_path, monkeypatch, 0.3)
        orc, events = _orc(runtime=s.rt)
        try:
            assert orc.shutdown() is ShutdownState.OPERATOR_HOLD
            with pytest.raises(LiquidationAdmissionClosedError):
                s.rt.liquidation_boundary.execute(capability=cap(s.rt))
            assert s.client.calls == 1
            late_cap = cap(s.rt)       # issued while held, BEFORE completion
            s.release.set()
            s.t.join(JOIN)
            assert len(s.done) == 1
            # After completion the boundary has revoked authority, so a NEW
            # capability is refused even earlier (MutationHaltError); a
            # capability issued before completion is refused at execute.
            from core.mutation_authority import MutationHaltError
            with pytest.raises(MutationHaltError):
                cap(s.rt)
            with pytest.raises((LiquidationAdmissionClosedError,
                                MutationHaltError)) as late:
                s.rt.liquidation_boundary.execute(capability=late_cap)
            print("b1d late refusal type:", type(late.value).__name__)
            assert s.client.calls == 1            # only the admitted one
            assert orc.shutdown() is ShutdownState.OPERATOR_HOLD
            assert s.closes == []
            _no_broker(orc)
        finally:
            self._finish(s)


    def test_b1e_defensive_busy_at_close_with_a_real_scope(
            self, tmp_path, caplog, monkeypatch):
        """
        DEFENSIVE BRANCH ONLY -- not drain coverage and NOT a production-path
        claim. The approved shutdown cannot reach this branch with a real
        scope: step 1 closes liquidation admission atomically under the
        lifecycle-gate lock, the drain proceeds only at active == 0, and no
        scope can begin afterwards. No production code executes a
        liquidation concurrently with startup cleanup (the other callers of
        the helper). The branch is therefore exercised by calling the SHARED
        release helper `_release_mutation_runtime()` DIRECTLY while a REAL
        admitted scope (real runtime, boundary, journal, authorizer,
        accepted trip) is in flight -- a direct-helper composition, labelled
        as such.
        """
        s = self._start(tmp_path, monkeypatch, 5.0)
        orc, events = _orc(runtime=s.rt)
        try:
            with caplog.at_level("WARNING"):
                with pytest.raises(LiquidationRuntimeBusyError):
                    orc._release_mutation_runtime()
            # Busy refusal: NOTHING was closed and NOTHING was forgotten.
            assert s.closes == [1]                 # attempted once, refused
            assert orc._mutation_runtime is s.rt   # the exact runtime kept
            assert s.rt._closed is False
            assert s.writer.state is J.WriterState.READY
            assert s.rt.liquidation_scopes_active() == 1   # scope retained
            assert ("refusing to release the mutation runtime: a protected "
                    "liquidation is in progress") in caplog.text
            # close() closed admission atomically even while refusing.
            with pytest.raises(LiquidationAdmissionClosedError):
                s.rt.liquidation_boundary.execute(capability=cap(s.rt))
            assert s.client.calls == 1
            # The admitted scope completes; ONE later close succeeds.
            s.release.set()
            s.t.join(JOIN)
            assert not s.t.is_alive() and len(s.done) == 1
            assert s.rt.liquidation_scopes_active() == 0
            orc._release_mutation_runtime()
            assert s.closes == [1, 1]
            assert orc._mutation_runtime is None
            assert s.rt._closed is True
            assert s.writer.state is J.WriterState.CLOSED
            assert s.client.calls == 1            # exactly one liquidation
            assert events == []                   # no finalization here
            _no_broker(orc)
        finally:
            self._finish(s)


# ===========================================================================
# C. Admission stays closed through refusal and retry
# ===========================================================================

class _AdmissionProxy:
    """Exposes ONLY `_shutdown_requested`; records every other read."""

    def __init__(self):
        object.__setattr__(self, "reads", [])

    def __getattribute__(self, name):
        if name in ("reads", "__class__"):
            return object.__getattribute__(self, name)
        if name == "_shutdown_requested":
            return True
        object.__getattribute__(self, "reads").append(name)
        raise AssertionError("bar handler read %s after shutdown" % name)


def _assert_bar_handlers_do_nothing():
    for handler, args in ((Orchestrator._on_bar, ("SPY", None)),
                          (Orchestrator._on_crypto_bar, ("BTC/USD", {}))):
        proxy = _AdmissionProxy()
        assert handler(proxy, *args) is None
        assert proxy.reads == [], (handler.__name__, proxy.reads)


class TestAdmission:

    def test_c1_admission_never_reopens_and_bars_do_no_work(self, runtime):
        worker = _Worker(NOT_Q)
        orc, events = _orc(runtime=runtime, worker=worker)
        # Every collaborator a bar handler would touch fails if touched.
        for name in ("market_data_bars", "hmm_engine", "risk_manager",
                     "strategy_orchestrator"):
            setattr(orc, name, _Tripwire(name))

        with pytest.raises(WorkerNotQuiescentError):
            orc.shutdown()
        assert orc._shutdown_requested is True
        # A late bar while the retry is pending does no work at all. The
        # handlers swallow their own exceptions, so "returned None" proves
        # nothing; a proxy `self` that RECORDS every attribute read except
        # the admission flag does.
        _assert_bar_handlers_do_nothing()
        assert orc.order_executor.touched == []

        worker.answer = QUIESCENT
        orc.shutdown()
        assert orc._shutdown_requested is True
        _assert_bar_handlers_do_nothing()
        _no_broker(orc)

    def test_c2_the_flag_is_never_written_false(self):
        import ast
        import inspect

        import core.orchestrator as ORC
        tree = ast.parse(inspect.getsource(ORC))
        klass = next(n for n in tree.body if isinstance(n, ast.ClassDef)
                     and n.name == "Orchestrator")
        writes = []
        for fn in klass.body:
            if not isinstance(fn, ast.FunctionDef):
                continue
            for n in ast.walk(fn):
                targets = (n.targets if isinstance(n, ast.Assign) else
                           [n.target] if isinstance(n, (ast.AnnAssign,
                                                        ast.AugAssign))
                           else [])
                for tgt in targets:
                    if isinstance(tgt, ast.Attribute) \
                            and tgt.attr == "_shutdown_requested":
                        writes.append((fn.name, ast.unparse(n.value)))
        # Only ever set True: by the signal-safe request and by the attempt.
        assert sorted(writes) == [("__init__", "False"),
                                  ("request_shutdown", "True"),
                                  ("shutdown", "True")], writes


# ===========================================================================
# D. Finalization only after a successful release, and only once
# ===========================================================================

class TestFinalization:

    def test_d1_finalization_follows_release_and_runs_once(self, runtime,
                                                           caplog):
        order = []
        real_close = runtime.close
        runtime.close = lambda: (order.append("runtime.close"),
                                 real_close())[1]
        worker = _Worker(NOT_Q)
        orc, events = _orc(runtime=runtime, worker=worker)
        orc._save_snapshot = lambda: order.append("snapshot")
        orc._print_session_summary = lambda: order.append("summary")
        with pytest.raises(WorkerNotQuiescentError):
            orc.shutdown()
        assert order == []
        worker.answer = QUIESCENT
        with caplog.at_level("WARNING"):
            orc.shutdown()
            orc.shutdown()
        assert order == ["runtime.close", "snapshot", "summary"]
        assert len(_offline(caplog)) == 1

    def test_d2_a_failed_snapshot_is_not_completion(self, runtime):
        """
        Finalization that RAISES is not completion: the error propagates,
        no "System offline" is claimed, and a later call finalizes. The
        runtime released in the first attempt is not released twice.
        """
        closes = _count_closes(runtime)
        orc, events = _orc(runtime=runtime)
        boom = [True]

        def snapshot():
            if boom[0]:
                boom[0] = False
                raise RuntimeError("snapshot failed")
            events.append("snapshot")
        orc._save_snapshot = snapshot
        with pytest.raises(RuntimeError, match="snapshot failed"):
            orc.shutdown()
        assert orc._shutdown_complete is False and closes == [1]
        orc.shutdown()
        assert orc._shutdown_complete is True
        assert closes == [1]
        assert events == COMPONENTS + ["snapshot", "summary"]


# ===========================================================================
# E. Concurrent and reentrant shutdown
# ===========================================================================

class TestOverlap:

    def test_e1_a_concurrent_caller_returns_without_waiting(self, runtime,
                                                            caplog):
        """
        A competing caller does NO teardown and does not wait: it returns
        while the first attempt is still blocked inside the worker stop.
        No deadlock, no double teardown, one finalization.
        """
        entered, release = threading.Event(), threading.Event()
        worker = _Worker(QUIESCENT, entered=entered, release=release)
        closes = _count_closes(runtime)
        orc, events = _orc(runtime=runtime, worker=worker)
        errors = []

        def first():
            try:
                orc.shutdown()
            except BaseException as exc:          # pragma: no cover
                errors.append(exc)

        a = threading.Thread(target=first)
        with caplog.at_level("WARNING"):
            a.start()
            assert entered.wait(JOIN)
            b_done = threading.Event()
            b = threading.Thread(target=lambda: (orc.shutdown(),
                                                 b_done.set()))
            b.start()
            assert b_done.wait(JOIN), "the competing caller blocked"
            b.join(JOIN)
            # The competing call returned while A still holds the attempt.
            assert a.is_alive()
            assert events == COMPONENTS
            assert orc._shutdown_complete is False
            release.set()
            a.join(JOIN)
        assert not a.is_alive() and errors == []
        assert "Shutdown already in progress" in caplog.text
        assert events == COMPONENTS + ["snapshot", "summary"]
        assert closes == [1]
        assert len(_offline(caplog)) == 1

    def test_e2_a_reentrant_call_returns_and_the_outer_finishes(
            self, runtime, caplog):
        """
        A callback inside teardown that calls shutdown() again on the SAME
        thread -- e.g. a signal handler -- returns immediately; the outer
        attempt finishes once. A blocking lock here would deadlock.
        """
        orc, events = _orc(runtime=runtime)
        inner = []

        def reenter():
            inner.append("entered")
            orc.shutdown()
            inner.append("returned")
        orc.dashboard = _Component("dashboard.stop", events, on_stop=reenter)
        with caplog.at_level("WARNING"):
            orc.shutdown()
        assert inner == ["entered", "returned"]
        assert events == COMPONENTS + ["snapshot", "summary"]
        assert "Shutdown already in progress" in caplog.text
        assert len(_offline(caplog)) == 1
        assert orc._mutation_runtime is None

    def test_e3_a_competing_call_during_a_refused_attempt_then_retry(
            self, runtime):
        entered, release = threading.Event(), threading.Event()
        worker = _Worker(NOT_Q, entered=entered, release=release)
        orc, events = _orc(runtime=runtime, worker=worker)
        raised = []

        def first():
            try:
                orc.shutdown()
            except WorkerNotQuiescentError as exc:
                raised.append(exc)

        a = threading.Thread(target=first)
        a.start()
        assert entered.wait(JOIN)
        orc.shutdown()                      # competing: returns at once
        release.set()
        a.join(JOIN)
        assert not a.is_alive() and len(raised) == 1
        assert orc._mutation_runtime is runtime
        worker.entered = None
        worker.answer = QUIESCENT
        orc.shutdown()                      # retry completes
        assert orc._mutation_runtime is None
        assert events == COMPONENTS + ["snapshot", "summary"]


# ===========================================================================
# F. Containment holds on every attempt
# ===========================================================================

class TestContainment:

    @pytest.mark.parametrize("dry_run", [False, True])
    def test_f1_every_attempt_sends_nothing_and_warns_accurately(
            self, runtime, caplog, dry_run):
        worker = _Worker(NOT_Q)
        orc, events = _orc(runtime=runtime, worker=worker, dry_run=dry_run)
        with caplog.at_level("INFO"):
            for _ in range(2):
                with pytest.raises(WorkerNotQuiescentError):
                    orc.shutdown()
            worker.answer = QUIESCENT
            orc.shutdown()
            orc.shutdown()
        _no_broker(orc)
        warns = [r for r in caplog.records if WARNING_HEAD in r.getMessage()]
        dry = [r for r in caplog.records
               if "[DRY RUN] Shutdown performed no broker cancellation"
               in r.getMessage()]
        # One accurate statement per ATTEMPT that ran (three), none for the
        # completed no-op; never a count, never a success claim.
        d8 = [r for r in caplog.records
              if r.getMessage().startswith("D8 SHUTDOWN REPORT:")]
        if dry_run:
            assert len(dry) == 3 and warns == []
        else:
            # D-8A REPLACEMENT: the runtime is D8-capable, so each ATTEMPT
            # that ran yields exactly ONE factual D8 report (deferred twice,
            # then not run) and the legacy warning is never repeated.
            assert len(d8) == 3 and warns == [] and dry == []
            assert all(r.levelname == "WARNING" for r in d8)
            msgs = [r.getMessage() for r in d8]
            assert "D8 deferred: risk worker not quiescent" in msgs[0]
            assert "D8 deferred: risk worker not quiescent" in msgs[1]
            assert "no order examined; broker state not observed" in msgs[2]
        assert "Cancelled" not in caplog.text
