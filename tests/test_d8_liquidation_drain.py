"""
tests/test_d8_liquidation_drain.py -- D8 lifecycle.
NEW behavioural coverage of the OWNER-APPROVED liquidation drain:

  new liquidation admission closes at step 1; an already-admitted liquidation
  may finish, but only within the ORIGINAL shutdown budget (deadline set once,
  never reset); still active at expiry -> OPERATOR_HOLD with the runtime
  retained; later completion does not release the hold.

REAL: Orchestrator.shutdown (bare object, the d8a test pattern), a real
MutationRuntime with a real LiquidationBoundary/authorizer/accepted trip
(HEAD fixture tests.test_liquidation_boundary.build), a real OrderExecutor on
that runtime. The adapter's client is HEAD's strict FakeClient whose
`liquidate_all` is parked on an Event so the scope is genuinely in flight.
"""
import threading
import time

import pytest

import core.orchestrator as ORC
from core.liquidation_boundary import LiquidationAdmissionClosedError
from core.order_executor import (OrdinaryAdmissionSignal,
                                 OrdinaryMutationClosedError, OrderExecutor)
from core.orchestrator import Orchestrator, ShutdownState
from tests.test_liquidation_boundary import FakeClient as LiqClient
from tests.test_liquidation_boundary import build, cap, succ
from tests.test_retry_reconciliation import (CONFIG, NOW, FakeAlerts,
                                             FakeClient, FakePosition,
                                             FakeRiskManager, FakeTrading,
                                             QuoteFetcher, decision, signal)
from tests.conftest import entry_intent

JOIN = 10.0


class _ParkedTrading(FakeTrading):
    """Parks an admitted flow at its FIRST status poll -- after the initial
    send, OUTSIDE the mutation lease -- so it can finish without needing the
    lease again while a liquidation holds it."""

    def __init__(self, **kw):
        super().__init__(**kw)
        self.parked = threading.Event()
        self.go = threading.Event()

    def get_order_by_id(self, oid):
        if not self.parked.is_set():
            self.parked.set()
            assert self.go.wait(JOIN)
        return super().get_order_by_id(oid)


class _Rig:
    def __init__(self, tmp_path, *, liquidation_in_flight, trading=None,
                 epoch=False):
        self.go = threading.Event()
        self.entered = threading.Event()

        def on_call():
            self.entered.set()
            assert self.go.wait(JOIN)
        self.liq = LiqClient(result=(succ(),), on_call=on_call)
        self.rt, _ = build(tmp_path / "rt", client=self.liq)
        if epoch:
            # PROPOSAL PR-7: REAL startup step 7a on this runtime. Nodes
            # built WITHOUT it remain as the epoch-absent negative controls.
            from tests.test_d8_epoch import open_epoch
            open_epoch(self.rt)
        self.trading = (trading if trading is not None else
                        FakeTrading(reads=[("new", 10.0, 0.0)]))
        # the shared signal, wired as _startup_components does.
        self.sig = OrdinaryAdmissionSignal()
        self.ex = OrderExecutor(
            FakeClient(self.trading, position=FakePosition(10)),
            FakeRiskManager(), config=CONFIG, now_fn=lambda: NOW,
            alert_manager=FakeAlerts(), quote_fetcher=QuoteFetcher(),
            submission_boundary=self.rt.submission_boundary,
            mutation_lease_manager=self.rt.mutation_lease_manager,
            cancel_boundary=self.rt.cancel_boundary,
            ordinary_admission_signal=self.sig)
        o = Orchestrator.__new__(Orchestrator)
        o._ordinary_admission_signal = self.sig
        o._shutdown_requested = False
        o._shutdown_stopped_components = set()
        o._shutdown_last_refusal = None
        o._shutdown_complete = False
        o._dry_run = False
        o.session_id = "d8-liq-drain"
        o.dashboard = o.market_data = o.tracker = None
        o._risk_worker = None
        o.order_executor = self.ex
        o._mutation_runtime = self.rt
        self.final = []
        o._save_snapshot = lambda: self.final.append("snapshot")
        o._print_session_summary = lambda: self.final.append("summary")
        self.orc = o
        self.thread = None
        self.box = {}
        if liquidation_in_flight:
            self.start_liquidation()

    def start_liquidation(self):
        def run():
            try:
                self.box["result"] = self.rt.liquidation_boundary.execute(
                    capability=cap(self.rt))
            except BaseException as exc:  # pragma: no cover - reported
                self.box["exc"] = exc
        self.thread = threading.Thread(target=run)
        self.thread.start()
        assert self.entered.wait(JOIN)
        assert self.rt.liquidation_scopes_active() == 1

    def finish(self):
        self.go.set()
        if self.thread is not None:
            self.thread.join(JOIN)
        if not getattr(self.rt, "_closed", True):
            try:
                self.rt.close()
            except Exception:
                pass


@pytest.fixture
def budget(monkeypatch):
    def _set(seconds):
        monkeypatch.setattr(ORC, "SHUTDOWN_DRAIN_BUDGET_SECONDS", seconds)
    return _set


class TestLiquidationDrain:

    def test_00_control_no_liquidation_completes_and_releases(self, tmp_path,
                                                               budget):
        budget(5.0)
        rig = _Rig(tmp_path, liquidation_in_flight=False)
        try:
            assert rig.orc.shutdown() is ShutdownState.COMPLETE
            assert rig.orc._mutation_runtime is None and rig.rt._closed
            assert rig.final == ["snapshot", "summary"]
            assert rig.liq.calls == 0
        finally:
            rig.finish()

    def test_01_admitted_liquidation_finishing_within_budget_completes(
            self, tmp_path, budget):
        budget(5.0)
        rig = _Rig(tmp_path, liquidation_in_flight=True)
        try:
            threading.Timer(0.3, rig.go.set).start()
            t0 = time.monotonic()
            assert rig.orc.shutdown() is ShutdownState.COMPLETE
            assert time.monotonic() - t0 < 5.0
            rig.thread.join(JOIN)
            assert rig.liq.calls == 1 and "exc" not in rig.box
            assert rig.rt._closed and rig.orc._mutation_runtime is None
            assert rig.final == ["snapshot", "summary"]
        finally:
            rig.finish()

    def test_02_still_active_at_expiry_holds_with_runtime_retained(
            self, tmp_path, budget):
        budget(0.4)
        rig = _Rig(tmp_path, liquidation_in_flight=True)
        try:
            t0 = time.monotonic()
            assert rig.orc.shutdown() is ShutdownState.OPERATOR_HOLD
            assert time.monotonic() - t0 < 3.0
            hold = rig.orc.operator_hold_report()
            assert hold["reason"] == "liquidation_drain_budget_expired"
            assert hold["liquidation_active_at_expiry"] == 1
            assert rig.orc._mutation_runtime is rig.rt
            assert not rig.rt._closed
            assert rig.final == []
            assert rig.orc.cleanup_confirmed() is False
        finally:
            rig.finish()

    def test_02e_opened_epoch_hold_records_liquidation_active_durably(
            self, tmp_path, budget):
        """PROPOSAL PR-7: same hold as test_02, but the process epoch is
        OPEN, so the 5a not-run is DURABLE (P5, `liquidation_active`) and
        never an in-memory epoch_not_opened outcome. No D8 broker contact."""
        import json
        from core.d8_shutdown import D8PassPhase
        budget(0.4)
        rig = _Rig(tmp_path, liquidation_in_flight=True, epoch=True)
        try:
            assert rig.orc.shutdown() is ShutdownState.OPERATOR_HOLD
            assert rig.orc.operator_hold_report()["reason"] == \
                "liquidation_drain_budget_expired"
            assert rig.orc._d8_pass_state is D8PassPhase.P5_NOT_RUN
            assert "liquidation_active" in rig.orc._d8_pass_detail
            assert "epoch_not_opened" not in rig.orc._d8_pass_detail
            payloads = [json.loads(l)["payload"] for l in open(
                rig.rt.session.writer.path, "rb").read().splitlines()]
            nr = [p for p in payloads if p["record_type"] ==
                  "d8_pass_not_run_v1"]
            assert [p["reason"] for p in nr] == ["liquidation_active"]
            assert nr[0]["process_epoch"] == rig.rt.epoch_id
            assert [p["record_type"] for p in payloads].count(
                "d8_pass_opened_v1") == 0
            assert rig.liq.calls == 1          # the liquidation only
        finally:
            rig.finish()

    def test_03_hold_refuses_new_liquidation_and_new_submission(
            self, tmp_path, budget):
        budget(0.4)
        rig = _Rig(tmp_path, liquidation_in_flight=True)
        try:
            assert rig.orc.shutdown() is ShutdownState.OPERATOR_HOLD
            with pytest.raises(LiquidationAdmissionClosedError):
                rig.rt.liquidation_boundary.execute(capability=cap(rig.rt))
            with pytest.raises(OrdinaryMutationClosedError) as err:
                rig.ex.submit_order(signal(side="sell"), decision(10.0),
                                    intent=entry_intent())
            assert err.value.scope == "flow"
            assert rig.liq.calls == 1                 # only the admitted one
            assert rig.trading.submitted == [] and rig.trading.cancels == []
        finally:
            rig.finish()

    def test_04_repeated_shutdown_does_not_redrain_or_reset_the_budget(
            self, tmp_path, budget):
        budget(0.4)
        rig = _Rig(tmp_path, liquidation_in_flight=True)
        try:
            assert rig.orc.shutdown() is ShutdownState.OPERATOR_HOLD
            deadline = rig.orc._shutdown_deadline
            for _ in range(3):
                t0 = time.monotonic()
                assert rig.orc.shutdown() is ShutdownState.OPERATOR_HOLD
                assert time.monotonic() - t0 < 0.1     # no second drain wait
            assert rig.orc._shutdown_deadline == deadline
            assert not rig.rt._closed and rig.final == []
        finally:
            rig.finish()

    def test_05_late_completion_does_not_release_the_terminal_hold(
            self, tmp_path, budget):
        budget(0.4)
        rig = _Rig(tmp_path, liquidation_in_flight=True)
        try:
            assert rig.orc.shutdown() is ShutdownState.OPERATOR_HOLD
            rig.go.set()
            rig.thread.join(JOIN)
            assert rig.liq.calls == 1 and "exc" not in rig.box
            assert rig.rt.liquidation_scopes_active() == 0
            assert rig.orc.shutdown() is ShutdownState.OPERATOR_HOLD
            assert rig.orc.shutdown_state is ShutdownState.OPERATOR_HOLD
            assert rig.orc._mutation_runtime is rig.rt and not rig.rt._closed
            assert rig.final == []
        finally:
            rig.finish()

    def test_06_flow_and_liquidation_drains_share_the_original_budget(
            self, tmp_path, budget):
        """The liquidation drain gets only what is LEFT of the one budget:
        a flow that drains late must not buy the liquidation a fresh one."""
        budget(0.6)
        trading = _ParkedTrading(reads=[("filled", "10", "10")])
        rig = _Rig(tmp_path, liquidation_in_flight=False, trading=trading)
        flow_box = {}

        def flow():
            try:
                flow_box["r"] = rig.ex.submit_order(
                    signal(side="sell"), decision(10.0),
                    intent=entry_intent())
            except BaseException as exc:  # pragma: no cover - reported
                flow_box["exc"] = exc
        ft = threading.Thread(target=flow)
        ft.start()
        try:
            assert trading.parked.wait(JOIN)     # flow admitted, lease free
            rig.start_liquidation()              # liquidation now in flight
            threading.Timer(0.4, trading.go.set).start()   # flow drains late
            t0 = time.monotonic()
            assert rig.orc.shutdown() is ShutdownState.OPERATOR_HOLD
            elapsed = time.monotonic() - t0
            ft.join(JOIN)
            assert rig.orc.operator_hold_report()["reason"] == \
                "liquidation_drain_budget_expired"
            assert elapsed < 0.85, elapsed                 # not 0.4 + 0.6
            assert "exc" not in flow_box, flow_box.get("exc")
            assert len(trading.submitted) == 1 and trading.cancels == []
            assert rig.orc.operator_hold_report()["flows_active_now"] == 0
            assert not rig.rt._closed
        finally:
            trading.go.set()
            rig.finish()
            ft.join(JOIN)
