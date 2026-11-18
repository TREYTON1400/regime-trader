"""
tests/test_d8_admission_gate.py -- D8 lifecycle.
NEW behavioural coverage; not a replacement for any original assertion.

Ordinary flow admission and ticket-scoped cancellation (approved C-1), driven
through the REAL `OrderExecutor.submit_order` / `_protected_cancel` with the
repository's own strict offline fakes and real capabilities (one real
MutationRuntime per test, closed by the autouse fixture in conftest).

Each refusal test is paired with an OPEN control on the same path, so a fake
that never reaches the broker cannot make a refusal look like containment.
These nodes FAIL if `enter_flow` is removed from `submit_order` (late submit
is no longer refused at flow entry, before any broker read) and if the flow
ticket is not threaded (the admitted in-flow cancellation is then refused).
"""
import threading
import uuid

import pytest

from core.orchestrator import Orchestrator, ShutdownState
from core.order_executor import (OrdinaryAdmissionSignal,
                                 OrdinaryMutationClosedError, OrderExecutor)
from tests.conftest import entry_intent, mutation_capabilities
from tests.test_retry_reconciliation import (CONFIG, NOW, FakeAlerts,
                                             FakeClient, FakePosition,
                                             FakeRiskManager, FakeTrading,
                                             QuoteFetcher, decision, signal)

UNFILLED = [("new", "10", "0"), ("canceled", "10", "0")]   # canonical script (test_retry_reconciliation.py:422)
JOIN = 10.0


def _executor(trading, *, sig=None):
    client = FakeClient(trading, position=FakePosition(10))
    boundary, lease, cancel = mutation_capabilities()
    ex = OrderExecutor(client, FakeRiskManager(), config=CONFIG,
                       now_fn=lambda: NOW, alert_manager=FakeAlerts(),
                       quote_fetcher=QuoteFetcher(),
                       submission_boundary=boundary,
                       mutation_lease_manager=lease, cancel_boundary=cancel,
                       ordinary_admission_signal=sig)
    return ex, client


def _sell(ex):
    return ex.submit_order(signal(side="sell"), decision(10.0),
                           intent=entry_intent())


class _ParkedTrading(FakeTrading):
    """Parks the flow right after its INITIAL send returns."""

    def __init__(self, **kw):
        super().__init__(**kw)
        self.parked = threading.Event()
        self.go = threading.Event()

    def submit_order(self, order_data=None):
        order = super().submit_order(order_data)
        if len(self.submitted) == 1:
            self.parked.set()
            assert self.go.wait(JOIN)
        return order


class TestFlowAdmission:

    def test_00_control_open_admission_reaches_the_broker(self):
        trading = FakeTrading(reads=UNFILLED)
        ex, client = _executor(trading)
        _sell(ex)
        # initial send, in-flow reconciliation DELETE, market retry
        assert len(trading.submitted) == 2
        assert len(trading.cancels) == 1
        assert client.position_calls >= 1

    def test_01_late_submit_is_refused_at_flow_entry_before_any_broker_read(
            self):
        trading = FakeTrading(reads=UNFILLED)
        ex, client = _executor(trading)
        ex.close_ordinary_admission()
        with pytest.raises(OrdinaryMutationClosedError) as err:
            _sell(ex)
        assert err.value.scope == "flow"
        assert trading.submitted == [] and trading.cancels == []
        assert trading.read_count == 0 and client.position_calls == 0
        assert ex.ordinary_flows_active() == 0

    def test_02_pre_close_signal_alone_refuses_a_new_flow(self):
        sig = OrdinaryAdmissionSignal()
        trading = FakeTrading(reads=UNFILLED)
        ex, client = _executor(trading, sig=sig)
        sig.closing = True                       # the OD-PS1 plain store
        with pytest.raises(OrdinaryMutationClosedError) as err:
            _sell(ex)
        assert err.value.scope == "flow"
        assert trading.submitted == [] and client.position_calls == 0


class TestTicketScopedCancellation:

    def test_10_admitted_flow_completes_its_ticketed_cancel_after_closure(
            self):
        trading = _ParkedTrading(reads=UNFILLED)
        ex, _ = _executor(trading)
        box = {}

        def flow():
            try:
                box["result"] = _sell(ex)
            except BaseException as exc:  # pragma: no cover - reported
                box["exc"] = exc
        t = threading.Thread(target=flow)
        t.start()
        assert trading.parked.wait(JOIN)
        assert ex.ordinary_flows_active() == 1
        ex.close_ordinary_admission()            # closure while in flight
        trading.go.set()
        t.join(JOIN)
        assert not t.is_alive() and "exc" not in box, box.get("exc")
        # PERMITTED: exactly one in-flow DELETE (ticketed); FORBIDDEN: retry
        assert len(trading.cancels) == 1
        assert len(trading.submitted) == 1
        assert box["result"].success is False
        assert "ordinary_mutation_closed" in box["result"].message
        assert ex.ordinary_flows_active() == 0

    def test_11_control_outside_flow_cancel_is_admitted_while_open(self):
        trading = FakeTrading(reads=UNFILLED)
        ex, _ = _executor(trading)
        ex._protected_cancel(broker_order_id=str(uuid.uuid4()), symbol="SPY")
        assert len(trading.cancels) == 1

    def test_12_outside_flow_cancel_is_refused_after_closure(self):
        trading = FakeTrading(reads=UNFILLED)
        ex, _ = _executor(trading)
        ex.close_ordinary_admission()
        with pytest.raises(OrdinaryMutationClosedError) as err:
            ex._protected_cancel(broker_order_id=str(uuid.uuid4()),
                                 symbol="SPY")
        assert err.value.scope == "cancel_outside_admitted_flow"
        assert trading.cancels == []

    def test_13_a_ticket_held_by_another_thread_is_refused(self):
        trading = FakeTrading(reads=UNFILLED)
        ex, _ = _executor(trading)
        gate = ex._ordinary_admission
        got, release = threading.Event(), threading.Event()
        box = {}

        def holder():
            with gate.enter_flow() as ticket:
                box["ticket"] = ticket
                got.set()
                assert release.wait(JOIN)
        t = threading.Thread(target=holder)
        t.start()
        assert got.wait(JOIN)
        ex.close_ordinary_admission()
        try:
            with pytest.raises(OrdinaryMutationClosedError):
                gate.require_cancel_admissible(box["ticket"])
        finally:
            release.set()
            t.join(JOIN)


class TestShutdownClosesCombinedAdmission:
    """The REAL `Orchestrator.shutdown` step 1 closes ordinary
    admission through TWO redundant closures: the shared orchestrator-owned
    signal (wired exactly as `_startup_components` wires it) and the
    executor gate. These nodes assert BEHAVIOUR only (a late submit never
    reaches the broker), so removing ONE redundant closure need not fail;
    removing BOTH (the effective combined admission) must."""

    def _wired(self):
        sig = OrdinaryAdmissionSignal()
        trading = FakeTrading(reads=UNFILLED)
        ex, client = _executor(trading, sig=sig)
        o = Orchestrator.__new__(Orchestrator)
        o._shutdown_requested = False
        o._shutdown_stopped_components = set()
        o._shutdown_last_refusal = None
        o._shutdown_complete = False
        o._dry_run = False
        o.session_id = "d8-combined"
        o.dashboard = o.market_data = o.tracker = None
        o._risk_worker = None
        o.order_executor = ex
        o._ordinary_admission_signal = sig
        o._mutation_runtime = None
        final = []
        o._save_snapshot = lambda: final.append("snapshot")
        o._print_session_summary = lambda: final.append("summary")
        return o, ex, client, trading, final

    def test_20_open_control_the_wired_executor_reaches_the_broker(self):
        o, ex, client, trading, final = self._wired()
        _sell(ex)
        assert len(trading.submitted) == 2 and len(trading.cancels) == 1
        assert client.position_calls >= 1

    def test_21_after_real_shutdown_a_late_submit_never_reaches_the_broker(
            self):
        o, ex, client, trading, final = self._wired()
        assert o.shutdown() is ShutdownState.COMPLETE
        assert final == ["snapshot", "summary"]
        with pytest.raises(OrdinaryMutationClosedError) as err:
            _sell(ex)
        assert err.value.scope == "flow"
        assert trading.submitted == [] and trading.cancels == []
        assert trading.read_count == 0 and client.position_calls == 0
