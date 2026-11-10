"""
R-W1 (OD-4): production producers already emit exact library types.

B-SNAPSHOT converts an allowlisted subclass and refuses everything else that
is not an exact library type. These tests drive the REAL production
producers of journal records and assert that none of them depends on that
conversion: every record a production producer hands the writer comes back
from the snapshot as the SAME object (nothing needed converting), and none
is refused.

Producers driven here:

  * `OrderExecutor._protected_initial_submit` with real alpaca-py
    `LimitOrderRequest` and `MarketOrderRequest` (submission PREPARED and
    transition);
  * `CancelBoundary.cancel` (cancellation PREPARED and transition);
  * `reconcile_cancellation_debt` (cancellation transition);
  * `LiquidationBoundary.execute` through a real runtime, including the
    accepted trip (`risk_trip_coordinator`), the PREPARED and the outcome;
  * `read_liquidation_recovery` (recovery observation);
  * the submission observation recorder and determination pass;
  * `JournalBaselineStore.record`, with values shaped as the risk worker
    shapes them (`float(...)`, `clock().astimezone(timezone.utc)`).

This is finite evidence about today's producers, not a universal proof:
an injected clock or a new producer must be re-checked here.
"""
from __future__ import annotations

import datetime as dt
import enum
import pathlib
import sys

import pytest

import core.mutation_journal as J
import core.mutation_journal_record as R
import tests.test_cancel_boundary as CT
import tests.test_cancel_reconciler as TCR
import tests.test_liquidation_boundary as LT
import tests.test_liquidation_recovery_reader as LRR
import tests.test_mutation_journal_submission_integrity as SI
import tests.test_protected_submit as PS
from alpaca.trading.enums import OrderSide, TimeInForce
from alpaca.trading.requests import MarketOrderRequest
from core.mutation_journal import WriterState
from core.risk_off_worker import JournalBaselineStore
from tests.conftest import journal_session
from tests.test_journal_unresolved_reporting import (  # noqa: F401
    Trading,
    client_for,
    journal,
    run,
    sessions,
)
import tests.test_submission_determination_eligibility as DE


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    import socket

    def _boom(*a, **k):
        raise AssertionError("network access attempted")
    monkeypatch.setattr(socket, "create_connection", _boom)
    monkeypatch.setattr(socket.socket, "connect", _boom)


class Spy:
    """Wraps `_rw1_canonical_record`; records producer and identity."""

    def __init__(self, monkeypatch):
        self.calls = []
        real = J._rw1_canonical_record

        def spy(record, expected):
            frame = sys._getframe(2)
            producer = "%s:%s" % (frame.f_globals.get("__name__"),
                                  frame.f_code.co_name)
            out = real(record, expected)
            self.calls.append((producer, expected.__name__, out is record))
            return out
        monkeypatch.setattr(J, "_rw1_canonical_record", spy)

    def production(self):
        return [c for c in self.calls if c[0].startswith("core.")]

    def assert_exact(self, *producers):
        prod = self.production()
        seen = {c[0] for c in prod}
        missing = [p for p in producers if p not in seen]
        assert missing == [], (missing, sorted(seen))
        converted = [c for c in prod if not c[2]]
        assert converted == []


@pytest.fixture
def spy(monkeypatch):
    return Spy(monkeypatch)


def test_executor_submission_with_real_alpaca_requests(tmp_path, spy):
    rt, _ = PS._runtime(pathlib.Path(tmp_path))
    try:
        client = PS._Client(PS._Trading())
        executor = PS._executor(rt, client=client)
        executor._protected_initial_submit(intent=PS._intent(),
                                           order_req=PS._request())
        market = MarketOrderRequest(symbol="SPY", qty=3.0,
                                    side=OrderSide.BUY,
                                    time_in_force=TimeInForce.DAY)
        assert type(market.symbol) is str and type(market.qty) is float
        executor._protected_initial_submit(intent=PS._intent(ordinal=2),
                                           order_req=market)
        assert client.mutate_calls == 2
    finally:
        rt.close()
    spy.assert_exact("core.submission_boundary:submit",
                     "core.submission_boundary:_append_transition")


def test_cancel_boundary(tmp_path, spy):
    with journal_session(tmp_path) as session:
        broker = CT._Broker()
        CT._boundary(session).cancel(
            target_broker_order_id=CT.O_TARGET, now=CT.NOW,
            lookup=CT._Lookup(CT._active(CT.O_TARGET)), mutate=broker)
        assert broker.count == 1
    spy.assert_exact("core.cancel_boundary:cancel",
                     "core.cancel_boundary:_append_transition")


def test_cancel_reconciler(tmp_path, spy):
    wrote, _client, replay, _gate, _same = TCR.run(
        tmp_path, [(TCR.CID_A, TCR.TARGET_A, ())],
        {TCR.TARGET_A: TCR.found(TCR.TARGET_A, "canceled")})
    assert wrote
    spy.assert_exact("core.cancel_reconciler:reconcile_cancellation_debt")


def test_liquidation_runtime_trip_prepared_outcome(tmp_path, spy):
    rt, client = LT.build(pathlib.Path(tmp_path),
                          client=LT.FakeClient(result=()))
    try:
        rt.liquidation_boundary.execute(capability=LT.cap(rt))
        assert client.calls == 1
    finally:
        rt.close()
    spy.assert_exact("core.risk_trip_coordinator:append",
                     "core.liquidation_boundary:_execute_under_lease",
                     "core.liquidation_boundary:_record_outcome")


def test_liquidation_recovery_reader(tmp_path, spy):
    s = LRR.open_session(tmp_path)
    try:
        LRR.acknowledged(s.writer)
        LRR.run(s, LRR.FakeReader(LRR.both_found()))
        assert s.writer.state is WriterState.READY
    finally:
        s.close()
    spy.assert_exact("core.liquidation_recovery:read_liquidation_recovery")


def test_submission_observation_recorder(tmp_path, sessions, spy):
    ids, s = journal(tmp_path, sessions, n=2)
    run(s, client_for(Trading()))
    spy.assert_exact("core.submission_observation_recorder:_run_pass")


def test_submission_determination(tmp_path, spy):
    a, b = sorted(DE.seed(tmp_path, 2))
    DE.run_pass(tmp_path, DE.Trading({b: DE.sdk(b, id=DE.Y)}))
    spy.assert_exact("core.submission_determination:_run_pass")


def test_risk_baseline_store_with_worker_shaped_values(tmp_path, spy):
    w = SI._writer(tmp_path)
    try:
        store = JournalBaselineStore(writer=w, replayed=None)
        now = dt.datetime.now(dt.timezone.utc)
        store.record(kind=R.RiskBaselineKind.SESSION_START,
                     origin=R.RiskBaselineOrigin.INITIAL,
                     session=dt.date(2026, 10, 22), equity=float(100),
                     observed_at=now.astimezone(dt.timezone.utc))
    finally:
        w.close()
    spy.assert_exact("core.risk_off_worker:record")


def test_int_subclass_broker_code_is_converted_at_an_allowlisted_path(
        tmp_path):
    """`_broker_code` passes any int instance; an IntEnum is converted to
    an exact int at the allowlisted observation path, never refused."""
    Code = enum.IntEnum("Code", {"FORBIDDEN": 40310000})
    w = SI._writer(tmp_path)
    try:
        p = w.append_prepared_at_next_seq(SI._prep())
        rec = SI._tr(p.client_order_id, R.JournalState.PREPARED,
                     R.JournalState.AMBIGUOUS, None)._replace(
                         last_observation=R.Observation(
                             http_status=403, broker_code=Code.FORBIDDEN,
                             exception_type="APIError", note=None))
        durable = w.append_transition_at_next_seq(rec)
        assert type(durable.last_observation.broker_code) is int
        assert durable.last_observation.broker_code == 40310000
        assert w.state is WriterState.READY
    finally:
        w.close()
