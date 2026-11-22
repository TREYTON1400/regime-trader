"""
FULL D8 (scratch discovery): startup on a journal holding D8 PREPARED debt.
The REAL `Orchestrator._startup` loop over a REAL runtime from a REAL
journal: exact R-33 refusal, no legacy reconciliation route, no component
startup, runtime released. Every D8 cancel state blocks forever (C-3).
"""
from __future__ import annotations

import pytest

import core.mutation_journal_record as R
from core.mutation_replay_gate import (D8_STARTUP_REFUSAL_TEMPLATE,
                                       ReplayEligibility,
                                       ReplayEligibilityVerdict,
                                       d8_startup_refusal)
from tests.test_d8_epoch import (  # noqa: F401
    _no_network, broker, fresh_runtime, replay)
from tests.test_d8_pass_states import Clock, run, setup


def _journal_with_d8_debt(tmp_path, cancel=None):
    from tests.test_d8_epoch import D8Client
    orch, rt, ex, client = setup(tmp_path, n=1,
                                 client=D8Client(cancel=cancel or {}))
    rt.d8_coordinator._clock = Clock(0.0)
    run(orch)
    rt.d8_coordinator._send_unresolved = False      # test teardown only
    rt.close()


def _orchestrator(monkeypatch, tmp_path, trace, *, dry_run):
    from types import SimpleNamespace
    import core.alpaca_client as AC
    import core.orchestrator as ORCH
    from core.orchestrator import Orchestrator
    orch = object.__new__(Orchestrator)
    orch.session_id = "d8-startup"
    orch._dry_run = dry_run
    orch._symbols = ("SPY",)
    orch.config = {}
    orch._trade_logger = None
    orch._mutation_bootstrap_attempted = False
    orch._mutation_runtime = None
    orch._shutdown_requested = False
    monkeypatch.setattr(Orchestrator, "_assess_acknowledged_orders",
                        lambda self: trace.append("k1"))
    monkeypatch.setattr(AC, "AlpacaClient",
                        lambda *a, **k: SimpleNamespace(is_paper=True))
    monkeypatch.setattr(ORCH, "Path", lambda *a, **k: SimpleNamespace(
        exists=lambda: False))
    monkeypatch.setattr(Orchestrator, "_check_market_hours",
                        lambda self: trace.append("market_hours"))

    def _bootstrap(*, client):
        trace.append("bootstrap")
        return fresh_runtime(tmp_path)

    def _reconcile(**kwargs):
        trace.append("reconcile")
        return True
    monkeypatch.setattr(ORCH, "bootstrap_mutation_runtime", _bootstrap)
    monkeypatch.setattr(ORCH, "reconcile_cancellation_debt", _reconcile)
    monkeypatch.setattr(Orchestrator, "_startup_components",
                        lambda self: trace.append("components"))
    return orch


@pytest.mark.parametrize("cancel,state", [
    ({}, "acknowledged"),
    ({broker(1): type("S", (Exception,), {"status_code": 422})()},
     "rejected"),
    ({broker(1): RuntimeError("reset")}, "ambiguous"),
])
def test_every_d8_outcome_blocks_startup_with_exact_r33(monkeypatch,
                                                        tmp_path, cancel,
                                                        state):
    _journal_with_d8_debt(tmp_path, cancel)
    result = replay(tmp_path)
    ids = result.d8_cancel_reconciliation
    assert len(ids) == 1
    target_state = next(iter(result.d8_targets.values())).state
    assert target_state.value == state
    trace = []
    orch = _orchestrator(monkeypatch, tmp_path, trace, dry_run=True)
    with pytest.raises(RuntimeError) as err:
        orch._startup()
    assert str(err.value) == D8_STARTUP_REFUSAL_TEMPLATE.format(
        ids=", ".join(ids))
    assert trace == ["bootstrap"]                 # no reconcile, no startup
    assert orch._mutation_runtime is None         # released


def test_journal_without_d8_prepared_does_not_block(monkeypatch, tmp_path):
    from tests.test_d8_epoch import D8Client
    orch0, rt, ex, client = setup(
        tmp_path, n=1, client=D8Client(lookups={broker(1): ("ABSENT",)}))
    rt.d8_coordinator._clock = Clock(0.0)
    run(orch0)
    rt.close()
    trace = []
    orch = _orchestrator(monkeypatch, tmp_path, trace, dry_run=True)
    orch._startup()
    assert trace == ["bootstrap", "k1", "components"]
    orch._release_mutation_runtime()


def test_non_dry_run_startup_opens_the_epoch_before_components(
        monkeypatch, tmp_path):
    rt = fresh_runtime(tmp_path)
    rt.close()
    trace = []
    orch = _orchestrator(monkeypatch, tmp_path, trace, dry_run=False)
    import core.orchestrator as ORCH
    monkeypatch.setattr(ORCH.Orchestrator, "_assess_acknowledged_orders",
                        lambda self: trace.append("k1"))
    real_open = ORCH.Orchestrator._open_process_epoch

    def spy(self):
        trace.append("epoch")
        return real_open(self)
    monkeypatch.setattr(ORCH.Orchestrator, "_open_process_epoch", spy)
    monkeypatch.setattr(ORCH.Orchestrator, "_declare_liquidation_policy",
                        lambda self: trace.append("policy"))
    orch._startup()
    assert trace == ["market_hours", "bootstrap", "k1", "epoch", "policy",
                     "components"]
    assert orch._mutation_runtime.epoch_state.value == "opened"
    orch._release_mutation_runtime()
    assert [e.seq for e in replay(tmp_path).process_epochs] == [2]


def test_dry_run_startup_writes_no_epoch(monkeypatch, tmp_path):
    rt = fresh_runtime(tmp_path)
    rt.close()
    trace = []
    orch = _orchestrator(monkeypatch, tmp_path, trace, dry_run=True)
    orch._startup()
    orch._release_mutation_runtime()
    assert replay(tmp_path).process_epochs == ()


def test_verdict_field_is_appended_with_a_default():
    v = ReplayEligibilityVerdict(eligibility=ReplayEligibility.SAFE_TO_MUTATE)
    assert v._fields[-1] == "blocking_d8_attempt_ids"
    assert v.blocking_d8_attempt_ids == ()
    assert d8_startup_refusal(v) is None


def test_refusal_reads_the_field_directly_and_fails_closed():
    class Incomplete:
        eligibility = ReplayEligibility.RECONCILIATION_REQUIRED
    with pytest.raises(AttributeError):
        d8_startup_refusal(Incomplete())
