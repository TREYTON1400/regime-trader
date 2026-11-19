"""
tests/test_d8_callback_accounting.py -- OBS-C1: callback accounting for the
D-7 zero-send refusal.

Both PRODUCTION callbacks run for real: `Orchestrator._on_bar` (equity, the
test_orchestrator TestOnBar wiring) and `Orchestrator._on_crypto_bar` (the
test_intent_ownership bare-orchestrator wiring). Each hands its decision to a
REAL `OrderExecutor` holding one real MutationRuntime (journal, lease,
authority, permit registry, cancel boundary) over the strict offline broker
fakes of tests/test_retry_reconciliation.py. Nothing between the callback and
the broker fake is replaced.

The rule under test: ONLY the exact D-7 result (shutdown closed admission
after flow admission, before the send) is excluded from the trade counters
and the "submitted" log. `success=False` is not proof of zero exposure, so a
failed result carrying partial-fill evidence keeps HEAD accounting, and an
exception keeps the existing callback failure branch.

The trade counters are the real `RiskManager.increment_trade_count`
(`_trades_today`, which gates MAX_DAILY_TRADES) observed through a spy, and
`Orchestrator._trades_this_session`.
"""
import logging
from datetime import datetime, timezone
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

import tests.test_d8_refusal_reporting as RR
import tests.test_intent_ownership as IO
import tests.test_orchestrator as TO
from core.order_executor import (D7_NOT_SUBMITTED_ERROR,
                                 D7_NOT_SUBMITTED_MESSAGE, FillResult,
                                 OrderRecord, OrderStatus,
                                 OrdinaryMutationClosedError,
                                 is_shutdown_not_submitted)
from core.risk_manager import RiskManager
from tests.test_retry_reconciliation import (FakePosition, FakeTrading,
                                             decision, executor)

# Fixtures re-exported for the equity orchestrator (tmp_path config).
base_config = TO.base_config
orchestrator = TO.orchestrator

FILLED = [("filled", "10", "10")]
UNFILLED = [("new", "10", "0"), ("canceled", "10", "0")]
PARTIAL = [("new", "10", "0"), ("canceled", "10", "4")]

SUBMITTED_EQ = "Order submitted: SPY sell weight=0.100"
REFUSED_EQ = ("Order not submitted (shutdown closed mutation admission): "
              "SPY sell weight=0.100")
SUBMITTED_CR = "Crypto order submitted: BTC/USD sell weight=0.400"
REFUSED_CR = ("Crypto order not submitted (shutdown closed mutation "
              "admission): BTC/USD sell weight=0.400")


# ------------------------------------------------------------------ harness
class _Wired:
    """One callback scenario: the real orchestrator, the real executor, and
    observers that only record."""

    def __init__(self, orc, reads, now_fn):
        self.orc = orc
        self.trading = FakeTrading(reads=reads)
        self.ex, _ = executor(self.trading, position=FakePosition(10))
        self.ex._now_fn = now_fn
        self.obs = RR._Observed(self.ex)
        self.journal_before = self.obs.types()
        self.results = []
        real_submit = self.ex.submit_order

        def submit(*a, **k):
            result = real_submit(*a, **k)
            self.results.append(result)
            return result
        self.ex.submit_order = submit
        orc.order_executor = self.ex

        self.rm = RiskManager(IO.POLICY)
        rm_spy = MagicMock()
        rm_spy.validate_signal.return_value = decision(10.0)
        rm_spy.increment_trade_count.side_effect = \
            self.rm.increment_trade_count
        orc.risk_manager = rm_spy
        self.rm_spy = rm_spy

    def counters(self):
        return (self.rm_spy.increment_trade_count.call_count,
                self.rm._trades_today, self.orc._trades_this_session)

    def new_journal(self):
        return self.obs.types()[len(self.journal_before):]


def _equity(orc, reads):
    TO.TestOnBar()._setup_bar_mocks(orc)
    orc._dry_run = False
    orc.strategy.should_rebalance.return_value = True
    orc.strategy.compute_allocation.return_value = MagicMock(
        symbol_weights={"SPY": 0.10}, leverage=1.0)
    orc.tracker.get_weights.return_value = {"SPY": 0.60}
    w = _Wired(orc, reads, lambda: datetime.now(timezone.utc))
    return w


def _run_equity(w):
    with patch.object(w.orc, "_save_snapshot"), \
            patch.object(w.orc, "_check_weekly_retrain"), \
            patch.object(w.orc, "_update_trailing_stops"):
        w.orc._on_bar("SPY", pd.Series())


def _crypto(reads):
    orc = IO._crypto_orchestrator()
    orc.tracker.get_weights.return_value = {"BTC/USD": 0.90}
    return _Wired(orc, reads, lambda: IO.CRYPTO_NOW)


def _run_crypto(w):
    with IO._FrozenNow(IO.CRYPTO_NOW):
        w.orc._on_crypto_bar("BTC/USD", {"close": 60000.0})


PATHS = {
    "equity": (lambda request, reads: _equity(
        request.getfixturevalue("orchestrator"), reads), _run_equity,
        SUBMITTED_EQ, REFUSED_EQ, "submit_order failed for SPY: "),
    "crypto": (lambda request, reads: _crypto(reads), _run_crypto,
               SUBMITTED_CR, REFUSED_CR, "Crypto submit_order failed for "
                                         "BTC/USD: "),
}


def _callback_lines(caplog):
    keys = ("submitted", "not submitted", "submit_order failed")
    return [(r.levelno, r.getMessage()) for r in caplog.records
            if r.name == "core.orchestrator"
            and any(k in r.getMessage() for k in keys)]


@pytest.fixture(params=sorted(PATHS))
def path(request, caplog):
    caplog.set_level(logging.DEBUG, logger="core.orchestrator")
    build, run, ok, refused, failed = PATHS[request.param]
    return (lambda reads: build(request, reads)), run, ok, refused, failed


# ================================================ REAL CALLBACK SCENARIOS
class TestCallbackAccounting:

    def test_01_successful_submission_is_counted_and_logged(self, path,
                                                             caplog):
        build, run, ok, _refused, _failed = path
        w = build(FILLED)
        run(w)
        assert len(w.results) == 1
        r = w.results[0]
        assert r.success is True
        assert r.order_record.status is OrderStatus.FILLED
        assert r.order_record.filled_qty == 10.0
        assert w.counters() == (1, 1, 1)
        assert _callback_lines(caplog) == [(logging.INFO, ok)]
        assert len(w.trading.submitted) == 1 and w.trading.cancels == []
        assert len(w.obs.grants) == 1
        assert w.new_journal().count("prepared") == 1

    def test_02_d7_zero_send_refusal_is_not_counted_or_logged_submitted(
            self, path, caplog):
        build, run, _ok, refused, _failed = path
        w = build(UNFILLED)
        w.obs.close_at("_protected_initial_submit")
        run(w)
        assert len(w.results) == 1
        r = w.results[0]
        assert r.success is False
        assert r.message == ("order not submitted (shutdown closed mutation "
                             "admission)")
        rec = r.order_record
        assert rec.status is OrderStatus.FAILED
        assert rec.alpaca_order_id is None
        assert rec.filled_qty == 0.0 and rec.filled_avg_price == 0.0
        assert rec.error == ("not submitted: shutdown closed mutation "
                             "admission before admission")
        assert w.counters() == (0, 0, 0)
        assert _callback_lines(caplog) == [(logging.WARNING, refused)]
        # zero broker / permit / journal activity attributable to it
        assert w.trading.submitted == [] and w.trading.cancels == []
        assert w.trading.read_count == 0
        assert w.obs.grants == []
        assert w.new_journal() == []
        assert w.obs.authority() == "allowed"

    def test_03_failed_result_with_partial_fill_keeps_accounting(
            self, path, caplog):
        """success=False is NOT zero exposure: 4 of 10 filled, the market
        retry was refused by closure, and the callback keeps HEAD accounting
        while the result keeps the fill evidence."""
        build, run, ok, _refused, _failed = path
        w = build(PARTIAL)
        w.obs.close_at("_submit_market_retry")
        run(w)
        assert len(w.results) == 1
        r = w.results[0]
        assert r.success is False
        assert r.message == ("market retry refused (ordinary_mutation_closed);"
                             " remainder 6.0 not sent")
        rec = r.order_record
        assert rec.filled_qty == 4.0 and rec.qty == 10.0
        assert rec.filled_avg_price == 100.0
        assert rec.alpaca_order_id == w.trading.original_id
        assert rec.error == ("market retry refused (ordinary_mutation_closed):"
                             " filled 4.0 of 10.0; remainder 6.0 not sent")
        assert is_shutdown_not_submitted(r) is False
        assert w.counters() == (1, 1, 1)
        assert _callback_lines(caplog) == [(logging.INFO, ok)]
        assert len(w.trading.submitted) == 1 and len(w.trading.cancels) == 1
        assert len(w.obs.grants) == 1
        assert w.new_journal().count("prepared") == 1

    def test_04_unfilled_failed_result_keeps_accounting(self, path, caplog):
        """A sent-but-unfilled order (success=False, retry refused by
        closure) is a submission: HEAD accounting is kept."""
        build, run, ok, _refused, _failed = path
        w = build(UNFILLED)
        w.obs.close_at("_submit_market_retry")
        run(w)
        r = w.results[0]
        assert r.success is False and r.order_record.filled_qty == 0.0
        assert r.order_record.alpaca_order_id == w.trading.original_id
        assert w.counters() == (1, 1, 1)
        assert _callback_lines(caplog) == [(logging.INFO, ok)]
        assert len(w.trading.submitted) == 1

    @pytest.mark.parametrize("exc", [
        RuntimeError("non-closure failure"),
        RR.RetryPreflightRefusal("non_closure_preflight",
                                 "a non-closure preflight refusal")],
        ids=["runtime", "preflight"])
    def test_05_non_closure_exception_keeps_the_failure_branch(
            self, path, caplog, exc):
        build, run, _ok, _refused, failed = path
        w = build(UNFILLED)
        w.obs.raise_at("_protected_initial_submit", exc)
        run(w)
        assert w.results == []                  # raised, never returned
        assert w.counters() == (0, 0, 0)
        assert _callback_lines(caplog) == [(logging.ERROR, failed + str(exc))]
        assert w.trading.submitted == [] and w.obs.grants == []

    def test_06_flow_entry_closure_keeps_the_failure_branch(self, path,
                                                           caplog):
        """R-01: closure BEFORE flow entry is still an exception, and the
        callback's existing failure branch reports it -- not the D-7 log."""
        build, run, _ok, _refused, failed = path
        w = build(UNFILLED)
        w.ex.close_ordinary_admission()
        run(w)
        assert w.results == []
        assert w.counters() == (0, 0, 0)
        lines = _callback_lines(caplog)
        assert len(lines) == 1 and lines[0][0] == logging.ERROR
        assert lines[0][1].startswith(failed)
        assert "(flow)" in lines[0][1]
        assert w.trading.submitted == [] and w.obs.grants == []

    def test_07_base_exception_still_propagates_out_of_the_callback(
            self, path, caplog):
        class _Stop(BaseException):
            pass
        build, run, _ok, _refused, _failed = path
        w = build(UNFILLED)
        stop = _Stop()
        w.obs.raise_at("_protected_initial_submit", stop)
        with pytest.raises(_Stop) as err:
            run(w)
        assert err.value is stop
        assert w.counters() == (0, 0, 0)
        assert _callback_lines(caplog) == []


# ======================================================= NARROW PREDICATE
def _d7_result(**record_overrides):
    fields = dict(
        trade_id="t", symbol="SPY", side="sell", order_type="limit",
        qty=10.0, limit_price=100.0, stop_loss=110.0, take_profit=None,
        submitted_at=datetime.utcnow(), filled_at=None, filled_qty=0.0,
        filled_avg_price=0.0, status=OrderStatus.FAILED,
        alpaca_order_id=None, regime_at_entry="low_vol",
        confidence_at_entry=0.8, risk_decision_id="rd",
        error=D7_NOT_SUBMITTED_ERROR)
    message = record_overrides.pop("_message", D7_NOT_SUBMITTED_MESSAGE)
    success = record_overrides.pop("_success", False)
    fields.update(record_overrides)
    return FillResult(trade_id="t", order_record=OrderRecord(**fields),
                      success=success, message=message)


class TestPredicateIsNarrow:

    def test_10_constants_are_the_approved_d7_bytes(self):
        assert D7_NOT_SUBMITTED_ERROR == ("not submitted: shutdown closed "
                                          "mutation admission before "
                                          "admission")
        assert D7_NOT_SUBMITTED_MESSAGE == ("order not submitted (shutdown "
                                            "closed mutation admission)")

    def test_11_exact_d7_result_is_recognised(self):
        assert is_shutdown_not_submitted(_d7_result()) is True

    @pytest.mark.parametrize("override", [
        {"filled_qty": 4.0}, {"filled_avg_price": 100.0},
        {"alpaca_order_id": "o1"}, {"status": OrderStatus.CANCELLED},
        {"error": "quantity inadmissible: x"},
        {"_message": "order not submitted (quote evidence unusable)"},
        {"_success": True}],
        ids=["filled_qty", "avg_price", "broker_id", "status", "error",
             "message", "success"])
    def test_12_any_exposure_or_other_failure_is_not_recognised(
            self, override):
        assert is_shutdown_not_submitted(_d7_result(**override)) is False

    @pytest.mark.parametrize("value", [None, MagicMock(), "x"],
                             ids=["none", "mock", "str"])
    def test_13_a_non_fillresult_is_not_recognised(self, value):
        assert is_shutdown_not_submitted(value) is False
