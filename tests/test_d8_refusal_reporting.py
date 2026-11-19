"""
tests/test_d8_refusal_reporting.py -- C-4 / D-7 public refusal reporting.

Approved design: consolidated lifecycle design 67f60214 §4.2 (C-4) and §4.5
(D-7); contract af8abae4 §4.2 (D-7); operator package feb73ecf §3.2
(S3-A1..A7). Driven ONLY through the PUBLIC entry point `submit_order` and the
REAL retry dispatch (`_reconcile_for_retry` -> `_submit_bounded_retry` /
`_submit_market_retry`), with the repository's strict offline fakes and real
capabilities (one real MutationRuntime per test: journal, lease, authority,
permit registry, cancel boundary).

CLOSURE TIMING. Shutdown can close ordinary admission after a flow was
admitted and before a given send is admitted. The tests model the
closure-first outcome of that race deterministically: an observer on the
production gate's `require_mutation_open` closes admission (the real
`close_ordinary_admission`) and then calls the REAL method, which refuses.
Nothing else is replaced.

Each refusal case is paired with an OPEN control on the same path, so a fake
that never reaches the broker cannot make a refusal look correct, and every
non-closure refusal is shown to keep its HEAD behaviour.
"""
import json
import os

import pytest

import tests.conftest as CF
from core.mutation_authority import MutationHaltError
from core.order_executor import (OrdinaryMutationClosedError, OrderStatus,
                                 RetryPreflightRefusal)
from tests.conftest import entry_intent
from tests.test_retry_reconciliation import (FakeClient, FakePosition,
                                             FakeTrading, decision, executor,
                                             signal)

UNFILLED = [("new", "10", "0"), ("canceled", "10", "0")]
PARTIAL = [("new", "10", "0"), ("canceled", "10", "4")]


# --------------------------------------------------------------- helpers
def _runtime_and_journal():
    runtime, tmp = CF._OPEN_MUTATION_RUNTIMES[-1]
    return runtime, os.path.join(tmp, "mj", "paper", "journal.jsonl")


def _record_types(path):
    out = []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if line:
                out.append(json.loads(line)["payload"].get("record_type"))
    return out


class _Observed:
    """Observers on REAL production objects (record, then call the real
    method). Never replaces behaviour except the scripted closure/revoke."""

    def __init__(self, ex):
        self.ex = ex
        self.runtime, self.journal = _runtime_and_journal()
        self.grants = []
        reg = self.runtime.permit_registry
        real_grant = reg.grant

        def grant(client_order_id):
            self.grants.append(client_order_id)
            return real_grant(client_order_id)
        reg.grant = grant
        self.admissions = []
        gate = ex._ordinary_admission
        self._real_require = gate.require_mutation_open

        def require(kind):
            self.admissions.append(kind)
            action = self.actions.get(kind)
            if action is not None:
                action()
            return self._real_require(kind)
        gate.require_mutation_open = require
        self.actions = {}

    def close_at(self, where):
        self.actions[where] = self.ex.close_ordinary_admission

    def raise_at(self, where, exc):
        """Inject a NON-closure exception at the same admission point."""
        def boom():
            raise exc
        self.actions[where] = boom

    def types(self):
        return _record_types(self.journal)

    def authority(self):
        return self.runtime.mutation_authority.state.value


def _submit(ex, side, qty=10.0):
    return ex.submit_order(signal(side=side), decision(qty),
                           intent=entry_intent())


# ===================================================================== D-7
class TestD7InitialSubmission:

    def test_d7_00_open_control_initial_submit_is_sent(self):
        trading = FakeTrading(reads=[("filled", "10", "10")])
        ex, _ = executor(trading)
        obs = _Observed(ex)
        result = _submit(ex, "buy")
        assert result.success is True
        assert len(trading.submitted) == 1
        assert obs.admissions == ["_protected_initial_submit"]
        assert len(obs.grants) == 1

    @pytest.mark.parametrize("side", ["buy", "sell"])
    def test_d7_01_closed_initial_submission_returns_not_submitted(
            self, side):
        trading = FakeTrading(reads=UNFILLED)
        ex, client = executor(trading, position=FakePosition(10))
        obs = _Observed(ex)
        obs.close_at("_protected_initial_submit")
        before = obs.types()
        result = _submit(ex, side)
        assert result.success is False
        assert result.message == ("order not submitted (shutdown closed "
                                  "mutation admission)")
        rec = result.order_record
        assert rec.status is OrderStatus.FAILED
        assert rec.alpaca_order_id is None
        assert rec.error == ("not submitted: shutdown closed mutation "
                             "admission before admission")
        assert rec.qty == 10.0 and rec.filled_qty == 0.0
        assert rec.filled_avg_price == 0.0
        assert ex._order_log[result.trade_id] is rec
        # zero NEW refused-mutation activity
        assert trading.submitted == [] and trading.cancels == []
        assert trading.read_count == 0
        assert obs.grants == []
        assert obs.types() == before
        assert "prepared" not in obs.types()
        assert obs.authority() == "allowed"
        assert ex.ordinary_flows_active() == 0

    def test_d7_02_flow_entry_refusal_stays_an_exception(self):
        """R-01 unchanged: closure BEFORE flow entry raises (no trade record
        exists yet)."""
        trading = FakeTrading(reads=UNFILLED)
        ex, _ = executor(trading)
        ex.close_ordinary_admission()
        with pytest.raises(OrdinaryMutationClosedError) as err:
            _submit(ex, "buy")
        assert err.value.scope == "flow"
        assert trading.submitted == []

    def test_d7_03_non_closure_refusal_still_propagates(self):
        trading = FakeTrading(reads=UNFILLED)
        ex, _ = executor(trading)
        obs = _Observed(ex)
        obs.runtime.mutation_authority.revoke(reason="test: revoked first")
        with pytest.raises(MutationHaltError):
            _submit(ex, "buy")
        assert trading.submitted == [] and obs.grants == []

    @pytest.mark.parametrize("exc", [
        RetryPreflightRefusal("non_closure_preflight",
                              "a non-closure preflight refusal"),
        RuntimeError("non-closure failure")], ids=["preflight", "runtime"])
    def test_d7_04_non_closure_exception_at_initial_admission_propagates(
            self, exc):
        """Only the closure subclass becomes the not-submitted result."""
        trading = FakeTrading(reads=UNFILLED)
        ex, _ = executor(trading)
        obs = _Observed(ex)
        obs.raise_at("_protected_initial_submit", exc)
        with pytest.raises(type(exc)) as err:
            _submit(ex, "buy")
        assert err.value is exc
        assert trading.submitted == [] and obs.grants == []
        assert ex.ordinary_flows_active() == 0


# ======================================================= C-4 bounded BUY
class TestC4BoundedBuyRetry:

    def test_c4_00_open_control_retry_is_sent(self):
        trading = FakeTrading(reads=UNFILLED)
        ex, _ = executor(trading)
        obs = _Observed(ex)
        _submit(ex, "buy")
        assert len(trading.submitted) == 2          # initial + bounded retry
        assert len(trading.cancels) == 1
        assert obs.admissions == ["_protected_initial_submit",
                                  "_submit_bounded_retry"]
        assert len(obs.grants) == 2

    @pytest.mark.parametrize("reads,filled,remainder", [
        (UNFILLED, 0.0, 10.0), (PARTIAL, 4.0, 6.0)])
    def test_c4_01_closed_buy_retry_returns_refusal_with_exposure(
            self, reads, filled, remainder):
        trading = FakeTrading(reads=reads)
        ex, _ = executor(trading)
        obs = _Observed(ex)
        obs.close_at("_submit_bounded_retry")
        result = _submit(ex, "buy")
        assert result.success is False
        assert result.message == (
            "bounded BUY retry refused (ordinary_mutation_closed); "
            "remainder %s not sent" % remainder)
        rec = result.order_record
        assert rec.error == (
            "bounded BUY retry refused (ordinary_mutation_closed): "
            "filled %s of 10.0; remainder %s not sent" % (filled, remainder))
        # exposure evidence exactly as reconciled
        assert rec.filled_qty == filled and rec.qty == 10.0
        assert rec.alpaca_order_id == trading.original_id
        assert ex._order_log[result.trade_id] is rec
        # only the initial send and its in-flow DELETE; no retry activity
        assert len(trading.submitted) == 1 and len(trading.cancels) == 1
        assert len(obs.grants) == 1
        assert obs.types().count("prepared") == 1
        assert obs.authority() == "allowed"
        assert ex.ordinary_flows_active() == 0

    def test_c4_02_prior_fill_fields_are_untouched_except_error(self):
        trading = FakeTrading(reads=PARTIAL)
        ex, _ = executor(trading)
        obs = _Observed(ex)
        obs.close_at("_submit_bounded_retry")
        rec_at = {}
        real_require = ex._ordinary_admission.require_mutation_open

        def capture(kind):
            if kind == "_submit_bounded_retry":
                for r in ex._order_log.values():
                    rec_at.update(dict(vars(r)))
            return real_require(kind)
        ex._ordinary_admission.require_mutation_open = capture
        result = _submit(ex, "buy")
        after = dict(vars(result.order_record))
        assert rec_at, "the reconciled record must exist before the retry"
        changed = {k for k in after if after[k] != rec_at.get(k)}
        assert changed == {"error"}, changed

    @pytest.mark.parametrize("exc", [
        RetryPreflightRefusal("non_closure_preflight",
                              "a non-closure preflight refusal"),
        RuntimeError("non-closure failure")], ids=["preflight", "runtime"])
    def test_c4_03_non_closure_buy_retry_refusal_still_propagates(self, exc):
        """Only the closure subclass is converted: the base refusal and any
        other exception keep HEAD behaviour (propagate out of submit_order)."""
        trading = FakeTrading(reads=UNFILLED)
        ex, _ = executor(trading)
        obs = _Observed(ex)
        obs.raise_at("_submit_bounded_retry", exc)
        with pytest.raises(type(exc)) as err:
            _submit(ex, "buy")
        assert err.value is exc
        assert len(trading.submitted) == 1
        assert len(obs.grants) == 1


# ===================================================== C-4 market SELL
class _PositionGoneInLease(FakeClient):
    """The position read succeeds until the market retry is inside the
    lease, then returns None (the existing non-closure preflight refusal)."""

    in_lease = False

    def get_position(self, symbol):
        self.position_calls += 1
        return None if self.in_lease else self._position


class TestC4MarketRetry:

    def test_m_00_open_control_retry_is_sent(self):
        trading = FakeTrading(reads=UNFILLED)
        ex, _ = executor(trading, position=FakePosition(10))
        obs = _Observed(ex)
        _submit(ex, "sell")
        assert len(trading.submitted) == 2
        assert obs.admissions == ["_protected_initial_submit",
                                  "_submit_market_retry"]

    @pytest.mark.parametrize("reads,filled,remainder", [
        (UNFILLED, 0.0, 10.0), (PARTIAL, 4.0, 6.0)])
    def test_m_01_closed_market_retry_returns_remainder_and_exposure(
            self, reads, filled, remainder):
        trading = FakeTrading(reads=reads)
        ex, _ = executor(trading, position=FakePosition(10))
        obs = _Observed(ex)
        obs.close_at("_submit_market_retry")
        result = _submit(ex, "sell")
        assert result.success is False
        assert result.message == (
            "market retry refused (ordinary_mutation_closed); "
            "remainder %s not sent" % remainder)
        rec = result.order_record
        assert rec.error == (
            "market retry refused (ordinary_mutation_closed): "
            "filled %s of 10.0; remainder %s not sent" % (filled, remainder))
        assert rec.filled_qty == filled and rec.qty == 10.0
        assert rec.alpaca_order_id == trading.original_id
        assert len(trading.submitted) == 1 and len(trading.cancels) == 1
        assert len(obs.grants) == 1
        assert obs.types().count("prepared") == 1
        assert obs.authority() == "allowed"

    def test_m_02_non_closure_preflight_refusal_keeps_its_message(self):
        trading = FakeTrading(reads=UNFILLED)
        ex, client = executor(trading, position=FakePosition(10))
        client.__class__ = _PositionGoneInLease
        obs = _Observed(ex)

        def enter_lease():
            client.in_lease = True
        obs.actions["_submit_market_retry"] = enter_lease
        result = _submit(ex, "sell")
        assert result.success is False
        assert result.message == ("market retry refused (position not "
                                  "safely established)")
        assert result.order_record.error == (
            "market retry refused: position not safely established")
        assert len(trading.submitted) == 1 and len(obs.grants) == 1

    def test_m_03_non_closure_exception_still_propagates(self):
        trading = FakeTrading(reads=UNFILLED)
        ex, _ = executor(trading, position=FakePosition(10))
        obs = _Observed(ex)
        exc = RuntimeError("non-closure failure")
        obs.raise_at("_submit_market_retry", exc)
        with pytest.raises(RuntimeError) as err:
            _submit(ex, "sell")
        assert err.value is exc
        assert len(trading.submitted) == 1 and len(obs.grants) == 1
