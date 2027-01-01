"""
F12 slice S4 -- the inactive, protected reduction route.

`OrderExecutor.submit_reduction` submits ONE bounded SELL (`rb/1`) whose
quantity is clamped INSIDE the mutation lease against a FRESH bracketed broker
observation, and at most one `mr/1` market retry on positive terminal proof.
NOTHING IN PRODUCTION CALLS IT (group G pins that). F12/F13 remain OPEN and
D2 (inventory completeness) remains UNPROVEN: production refuses with
`inventory_unproven`.

REAL PRIMITIVES. Every executor here is built over a real `MutationRuntime`
whose journal session is RESUMED (created, closed and reopened under
`tmp_path`), so the binding, boundary, lease manager and authority are the
production objects. Only the broker is doubled, by a STRICT fake: it records
every call, and any read it was not scripted for is recorded as a failure.

`_TEST_ONLY_SyntheticD2Evidence` is SYNTHETIC, TEST-ONLY completeness evidence
used to reach the PROVEN path on controlled fixtures. It is not D2 evidence and
is never importable from production code.

The concurrency nodes (X1-X3) follow the corrected clauses of the S4 scratch
authorization (CORRECTED-CLAUSES.md C2): a test-only wrapper around the lease
manager's execution lock, a failed NONBLOCKING probe as the only "B is
waiting" fact, `lock_release_started` recorded BEFORE the delegated unlock,
bounded events and no sleeps. They do NOT claim to remove the pre-first-
instruction interrupt window of `MutationAuthority.revoke` (C4).
"""
from __future__ import annotations

import ast
import contextlib
import dataclasses
import json
import pathlib
import shutil
import socket
import sys
import threading
import time
import uuid
from datetime import datetime, timezone
from decimal import Decimal
from types import SimpleNamespace

import pytest
from alpaca.trading.enums import OrderSide as AlpacaSide
from alpaca.trading.enums import TimeInForce
from alpaca.trading.requests import LimitOrderRequest

from core import portfolio_decision as pdc
from core import portfolio_snapshot as ps
from core.alpaca_client import (AccountInfo, BrokerOrderLookupResult,
                                BrokerPosition, OrderLookupOutcome,
                                RawOpenOrdersRead)
from core.journal_identity import JournalProvenanceBinding
from core.mutation_authority import MutationAuthorityState, MutationHaltError
from core.mutation_journal import (JournalMode, MutationJournalError,
                                   account_fingerprint)
from core.mutation_journal_session import open_journal_session
from core.mutation_replay_gate import (ReplayEligibility,
                                       classify_replay_eligibility)
from core.mutation_runtime import MutationRuntime
from core.order_executor import (
    REDUCTION_REFUSED_AT_FLOW,
    REVOKE_REASON_SUBMISSION_UNPROVEN,
    AttemptDisposition,
    AttemptTerminal,
    ClampEvidence,
    DryRunMutationError,
    NoSendStage,
    OrderExecutor,
    OrderStatus,
    ReductionAttempt,
    ReductionClampInputs,
    ReductionResult,
    TerminalOriginalEvidence,
)
from core.order_intent import (IntentKind, OrderIntent, OrderIntentError,
                               encode_client_order_id)
from core.risk_manager import (DecisionAction, RejectionReason, RiskDecision,
                               RiskManager, TradeSignal)
from core.submission_boundary import SubmissionBoundaryError

ROOT = pathlib.Path(__file__).resolve().parents[1]
EXECUTOR_SRC = ROOT / "core" / "order_executor.py"

ACCOUNT = "00000000-0000-4000-8000-0000000000a1"
OTHER_ACCOUNT = "00000000-0000-4000-8000-0000000000b2"
FP = account_fingerprint(JournalMode.PAPER, ACCOUNT)
OTHER_FP = account_fingerprint(JournalMode.PAPER, OTHER_ACCOUNT)
TRADE = "5a0d9f3e-6a7b-4c1d-9e2f-0123456789ab"
OTHER_TRADE = "6b1e0a4f-7b8c-4d2e-8f30-123456789abc"
NOW = datetime(2026, 12, 8, 17, 30, 0, tzinfo=timezone.utc)
QUERY = (("direction", "desc"), ("limit", 500), ("nested", True),
         ("status", "open"))
JOIN_TIMEOUT = 10.0

#: Ledger and external order identities (canonical uuid text).
L1 = "00000000-0000-4000-8000-00000000c001"
L2 = "00000000-0000-4000-8000-00000000c002"
X1_ID = "00000000-0000-4000-8000-00000000d001"
X2_ID = "00000000-0000-4000-8000-00000000d002"

RB = OrderIntent(TRADE, IntentKind.REBALANCE_LEG, 1)
MR = OrderIntent(TRADE, IntentKind.MARKET_RETRY, 1)
RB_CID = encode_client_order_id(RB)
MR_CID = encode_client_order_id(MR)


class _TEST_ONLY_SyntheticD2Evidence:
    """TEST-ONLY synthetic completeness evidence. NOT D2. Says PROVEN; the
    module wrapper still enforces the exact query and count < 500."""

    def __init__(self, answers=None):
        self.calls = []
        self._answers = list(answers or [])

    def assess(self, query, count):
        self.calls.append((query, count))
        if self._answers:
            return self._answers.pop(0)
        return ps.InventoryCompleteness.PROVEN


@pytest.fixture(autouse=True)
def _offline(monkeypatch):
    def _boom(*a, **k):
        raise AssertionError("this suite must not reach the network")
    monkeypatch.setattr(socket.socket, "connect", _boom, raising=False)
    monkeypatch.setattr(socket, "create_connection", _boom, raising=False)
    monkeypatch.setattr(time, "sleep", lambda *a, **k: None)


# ---------------------------------------------------------------------------
# Strict broker double
# ---------------------------------------------------------------------------

class _Boom(Exception):
    """A transport failure with no HTTP status: AMBIGUOUS."""


class _Status(Exception):
    def __init__(self, status):
        super().__init__("broker returned %s" % status)
        self.status_code = status


def _bid(n):
    return "00000000-0000-4000-8000-%012d" % (900000 + n)


def row(oid, cid, *, side="sell", qty="40", filled="0", status="new",
        typ="limit", limit="99.00", replaces=None):
    return {"id": oid, "client_order_id": cid, "symbol": "SPY", "side": side,
            "type": typ, "order_class": "simple", "legs": None,
            "replaces": replaces, "replaced_by": None, "qty": qty,
            "filled_qty": filled,
            "limit_price": limit if typ == "limit" else None,
            "stop_price": None, "status": status, "notional": None,
            "filled_avg_price": None}


def pos(qty=100.0, symbol="SPY", side="long"):
    return BrokerPosition(symbol=symbol, qty=qty, side=side, market_value=0.0,
                          avg_entry_price=0.0, unrealized_pnl=0.0,
                          unrealized_pnl_pct=0.0, current_price=0.0)


def acct():
    return AccountInfo(equity=100_000.0, cash=50_000.0, buying_power=50_000.0,
                       portfolio_value=100_000.0, daytrade_count=0,
                       pattern_day_trader=False, trading_blocked=False,
                       account_blocked=False, status="ACTIVE")


def read(oid, *, status, qty, filled="0", avg=None, cid=None):
    return SimpleNamespace(id=oid, client_order_id=cid, status=status,
                           qty=qty, filled_qty=filled, filled_avg_price=avg)


def found(oid, **order):
    order.setdefault("id", oid)
    return BrokerOrderLookupResult(outcome=OrderLookupOutcome.FOUND,
                                   broker_order_id=oid, order=order)


def outcome_only(oid, name):
    return BrokerOrderLookupResult(outcome=getattr(OrderLookupOutcome, name),
                                   broker_order_id=oid)


class _Trading:
    def __init__(self, broker):
        self._b = broker

    def submit_order(self, order_data=None):
        b = self._b
        b.events.append("submit")
        b.requests.append(order_data)
        if b.on_submit is not None:
            b.on_submit(order_data)
        behaviour = b.submit_behaviour.pop(0) if b.submit_behaviour else None
        if isinstance(behaviour, BaseException):
            raise behaviour
        oid = _bid(len(b.sent_ids) + 1)
        b.sent_ids.append(oid)
        b.sent_cids.append(order_data.client_order_id)
        return SimpleNamespace(id=oid, client_order_id=order_data.client_order_id,
                               status="new", qty=str(order_data.qty),
                               filled_qty="0", filled_avg_price=None)

    def get_order_by_id(self, oid):
        b = self._b
        b.events.append("get_order")
        queue = b.reads.get(oid)
        if not queue:
            b.unscripted.append(("get_order_by_id", oid))
            raise RuntimeError("unscripted get_order_by_id(%s)" % oid)
        item = queue.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item(oid) if callable(item) else item

    def cancel_order_by_id(self, oid):
        self._b.unscripted.append(("raw cancel_order_by_id", oid))
        raise AssertionError("the raw SDK cancel is never reached")


class Broker:
    """STRICT. Every read is scripted; an unscripted read is recorded in
    `unscripted` (and fails the read)."""

    def __init__(self, *, account=ACCOUNT):
        self._paper = [True]
        self.paper_default = True
        self.account = account
        self.identity_flip = None       # (n_reads, account) after n reads
        self.events = []
        self.inventories = []
        self.positions = []
        self.accounts = []
        self.reads = {}
        self.lookups = {}
        self.lookup_calls = []
        self.cancel_calls = 0
        self.cancel_behaviour = []
        self.mutate_calls = 0
        self.requests = []
        self.sent_ids = []
        self.sent_cids = []
        self.submit_behaviour = []
        self.on_submit = None
        self.unscripted = []
        self._trading = _Trading(self)

    # -- identity -------------------------------------------------------
    @property
    def is_paper(self):
        if self._paper:
            return self._paper.pop(0)
        return self.paper_default

    def account_identity(self):
        if self.identity_flip is not None:
            n, other = self.identity_flip
            done = sum(1 for e in self.events if e in ("I", "P", "A", "L"))
            if done >= n:
                return other
        return self.account

    # -- reads used by the bracket -------------------------------------
    def _next(self, q, name):
        self.events.append(name)
        if not q:
            self.unscripted.append(name)
            raise RuntimeError("unscripted %s read" % name)
        item = q.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item(self) if callable(item) else item

    def get_open_orders_complete(self, *, expected_account_fingerprint):
        rows = self._next(self.inventories, "I")
        rows = tuple(rows)
        return RawOpenOrdersRead(orders=rows, query=QUERY, count=len(rows))

    def get_positions(self):
        return self._next(self.positions, "P")

    def get_account(self):
        return self._next(self.accounts, "A") if self.accounts else (
            self.events.append("A") or acct())

    def lookup_order_by_broker_order_id(self, oid):
        self.events.append("L")
        self.lookup_calls.append(oid)
        queue = self.lookups.get(oid)
        if queue:
            item = queue.pop(0)
            if isinstance(item, BaseException):
                raise item
            return item(oid) if callable(item) else item
        if oid in self.sent_ids:
            # The protected cancel's own exact target read.
            return found(oid, status="new")
        self.unscripted.append(("lookup", oid))
        raise RuntimeError("unscripted lookup %s" % oid)

    # -- mutation seams -------------------------------------------------
    def cancel_order(self, oid):
        self.events.append("cancel")
        self.cancel_calls += 1
        if self.cancel_behaviour:
            item = self.cancel_behaviour.pop(0)
            if isinstance(item, BaseException):
                raise item
        return None

    def _mutate_once(self, fn, *a, **k):
        self.mutate_calls += 1
        return fn(*a, **k)

    def _with_retry(self, fn, *a, **k):
        return fn(*a, **k)

    def _rate_limit(self):
        pass

    def get_position(self, symbol):
        self.unscripted.append(("get_position", symbol))
        raise AssertionError("the reduction route never uses the ENTRY "
                             "position read")


# ---------------------------------------------------------------------------
# Real runtime (RESUMED session), real executor
# ---------------------------------------------------------------------------

def _open(tmp_path, *, allow_create):
    return open_journal_session(
        mode=JournalMode.PAPER, account_id=ACCOUNT, base=str(tmp_path),
        path=str(tmp_path / "mj" / "paper" / "journal.jsonl"),
        allow_create=allow_create)


def resumed_runtime(tmp_path):
    _open(tmp_path, allow_create=True).close()
    session = _open(tmp_path, allow_create=False)
    assert session.replay is not None
    return MutationRuntime(session=session)


@pytest.fixture
def rt(tmp_path):
    runtime = resumed_runtime(tmp_path)
    try:
        yield runtime
    finally:
        runtime.close()


def journal_path(tmp_path):
    return tmp_path / "mj" / "paper" / "journal.jsonl"


def records(tmp_path):
    return [json.loads(line)["payload"]
            for line in journal_path(tmp_path).read_text().splitlines()]


def prepared_cids(tmp_path):
    return [r["client_order_id"] for r in records(tmp_path)
            if r.get("record_type") == "prepared"]


class _Clock:
    def __init__(self):
        self.calls = 0

    def __call__(self):
        self.calls += 1
        return NOW


def executor(runtime, broker, *, synthetic=True, dry_run=False, timeout=0,
             retry_as_market=True, clock=None):
    ex = OrderExecutor(
        broker, SimpleNamespace(),
        config={"broker": {"paper_trading": True,
                           "order_timeout_seconds": timeout,
                           "retry_as_market": retry_as_market}},
        dry_run=dry_run,
        now_fn=clock if clock is not None else _Clock(),
        submission_boundary=runtime.submission_boundary if runtime else None,
        mutation_lease_manager=(runtime.mutation_lease_manager
                                if runtime else None),
        cancel_boundary=runtime.cancel_boundary if runtime else None,
    )
    if synthetic:
        ex._reduction_completeness = _TEST_ONLY_SyntheticD2Evidence()
    ex._test_polls = []
    ex._test_poll_calls = []

    def _scripted_poll(alpaca_id, timeout_seconds):
        ex._test_poll_calls.append(alpaca_id)
        if ex._test_polls:
            item = ex._test_polls.pop(0)
            if isinstance(item, BaseException):
                raise item
            return item
        return OrderStatus.PENDING

    ex._poll_for_fill = _scripted_poll
    return ex


def signal(side="sell", symbol="SPY"):
    return SimpleNamespace(symbol=symbol, side=side, entry_price=100.0,
                           stop_loss=0.0, regime_name="low_vol",
                           confidence=0.8)


def decision(qty=30.0, *, action=DecisionAction.REDUCE, approved=True):
    return RiskDecision(approved=approved, reason=RejectionReason.APPROVED,
                        adjusted_size=qty, action=action)


def clamp_inputs(*, baseline=100, ledger=(), rule=None, fp=FP,
                 listed=frozenset(), reconciled=True, fills=None,
                 symbol="SPY"):
    return ReductionClampInputs(
        symbol=symbol, account_fingerprint=fp, baseline_held=Decimal(baseline),
        baseline_reconciled=reconciled, baseline_listed_ids=listed,
        baseline_fills=fills or {}, ledger=tuple(ledger), mark=Decimal("100"),
        rule=rule or pdc.QuantityRule())


def ledger_view(cid, bid, *, side="sell", filled="0", remaining="40"):
    return ps.LedgerOrderView(client_order_id=cid, broker_id=bid,
                              symbol="SPY", side=side,
                              filled_qty=Decimal(filled),
                              remaining_qty=Decimal(remaining))


def bracket(broker, rows_o1, rows_o2=None, *, held=100.0):
    """Script ONE accepted bracket: O1, positions, account, O2."""
    broker.inventories.append(rows_o1)
    broker.positions.append([pos(held)] if held is not None else [])
    broker.inventories.append(rows_o1 if rows_o2 is None else rows_o2)


def run(ex, *, qty=30.0, clamp=None, intent=RB, sig=None, dec=None):
    return ex.submit_reduction(sig or signal(), dec or decision(qty),
                               intent=intent,
                               clamp=clamp if clamp is not None
                               else clamp_inputs())


def original_listed(broker, *, filled="10", by="both"):
    """A row listing the ORIGINAL rb/1 order after its terminal proof."""
    def rows(b):
        oid = b.sent_ids[0] if by in ("both", "bid") else _bid(77)
        cid = b.sent_cids[0] if by in ("both", "cid") else "external-cid-1"
        return [row(oid, cid, qty="30", filled=filled)]
    return rows


def script_dead_original(broker, *, sent="30", filled="10", post=None):
    """Reconciliation of the first sent order: pre-read open, protected
    cancel (FOUND new -> DELETE), post-read `canceled` with F filled."""
    oid = _bid(1)
    broker.reads[oid] = [
        read(oid, status="new", qty=sent, filled="0"),
        post if post is not None else read(oid, status="canceled", qty=sent,
                                           filled=filled, avg="99.50"),
    ]
    return oid


def script_retry_fill(broker, ex, *, qty):
    oid = _bid(2)
    broker.reads[oid] = [read(oid, status="filled", qty=qty, filled=qty,
                              avg="99.40", cid=MR_CID)]
    ex._test_polls[:] = [OrderStatus.PENDING, OrderStatus.FILLED]
    return oid


def no_unscripted(broker):
    assert broker.unscripted == [], broker.unscripted


def revoke_spy(ex):
    """Record every call of the single revocation helper, with whether the
    lease was held and which function called it."""
    calls = []
    real = ex._revoke_for_unproven_submission

    def spy(reason, client_order_id):
        calls.append({
            "reason": reason, "client_order_id": client_order_id,
            "active": ex._mutation_lease_manager.active,
            "caller": sys._getframe(1).f_code.co_name,
            "after_market_retry": ex._test_market_retry_returned[0],
        })
        return real(reason, client_order_id)

    ex._test_market_retry_returned = [False]
    real_mr = ex._submit_market_retry

    def market_retry(*a, **k):
        try:
            return real_mr(*a, **k)
        finally:
            ex._test_market_retry_returned[0] = True

    ex._revoke_for_unproven_submission = spy
    ex._submit_market_retry = market_retry
    return calls


def state(runtime):
    return runtime.mutation_authority.state


def later_submission_refused(ex, broker):
    before = broker.mutate_calls
    called = []

    def factory():
        called.append(1)
        return LimitOrderRequest(symbol="SPY", qty=1, side=AlpacaSide.BUY,
                                 time_in_force=TimeInForce.DAY,
                                 limit_price=100.0)
    with pytest.raises(MutationHaltError):
        ex._protected_submit(intent=OrderIntent(OTHER_TRADE, IntentKind.ENTRY, 1),
                             request_factory=factory, where="next",
                             symbol="SPY")
    return called == [] and broker.mutate_calls == before


# ===========================================================================
# A. Strict action
# ===========================================================================

class TestStrictAction:
    def test_a1_risk_decision_defaults_to_entry(self):
        d = RiskDecision(approved=True, reason=RejectionReason.APPROVED)
        assert d.action is DecisionAction.ENTRY

    @pytest.mark.parametrize("bad", ["reduce", "entry", None, 1,
                                     OrderStatus.FILLED])
    def test_a1_non_decision_action_is_a_type_error(self, bad):
        with pytest.raises(TypeError):
            RiskDecision(approved=True, reason=RejectionReason.APPROVED,
                         action=bad)

    def test_a1_positional_construction_of_five_fields_is_unchanged(self):
        d = RiskDecision(True, RejectionReason.APPROVED, 5.0)
        assert d.adjusted_size == 5.0 and d.action is DecisionAction.ENTRY


def _risk_manager(tmp_path):
    from tests.test_risks import BASE_CONFIG
    from tests.conftest import quote_fetcher
    rm = RiskManager(BASE_CONFIG,
                     lock_file_path=str(tmp_path / "trading_halted.lock"),
                     quote_fetcher=quote_fetcher())
    events = []
    rm._trade_logger = SimpleNamespace(
        log_risk_event=lambda **kw: events.append(kw))
    return rm, events


def _sell_signal(symbol="SPY", side="sell"):
    return TradeSignal(symbol=symbol, side=side, entry_price=100.0,
                       stop_loss=0.0, proposed_weight=0.0)


def _reduction(qty="30", action=pdc.PortfolioAction.SELL, symbol="SPY"):
    return pdc.PortfolioDecision(action, symbol, Decimal(qty), "test")


class TestValidateReduction:
    def test_a4_approval_is_reduce_with_the_core_quantity(self, tmp_path):
        rm, events = _risk_manager(tmp_path)
        d = rm.validate_reduction(_sell_signal(), _reduction("30"))
        assert d.approved is True and d.action is DecisionAction.REDUCE
        assert d.adjusted_size == 30.0
        assert events[-1]["details"]["action"] == "reduce"

    def test_a4_lock_file_first(self, tmp_path):
        rm, _ = _risk_manager(tmp_path)
        (tmp_path / "trading_halted.lock").write_text("halt")
        d = rm.validate_reduction(_sell_signal(side="buy"),
                                  _reduction("0", pdc.PortfolioAction.BUY))
        assert d.reason is RejectionReason.LOCK_FILE_EXISTS
        assert d.action is DecisionAction.REDUCE and d.approved is False

    @pytest.mark.parametrize("sig,red", [
        (dict(side="sell"), dict(action=pdc.PortfolioAction.BUY)),
        (dict(side="sell"), dict(symbol="QQQ")),
        (dict(side="buy"), dict()),
    ])
    def test_a4_validity_is_reduction_invalid(self, tmp_path, sig, red):
        rm, _ = _risk_manager(tmp_path)
        d = rm.validate_reduction(_sell_signal(**sig), _reduction(**red))
        assert d.reason is RejectionReason.REDUCTION_INVALID
        assert d.action is DecisionAction.REDUCE and d.approved is False

    def test_a4_validity_precedes_quantity(self, tmp_path):
        rm, _ = _risk_manager(tmp_path)
        d = rm.validate_reduction(_sell_signal(side="buy"), _reduction("0"))
        assert d.reason is RejectionReason.REDUCTION_INVALID

    def test_a4_duplicate_then_quantity(self, tmp_path):
        rm, _ = _risk_manager(tmp_path)
        s = _sell_signal()
        assert rm.validate_reduction(s, _reduction("30")).approved is True
        d = rm.validate_reduction(s, _reduction("0"))
        assert d.reason is RejectionReason.DUPLICATE_SIGNAL
        assert d.action is DecisionAction.REDUCE

    def test_a4_zero_quantity_is_position_size_zero(self, tmp_path):
        rm, _ = _risk_manager(tmp_path)
        d = rm.validate_reduction(_sell_signal(), _reduction("0"))
        assert d.reason is RejectionReason.POSITION_SIZE_ZERO
        assert d.action is DecisionAction.REDUCE

    def test_a4_max_daily_trades(self, tmp_path):
        rm, _ = _risk_manager(tmp_path)
        rm._trades_today = rm._max_daily_trades
        d = rm.validate_reduction(_sell_signal(), _reduction("30"))
        assert d.reason is RejectionReason.MAX_DAILY_TRADES
        assert d.action is DecisionAction.REDUCE

    def test_a4_inputs_are_type_checked(self, tmp_path):
        rm, _ = _risk_manager(tmp_path)
        with pytest.raises(TypeError):
            rm.validate_reduction(_sell_signal(), SimpleNamespace(
                action=pdc.PortfolioAction.SELL, symbol="SPY",
                quantity=Decimal(1)))
        with pytest.raises(TypeError):
            rm.validate_reduction(object(), _reduction())


# ===========================================================================
# O. Ordering
# ===========================================================================

def _enter_flow_spy(ex):
    log = []
    real = ex._ordinary_admission.enter_flow

    @contextlib.contextmanager
    def spy():
        log.append("enter")
        try:
            with real() as ticket:
                yield ticket
        finally:
            log.append("exit")
    ex._ordinary_admission.enter_flow = spy
    return log


def _lease_spy(runtime, log):
    real = runtime.mutation_lease_manager.acquire

    def acquire(*a, **k):
        log.append("acquire")
        return real(*a, **k)
    runtime.mutation_lease_manager.acquire = acquire


def _binding_spy(runtime, log):
    boundary = runtime.submission_boundary
    real = boundary.provenance_binding

    def provenance_binding():
        log.append(("binding", id(boundary),
                    runtime.mutation_lease_manager.active))
        return real()
    boundary.provenance_binding = provenance_binding


MALFORMED = {
    "action_entry": dict(dec=decision(action=DecisionAction.ENTRY)),
    "action_missing": dict(dec=SimpleNamespace(approved=True,
                                               adjusted_size=30.0)),
    "action_string": dict(dec=SimpleNamespace(approved=True, action="reduce",
                                              adjusted_size=30.0)),
    "not_approved": dict(dec=decision(approved=False)),
    "buy_side": dict(sig=signal(side="buy")),
    "intent_not_intent": dict(intent="rb-1"),
    "intent_entry_kind": dict(intent=OrderIntent(TRADE, IntentKind.ENTRY, 1)),
    "intent_ordinal_2": dict(intent=OrderIntent(TRADE,
                                                IntentKind.REBALANCE_LEG, 2)),
    "qty_zero": dict(dec=decision(0.0)),
    "qty_none": dict(dec=decision(None)),
    "qty_nan": dict(dec=decision(float("nan"))),
    "clamp_wrong_type": dict(clamp=SimpleNamespace(symbol="SPY")),
    "clamp_other_symbol": dict(clamp=clamp_inputs(symbol="QQQ")),
}


class TestOrdering:
    def test_o1_dry_run_refusal_is_first(self, rt):
        b = Broker()
        ex = executor(rt, b, dry_run=True)
        ex._ordinary_admission.close()
        flow = _enter_flow_spy(ex)
        with pytest.raises(DryRunMutationError):
            ex.submit_reduction(None, None, intent="x", clamp=None)
        assert flow == [] and b.events == []

    def test_o2_closed_admission_precedes_validation(self, rt, tmp_path):
        b = Broker()
        clock = _Clock()
        ex = executor(rt, b, clock=clock)
        ex._ordinary_admission.close()
        lease = []
        _lease_spy(rt, lease)
        before = journal_path(tmp_path).read_bytes()
        res = ex.submit_reduction(signal(), None, intent="garbage",
                                  clamp=None)
        [a] = res.attempts
        assert a.disposition is AttemptDisposition.NO_SEND_PROVEN
        assert a.no_send_stage is NoSendStage.ADMISSION_CLOSED
        assert a.reason == REDUCTION_REFUSED_AT_FLOW
        assert res.approved_qty is None and res.fill is None
        assert b.events == [] and lease == [] and clock.calls == 0
        assert journal_path(tmp_path).read_bytes() == before

    @pytest.mark.parametrize("case", sorted(MALFORMED))
    def test_o3_malformed_input_refuses_before_anything_stateful(
            self, rt, tmp_path, case):
        b = Broker()
        clock = _Clock()
        ex = executor(rt, b, clock=clock)
        flow = _enter_flow_spy(ex)
        lease, binding = [], []
        _lease_spy(rt, lease)
        _binding_spy(rt, binding)
        before = journal_path(tmp_path).read_bytes()
        with pytest.raises((ValueError, TypeError, OrderIntentError)):
            run(ex, **MALFORMED[case])
        assert flow == ["enter", "exit"]
        assert b.events == [] and lease == [] and binding == []
        assert clock.calls == 0
        assert journal_path(tmp_path).read_bytes() == before

    def test_o4_first_stateful_call_is_the_lease(self, rt):
        b = Broker()
        ex = executor(rt, b)
        trace = []
        _lease_spy(rt, trace)
        bracket(b, [])
        b.events = trace          # one ordered trace for lease + broker
        b.reads[_bid(1)] = [read(_bid(1), status="filled", qty="30",
                                 filled="30", avg="99.0", cid=RB_CID)]
        ex._test_polls[:] = [OrderStatus.FILLED]
        run(ex)
        assert trace[0] == "acquire"
        assert trace[1:5] == ["I", "P", "A", "I"]
        no_unscripted(b)

    def test_o5_submit_order_refuses_reduce_before_the_clock(self, rt):
        b = Broker()
        clock = _Clock()
        ex = executor(rt, b, clock=clock)
        with pytest.raises(ValueError, match="ENTRY"):
            ex.submit_order(signal(side="buy"), decision(),
                            intent=OrderIntent(TRADE, IntentKind.ENTRY, 1))
        assert clock.calls == 0 and b.events == []


# ===========================================================================
# B. Binding and provenance
# ===========================================================================

class TestBinding:
    def test_b1_binding_comes_from_the_same_boundary_inside_the_lease(
            self, rt):
        b = Broker()
        ex = executor(rt, b)
        trace = []
        _lease_spy(rt, trace)
        boundary = rt.submission_boundary
        real_binding, real_submit = boundary.provenance_binding, boundary.submit
        real_open = ex._ordinary_admission.require_mutation_open

        def binding():
            trace.append(("binding", id(boundary),
                          rt.mutation_lease_manager.active))
            return real_binding()

        def submit(*a, **k):
            trace.append(("submit", id(boundary)))
            return real_submit(*a, **k)

        def require_open(kind):
            trace.append(("open", kind))
            return real_open(kind)
        boundary.provenance_binding = binding
        boundary.submit = submit
        ex._ordinary_admission.require_mutation_open = require_open
        bracket(b, [])
        b.reads[_bid(1)] = [read(_bid(1), status="filled", qty="30",
                                 filled="30", avg="99.0", cid=RB_CID)]
        ex._test_polls[:] = [OrderStatus.FILLED]
        run(ex)
        assert ex._submission_boundary is boundary
        assert trace[:4] == ["acquire", ("open", "submit_reduction"),
                             ("binding", id(boundary), True),
                             ("submit", id(boundary))]

    def test_b2_static_provenance_constraints(self):
        tree = ast.parse(EXECUTOR_SRC.read_text())
        text = EXECUTOR_SRC.read_text()
        attrs = [n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)]
        assert "session" not in attrs
        assert ".replay" not in text
        methods = _methods(tree)
        for name in ("submit_reduction", "_reduction_clamp_quantity"):
            assert "_journal_session" not in ast.unparse(methods[name])
        sites = [(_enclosing(tree, n)) for n in ast.walk(tree)
                 if isinstance(n, ast.Call)
                 and _callee(n) == "ClientSnapshotSource"]
        assert sites == ["_reduction_clamp_quantity"]
        lookups = [_enclosing(tree, n) for n in ast.walk(tree)
                   if isinstance(n, ast.Call)
                   and _callee(n) == "lookup_order_by_broker_order_id"]
        assert lookups == ["_cancel_target_lookup"]

    def _assert_factory_refused(self, res, b, rt, tmp_path, reason):
        [a] = res.attempts
        assert a.disposition is AttemptDisposition.NO_SEND_PROVEN
        assert a.no_send_stage is NoSendStage.FACTORY_REFUSED
        assert a.reason == reason
        assert [e for e in b.events if e in ("I", "P", "A", "L")] == []
        assert prepared_cids(tmp_path) == []
        assert b.mutate_calls == 0
        assert state(rt) is MutationAuthorityState.ALLOWED

    def test_b3_created_session_has_no_binding(self, tmp_path):
        session = _open(tmp_path, allow_create=True)
        runtime = MutationRuntime(session=session)
        try:
            with pytest.raises(SubmissionBoundaryError):
                runtime.submission_boundary.provenance_binding()
            b = Broker()
            ex = executor(runtime, b)
            res = run(ex)
            self._assert_factory_refused(res, b, runtime, tmp_path,
                                         "provenance_binding_unavailable")
        finally:
            runtime.close()

    def test_b3_accessor_raising_journal_error(self, rt, tmp_path):
        b = Broker()
        ex = executor(rt, b)

        def broken():
            raise MutationJournalError("session pairing invalid")
        rt.submission_boundary.provenance_binding = broken
        res = run(ex)
        self._assert_factory_refused(res, b, rt, tmp_path,
                                     "provenance_binding_unavailable")

    def _session_standin(self, rt, *, wmode=JournalMode.PAPER, wfp=FP,
                         rmode=JournalMode.PAPER, rfp=FP):
        """The REAL accessor over a stand-in session: only the four facts
        the accessor reads are varied."""
        boundary = rt.submission_boundary
        boundary._session = SimpleNamespace(
            validate=lambda: None,
            writer=SimpleNamespace(mode=wmode, fingerprint=wfp),
            replay=SimpleNamespace(mode=rmode, account_fingerprint=rfp))

    def test_b3_writer_replay_fingerprint_disagreement(self, rt, tmp_path):
        real = rt.submission_boundary._session
        b = Broker()
        ex = executor(rt, b)
        try:
            self._session_standin(rt, rfp=OTHER_FP)
            res = run(ex)
        finally:
            rt.submission_boundary._session = real
        self._assert_factory_refused(res, b, rt, tmp_path,
                                     "provenance_binding_unavailable")

    def test_b3_malformed_fingerprint(self, rt, tmp_path):
        real = rt.submission_boundary._session
        b = Broker()
        ex = executor(rt, b)
        try:
            self._session_standin(rt, wfp="not-a-fingerprint",
                                  rfp="not-a-fingerprint")
            res = run(ex)
        finally:
            rt.submission_boundary._session = real
        self._assert_factory_refused(res, b, rt, tmp_path,
                                     "provenance_binding_unavailable")

    def test_b3_live_mode_binding(self, rt, tmp_path):
        real = rt.submission_boundary._session
        b = Broker()
        ex = executor(rt, b)
        try:
            self._session_standin(rt, wmode=JournalMode.LIVE,
                                  rmode=JournalMode.LIVE)
            res = run(ex)
        finally:
            rt.submission_boundary._session = real
        self._assert_factory_refused(res, b, rt, tmp_path,
                                     "provenance_mismatch")

    def test_b3_client_not_paper_at_the_source(self, rt, tmp_path):
        """The chokepoint's PAPER gate reads `is_paper` once and passes; the
        source's own verification then reads False and refuses."""
        b = Broker()
        b._paper = [True]
        b.paper_default = False
        ex = executor(rt, b)
        res = run(ex)
        self._assert_factory_refused(res, b, rt, tmp_path,
                                     "provenance_mismatch")

    def test_b3_live_client_is_refused_at_the_chokepoint(self, rt, tmp_path):
        b = Broker()
        b._paper = []
        b.paper_default = False
        ex = executor(rt, b)
        with pytest.raises(Exception) as info:
            run(ex)
        assert "paper" in str(info.value).lower()
        assert b.events == [] and prepared_cids(tmp_path) == []

    def test_b3_client_for_another_account(self, rt, tmp_path):
        b = Broker(account=OTHER_ACCOUNT)
        ex = executor(rt, b)
        res = run(ex)
        self._assert_factory_refused(res, b, rt, tmp_path,
                                     "provenance_mismatch")

    def test_b3_clamp_fingerprint_cross_check(self, rt, tmp_path):
        b = Broker()
        ex = executor(rt, b)
        res = run(ex, clamp=clamp_inputs(fp=OTHER_FP))
        self._assert_factory_refused(res, b, rt, tmp_path,
                                     "provenance_mismatch")

    @pytest.mark.parametrize("flip_after,seen", [
        (1, ["I", "P"]), (2, ["I", "P", "A"]), (3, ["I", "P", "A", "I"])])
    def test_b4_identity_flip_mid_bracket_refuses(self, rt, tmp_path,
                                                  flip_after, seen):
        b = Broker()
        b.identity_flip = (flip_after, OTHER_ACCOUNT)
        ex = executor(rt, b)
        bracket(b, [])
        res = run(ex)
        [a] = res.attempts
        assert a.reason == "provenance_mismatch"
        # The read whose verification failed is never issued.
        assert [e for e in b.events if e in ("I", "P", "A")] == seen[:-1]
        assert prepared_cids(tmp_path) == [] and b.mutate_calls == 0

    def test_b4_identity_flip_before_by_id_read(self, rt, tmp_path):
        b = Broker()
        b.identity_flip = (4, OTHER_ACCOUNT)
        ex = executor(rt, b)
        bracket(b, [])
        res = run(ex, clamp=clamp_inputs(ledger=[ledger_view("l1", L1)]))
        [a] = res.attempts
        assert a.reason == "provenance_mismatch"
        assert b.lookup_calls == [] and b.mutate_calls == 0

    def test_b5_binding_is_an_inert_value(self, rt):
        bnd = rt.submission_boundary.provenance_binding()
        assert type(bnd) is JournalProvenanceBinding
        with pytest.raises(AttributeError):
            bnd.writer_fingerprint = "x"
        with pytest.raises(AttributeError):
            del bnd.writer_mode
        with pytest.raises(TypeError):
            hash(bnd)
        import pickle
        with pytest.raises(TypeError):
            pickle.dumps(bnd)
        for name in ("session", "writer", "replay"):
            assert not hasattr(bnd, name)
        assert not isinstance(bnd, tuple)
        from enum import Enum
        assert not isinstance(bnd, Enum)
        assert bnd.writer_fingerprint == FP == bnd.replay_account_fingerprint

    def test_b6_accessor_changes_nothing_and_never_caches(self, rt):
        boundary = rt.submission_boundary
        before = dict(vars(boundary))
        one = boundary.provenance_binding()
        two = boundary.provenance_binding()
        after = dict(vars(boundary))
        assert before.keys() == after.keys()
        assert all(before[k] is after[k] for k in before)
        assert one == two and one is not two


def _methods(tree):
    out = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            for item in node.body:
                if isinstance(item, ast.FunctionDef):
                    out.setdefault(item.name, item)
    return out


def _callee(call):
    f = call.func
    if isinstance(f, ast.Attribute):
        return f.attr
    if isinstance(f, ast.Name):
        return f.id
    return None


def _enclosing(tree, target):
    """Name of the outermost class-level method lexically containing
    *target*."""
    for cls in (n for n in ast.walk(tree) if isinstance(n, ast.ClassDef)):
        for item in cls.body:
            if isinstance(item, ast.FunctionDef) and any(
                    n is target for n in ast.walk(item)):
                return item.name
    return "<module>"


# ===========================================================================
# C. Fresh in-lease reads and the quantity formula
# ===========================================================================

def _sent_qty(b):
    return b.requests[0].qty if b.requests else None


def _fill_first(b, ex, qty):
    b.reads[_bid(1)] = [read(_bid(1), status="filled", qty=qty, filled=qty,
                             avg="99.0", cid=RB_CID)]
    ex._test_polls[:] = [OrderStatus.FILLED]


class TestFormula:
    def test_c_valid_bounded_reduction_30(self, rt, tmp_path):
        b = Broker()
        ex = executor(rt, b)
        bracket(b, [])
        _fill_first(b, ex, "30")
        res = run(ex)
        assert _sent_qty(b) == 30.0
        req = b.requests[0]
        assert type(req) is LimitOrderRequest
        assert req.side is AlpacaSide.SELL and req.limit_price == 99.9
        [a] = res.attempts
        assert a.terminal is AttemptTerminal.FILLED
        assert a.filled_qty == Decimal("30") and a.sent_qty == Decimal(30)
        assert b.events[:4] == ["I", "P", "A", "I"]
        assert prepared_cids(tmp_path) == [RB_CID]
        no_unscripted(b)

    def test_c_straddle_rereads_once_and_uses_the_agreeing_pair(self, rt):
        b = Broker()
        ex = executor(rt, b, synthetic=True)
        ext = [row(X1_ID, "ext-1", qty="40")]
        bracket(b, [], ext)          # I1 != I2
        bracket(b, ext)              # agreeing re-read
        _fill_first(b, ex, "60")
        res = run(ex, qty=100.0)
        assert _sent_qty(b) == 60.0
        assert res.attempts[0].clamp.bracket_attempts == 2
        assert b.events[:8] == ["I", "P", "A", "I"] * 2

    def test_c_persistent_mismatch_refuses(self, rt, tmp_path):
        b = Broker()
        ex = executor(rt, b)
        bracket(b, [], [row(X1_ID, "ext-1")])
        bracket(b, [], [row(X2_ID, "ext-2")])
        res = run(ex)
        assert res.attempts[0].reason == "bracket_mismatch"
        assert prepared_cids(tmp_path) == []

    @pytest.mark.parametrize("positions,reason", [
        ([pos(-5.0, side="short")], "short_position"),
        (RuntimeError("positions down"), "positions_read_failed"),
    ])
    def test_c_position_refusals(self, rt, tmp_path, positions, reason):
        b = Broker()
        ex = executor(rt, b)
        b.inventories.append([])
        b.positions.append(positions)
        res = run(ex)
        assert res.attempts[0].reason == reason
        assert prepared_cids(tmp_path) == [] and b.mutate_calls == 0

    @pytest.mark.parametrize("bad,reason", [
        (dict(qty="abc"), "inventory_malformed"),
        (dict(status="mystery"), "inventory_unknown_status"),
    ])
    def test_c_inventory_refusals(self, rt, tmp_path, bad, reason):
        b = Broker()
        ex = executor(rt, b)
        b.inventories.append([row(X1_ID, "ext-1", **bad)])
        res = run(ex)
        assert res.attempts[0].reason == reason
        assert prepared_cids(tmp_path) == []

    def test_c_multileg_refuses(self, rt):
        b = Broker()
        ex = executor(rt, b)
        r = row(X1_ID, "ext-1")
        r["order_class"] = "bracket"
        r["legs"] = [{"id": X2_ID}]
        b.inventories.append([r])
        res = run(ex)
        assert res.attempts[0].reason == "inventory_unsupported_multileg"

    def test_c_inventory_read_failure_refuses(self, rt):
        b = Broker()
        ex = executor(rt, b)
        b.inventories.append(RuntimeError("down"))
        res = run(ex)
        assert res.attempts[0].reason == "inventory_read_failed"

    def test_c_baseline_cannot_replace_the_current_read(self, rt):
        b = Broker()
        ex = executor(rt, b)
        bracket(b, [], held=50.0)
        _fill_first(b, ex, "50")
        run(ex, qty=100.0, clamp=clamp_inputs(baseline=100))
        assert _sent_qty(b) == 50.0

    def test_c_absent_ledger_sell_is_reserved_60(self, rt):
        b = Broker()
        ex = executor(rt, b)
        bracket(b, [])
        b.lookups[L1] = [outcome_only(L1, "ABSENT")]
        _fill_first(b, ex, "60")
        res = run(ex, qty=100.0,
                  clamp=clamp_inputs(ledger=[ledger_view("l1", L1)]))
        assert _sent_qty(b) == 60.0
        assert res.attempts[0].clamp.unresolved_ids == (L1,)

    def test_c_listed_sell_is_subtracted_once_60(self, rt):
        b = Broker()
        ex = executor(rt, b)
        bracket(b, [row(L1, "l1", qty="40")])
        _fill_first(b, ex, "60")
        res = run(ex, qty=100.0,
                  clamp=clamp_inputs(ledger=[ledger_view("l1", L1)]))
        assert _sent_qty(b) == 60.0
        ev = res.attempts[0].clamp
        assert ev.held_lower == Decimal(100)
        assert ev.other_open_sell_remaining == Decimal(40)

    def test_c_untracked_external_sell_60(self, rt):
        b = Broker()
        ex = executor(rt, b)
        bracket(b, [row(X1_ID, "ext-1", qty="40")])
        _fill_first(b, ex, "60")
        run(ex, qty=100.0)
        assert _sent_qty(b) == 60.0

    def test_c_partial_remainder_60(self, rt):
        b = Broker()
        ex = executor(rt, b)
        bracket(b, [row(L1, "l1", qty="40", filled="10")], held=90.0)
        _fill_first(b, ex, "60")
        run(ex, qty=100.0, clamp=clamp_inputs(ledger=[
            ledger_view("l1", L1, filled="10", remaining="30")]))
        assert _sent_qty(b) == 60.0

    def test_c_fill_regression_refuses(self, rt, tmp_path):
        b = Broker()
        ex = executor(rt, b)
        bracket(b, [row(L1, "l1", qty="40", filled="5")])
        res = run(ex, qty=100.0, clamp=clamp_inputs(ledger=[
            ledger_view("l1", L1, filled="10", remaining="30")]))
        assert res.attempts[0].reason == "merge_fill_regression"
        assert prepared_cids(tmp_path) == []

    def test_c_class_u_baseline_60(self, rt):
        b = Broker()
        ex = executor(rt, b)
        bracket(b, [row(L1, "l1", qty="40", filled="10")])
        _fill_first(b, ex, "60")
        run(ex, qty=100.0, clamp=clamp_inputs(
            ledger=[ledger_view("l1", L1, filled="10", remaining="30")],
            listed=frozenset({L1}), reconciled=False, fills={L1: "10"}))
        assert _sent_qty(b) == 60.0

    def test_c_two_sells_60(self, rt):
        b = Broker()
        ex = executor(rt, b)
        bracket(b, [row(L1, "l1", qty="20"), row(X1_ID, "ext-1", qty="20")])
        _fill_first(b, ex, "60")
        run(ex, qty=100.0, clamp=clamp_inputs(ledger=[
            ledger_view("l1", L1, remaining="20")]))
        assert _sent_qty(b) == 60.0

    def test_c_floor_to_increment(self, rt):
        b = Broker()
        ex = executor(rt, b)
        bracket(b, [row(X1_ID, "ext-1", qty="39.5")])
        _fill_first(b, ex, "60")
        run(ex, qty=100.0)
        assert _sent_qty(b) == 60.0

    def test_c_below_minimum_refuses(self, rt, tmp_path):
        b = Broker()
        ex = executor(rt, b)
        bracket(b, [row(X1_ID, "ext-1", qty="39.5")])
        res = run(ex, qty=100.0, clamp=clamp_inputs(
            rule=pdc.QuantityRule(min_order_qty=Decimal(61))))
        assert res.attempts[0].reason == "reduction_below_minimum"
        assert prepared_cids(tmp_path) == []

    def test_c_nothing_sellable_refuses(self, rt):
        b = Broker()
        ex = executor(rt, b)
        bracket(b, [row(X1_ID, "ext-1", qty="100")])
        res = run(ex, qty=100.0)
        assert res.attempts[0].reason == "reduction_nothing_sellable"

    def test_c_duplicate_ledger_client_id_refused_at_construction(self):
        with pytest.raises(ValueError, match="duplicate"):
            clamp_inputs(ledger=[ledger_view("l1", L1),
                                 ledger_view("l1", L2)])

    def test_c_duplicate_reaching_the_merge_is_inconsistent(self):
        """Duplicate client ids cannot reach the executor's merge (refused at
        construction above); the S3 merge refuses them on its own too."""
        snap = ps.AcceptedSnapshot(
            orders=(), positions={}, equity=Decimal(1), cash=Decimal(1),
            completeness=ps.InventoryCompleteness.PROVEN, attempts=1,
            unpriceable_buy_present=False)
        out = ps.merge_with_ledger(snap, (ledger_view("l1", L1),
                                          ledger_view("l1", L2)))
        assert out.refusal is ps.MergeRefusal.LEDGER_INCONSISTENT

    def test_c_ledger_inconsistent_with_inventory_refuses(self, rt, tmp_path):
        b = Broker()
        ex = executor(rt, b)
        bracket(b, [row(L1, "l1", side="buy")])
        res = run(ex, qty=100.0,
                  clamp=clamp_inputs(ledger=[ledger_view("l1", L1)]))
        assert res.attempts[0].reason == "merge_ledger_inconsistent"
        assert prepared_cids(tmp_path) == []

    def test_c_duplicate_broker_id_in_the_ledger_refuses(self, rt, tmp_path):
        b = Broker()
        ex = executor(rt, b)
        bracket(b, [row(L1, "l1")])
        res = run(ex, qty=100.0, clamp=clamp_inputs(ledger=[
            ledger_view("l1", L1), ledger_view("l2", L1)]))
        assert res.attempts[0].no_send_stage is NoSendStage.FACTORY_REFUSED
        assert res.attempts[0].reason == "tracked_orders_invalid"
        assert prepared_cids(tmp_path) == [] and b.mutate_calls == 0


# ===========================================================================
# D. By-id resolution of an absent ledger order
# ===========================================================================

BY_ID_ROWS = {
    "found_dead": (lambda: found(L1, status="canceled", qty=40.0,
                                 filled_qty=0.0), 100.0),
    "absent": (lambda: outcome_only(L1, "ABSENT"), 60.0),
    "inconclusive": (lambda: outcome_only(L1, "INCONCLUSIVE"), 60.0),
    "permanent_failure": (lambda: outcome_only(L1, "PERMANENT_FAILURE"),
                          60.0),
    "partial_open": (lambda: found(L1, status="partially_filled", qty=40.0,
                                   filled_qty=10.0), 60.0),
    "invalid_filled": (lambda: found(L1, status="canceled", qty=40.0,
                                     filled_qty="abc"), 60.0),
    "filled_exceeds_qty": (lambda: found(L1, status="canceled", qty=40.0,
                                         filled_qty=50.0), 60.0),
    "unlinked_replaced": (lambda: found(L1, status="replaced", qty=40.0,
                                        filled_qty=0.0), 60.0),
    "read_raises": (lambda: RuntimeError("down"), 60.0),
}


class TestById:
    @pytest.mark.parametrize("case", sorted(BY_ID_ROWS))
    def test_d_by_id_row(self, rt, tmp_path, case):
        make, expected = BY_ID_ROWS[case]
        b = Broker()
        ex = executor(rt, b)
        bracket(b, [])
        b.lookups[L1] = [make()]
        q = "%g" % expected
        _fill_first(b, ex, q)
        res = run(ex, qty=100.0,
                  clamp=clamp_inputs(ledger=[ledger_view("l1", L1)]))
        assert b.lookup_calls == [L1]        # the exact ledger uuid, once
        assert _sent_qty(b) == expected
        ev = res.attempts[0].clamp
        if expected == 100.0:
            assert ev.resolved_ids == (L1,) and ev.unresolved_ids == ()
        else:
            assert ev.unresolved_ids == (L1,)
        # No journal record for the by-id read: only rb/1.
        assert prepared_cids(tmp_path) == [RB_CID]

    def test_d_linked_replaced_resolves(self, rt):
        b = Broker()
        ex = executor(rt, b)
        bracket(b, [row(X1_ID, "succ-1", qty="40", replaces=L1)])
        b.lookups[L1] = [found(L1, status="replaced", qty=40.0,
                               filled_qty=0.0)]
        _fill_first(b, ex, "60")
        res = run(ex, qty=100.0,
                  clamp=clamp_inputs(ledger=[ledger_view("l1", L1)]))
        # Resolved (F=0); the listed successor is still an open SELL.
        assert res.attempts[0].clamp.resolved_ids == (L1,)
        assert _sent_qty(b) == 60.0

    def test_d_fill_regression_refuses(self, rt, tmp_path):
        b = Broker()
        ex = executor(rt, b)
        bracket(b, [])
        b.lookups[L1] = [found(L1, status="canceled", qty=40.0,
                               filled_qty=5.0)]
        res = run(ex, qty=100.0, clamp=clamp_inputs(ledger=[
            ledger_view("l1", L1, filled="10", remaining="30")]))
        assert res.attempts[0].reason == "by_id_fill_regression"
        assert prepared_cids(tmp_path) == []

    def test_d_malformed_ledger_id_refused_at_construction(self):
        with pytest.raises(ValueError):
            clamp_inputs(ledger=[ledger_view("l1", L1.upper())])

    def test_d_by_id_resolution_discharges_no_debt(self, tmp_path):
        runtime = resumed_runtime(tmp_path)
        b = Broker()
        ex = executor(runtime, b)
        bracket(b, [])
        b.lookups[L1] = [found(L1, status="canceled", qty=40.0,
                               filled_qty=0.0)]
        run(ex, qty=100.0,
            clamp=clamp_inputs(ledger=[ledger_view("l1", L1)]))
        runtime.close()
        session = _open(tmp_path, allow_create=False)
        try:
            # The rb/1 order is ACKNOWLEDGED and still owed; nothing the
            # by-id read established was written or discharged.
            assert session.replay.acknowledged == (RB_CID,)
            assert set(session.replay.intents) == {RB_CID}
        finally:
            session.close()


# ===========================================================================
# E. Retry and conflict
# ===========================================================================

def _retry_setup(rt, *, retry_rows=None, retry_held=90.0, filled="10",
                 retry_fill=True, rule=None, ledger=()):
    b = Broker()
    ex = executor(rt, b)
    bracket(b, [])
    script_dead_original(b, filled=filled)
    rows = retry_rows if retry_rows is not None else []
    bracket(b, rows, held=retry_held)
    if retry_fill:
        script_retry_fill(b, ex, qty="20")
    else:
        ex._test_polls[:] = [OrderStatus.PENDING]
    return b, ex


class TestRetry:
    def test_e_one_valid_retry_of_20_totals_30(self, rt, tmp_path):
        b, ex = _retry_setup(rt)
        res = run(ex)
        orig, retry = res.attempts
        assert orig.terminal is AttemptTerminal.DEAD_PROVEN
        assert orig.filled_qty == Decimal("10")
        assert retry.intent == MR and retry.sent_qty == Decimal(20)
        assert retry.terminal is AttemptTerminal.FILLED
        assert res.chain_filled_qty == Decimal(30)
        assert res.all_attempts_settled
        assert b.mutate_calls == 2 and b.cancel_calls == 1
        assert [r.qty for r in b.requests] == [30.0, 20.0]
        assert type(b.requests[1]).__name__ == "MarketOrderRequest"
        assert prepared_cids(tmp_path) == [RB_CID, MR_CID]
        assert state(rt) is MutationAuthorityState.ALLOWED
        no_unscripted(b)

    def test_e_retry_is_capped_by_the_chain_with_ample_holdings(self, rt):
        b, ex = _retry_setup(rt, retry_held=100.0)
        res = run(ex)
        assert res.attempts[1].sent_qty == Decimal(20)
        assert res.attempts[1].clamp.cap == Decimal(20)

    def test_e_external_sell_in_the_retry_bracket_shrinks_it(self, rt):
        b = Broker()
        ex = executor(rt, b)
        bracket(b, [])
        script_dead_original(b)
        bracket(b, [row(X1_ID, "ext-1", qty="75")], held=90.0)
        script_retry_fill(b, ex, qty="15")
        res = run(ex)
        assert res.attempts[1].sent_qty == Decimal(15)
        assert [r.qty for r in b.requests] == [30.0, 15.0]

    def test_e_external_sell_in_the_retry_bracket_refuses_it(self, rt):
        b, ex = _retry_setup(rt, retry_rows=[row(X1_ID, "ext-1", qty="88")],
                             retry_fill=False)
        calls = revoke_spy(ex)
        res = run(ex, clamp=clamp_inputs(
            rule=pdc.QuantityRule(min_order_qty=Decimal(5))))
        retry = res.attempts[1]
        assert retry.disposition is AttemptDisposition.NO_SEND_PROVEN
        assert retry.reason == "reduction_below_minimum"
        assert calls == [] and state(rt) is MutationAuthorityState.ALLOWED
        assert b.mutate_calls == 1

    def test_e_single_retry_only(self, rt):
        b, ex = _retry_setup(rt)
        res = run(ex)
        assert len(res.attempts) == 2
        assert b.mutate_calls == 2

    @pytest.mark.parametrize("case", [
        "cancel_ack_no_terminal_read", "absent_target", "unreadable",
        "cancel_ambiguous", "open_status"])
    def test_e_no_retry_without_positive_terminal_proof(self, rt, tmp_path,
                                                        case):
        b = Broker()
        ex = executor(rt, b)
        bracket(b, [])
        oid = _bid(1)
        pre = read(oid, status="new", qty="30")
        if case == "cancel_ack_no_terminal_read":
            b.reads[oid] = [pre, read(oid, status="pending_cancel", qty="30",
                                      filled="10")]
        elif case == "absent_target":
            b.lookups[oid] = [outcome_only(oid, "ABSENT")]
            b.reads[oid] = [pre, read(oid, status="new", qty="30",
                                      filled="10")]
        elif case == "unreadable":
            b.reads[oid] = [pre, None]
        elif case == "cancel_ambiguous":
            b.cancel_behaviour = [_Boom("reset")]
            b.reads[oid] = [pre, read(oid, status="canceled", qty="30",
                                      filled="10")]
        else:
            b.reads[oid] = [pre, read(oid, status="new", qty="30",
                                      filled="10")]
        res = run(ex)
        [orig] = res.attempts
        assert orig.terminal is AttemptTerminal.NOT_PROVEN
        assert orig.disposition is AttemptDisposition.ACKNOWLEDGED
        assert b.mutate_calls == 1
        assert prepared_cids(tmp_path) == [RB_CID]

    def test_e_no_retry_after_an_ambiguous_original(self, rt, tmp_path):
        b = Broker()
        ex = executor(rt, b)
        bracket(b, [])
        b.submit_behaviour = [_Boom("reset")]
        res = run(ex)
        [orig] = res.attempts
        assert orig.disposition is AttemptDisposition.AMBIGUOUS
        assert orig.terminal is AttemptTerminal.NOT_PROVEN
        assert orig.filled_qty is None
        assert b.mutate_calls == 1 and b.cancel_calls == 0
        assert state(rt) is MutationAuthorityState.REVOKED

    def test_e_rejected_original_is_not_retried(self, rt):
        b = Broker()
        ex = executor(rt, b)
        bracket(b, [])
        b.submit_behaviour = [_Status(422)]
        res = run(ex)
        [orig] = res.attempts
        assert orig.disposition is AttemptDisposition.REJECTED
        assert orig.terminal is AttemptTerminal.NOT_APPLICABLE
        assert state(rt) is MutationAuthorityState.ALLOWED

    def test_e_nothing_remaining_is_dead_without_retry(self, rt):
        b = Broker()
        ex = executor(rt, b)
        bracket(b, [])
        script_dead_original(b, post=read(_bid(1), status="canceled",
                                          qty="30", filled="30", avg="99.5"))
        res = run(ex)
        # filled == qty: reconciliation finalizes it as a late fill.
        assert len(res.attempts) == 1 and b.mutate_calls == 1

    def test_e_retry_disabled_by_config(self, rt):
        b = Broker()
        ex = executor(rt, b, retry_as_market=False)
        bracket(b, [])
        script_dead_original(b)
        res = run(ex)
        [orig] = res.attempts
        assert orig.terminal is AttemptTerminal.DEAD_PROVEN
        assert b.mutate_calls == 1


CONTRADICTIONS = {
    "by_broker_id": dict(by="bid", filled="10"),
    "by_client_id_under_other_broker_id": dict(by="cid", filled="10"),
    "with_fill_regression": dict(by="both", filled="5"),
}


class TestConflict:
    @pytest.mark.parametrize("case", sorted(CONTRADICTIONS))
    def test_e_contradiction_revokes_in_lease_then_refuses(self, rt,
                                                           tmp_path, case):
        b = Broker()
        ex = executor(rt, b)
        bracket(b, [])
        script_dead_original(b)
        listed = original_listed(b, **CONTRADICTIONS[case])
        bracket(b, listed, held=90.0)
        calls = revoke_spy(ex)
        res = run(ex)
        orig, retry = res.attempts
        assert retry.disposition is AttemptDisposition.NO_SEND_PROVEN
        assert retry.no_send_stage is NoSendStage.FACTORY_REFUSED
        assert retry.reason == "retry_original_listed_after_terminal"
        assert orig.terminal is AttemptTerminal.NOT_PROVEN
        assert orig.reason == "terminal_contradicted_by_fresh_listing"
        assert orig.broker_order_id == _bid(1)
        assert orig.filled_qty == Decimal("10")
        assert [(c["caller"], c["active"], c["after_market_retry"],
                 c["reason"], c["client_order_id"]) for c in calls] == [
            ("_reduction_clamp_quantity", True, False,
             REVOKE_REASON_SUBMISSION_UNPROVEN, RB_CID)]
        assert state(rt) is MutationAuthorityState.REVOKED
        assert res.authority_state == "revoked"
        assert b.mutate_calls == 1
        assert later_submission_refused(ex, b)
        no_unscripted(b)

    def test_e_caller_ledger_holding_the_chain_order(self, rt):
        b = Broker()
        ex = executor(rt, b)
        bracket(b, [])
        script_dead_original(b)
        bracket(b, [], held=90.0)
        calls = revoke_spy(ex)
        ledger = [ledger_view(RB_CID, None, remaining="0")]
        res = run(ex, clamp=clamp_inputs(ledger=ledger))
        orig, retry = res.attempts
        assert retry.reason == "ledger_contains_chain_order"
        assert orig.terminal is AttemptTerminal.DEAD_PROVEN
        assert calls == [] and state(rt) is MutationAuthorityState.ALLOWED

    def test_e_unmatched_terminal_evidence(self, rt, monkeypatch):
        b = Broker()
        ex = executor(rt, b)
        bracket(b, [])
        script_dead_original(b)
        bracket(b, [], held=90.0)
        calls = revoke_spy(ex)
        real = ps.merge_with_ledger

        def merge_dropping_the_evidence(snapshot, ledger):
            return real(snapshot, tuple(v for v in ledger
                                        if v.client_order_id != RB_CID))
        monkeypatch.setattr(ps, "merge_with_ledger",
                            merge_dropping_the_evidence)
        res = run(ex)
        assert res.attempts[1].reason == "terminal_evidence_unmatched"
        assert calls == [] and state(rt) is MutationAuthorityState.ALLOWED

    def test_e_merge_refusal_on_the_retry_does_not_revoke(self, rt):
        b = Broker()
        ex = executor(rt, b)
        bracket(b, [row(L1, "l1", filled="10")])
        script_dead_original(b)
        bracket(b, [row(L1, "l1", filled="5")], held=90.0)
        calls = revoke_spy(ex)
        res = run(ex, clamp=clamp_inputs(ledger=[
            ledger_view("l1", L1, filled="10", remaining="30")]))
        assert res.attempts[1].reason == "merge_fill_regression"
        assert calls == [] and state(rt) is MutationAuthorityState.ALLOWED

    def test_e_inventory_unproven_on_the_retry_does_not_revoke(self, rt):
        b = Broker()
        ex = executor(rt, b)
        U = ps.InventoryCompleteness.UNPROVEN
        ex._reduction_completeness = _TEST_ONLY_SyntheticD2Evidence(
            answers=[ps.InventoryCompleteness.PROVEN] * 2 + [U] * 4)
        bracket(b, [])
        script_dead_original(b)
        bracket(b, [], held=90.0)
        bracket(b, [], held=90.0)
        calls = revoke_spy(ex)
        res = run(ex)
        assert res.attempts[1].reason == "inventory_unproven"
        assert calls == [] and state(rt) is MutationAuthorityState.ALLOWED

    def test_e_below_minimum_on_the_retry_does_not_revoke(self, rt):
        b, ex = _retry_setup(rt, retry_held=3.0, retry_fill=False)
        calls = revoke_spy(ex)
        res = run(ex, clamp=clamp_inputs(
            rule=pdc.QuantityRule(min_order_qty=Decimal(5))))
        assert res.attempts[1].reason == "reduction_below_minimum"
        assert calls == [] and state(rt) is MutationAuthorityState.ALLOWED


# ===========================================================================
# F. Attempt-scoped results and immutable historical facts
# ===========================================================================

def _contradiction_run(rt, tmp_path, *, capture=None):
    b = Broker()
    ex = executor(rt, b)
    bracket(b, [])
    script_dead_original(b)

    def o1(broker):
        if capture is not None:
            capture["journal"] = journal_path(tmp_path).read_bytes()
        return original_listed(broker)(broker)
    b.inventories.append(o1)
    b.positions.append([pos(90.0)])
    b.inventories.append(original_listed(b))
    return b, ex


class TestAttemptScoped:
    def test_f_hist_only_terminal_and_reason_change(self, tmp_path):
        (tmp_path / "one").mkdir()
        (tmp_path / "two").mkdir()
        rt1 = resumed_runtime(tmp_path / "one")
        try:
            b1, ex1 = _retry_setup(rt1)
            control = run(ex1).attempts[0]
        finally:
            rt1.close()
        rt2 = resumed_runtime(tmp_path / "two")
        try:
            record_before = {}
            b2, ex2 = _contradiction_run(rt2, tmp_path / "two")
            real_mr = ex2._submit_market_retry

            def capture(sig, record, *a, **k):
                record_before.update(vars(record))
                out = real_mr(sig, record, *a, **k)
                record_before["__after__"] = dict(vars(record))
                return out
            ex2._submit_market_retry = capture
            res = run(ex2)
        finally:
            rt2.close()
        orig = res.attempts[0]
        assert orig.intent is RB
        for f in dataclasses.fields(ReductionAttempt):
            if f.name == "terminal":
                assert control.terminal is AttemptTerminal.DEAD_PROVEN
                assert orig.terminal is AttemptTerminal.NOT_PROVEN
            elif f.name == "reason":
                assert orig.reason == "terminal_contradicted_by_fresh_listing"
            else:
                assert getattr(orig, f.name) == getattr(control, f.name), f.name
        after = record_before.pop("__after__")
        changed = {k for k in record_before if record_before[k] != after[k]}
        assert changed == {"error"}
        assert res.approved_qty == Decimal(30) and res.trade_id == TRADE

    def test_f_journal_prefix_no_retry_record_and_debt_kept(self, tmp_path):
        runtime = resumed_runtime(tmp_path)
        captured = {}
        b, ex = _contradiction_run(runtime, tmp_path, capture=captured)
        run(ex)
        final = journal_path(tmp_path).read_bytes()
        runtime.close()
        assert final == captured["journal"]
        assert MR_CID not in final.decode()
        session = _open(tmp_path, allow_create=False)
        try:
            assert session.replay.acknowledged == (RB_CID,)
            assert MR_CID not in session.replay.intents
        finally:
            session.close()

    def test_f_nosend_with_broker_identity_is_unconstructible(self):
        base = dict(intent=MR, disposition=AttemptDisposition.NO_SEND_PROVEN,
                    no_send_stage=NoSendStage.FACTORY_REFUSED,
                    client_order_id=None, broker_order_id=None, sent_qty=None,
                    filled_qty=Decimal(0),
                    terminal=AttemptTerminal.NOT_APPLICABLE, clamp=None,
                    reason="x")
        ReductionAttempt(**base)
        for bad in (dict(broker_order_id=_bid(1)), dict(sent_qty=Decimal(1)),
                    dict(client_order_id=MR_CID),
                    dict(terminal=AttemptTerminal.DEAD_PROVEN),
                    dict(no_send_stage=None)):
            with pytest.raises((ValueError, TypeError)):
                ReductionAttempt(**{**base, **bad})

    def test_f_the_original_is_never_no_send(self, rt):
        b, ex = _contradiction_run(rt, pathlib.Path("."))
        res = run(ex)
        assert res.attempts[0].disposition is AttemptDisposition.ACKNOWLEDGED

    def test_f_result_invariants(self):
        a = ReductionAttempt(
            intent=RB, disposition=AttemptDisposition.ACKNOWLEDGED,
            no_send_stage=None, client_order_id=RB_CID,
            broker_order_id=_bid(1), sent_qty=Decimal(30),
            filled_qty=Decimal(30), terminal=AttemptTerminal.FILLED,
            clamp=None, reason="x")
        with pytest.raises(ValueError):
            ReductionResult(trade_id=TRADE, symbol="SPY",
                            approved_qty=Decimal(20), attempts=(a,),
                            fill=None, authority_state=None)
        with pytest.raises(ValueError):
            ReductionResult(trade_id=TRADE, symbol="SPY",
                            approved_qty=Decimal(30), attempts=(a, a),
                            fill=None, authority_state=None)

    def test_f_post_broker_exception_propagates_and_revokes(self, rt):
        b = Broker()
        ex = executor(rt, b)
        bracket(b, [])

        def boom(*a, **k):
            raise RuntimeError("reconcile exploded")
        ex._reconcile_for_retry = boom
        with pytest.raises(RuntimeError, match="reconcile exploded"):
            run(ex)
        snap = rt.mutation_authority.snapshot()
        assert snap.state is MutationAuthorityState.REVOKED
        assert snap.reason == REVOKE_REASON_SUBMISSION_UNPROVEN
        assert snap.client_order_id == RB_CID

    def test_f_terminal_evidence_validation(self):
        with pytest.raises(ValueError):
            TerminalOriginalEvidence(client_order_id=RB_CID,
                                     broker_order_id="not-a-uuid",
                                     symbol="SPY", side="sell",
                                     original_qty=Decimal(30),
                                     final_filled_qty=Decimal(10))
        with pytest.raises(ValueError):
            TerminalOriginalEvidence(client_order_id=RB_CID,
                                     broker_order_id=_bid(1), symbol="SPY",
                                     side="buy", original_qty=Decimal(30),
                                     final_filled_qty=Decimal(10))


# ===========================================================================
# G. ENTRY unchanged, no production caller, production refuses
# ===========================================================================

def _production_callers(sources):
    hits = []
    for name, src in sources:
        for node in ast.walk(ast.parse(src)):
            if isinstance(node, ast.Call) and _callee(node) in (
                    "submit_reduction", "validate_reduction"):
                hits.append((name, _callee(node)))
    return hits


def _production_sources():
    out = []
    for p in sorted(ROOT.rglob("*.py")):
        rel = p.relative_to(ROOT).as_posix()
        if rel.startswith(("tests/", ".venv/", "venv/")) or "/." in "/" + rel:
            continue
        out.append((rel, p.read_text()))
    return out


class TestNoProductionCaller:
    def test_g_no_production_caller(self):
        srcs = _production_sources()
        assert any(n == "core/order_executor.py" for n, _ in srcs)
        assert _production_callers(srcs) == []

    def test_g_the_caller_scan_detects_an_injected_probe(self):
        probe = [("probe.py", "ex.submit_reduction(s, d, intent=i, clamp=c)\n"
                              "rm.validate_reduction(s, r)\n")]
        assert _production_callers(probe) == [
            ("probe.py", "submit_reduction"), ("probe.py", "validate_reduction")]

    def test_g_entry_retry_has_no_reduction_keyword(self):
        tree = ast.parse(EXECUTOR_SRC.read_text())
        so = _methods(tree)["submit_order"]
        calls = [n for n in ast.walk(so) if isinstance(n, ast.Call)
                 and _callee(n) == "_submit_market_retry"]
        assert calls and all(
            "reduction" not in {k.arg for k in c.keywords} for c in calls)
        mr = _methods(tree)["_submit_market_retry"]
        assert "_clamp_sell_retry_qty" in ast.unparse(mr)

    def test_g_default_executor_refuses_inventory_unproven(self, rt, tmp_path):
        b = Broker()
        ex = executor(rt, b, synthetic=False)
        assert ex._reduction_completeness is ps.PRODUCTION_COMPLETENESS
        bracket(b, [])
        bracket(b, [])
        res = run(ex)
        [a] = res.attempts
        assert a.disposition is AttemptDisposition.NO_SEND_PROVEN
        assert a.reason == "inventory_unproven"
        assert prepared_cids(tmp_path) == [] and b.mutate_calls == 0


# ===========================================================================
# H. Authority and debt
# ===========================================================================

class TestAuthority:
    def test_h_revoked_authority_refuses_the_reduction(self, rt, tmp_path):
        rt.mutation_authority.revoke(reason="test")
        b = Broker()
        ex = executor(rt, b)
        with pytest.raises(MutationHaltError):
            run(ex)
        assert b.events == [] and prepared_cids(tmp_path) == []

    def test_h_interrupt_after_ack_revokes_then_propagates(self, rt):
        b = Broker()
        ex = executor(rt, b)
        bracket(b, [])
        ex._test_polls[:] = [KeyboardInterrupt()]
        with pytest.raises(KeyboardInterrupt):
            run(ex)
        snap = rt.mutation_authority.snapshot()
        assert snap.state is MutationAuthorityState.REVOKED
        assert snap.client_order_id == RB_CID
        assert b.mutate_calls == 1

    def test_h_prepared_precedes_send(self, rt, tmp_path):
        b = Broker()
        ex = executor(rt, b)
        bracket(b, [])
        seen = []
        b.on_submit = lambda req: seen.append(prepared_cids(tmp_path))
        _fill_first(b, ex, "30")
        run(ex)
        assert seen == [[RB_CID]]

    def test_h_unresolved_rb1_blocks_the_replay_gate(self, tmp_path):
        runtime = resumed_runtime(tmp_path)
        b = Broker()
        ex = executor(runtime, b)
        bracket(b, [])
        b.submit_behaviour = [_Boom("reset")]
        run(ex)
        runtime.close()
        session = _open(tmp_path, allow_create=False)
        try:
            verdict = classify_replay_eligibility(session)
            assert verdict.eligibility is not ReplayEligibility.SAFE_TO_MUTATE
            assert RB_CID in verdict.blocking_client_order_ids
        finally:
            session.close()

    def test_h_no_debt_clearing_call_exists(self):
        tree = ast.parse(EXECUTOR_SRC.read_text())
        methods = _methods(tree)
        for name in ("submit_reduction", "_reduction_clamp_quantity"):
            names = {_callee(n) for n in ast.walk(methods[name])
                     if isinstance(n, ast.Call)}
            assert not names & {"restore", "discharge", "clear_debt", "adopt"}

    def test_h_post_latch_interrupt_during_the_contradiction(self, rt):
        b = Broker()
        ex = executor(rt, b)
        bracket(b, [])
        script_dead_original(b)
        bracket(b, original_listed(b), held=90.0)
        authority = rt.mutation_authority
        real = authority.revoke
        calls = []

        def revoke(**kw):
            calls.append(kw)
            real(**kw)
            if len(calls) == 1:
                raise KeyboardInterrupt
        authority.revoke = revoke
        with pytest.raises(KeyboardInterrupt):
            run(ex)
        assert not rt.mutation_lease_manager.active
        snap = authority.snapshot()
        assert snap.state is MutationAuthorityState.REVOKED
        assert snap.reason == REVOKE_REASON_SUBMISSION_UNPROVEN
        assert snap.client_order_id == RB_CID
        # The guard's second helper call re-latched nothing new.
        assert len(calls) == 2
        assert b.mutate_calls == 1


# ===========================================================================
# X. Concurrency: in-lease revocation refuses a queued waiter
# ===========================================================================

class _ObservedLock:
    """TEST-ONLY wrapper for the lease manager's execution lock
    (CORRECTED-CLAUSES C2.1)."""

    def __init__(self, inner, log, authority):
        self.inner = inner
        self.log = log
        self.authority = authority
        self.owner = None
        self.probe_for_b = False
        self.b_queued = threading.Event()
        self.b_decided = threading.Event()
        self.park_armed = False
        self.on_a_release = None

    def acquire(self, blocking=True, timeout=-1):
        name = threading.current_thread().name
        if name == "B" and self.probe_for_b:
            got = self.inner.acquire(blocking=False)
            if got:
                self.log.append(("B.probe_unexpectedly_acquired",))
                self.inner.release()
                raise AssertionError("A did not hold the lock")
            self.log.append(("B.probe_failed_while_held",))
            self.b_queued.set()
        ok = self.inner.acquire(blocking, timeout)
        if ok:
            self.owner = name
            self.log.append(("%s.lock_acquired" % name,))
        return ok

    def release(self):
        name = threading.current_thread().name
        self.log.append(("%s.lock_release_started" % name,
                         self.authority.state.value))
        self.owner = None
        self.inner.release()
        if name == "A" and self.park_armed:
            self.park_armed = False
            if self.on_a_release is not None:
                self.on_a_release()
            if not self.b_decided.wait(JOIN_TIMEOUT):
                self.log.append(("A.park_timeout",))


class _Race:
    def __init__(self, runtime, tmp_path, *, contradiction, probe):
        self.rt = runtime
        self.tmp_path = tmp_path
        self.log = []
        self.b = Broker()
        self.ex = executor(runtime, self.b)
        mgr = runtime.mutation_lease_manager
        self.authority = mgr.authority
        self.lock = _ObservedLock(mgr._execution_lock, self.log,
                                  self.authority)
        mgr._execution_lock = self.lock
        self.revokes = []
        real_revoke = self.authority.revoke
        real_require = self.authority.require_allowed

        def revoke(**kw):
            name = threading.current_thread().name
            self.log.append(("%s.revoke" % name, mgr.active, self.lock.owner))
            self.revokes.append((name, kw))
            return real_revoke(**kw)

        def require_allowed():
            if threading.current_thread().name != "B":
                return real_require()
            try:
                real_require()
            except MutationHaltError:
                self.log.append(("B.admission_refused",))
                self.lock.b_decided.set()
                raise
            self.log.append(("B.admission_passed",))
            self.lock.b_decided.set()

        self.authority.revoke = revoke
        self.authority.require_allowed = require_allowed
        self.b_result = {}
        self.a_result = {}
        self.thread_b = threading.Thread(target=self._run_b, name="B",
                                         daemon=True)
        self.thread_a = threading.Thread(target=self._run_a, name="A",
                                         daemon=True)
        self.probe = probe

        bracket(self.b, [])
        script_dead_original(self.b)
        rule = pdc.QuantityRule(min_order_qty=Decimal(5))
        self.clamp = clamp_inputs(rule=rule)
        if contradiction:
            retry_rows = original_listed(self.b)
        else:
            retry_rows = [row(X1_ID, "ext-1", qty="88")]
        self.b.inventories.append(retry_rows)
        self.b.positions.append([pos(90.0)])

        def o2(broker):
            self.log.append(("A.O2",))
            self.lock.park_armed = True
            if self.probe:
                self.lock.probe_for_b = True
                self.thread_b.start()
                if not self.lock.b_queued.wait(JOIN_TIMEOUT):
                    self.log.append(("A.b_queued_timeout",))
            else:
                self.lock.on_a_release = self.thread_b.start
            return retry_rows(broker) if callable(retry_rows) else retry_rows
        self.b.inventories.append(o2)

    def _factory(self):
        self.log.append(("B.factory_called",))
        return LimitOrderRequest(symbol="SPY", qty=1, side=AlpacaSide.BUY,
                                 time_in_force=TimeInForce.DAY,
                                 limit_price=100.0)

    def _run_b(self):
        try:
            self.b_result["value"] = self.ex._protected_submit(
                intent=OrderIntent(OTHER_TRADE, IntentKind.ENTRY, 1),
                request_factory=self._factory, where="race-B", symbol="SPY")
        except BaseException as exc:          # recorded, asserted below
            self.b_result["error"] = exc

    def _run_a(self):
        try:
            self.a_result["value"] = run(self.ex, clamp=self.clamp)
        except BaseException as exc:
            self.a_result["error"] = exc

    def go(self):
        self.thread_a.start()
        self.thread_a.join(JOIN_TIMEOUT)
        assert not self.thread_a.is_alive(), "A did not finish"
        self.thread_b.join(JOIN_TIMEOUT)
        assert not self.thread_b.is_alive(), "B did not finish"
        assert "error" not in self.a_result, self.a_result
        return self.a_result["value"]

    def names(self):
        return [e[0] for e in self.log]

    def subseq(self, names):
        """Indices of *names* as an in-order subsequence of the log: each is
        the first occurrence AFTER the previous one."""
        out, start = [], 0
        log = self.names()
        for n in names:
            assert n in log[start:], (n, self.log)
            i = log.index(n, start)
            out.append(i)
            start = i + 1
        return out

    def idx(self, name):
        names = self.names()
        assert name in names, (name, self.log)
        return names.index(name)

    def b_cid(self):
        return encode_client_order_id(
            OrderIntent(OTHER_TRADE, IntentKind.ENTRY, 1))


class TestInLeaseContradictionRevocation:
    def test_x1_queued_waiter_is_refused_after_in_lease_revocation(
            self, rt, tmp_path):
        race = _Race(rt, tmp_path, contradiction=True, probe=True)
        res = race.go()
        order = ["A.O2", "B.probe_failed_while_held", "A.revoke",
                 "A.lock_release_started", "B.lock_acquired",
                 "B.admission_refused"]
        positions = race.subseq(order)
        assert race.log[positions[3]][1] == "revoked"
        # No A unlock between the revoke and B's acquisition reported ALLOWED.
        assert all(e[1] == "revoked" for e in race.log[positions[2]:positions[4]]
                   if e[0] == "A.lock_release_started")
        revoke_event = race.log[race.idx("A.revoke")]
        assert revoke_event[1] is True and revoke_event[2] == "A"
        assert isinstance(race.b_result.get("error"), MutationHaltError)
        names = race.names()
        assert "B.factory_called" not in names
        assert "B.probe_unexpectedly_acquired" not in names
        assert "A.park_timeout" not in names
        assert race.b_cid() not in journal_path(tmp_path).read_text()
        assert race.b.mutate_calls == 1 and race.b.cancel_calls == 1
        assert [n for n, _ in race.revokes] == ["A"]
        assert race.revokes[0][1]["reason"] == REVOKE_REASON_SUBMISSION_UNPROVEN
        assert race.revokes[0][1]["client_order_id"] == RB_CID
        orig, retry = res.attempts
        assert retry.disposition is AttemptDisposition.NO_SEND_PROVEN
        assert retry.no_send_stage is NoSendStage.FACTORY_REFUSED
        assert retry.reason == "retry_original_listed_after_terminal"
        assert orig.disposition is AttemptDisposition.ACKNOWLEDGED
        assert orig.broker_order_id == _bid(1)
        assert orig.filled_qty == Decimal("10")
        assert res.authority_state == "revoked"

    def test_x2_late_arrival_after_release_is_refused(self, rt, tmp_path):
        race = _Race(rt, tmp_path, contradiction=True, probe=False)
        race.go()
        positions = race.subseq(["A.O2", "A.revoke", "A.lock_release_started",
                                 "B.lock_acquired", "B.admission_refused"])
        assert race.log[positions[2]][1] == "revoked"
        names = race.names()
        assert "B.factory_called" not in names
        assert "A.park_timeout" not in names
        assert isinstance(race.b_result.get("error"), MutationHaltError)
        assert race.b.mutate_calls == 1

    def test_x3_positive_control_ordinary_refusal_admits_the_waiter(
            self, rt, tmp_path):
        race = _Race(rt, tmp_path, contradiction=False, probe=True)
        res = race.go()
        order = ["A.O2", "B.probe_failed_while_held",
                 "A.lock_release_started", "B.lock_acquired",
                 "B.admission_passed", "B.factory_called"]
        seq = race.subseq(order)
        assert race.log[seq[2]][1] == "allowed"
        names = race.names()
        assert "A.revoke" not in names and "A.park_timeout" not in names
        assert "error" not in race.b_result
        assert race.b.mutate_calls == 2
        assert state(rt) is MutationAuthorityState.ALLOWED
        assert res.attempts[1].reason == "reduction_below_minimum"

    def test_x4_contradiction_revokes_before_release_structurally(self):
        tree = ast.parse(EXECUTOR_SRC.read_text())
        methods = _methods(tree)
        clamp = methods["_reduction_clamp_quantity"]
        helper = "_revoke_for_unproven_submission"

        def helper_calls(node):
            return [n for n in ast.walk(node) if isinstance(n, ast.Call)
                    and _callee(n) == helper]
        assert len(helper_calls(clamp)) == 1
        ifs = [n for n in ast.walk(clamp) if isinstance(n, ast.If)
               and any(isinstance(s, ast.Expr) and isinstance(s.value, ast.Call)
                       and _callee(s.value) == helper for s in n.body)]
        assert len(ifs) == 1
        branch = ifs[0]
        assert "accepted.orders" in ast.unparse(branch.test)
        first, last = branch.body[0], branch.body[-1]
        assert isinstance(first, ast.Expr) and _callee(first.value) == helper
        assert isinstance(last, ast.Raise)
        assert _callee(last.exc) == "RetryPreflightRefusal"

        # C3.1: exactly two direct call sites of the clamp.
        sites = []
        for cls in (n for n in ast.walk(tree) if isinstance(n, ast.ClassDef)):
            for item in cls.body:
                if not isinstance(item, ast.FunctionDef):
                    continue
                for n in ast.walk(item):
                    if isinstance(n, ast.Call) and \
                            _callee(n) == "_reduction_clamp_quantity":
                        sites.append((cls.name, item.name,
                                      _nested_factory(item, n)))
        assert sorted(sites) == [
            ("OrderExecutor", "submit_reduction", "_reduction_initial_request"),
            ("_ReductionRetryHook", "clamp", None)]
        assert _passed_as_request_factory(methods["submit_reduction"],
                                          "_reduction_initial_request")

        # C3.2: exactly one `.clamp(` call, in _submit_market_retry's
        # request factory, guarded by `reduction is not None`.
        clamps = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
                  and _callee(n) == "clamp"]
        assert len(clamps) == 1
        mr = methods["_submit_market_retry"]
        factory = _nested_factory(mr, clamps[0])
        assert factory == "_revalidated_market_request"
        assert _passed_as_request_factory(mr, factory)
        guards = [n for n in ast.walk(mr) if isinstance(n, ast.If)
                  and any(c is clamps[0] for c in ast.walk(
                      ast.Module(body=n.body, type_ignores=[])))]
        assert any(ast.unparse(g.test) == "reduction is not None"
                   for g in guards)

        # No helper call in submit_reduction outside its single post-ACK
        # `except BaseException` guard.
        sr = methods["submit_reduction"]
        handlers = [h for n in ast.walk(sr) if isinstance(n, ast.Try)
                    for h in n.handlers if isinstance(h.type, ast.Name)
                    and h.type.id == "BaseException"]
        assert len(handlers) == 1
        inside = helper_calls(ast.Module(body=handlers[0].body,
                                         type_ignores=[]))
        assert len(inside) == 1 and len(helper_calls(sr)) == 1


def _nested_factory(method, call):
    for n in ast.walk(method):
        if isinstance(n, ast.FunctionDef) and n is not method and any(
                c is call for c in ast.walk(n)):
            return n.name
    return None


def _passed_as_request_factory(method, name):
    return any(isinstance(n, ast.Call) and _callee(n) == "_protected_submit"
               and any(k.arg == "request_factory"
                       and isinstance(k.value, ast.Name)
                       and k.value.id == name for k in n.keywords)
               for n in ast.walk(method))
