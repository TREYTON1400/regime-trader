"""
tests/test_journal_session_injection.py -- F17-5: JournalSession injection.

Offline only. In-process fakes; an autouse guard hard-fails any socket.

WHAT THIS SLICE LANDS. `OrderExecutor` can now be handed an ALREADY-OPEN
`JournalSession`, and refuses, through one private accessor, when it has
none. That is the whole change. Nothing opens a journal, nothing appends,
nothing reads replay, and the accessor has ZERO production callers -- a
census below pins that, because the moment it gains one this stops being a
dependency-injection slice.

WHY THE ACCESSOR EXISTS BEFORE ITS CALLER. The fail-closed rule is the part
worth getting reviewed calmly: a mutation-capable executor with no durable
authority must not reach the venue. Writing it now, with its tests, means
the later write-before-submit unit consumes a settled decision instead of
inventing one at the moment a durable record first matters.

WHY `None` IS STILL ACCEPTED. Production passes no session yet, so requiring
one would force a journal open at startup -- which would force the
first-run creation question this unit is explicitly barred from deciding.
Optional is therefore MIGRATION state, not the final contract, and the tests
below pin both halves so the distinction cannot blur: construction succeeds
without a session, and the accessor refuses without one.

THE NEGATIVE TESTS DO NOT USE THE SHARED FACTORY. `conftest.journal_session`
supplies a real session for positive paths; a test proving that a MISSING
session fails closed must construct its input directly, or the helper would
hand back the very thing the test exists to withhold.
"""

import ast
import os
import pathlib
import socket
import time
from datetime import datetime, timezone

import pandas as pd
import pytest

from tests import f17_tripwire as tw

from tests.conftest import protected_capabilities

from core.market_data import Quote
from core.mutation_journal import JournalMode, MutationJournalWriter, WriterState
from core.mutation_journal_session import JournalSession, open_journal_session
from core.order_executor import OrderExecutor
from core.order_intent import IntentKind, new_intent
from core.risk_manager import (
    CircuitBreakerStatus,
    RejectionReason,
    RiskDecision,
    RiskManager,
    TradeSignal,
)
from tests.conftest import journal_session


# ---------------------------------------------------------------------------
# Offline guard
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    def _refuse(*_a, **_k):
        raise AssertionError("network access attempted in an offline test")
    monkeypatch.setattr(socket.socket, "connect", _refuse, raising=True)
    monkeypatch.setattr(socket.socket, "connect_ex", _refuse, raising=True)
    monkeypatch.setattr(time, "sleep", lambda *_a, **_k: None)
    yield


# ---------------------------------------------------------------------------
# Executor scaffolding -- the established offline pattern
# ---------------------------------------------------------------------------

UTC = timezone.utc
NOW = datetime(2026, 9, 14, 17, 30, 0, tzinfo=UTC)
FRIDAY = pd.Timestamp("2026-09-11 20:00:00+00:00")

POLICY = {
    "broker": {"crypto_symbols": ["BTC/USD"]},
    "risk": {"equity_max_spread_bps": 100,
             "crypto_max_spread_bps": {"BTC/USD": 15},
             "equity_quote_max_age_seconds": 15,
             "crypto_quote_max_age_seconds": 300},
}
EXEC_CFG = {"broker": {"order_timeout_seconds": 0, "retry_as_market": False,
                       "limit_order_offset_pct": 0.001}}


def _repo_root():
    return pathlib.Path(__file__).resolve().parent.parent


def _source(relpath):
    return (_repo_root() / relpath).read_text()


class _Order:
    def __init__(self, oid):
        self.id = oid
        self.status = "filled"
        self.qty = 10.0
        self.filled_qty = 10.0
        self.filled_avg_price = 100.0


class _Trading:
    def __init__(self):
        self.submitted = []

    def submit_order(self, order_data=None):
        self.submitted.append(order_data)
        order = _Order("o%d" % len(self.submitted))
        # F17-6: a real broker echoes the submitted client_order_id, and
        # SubmissionBoundary requires that echo to record ACKNOWLEDGED.
        order.client_order_id = getattr(order_data, "client_order_id", None)
        return order

    def get_order_by_id(self, oid):
        return _Order(oid)

    def cancel_order_by_id(self, oid):
        pass


class _Client:
    #: F17-6: the protected initial submit refuses unless the client
    #: resolved to PAPER. This suite is offline and paper.
    is_paper = True

    def __init__(self, trading):
        self._trading = trading
        self._api_key = "PKTESTONLY"
        self._secret_key = "x"

    def _with_retry(self, fn, *a, **k):
        return fn(*a, **k)

    def _mutate_once(self, fn, *a, **k):
        return fn(*a, **k)

    def _rate_limit(self):
        pass


def _exec(*, dry_run=False, **kw):
    trading = _Trading()
    # F17-6: the protected initial submit is fail-closed, so a suite that
    # drives a real submission must supply real capabilities. They are
    # DEFAULTS, not overrides: a test that wants to observe the refusal
    # passes its own (or None) and still gets it.
    kw.setdefault("submission_boundary", None)
    kw.setdefault("mutation_lease_manager", None)
    if (kw["submission_boundary"] is None
            and kw["mutation_lease_manager"] is None):
        kw["submission_boundary"], kw["mutation_lease_manager"] = (
            protected_capabilities())
    ex = OrderExecutor(
        _Client(trading), RiskManager(POLICY), config=EXEC_CFG,
        dry_run=dry_run, now_fn=lambda: NOW,
        quote_fetcher=lambda s: Quote(
            symbol=s, bid=99.95, ask=100.05, mid=100.0, spread=0.1,
            spread_pct=float("nan"),
            quote_asof=pd.Timestamp(NOW) - pd.Timedelta(seconds=1)),
        **kw)
    return ex, trading


def _signal(symbol="SPY"):
    return TradeSignal(
        symbol=symbol, side="buy", entry_price=100.0, stop_loss=90.0,
        proposed_weight=0.1, bid=99.95, ask=100.05,
        market_data_asof=FRIDAY, regime_asof=FRIDAY, regime_name="lv")


def _decision(qty=10.0):
    return RiskDecision(approved=True, reason=RejectionReason.APPROVED,
                        adjusted_size=qty,
                        cb_status=CircuitBreakerStatus.CLEAR)


def _entry():
    return new_intent(OrderExecutor.generate_trade_id(), IntentKind.ENTRY, 1)


# ===========================================================================
# 1-5  POSITIVE INJECTION
# ===========================================================================

class TestInjection:

    def test_01_a_valid_session_is_accepted(self, tmp_path):
        with journal_session(tmp_path) as session:
            ex, _ = _exec(journal_session=session)
            assert ex._journal_session is not None

    def test_02_the_exact_object_is_stored(self, tmp_path):
        """
        IDENTITY, not equality. A copy or a wrapper would be a second handle
        on one exclusive authority, and the two could diverge in what they
        believe about the writer's health.
        """
        with journal_session(tmp_path) as session:
            ex, _ = _exec(journal_session=session)
            assert ex._journal_session is session

    def test_03_the_accessor_returns_the_exact_object(self, tmp_path):
        with journal_session(tmp_path) as session:
            ex, _ = _exec(journal_session=session)
            assert ex._require_journal_session() is session

    def test_04_the_object_survives_normal_activity(self, tmp_path):
        """
        Submissions must not replace, rewrap or refresh the session.
        """
        with journal_session(tmp_path) as session:
            ex, trading = _exec(journal_session=session)
            for _ in range(3):
                ex.submit_order(_signal(), _decision(), intent=_entry())
            assert len(trading.submitted) == 3, "positive control"
            assert ex._journal_session is session
            assert ex._require_journal_session() is session
            assert ex._journal_session.writer is session.writer

    def test_05_repeated_submissions_open_nothing(self, tmp_path, monkeypatch):
        """
        The executor must not reach for a fresh authority per order. One
        session is a process-wide exclusive lock; a second open would refuse
        anyway, and reaching for one at all is the defect.
        """
        import core.mutation_journal_session as mod

        def _boom(*_a, **_k):
            raise AssertionError("the executor obtained a journal session")

        with journal_session(tmp_path) as session:
            ex, trading = _exec(journal_session=session)
            monkeypatch.setattr(mod, "open_journal_session", _boom)
            for _ in range(3):
                ex.submit_order(_signal(), _decision(), intent=_entry())
            assert len(trading.submitted) == 3


# ===========================================================================
# 6-9  NEGATIVE TYPES  (deliberately NOT via the shared factory)
# ===========================================================================

class TestWrongType:

    def test_06_a_bare_writer_is_refused(self, tmp_path):
        """
        The writer is the wrong dependency, not merely the wrong type: it
        carries no evidence of how it was obtained, which is exactly what
        the session exists to make unforgeable.
        """
        with journal_session(tmp_path) as session:
            with pytest.raises(TypeError):
                _exec(journal_session=session.writer)

    @pytest.mark.parametrize("bogus", [
        object(),
        "session",
        42,
        [],
        {"writer": None, "origin": None, "replay": None},
    ])
    def test_07_unrelated_objects_are_refused(self, bogus):
        with pytest.raises(TypeError):
            _exec(journal_session=bogus)

    def test_08_a_three_field_lookalike_is_refused(self, tmp_path):
        """
        A plain 3-tuple has the same shape as the NamedTuple and would be
        accepted by a duck-typed check.
        """
        with journal_session(tmp_path) as session:
            with pytest.raises(TypeError):
                _exec(journal_session=(session.writer, None, None))

    def test_09_the_parameter_is_keyword_only_and_optional(self):
        import inspect
        p = inspect.signature(OrderExecutor.__init__).parameters["journal_session"]
        assert p.kind is inspect.Parameter.KEYWORD_ONLY
        assert p.default is None


# ===========================================================================
# 10-13  MISSING SESSION  (migration state, pinned on both halves)
# ===========================================================================

class TestMissingSession:

    @pytest.mark.parametrize("dry_run", [True, False])
    def test_10_construction_succeeds_without_a_session(self, dry_run):
        """
        BOTH halves are pinned deliberately. Dry-run must never need a
        journal -- it cannot reach a broker at all. Non-dry-run succeeds
        only because the accessor is still unwired; that is migration
        state, and the next unit is what makes it load-bearing.
        """
        ex, _ = _exec(dry_run=dry_run)
        assert ex._journal_session is None

    @pytest.mark.parametrize("dry_run", [True, False])
    def test_11_the_accessor_refuses_without_a_session(self, dry_run):
        ex, _ = _exec(dry_run=dry_run)
        with pytest.raises(RuntimeError):
            ex._require_journal_session()

    def test_12_submission_still_works_without_a_session(self):
        """
        Behaviour-neutrality, stated as a test: because the accessor is
        unwired, a missing session changes nothing at the broker.
        """
        ex, trading = _exec()
        result = ex.submit_order(_signal(), _decision(), intent=_entry())
        assert len(trading.submitted) == 1
        assert result.order_record is not None

    def test_13_no_filesystem_artifact_is_created(self, tmp_path, monkeypatch):
        """
        Snapshot a directory the executor could plausibly write into. A
        broad cwd-wide assertion would catch pytest's own files and report
        noise as a finding.
        """
        monkeypatch.chdir(tmp_path)
        before = set(os.listdir(tmp_path))
        ex, trading = _exec()
        ex.submit_order(_signal(), _decision(), intent=_entry())
        assert len(trading.submitted) == 1, "positive control"
        assert set(os.listdir(tmp_path)) == before


# ===========================================================================
# 14-16  EXTERNAL OWNERSHIP
# ===========================================================================

class TestOwnership:

    def test_14_the_executor_does_not_close_the_session(self, tmp_path):
        """
        WHOEVER OPENED IT CLOSES IT. The executor did not, so it must not.
        A stray close would release the process's journal authority
        underneath its owner.
        """
        with journal_session(tmp_path) as session:
            ex, _ = _exec(journal_session=session)
            for _ in range(2):
                ex.submit_order(_signal(), _decision(), intent=_entry())
            assert session.writer.state is WriterState.READY

    def test_15_no_close_method_was_added_to_the_executor(self):
        assert not hasattr(OrderExecutor, "close")

    def test_16_the_executor_caches_no_session_state(self, tmp_path):
        """
        No snapshot of the writer, its state, or replay may be stored
        separately. All three change under this object's feet -- an append
        can retire the writer -- so a cached view would report a health the
        executor no longer has.
        """
        from core.mutation_journal_replay import ReplayResult

        with journal_session(tmp_path) as session:
            ex, _ = _exec(journal_session=session)
            held = {k: v for k, v in vars(ex).items()
                    if k != "_journal_session"}
            for name, value in held.items():
                # Identity, for the objects that actually exist. `replay`
                # is None on a CREATED session, so an identity check against
                # it would match every unrelated None-valued attribute --
                # asserting nothing while appearing to.
                assert value is not session, name
                assert value is not session.writer, name
                # Type, for the classes that must never be snapshotted.
                assert not isinstance(
                    value, (WriterState, MutationJournalWriter,
                            JournalSession, ReplayResult)), name
            assert vars(ex)["_journal_session"] is session


# ===========================================================================
# 17-22  THE SLICE IS UNWIRED
# ===========================================================================

class TestUnwired:

    EXEC = "core/order_executor.py"

    def test_17_the_accessor_has_zero_production_callers(self):
        """
        LOAD-BEARING. The accessor exists ahead of its caller on purpose;
        the moment production calls it, this stops being an injection slice
        and the fail-closed rule becomes live without review.
        """
        callers = []
        for path in sorted((_repo_root() / "core").glob("*.py")):
            for node in ast.walk(ast.parse(path.read_text())):
                if (isinstance(node, ast.Call)
                        and isinstance(node.func, ast.Attribute)
                        and node.func.attr == "_require_journal_session"):
                    callers.append("%s:%d" % (path.name, node.lineno))
        assert callers == [], callers

    def test_18_the_executor_never_obtains_a_session(self):
        tree = ast.parse(_source(self.EXEC))
        called = {n.func.id if isinstance(n.func, ast.Name)
                  else getattr(n.func, "attr", "")
                  for n in ast.walk(tree) if isinstance(n, ast.Call)}
        assert "open_journal_session" not in called
        assert "resume_journal" not in called
        src = _source(self.EXEC)
        assert "open_journal_session" not in src
        assert "allow_create" not in src

    def test_19_only_the_type_is_imported(self):
        """
        The one authorized journal reference, pinned exactly.
        """
        tree = ast.parse(_source(self.EXEC))
        names = []
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module \
                    and "mutation_journal" in node.module:
                names.append((node.module, tuple(a.name for a in node.names)))
        # F17-6 ADDS THE FOUR SHARED ENUMS, AND NOTHING ELSE. The protected
        # submit must DESCRIBE its mutation to the boundary and branch on the
        # outcome state it is handed back; it still builds no record, reaches
        # no writer and opens nothing.
        # F17 SLICE B adds `CancelJournalState` (branched on) and
        # `Observation` (built, bounded, handed to the cancel boundary).
        # Still no writer, no session factory, no record construction.
        assert names == [
            ("core.mutation_journal_record",
             ("CancelJournalState", "JournalOrderType", "JournalSide",
              "JournalState", "JournalTimeInForce", "Observation")),
            ("core.mutation_journal_session", ("JournalSession",))], names

    def test_20_no_journal_capability_is_used(self):
        tree = ast.parse(_source(self.EXEC))
        called = {n.func.id if isinstance(n.func, ast.Name)
                  else getattr(n.func, "attr", "")
                  for n in ast.walk(tree) if isinstance(n, ast.Call)}
        for forbidden in ("append_prepared", "append_transition",
                          "new_prepared_record", "new_transition_record",
                          "resume_journal", "encode_client_order_id",
                          "grant", "consume_before_send"):
            assert forbidden not in called, forbidden

    def test_21_replay_is_never_read(self):
        src = _source(self.EXEC)
        for forbidden in (".replay", "ReplayResult", "IntentReplayState",
                          "JournalOrigin"):
            assert forbidden not in src, forbidden

    def test_22_no_permit_or_identity_wiring(self):
        """
        NARROWED BY F17-6, ON INTENT. The executor now drives an injected
        `SubmissionBoundary`, which holds the permit registry PRIVATELY -- so
        the executor still cannot grant, consume or observe a permit, and
        still cannot decide an identity. Those are the properties asserted
        here; the substring ban that used to stand in for them would now trip
        over the module's own prose about what it deliberately does not hold.
        """
        src = _source(self.EXEC)
        code = tw.code_only(src)
        for forbidden in ("SubmissionPermitRegistry", "SubmissionPermit",
                          "submission_permit", "grant(", "consume_before_send"):
            assert forbidden not in code, forbidden
        tw.assert_never_stamps_client_order_id(src, self.EXEC)
        assert "encode_client_order_id" not in src


# ===========================================================================
# 23-26  PRODUCTION BOOTSTRAP AND BROKER FREEZE
# ===========================================================================

class TestFrozen:

    def test_23_the_orchestrator_supplies_no_session(self):
        """
        The slice is deliberately unwired at runtime: production still
        constructs the executor exactly as before.
        """
        tree = ast.parse(_source("core/orchestrator.py"))
        calls = [n for n in ast.walk(tree)
                 if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                 and n.func.id == "OrderExecutor"]
        assert len(calls) == 1
        assert "journal_session" not in {k.arg for k in calls[0].keywords}

    def test_24_no_bootstrap_names_the_journal(self):
        """
        UNCHANGED IN SUBSTANCE. Neither the orchestrator nor the entry point
        may open, create or manage a journal.

        CODE-ONLY SINCE F17-6, and only that. The orchestrator now documents
        WHY it does not pass `journal_session` when it hands the executor its
        two mutation capabilities -- prose that exists precisely to keep the
        dormant parameter dormant. Reading it as wiring would punish the
        comment that protects the invariant. Every executable form stays
        banned, in both modules, exactly as before.
        """
        for rel in ("core/orchestrator.py", "main.py"):
            code = tw.code_only(_source(rel))
            for forbidden in ("mutation_journal", "journal_session",
                              "allow_create"):
                assert forbidden not in code, (rel, forbidden)

    def test_25_broker_request_fields_are_unchanged(self):
        tree = ast.parse(_source("core/order_executor.py"))
        shapes = sorted({tuple(sorted(k.arg for k in n.keywords))
                         for n in ast.walk(tree)
                         if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                         and n.func.id in ("LimitOrderRequest", "MarketOrderRequest")})
        # F17 legacy-submission containment retired the bracket and notional
        # rebalance shapes with their routes; two shapes remain.
        assert shapes == [
            ("limit_price", "qty", "side", "symbol", "time_in_force"),
            ("qty", "side", "symbol", "time_in_force"),
        ], shapes

    def test_26_one_broker_call_per_submission(self, tmp_path):
        with journal_session(tmp_path) as session:
            ex, trading = _exec(journal_session=session)
            ex.submit_order(_signal(), _decision(), intent=_entry())
            assert len(trading.submitted) == 1


# ===========================================================================
# 27-29  RETRY-SAFETY CHECKPOINT
# ===========================================================================

MUTATION_METHODS = frozenset({
    "submit_order", "cancel_order_by_id", "cancel_orders",
    "replace_order_by_id", "close_position", "close_all_positions",
})


def _topology():
    wr = mo = wrm = mor = 0
    for path in sorted((_repo_root() / "core").glob("*.py")):
        for node in ast.walk(ast.parse(path.read_text())):
            if not (isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and node.args
                    and isinstance(node.args[0], ast.Attribute)):
                continue
            target = node.args[0].attr
            if node.func.attr == "_with_retry":
                wr += 1
                wrm += target in MUTATION_METHODS
            elif node.func.attr == "_mutate_once":
                mo += 1
                mor += target not in MUTATION_METHODS
    return wr, wrm, mo, mor


class TestRetrySafetyPreserved:

    def test_27_read_retry_topology_is_unchanged(self):
        # 21 since the exact order-read primitive: exactly one new bounded
        # READ site, `lookup_order_by_broker_order_id`. The `0 mutations`
        # half is the invariant and has not moved. 22 since F17 S1 Stage 1
        # (named below).
        wr, wrm, _, _ = _topology()
        # 23 since F12 S3 (named below).
        assert (wr, wrm) == (23, 0)
        # F17 S1 STAGE 1 (owner-authorised option (a), 2026-11-01): the 22nd
        # site is exactly ONE bounded READ -- the additive
        # `lookup_order_evidence_by_client_order_id`, wrapping
        # `get_order_by_client_id` -- beside the byte-unchanged
        # `lookup_order_by_client_order_id`. Named here so the count increase
        # cannot hide any other new retry use; the zero-mutation half is unmoved.
        _tree = ast.parse((_repo_root() / "core" / "alpaca_client.py").read_text())
        _sites = {}
        for _fn in ast.walk(_tree):
            if isinstance(_fn, ast.FunctionDef):
                for _node in ast.walk(_fn):
                    if (isinstance(_node, ast.Call)
                            and isinstance(_node.func, ast.Attribute)
                            and _node.func.attr == "_with_retry" and _node.args
                            and isinstance(_node.args[0], ast.Attribute)):
                        _sites.setdefault(_fn.name, []).append(
                            _node.args[0].attr)
        assert _sites["lookup_order_evidence_by_client_order_id"] == [
            "get_order_by_client_id"], _sites
        assert _sites["lookup_order_by_client_order_id"] == [
            "get_order_by_client_id"], _sites
        assert "get_order_by_client_id" not in MUTATION_METHODS
        # F12 S3 (owner-authorised boundary-preserving correction,
        # 2026-12-02): 23 -- the 23rd site is exactly ONE bounded READ, the
        # additive raw inventory read `get_open_orders_complete`, wrapping the
        # SDK's raw `get` (GET /orders). Named here so the count increase
        # cannot hide any other new retry use; the zero-mutation half is unmoved.
        assert _sites["get_open_orders_complete"] == ["get"], _sites
        assert "get" not in MUTATION_METHODS

    def test_28_mutation_topology_is_unchanged(self):
        _, _, mo, mor = _topology()
        # Nine since F17-7: the bounded BUY and market SELL retry sends gave
        # up their own `_mutate_once` calls when they moved behind the one
        # shared protected core. `mor == 0` -- no mutate_once site is a read
        # -- is the invariant and has not moved.
        # Five since F17 legacy-submission containment retired four routes'
        # own `_mutate_once` calls; `mor == 0` is unchanged.
        # Four since F17 close-position containment retired the
        # per-position close's raw send; `mor == 0` is unchanged.
        assert (mo, mor) == (4, 0)

    def test_29_sdk_retry_codes_remain_empty(self):
        from core.alpaca_client import SDK_RETRY_CODES
        assert SDK_RETRY_CODES == []
