"""
tests/test_orchestrator_mutation_bootstrap.py

Orchestrator ownership of the F17 mutation runtime (audit F17).

WHAT THIS SUITE IS ABOUT. The bootstrap helper is already proven in
`tests/test_mutation_bootstrap.py`; this suite is about what the Orchestrator
does with it -- when it calls it, what it refuses, who owns the journal lock
afterwards, and above all whether that lock is released when startup fails
half-way through.

THE LOCK IS THE SUBJECT, NOT THE MOCK. Several tests here use a REAL
temporary journal and a REAL `MutationRuntime`, then prove the outcome by
reopening the journal in the same process. A test that only asserted
`close()` was called would pass against an implementation that closed the
wrong object; only a successful reopen proves the `flock` actually went away.

TIER 2. `tests/test_orchestrator.py` stubs the bootstrap because its subject
is startup plumbing. This module deliberately does not, so the safety gate is
never blind.
"""
from __future__ import annotations

import ast
import os
import pathlib

import pytest

from core.mutation_journal import JournalLockError, JournalMode, default_journal_path
from core.mutation_journal_replay import JournalNotFoundError
from core.mutation_journal_session import open_journal_session
from core.mutation_replay_gate import ReplayEligibility
from core.orchestrator import Orchestrator

import core.orchestrator as O

ACCOUNT_A = "7b2f1e04-9a1c-4c1f-8a3e-5d9b2c6f1a77"


# ---------------------------------------------------------------------------
# Fixtures and doubles
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    """Any socket use in this module is a bug; make it loud rather than slow."""
    import socket

    def _boom(*args, **kwargs):
        raise AssertionError("this suite must not reach the network")

    monkeypatch.setattr(socket.socket, "connect", _boom, raising=False)
    monkeypatch.setattr(socket, "create_connection", _boom, raising=False)


@pytest.fixture
def journal_cwd(tmp_path, monkeypatch):
    """
    Run inside *tmp_path* so the relative default journal root lands there.

    The helper takes no path argument by design, so moving the working
    directory is the only honest way to point the whole stack -- seeding,
    bootstrap and the verifying reopen -- at the same temporary journal.
    """
    monkeypatch.chdir(tmp_path)
    return tmp_path


class _Client:
    """A read-only stand-in for AlpacaClient, exposing only what F17 uses."""

    def __init__(self, *, paper=True, account_id=ACCOUNT_A):
        self._paper_value = paper
        self._account_id = account_id

    @property
    def is_paper(self):
        return self._paper_value

    def account_identity(self):
        return self._account_id


def _orc(monkeypatch, *, dry_run=True, client=None, halt=False):
    """
    An Orchestrator whose `__init__` really ran, with startup I/O stubbed.

    Everything BEFORE the bootstrap (the broker client, the halt gate, the
    market-hours gate) is replaced, and everything AFTER it is replaced by
    `_startup_components`. What remains executing is exactly the slice under
    test: the bootstrap call, the verdict policy and the cleanup boundary.
    """
    orc = Orchestrator(config=_CONFIG, logger_instance=None, session_id="t")
    orc._dry_run = dry_run
    monkeypatch.setattr(O, "AlpacaClient", lambda *a, **k: client or _Client(),
                        raising=False)
    monkeypatch.setattr("core.alpaca_client.AlpacaClient",
                        lambda *a, **k: client or _Client())
    monkeypatch.setattr(Orchestrator, "_check_market_hours",
                        lambda self: None)
    if not halt:
        monkeypatch.setattr(O.Path, "exists", lambda self: False, raising=False)
    return orc


_CONFIG = {
    "broker": {"paper_trading": True, "symbols": ["SPY"]},
    "hmm": {}, "strategy": {}, "risk": {}, "backtest": {},
    "monitoring": {}, "system": {},
}


def _seed(mode=JournalMode.PAPER, account_id=ACCOUNT_A):
    """One real, closed journal at the current directory's default path."""
    session = open_journal_session(mode=mode, account_id=account_id,
                                   allow_create=True)
    session.close()
    return default_journal_path(mode)


def _seed_liquidation_prepared(account_id=ACCOUNT_A):
    """A journal owing LIQUIDATION reconciliation: an accepted trip and its
    durable PREPARED, no outcome. Returns the attempt id."""
    import datetime as dt

    import core.mutation_journal as J
    import core.mutation_journal_record as R

    now = dt.datetime(2026, 10, 20, 14, tzinfo=dt.timezone.utc)
    fingerprint = J.account_fingerprint(JournalMode.PAPER, account_id)
    facts = dict(account_fingerprint=fingerprint, mode=JournalMode.PAPER,
                 status=R.RiskTripStatus.HALTED_DAILY, daily_dd=-0.04,
                 weekly_dd=0.0, peak_dd=-0.035, trip_at=1790000000.25)
    session = open_journal_session(mode=JournalMode.PAPER,
                                   account_id=account_id, allow_create=True)
    try:
        trip = session.writer.append_risk_trip_accepted_at_next_seq(
            R.RiskTripAcceptedRecord(
                journal_schema=R.JOURNAL_SCHEMA,
                source_trip_key=J.risk_trip_source_key(**facts),
                trip_seq=1, accepted_at=now, seq=R.SEQ_UNASSIGNED, **facts))
        bound = dict(source_trip_key=trip.source_trip_key,
                     trip_record_seq=trip.seq, status=trip.status,
                     account_fingerprint=fingerprint, mode=JournalMode.PAPER,
                     operation=R.LiquidationOperation.CLOSE_ALL_POSITIONS,
                     cancel_open_orders=True)
        durable = session.writer.append_liquidation_prepared_at_next_seq(
            R.LiquidationPreparedRecord(
                journal_schema=R.JOURNAL_SCHEMA,
                attempt_id=J.liquidation_attempt_id(**bound),
                prepared_at=now, seq=R.SEQ_UNASSIGNED, **bound))
    finally:
        session.close()
    return durable.attempt_id


def _seed_unresolved(account_id=ACCOUNT_A):
    """A journal owing reconciliation: one PREPARED intent, no outcome."""
    import datetime as dt

    from core.mutation_journal_record import (
        JournalOrderType, JournalSide, JournalTimeInForce, new_prepared_record,
    )
    from core.order_intent import IntentKind, new_intent

    session = open_journal_session(mode=JournalMode.PAPER,
                                   account_id=account_id, allow_create=True)
    try:
        writer = session.writer
        writer.append_prepared(new_prepared_record(
            new_intent("81753ae0-5dbc-4db3-97f9-1769a59f0b61",
                       IntentKind.ENTRY, 1),
            symbol="SPY", side=JournalSide.BUY,
            order_type=JournalOrderType.MARKET,
            time_in_force=JournalTimeInForce.DAY, qty=1.0,
            seq=writer.next_seq,
            created_at=dt.datetime(2026, 9, 9, 6, 34, 40,
                                   tzinfo=dt.timezone.utc)))
    finally:
        session.close()
    return default_journal_path(JournalMode.PAPER)


def _reopen():
    """Open the seeded journal independently; raises if the lock is held."""
    session = open_journal_session(mode=JournalMode.PAPER,
                                   account_id=ACCOUNT_A, allow_create=False)
    session.close()
    return True


def _repo_root() -> pathlib.Path:
    return pathlib.Path(__file__).resolve().parent.parent


def _code_only(relpath: str) -> str:
    """Source with every docstring removed; the repository's structural idiom."""
    tree = ast.parse((_repo_root() / relpath).read_text())
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef,
                             ast.AsyncFunctionDef)) and node.body:
            first = node.body[0]
            if (isinstance(first, ast.Expr)
                    and isinstance(first.value, ast.Constant)
                    and isinstance(first.value.value, str)):
                node.body.pop(0)
                if not node.body:
                    node.body.append(ast.Pass())
    return ast.unparse(ast.fix_missing_locations(tree))


# ===========================================================================
# 01-06  SAFE STARTUP
# ===========================================================================

class TestSafeStartup:

    def test_01_safe_journal_yields_a_retained_runtime(self, journal_cwd,
                                                       monkeypatch):
        _seed()
        orc = _orc(monkeypatch)
        monkeypatch.setattr(Orchestrator, "_startup_components",
                            lambda self: None)
        orc._startup()
        try:
            assert orc._mutation_runtime is not None
            assert (orc._mutation_runtime.replay_verdict.eligibility
                    is ReplayEligibility.SAFE_TO_MUTATE)
        finally:
            orc._release_mutation_runtime()

    def test_02_the_helper_is_called_exactly_once(self, journal_cwd,
                                                  monkeypatch):
        _seed()
        calls = []
        real = O.bootstrap_mutation_runtime
        monkeypatch.setattr(O, "bootstrap_mutation_runtime",
                            lambda **kw: (calls.append(kw), real(**kw))[1])
        orc = _orc(monkeypatch)
        monkeypatch.setattr(Orchestrator, "_startup_components",
                            lambda self: None)
        orc._startup()
        try:
            assert len(calls) == 1, calls
            assert set(calls[0]) == {"client"}
        finally:
            orc._release_mutation_runtime()

    def test_03_success_retains_the_journal_lock(self, journal_cwd,
                                                 monkeypatch):
        """
        OWNERSHIP, PROVEN BY EXCLUSION. While the Orchestrator holds the
        runtime nobody else can open the journal; after release they can.
        """
        _seed()
        orc = _orc(monkeypatch)
        monkeypatch.setattr(Orchestrator, "_startup_components",
                            lambda self: None)
        orc._startup()
        with pytest.raises(JournalLockError):
            _reopen()
        orc._release_mutation_runtime()
        assert _reopen()

    def test_04_components_run_after_the_safe_verdict(self, journal_cwd,
                                                      monkeypatch):
        """
        ORDERING. The component phase must observe an already-SAFE runtime,
        never the other way round.
        """
        _seed()
        seen = {}
        orc = _orc(monkeypatch)

        def _components(self):
            seen["runtime"] = self._mutation_runtime
            seen["verdict"] = self._mutation_runtime.replay_verdict.eligibility

        monkeypatch.setattr(Orchestrator, "_startup_components", _components)
        orc._startup()
        try:
            assert seen["runtime"] is orc._mutation_runtime
            assert seen["verdict"] is ReplayEligibility.SAFE_TO_MUTATE
        finally:
            orc._release_mutation_runtime()

    def test_04a_startup_itself_constructs_no_executor(self):
        """
        NO MUTATION-CAPABLE COMPONENT BEFORE THE VERDICT. `_startup` runs
        the gates and the bootstrap; every component -- the executor above
        all -- lives in `_startup_components`, which is reached only after
        SAFE. Building an executor in `_startup` would put it before the
        decision whose whole purpose is to prevent that, and a sensitivity
        mutant that did exactly this escaped every behavioural test here,
        because they all stub the component phase out.
        """
        tree = ast.parse(_code_only("core/orchestrator.py"))
        fns = {n.name: n for n in ast.walk(tree)
               if isinstance(n, ast.FunctionDef)}
        startup = ast.unparse(fns["_startup"])
        assert "OrderExecutor" not in startup, startup
        for forbidden in ("PositionTracker", "RiskManager", "MarketData",
                          "TerminalDashboard", "CircuitBreaker"):
            assert forbidden not in startup, forbidden
        # ...and the executor really is in the guarded phase.
        assert "OrderExecutor(" in ast.unparse(fns["_startup_components"])

    def test_04b_the_bootstrap_precedes_the_component_phase(self):
        """Textual order inside `_startup`, so the guard cannot be reordered."""
        startup = ast.unparse(
            [n for n in ast.walk(ast.parse(_code_only("core/orchestrator.py")))
             if isinstance(n, ast.FunctionDef) and n.name == "_startup"][0])
        assert (startup.index("bootstrap_mutation_runtime")
                < startup.index("_startup_components")), startup

    def test_05_startup_adds_no_broker_mutation(self):
        """
        The wiring must not introduce a mutation into startup. Checked on
        the ordering-critical methods only, so existing shutdown behaviour
        is not miscounted.
        """
        code = _code_only("core/orchestrator.py")
        tree = ast.parse(code)
        fns = {n.name: n for n in ast.walk(tree)
               if isinstance(n, ast.FunctionDef)}
        for name in ("_startup", "_release_mutation_runtime",
                     "_reconciliation_refusal"):
            body = ast.unparse(fns[name])
            for verb in ("submit_order", "cancel_order", "cancel_all_orders",
                         "replace_order", "close_position",
                         "close_all_positions", "liquidate_all"):
                assert verb not in body, (name, verb)

    def test_06_dry_run_still_bootstraps(self, journal_cwd, monkeypatch):
        """
        DRY-RUN IS THE REHEARSAL. It exists to validate the same startup
        prerequisites live startup will face; skipping the journal gate
        would make it rehearse the wrong thing.
        """
        _seed()
        calls = []
        real = O.bootstrap_mutation_runtime
        monkeypatch.setattr(O, "bootstrap_mutation_runtime",
                            lambda **kw: (calls.append(kw), real(**kw))[1])
        orc = _orc(monkeypatch, dry_run=True)
        monkeypatch.setattr(Orchestrator, "_startup_components",
                            lambda self: None)
        orc._startup()
        try:
            assert len(calls) == 1
        finally:
            orc._release_mutation_runtime()


# ===========================================================================
# 07-12  REFUSALS
# ===========================================================================

class TestStartupRefusals:

    def test_07_reconciliation_required_fails_startup(self, journal_cwd,
                                                      monkeypatch):
        _seed_unresolved()
        orc = _orc(monkeypatch)

        def _boom(self):
            raise AssertionError("components ran despite reconciliation")

        monkeypatch.setattr(Orchestrator, "_startup_components", _boom)
        with pytest.raises(RuntimeError, match="owes reconciliation"):
            orc._startup()

    def test_08_reconciliation_releases_the_lock(self, journal_cwd,
                                                 monkeypatch):
        """The refusal must not leave the journal locked behind it."""
        _seed_unresolved()
        orc = _orc(monkeypatch)
        monkeypatch.setattr(Orchestrator, "_startup_components",
                            lambda self: None)
        with pytest.raises(RuntimeError):
            orc._startup()
        assert orc._mutation_runtime is None
        assert _reopen()

    def test_09_reconciliation_message_is_bounded(self, journal_cwd):
        """
        BOUNDED AND HONEST. The count is exact, the sample is small, the
        omission is stated, and nothing suggests deleting the evidence.
        """
        class _V:
            eligibility = ReplayEligibility.RECONCILIATION_REQUIRED
            # The real verdict always carries this field (default empty).
            blocking_liquidation_attempt_ids = ()

            def __init__(self, n, c=0):
                self.blocking_client_order_ids = tuple(
                    "rt1-%032d-en-1" % i for i in range(n))
                self.blocking_cancel_ids = tuple(
                    "cid-%032d" % i for i in range(c))

        for n, expect_more in ((0, False), (1, False), (5, False), (9, True)):
            v = _V(n)
            msg = Orchestrator._reconciliation_refusal(v)
            assert "owes reconciliation for %d" % n in msg, (n, msg)
            # BOUNDED, BUT NOT SILENT. Withholding the identities entirely
            # would satisfy an upper bound while telling the operator
            # nothing about WHICH intents are unfinished -- so the sample
            # is asserted present, not merely small.
            assert msg.count("rt1-") == min(n, 5), (n, msg)
            if n:
                assert v.blocking_client_order_ids[0] in msg, (n, msg)
            assert ("more not shown" in msg) is expect_more, n
            assert "do not delete" in msg.lower()
            assert ACCOUNT_A not in msg

    def test_09b_both_reconciliation_families_are_reported(self, journal_cwd):
        """
        THE DEFECT THIS REPLACES. Reading only `blocking_client_order_ids`
        made a cancel-only refusal announce "0 unfinished broker mutation(s):
        (none reported)" WHILE REFUSING TO START, and made a mixed refusal
        undercount. An operator told there is nothing unfinished, by a
        process that will not start, is being pointed at deleting the
        journal -- which the last sentence of the same message forbids.

        The two families stay separately labelled: a `cancel_id` is
        journal-local and addresses no broker order, so it must never appear
        under a heading that claims otherwise.
        """
        class _V:
            eligibility = ReplayEligibility.RECONCILIATION_REQUIRED
            # The real verdict always carries this field (default empty).
            blocking_liquidation_attempt_ids = ()

            def __init__(self, subs, cans):
                self.blocking_client_order_ids = tuple(subs)
                self.blocking_cancel_ids = tuple(cans)

        COID = "rt1-3f2504e04f8911d39a0c0305e82c3301-en-1"
        CID = "11111111-2222-4333-8444-555555555555"

        # OM1 submit-only: count 1, cancel family honestly empty.
        m = Orchestrator._reconciliation_refusal(_V([COID], []))
        assert "owes reconciliation for 1 " in m
        assert COID in m
        assert "cancellation identities: (none reported)" in m

        # OM2 cancel-only: count 1, and NOT zero.
        m = Orchestrator._reconciliation_refusal(_V([], [CID]))
        assert "owes reconciliation for 1 " in m
        assert "owes reconciliation for 0 " not in m
        assert CID in m
        assert "submission identities: (none reported)" in m

        # OM3 mixed: combined count 2, both identities present.
        m = Orchestrator._reconciliation_refusal(_V([COID], [CID]))
        assert "owes reconciliation for 2 " in m
        assert COID in m and CID in m

        # OM4/OM5 each family owns its own sample budget and its own
        # omission notice -- one long family must not crowd out the other.
        subs = ["rt1-%032d-en-1" % i for i in range(9)]
        cans = ["cid-%032d" % i for i in range(7)]
        m = Orchestrator._reconciliation_refusal(_V(subs, cans))
        assert "owes reconciliation for 16 " in m
        assert m.count("rt1-") == 5 and m.count("cid-") == 5
        assert "(+4 more not shown)" in m and "(+2 more not shown)" in m

        # OM6/OM7 domain separation, asserted on the text between the two
        # headings rather than on the whole message.
        head = m.index("submission identities:")
        mid = m.index("cancellation identities:")
        submit_section, cancel_section = m[head:mid], m[mid:]
        assert "rt1-" in submit_section and "cid-" not in submit_section
        assert "cid-" in cancel_section and "rt1-" not in cancel_section
        for mislabel in ("broker order id", "client order id",
                         "client_order_id", "order id"):
            assert mislabel not in cancel_section.lower(), mislabel

        # OM8 the recovery guidance survives IN FULL. Asserting only the
        # "do not delete or re-provision it" fragment is not enough: a
        # mutation that truncated the sentence there still satisfied it
        # while dropping the clause that says WHY, which is the part that
        # stops an operator reasoning "the journal says nothing is
        # unfinished, so it must be junk". The whole sentence is pinned.
        assert ("The journal was left untouched -- do not delete or "
                "re-provision it, it is the only record of what is "
                "unfinished.") in m
        # C22: no supported submission-debt clearance procedure exists, and
        # evidence records clear nothing -- so the message must not tell an
        # operator to resolve anything "manually".
        assert ("Apart from the single startup cancellation reconciliation "
                "pass, automatic reconciliation is not implemented, and no "
                "supported procedure clears outstanding submission debt. "
                "Recorded submission observations or determinations do not "
                "clear it or restore mutation authority.") in m
        assert "manually" not in m and "by hand" not in m
        # OM9 nothing account-identifying leaks.
        assert ACCOUNT_A not in m

    def test_09c_liquidation_debt_is_reported_as_its_own_family(
            self, journal_cwd):
        """
        CIRCUIT-BREAKER L2-D1. A liquidation-only refusal must not announce
        "0 unfinished broker mutation(s)" -- the same defect test_09b fixed
        for cancellations. An attempt id is journal-local correlation, so it
        gets its own heading and its own sample budget.
        """
        from core.mutation_replay_gate import ReplayEligibilityVerdict

        COID = "rt1-3f2504e04f8911d39a0c0305e82c3301-en-1"
        CID = "11111111-2222-4333-8444-555555555555"
        AID = "a" * 64
        R_ = ReplayEligibility.RECONCILIATION_REQUIRED

        def _v(subs=(), cans=(), liqs=()):
            # The REAL verdict type, so the test cannot drift from it.
            return ReplayEligibilityVerdict(
                eligibility=R_, blocking_client_order_ids=tuple(subs),
                blocking_cancel_ids=tuple(cans),
                blocking_liquidation_attempt_ids=tuple(liqs))

        # Liquidation-only: count 1, NOT zero, the attempt is named.
        m = Orchestrator._reconciliation_refusal(_v(liqs=[AID]))
        assert "owes reconciliation for 1 " in m
        assert "owes reconciliation for 0 " not in m
        assert AID in m
        assert "submission identities: (none reported)" in m
        assert "cancellation identities: (none reported)" in m
        assert "liquidation attempt identities: " + AID in m

        # Submission/cancellation-only diagnostics are unchanged.
        m = Orchestrator._reconciliation_refusal(_v(subs=[COID], cans=[CID]))
        assert "owes reconciliation for 2 " in m
        assert "liquidation attempt identities: (none reported)" in m

        # All three families: exact count, each in its own section.
        m = Orchestrator._reconciliation_refusal(
            _v(subs=[COID], cans=[CID], liqs=[AID]))
        assert "owes reconciliation for 3 " in m
        a = m.index("submission identities:")
        b = m.index("cancellation identities:")
        c = m.index("liquidation attempt identities:")
        assert a < b < c
        assert COID in m[a:b] and CID not in m[a:b] and AID not in m[a:b]
        assert CID in m[b:c] and COID not in m[b:c] and AID not in m[b:c]
        assert AID in m[c:] and COID not in m[c:] and CID not in m[c:]
        for mislabel in ("broker order id", "client order id",
                         "client_order_id", "order id"):
            assert mislabel not in m[c:].lower(), mislabel

        # Its own budget and omission notice.
        liqs = ["%064x" % i for i in range(7)]
        m = Orchestrator._reconciliation_refusal(_v(liqs=liqs))
        assert "owes reconciliation for 7 " in m
        assert sum(1 for x in liqs if x in m) == 5
        assert "(+2 more not shown)" in m

        # The recovery guidance and redaction are preserved.
        assert ("The journal was left untouched -- do not delete or "
                "re-provision it, it is the only record of what is "
                "unfinished.") in m
        assert ACCOUNT_A not in m

    def test_09c2_a_verdict_missing_the_field_is_not_read_as_none(
            self, journal_cwd):
        """No silent fallback: a stand-in that cannot answer raises."""
        class _Old:
            eligibility = ReplayEligibility.RECONCILIATION_REQUIRED
            blocking_client_order_ids = ()
            blocking_cancel_ids = ()

        with pytest.raises(AttributeError):
            Orchestrator._reconciliation_refusal(_Old())
        src = pathlib.Path(O.__file__).read_text()
        fn = [n for n in ast.walk(ast.parse(src))
              if isinstance(n, ast.FunctionDef)
              and n.name == "_reconciliation_refusal"][0]
        getattr_targets = [ast.unparse(n.args[1]) for n in ast.walk(fn)
                           if isinstance(n, ast.Call)
                           and getattr(n.func, "id", None) == "getattr"]
        assert getattr_targets == ["'name'"], getattr_targets

    def test_09d_a_real_liquidation_prepared_refuses_startup(
            self, journal_cwd, monkeypatch):
        attempt_id = _seed_liquidation_prepared()
        orc = _orc(monkeypatch)

        def _boom(self):
            raise AssertionError("components ran despite liquidation debt")

        monkeypatch.setattr(Orchestrator, "_startup_components", _boom)
        with pytest.raises(RuntimeError) as info:
            orc._startup()
        msg = str(info.value)
        assert "owes reconciliation for 1 " in msg
        assert "liquidation attempt identities: " + attempt_id in msg
        assert ACCOUNT_A not in msg
        assert orc._mutation_runtime is None
        assert _reopen()

    def test_09e_mixed_cancel_and_liquidation_debt_runs_one_read_only_pass(
            self, journal_cwd, monkeypatch):
        """
        OBSERVED POLICY, NOT CHANGED. With cancellation AND liquidation debt
        the loop runs the read-only cancel reconciler ONCE, re-bootstraps,
        and -- liquidation debt remaining -- refuses. No runtime it built
        held authority, and no component started.
        """
        import types

        from core.mutation_replay_gate import ReplayEligibilityVerdict

        AID, CID = "b" * 64, "11111111-2222-4333-8444-555555555555"
        verdicts = [
            ReplayEligibilityVerdict(
                ReplayEligibility.RECONCILIATION_REQUIRED, (), (CID,),
                (AID,)),
            ReplayEligibilityVerdict(
                ReplayEligibility.RECONCILIATION_REQUIRED, (), (), (AID,)),
        ]
        events = []

        def _bootstrap(*, client):
            v = verdicts.pop(0)
            events.append("bootstrap")
            return types.SimpleNamespace(
                replay_verdict=v, mutation_authority=None,
                session=types.SimpleNamespace(replay=object(),
                                              writer=object()),
                close=lambda: events.append("close"))

        def _reconcile(*, replay, writer, client):
            events.append("reconcile")
            return True

        monkeypatch.setattr(O, "bootstrap_mutation_runtime", _bootstrap)
        monkeypatch.setattr(O, "reconcile_cancellation_debt", _reconcile)
        orc = _orc(monkeypatch)
        monkeypatch.setattr(
            Orchestrator, "_startup_components",
            lambda self: (_ for _ in ()).throw(
                AssertionError("components ran")))
        with pytest.raises(RuntimeError) as info:
            orc._startup()
        assert events == ["bootstrap", "reconcile", "close", "bootstrap",
                          "close"]
        assert "liquidation attempt identities: " + AID in str(info.value)
        assert "owes reconciliation for 1 " in str(info.value)

    def test_10_missing_journal_fails_startup(self, journal_cwd, monkeypatch):
        orc = _orc(monkeypatch)

        def _boom(self):
            raise AssertionError("components ran without a journal")

        monkeypatch.setattr(Orchestrator, "_startup_components", _boom)
        with pytest.raises(JournalNotFoundError):
            orc._startup()
        assert orc._mutation_runtime is None
        assert not os.path.exists(default_journal_path(JournalMode.PAPER))

    def test_11_live_client_fails_startup(self, journal_cwd, monkeypatch):
        _seed()
        orc = _orc(monkeypatch, client=_Client(paper=False))

        def _boom(self):
            raise AssertionError("components ran for a live client")

        monkeypatch.setattr(Orchestrator, "_startup_components", _boom)
        with pytest.raises(RuntimeError, match="did not resolve to PAPER"):
            orc._startup()
        assert orc._mutation_runtime is None

    def test_12_an_unknown_eligibility_fails_closed(self, journal_cwd,
                                                    monkeypatch):
        """
        `is not SAFE_TO_MUTATE`, not `is RECONCILIATION_REQUIRED`. A future
        third state must refuse rather than fall through the gap between
        two named ones.
        """
        _seed()

        class _Verdict:
            eligibility = "SOME_FUTURE_STATE"
            blocking_client_order_ids = ()
            # A real verdict is a NamedTuple with EVERY family defaulted
            # (three since L2-D1), so a double that omits one is modelling
            # an object that cannot exist. The unknown ELIGIBILITY is the
            # forward-compatibility case this test exercises -- a missing
            # FIELD is not, and the refusal builder is deliberately not
            # defensive about it.
            blocking_cancel_ids = ()
            blocking_liquidation_attempt_ids = ()

        class _Runtime:
            replay_verdict = _Verdict()
            closed = False

            def close(self):
                type(self).closed = True

        monkeypatch.setattr(O, "bootstrap_mutation_runtime",
                            lambda **kw: _Runtime())
        orc = _orc(monkeypatch)
        monkeypatch.setattr(Orchestrator, "_startup_components",
                            lambda self: None)
        with pytest.raises(RuntimeError):
            orc._startup()
        assert _Runtime.closed is True
        assert orc._mutation_runtime is None


# ===========================================================================
# 13-19  PARTIAL-STARTUP CLEANUP — THE LOAD-BEARING SECTION
# ===========================================================================

class TestPartialStartupCleanup:

    @pytest.mark.parametrize("exc", [
        RuntimeError("component exploded"),
        ValueError("bad config"),
        KeyboardInterrupt(),
        SystemExit(3),
    ])
    def test_13_a_later_failure_releases_the_lock(self, journal_cwd,
                                                  monkeypatch, exc):
        """
        THE BLOCKER THIS SLICE EXISTS TO SOLVE. `run_live` re-raises a
        startup failure WITHOUT calling `shutdown()`, so if `_startup` did
        not clean up, the journal's exclusive lock would be held for the
        life of the process and the next start would refuse with a lock
        conflict describing nothing.

        Proven by REOPENING the journal, not by observing a close() call.
        `BaseException` coverage is why KeyboardInterrupt and SystemExit
        are in the parameter list.
        """
        _seed()

        def _boom(self):
            raise exc

        orc = _orc(monkeypatch)
        monkeypatch.setattr(Orchestrator, "_startup_components", _boom)
        with pytest.raises(type(exc)) as excinfo:
            orc._startup()
        assert excinfo.value is exc or isinstance(excinfo.value, type(exc))
        assert orc._mutation_runtime is None
        assert _reopen()

    def test_14_the_original_exception_is_not_masked(self, journal_cwd,
                                                     monkeypatch):
        """Cleanup must not replace the reason startup actually failed."""
        _seed()
        marker = RuntimeError("the real startup failure")

        def _boom(self):
            raise marker

        orc = _orc(monkeypatch)
        monkeypatch.setattr(Orchestrator, "_startup_components", _boom)
        with pytest.raises(RuntimeError) as excinfo:
            orc._startup()
        assert excinfo.value is marker

    def test_15_a_failing_close_still_clears_the_field(self, journal_cwd,
                                                       monkeypatch):
        """
        If close() itself raises, the original startup failure must still
        surface and the reference must not survive as a stale handle.
        """
        _seed()
        orc = _orc(monkeypatch)
        marker = RuntimeError("the real startup failure")
        monkeypatch.setattr(Orchestrator, "_startup_components",
                            lambda self: (_ for _ in ()).throw(marker))
        real_bootstrap = O.bootstrap_mutation_runtime

        def _wrap(**kw):
            runtime = real_bootstrap(**kw)
            monkeypatch.setattr(
                runtime, "close",
                lambda: (_ for _ in ()).throw(RuntimeError("close failed")),
                raising=False)
            return runtime

        monkeypatch.setattr(O, "bootstrap_mutation_runtime", _wrap)
        with pytest.raises(RuntimeError) as excinfo:
            orc._startup()
        assert excinfo.value is marker
        assert orc._mutation_runtime is None

    def test_16_cleanup_closes_and_clears_together(self, journal_cwd,
                                                   monkeypatch):
        """Both halves, or neither is worth anything."""
        _seed()
        orc = _orc(monkeypatch)
        monkeypatch.setattr(Orchestrator, "_startup_components",
                            lambda self: None)
        orc._startup()
        runtime = orc._mutation_runtime
        orc._release_mutation_runtime()
        assert orc._mutation_runtime is None
        assert runtime.session.writer.state.value == "closed"

    def test_17_release_is_idempotent(self, journal_cwd, monkeypatch):
        _seed()
        orc = _orc(monkeypatch)
        monkeypatch.setattr(Orchestrator, "_startup_components",
                            lambda self: None)
        orc._startup()
        orc._release_mutation_runtime()
        orc._release_mutation_runtime()
        assert orc._mutation_runtime is None

    def test_18_release_survives_a_half_built_orchestrator(self):
        """
        `shutdown()` is reachable from a signal handler at any moment,
        including on an object whose `__init__` never finished. An
        AttributeError here would abort the rest of teardown.
        """
        orc = Orchestrator.__new__(Orchestrator)
        orc._release_mutation_runtime()
        assert orc._mutation_runtime is None

    def test_19_cleanup_covers_every_later_phase(self, journal_cwd,
                                                 monkeypatch):
        """
        The guard wraps ONE call, so every component phase is inside it by
        construction. Asserted by failing at the first statement and at the
        last, which bracket the whole block.
        """
        for position in ("first", "last"):
            _seed()

            def _boom(self, _p=position):
                raise RuntimeError("failed %s" % _p)

            orc = _orc(monkeypatch)
            monkeypatch.setattr(Orchestrator, "_startup_components", _boom)
            with pytest.raises(RuntimeError):
                orc._startup()
            assert orc._mutation_runtime is None
            assert _reopen()
            os.remove(default_journal_path(JournalMode.PAPER))


# ===========================================================================
# 20-25  ONE AUTHORITY EPOCH PER PROCESS
# ===========================================================================

class TestBootstrapEpoch:

    def _no_second_helper(self, monkeypatch):
        def _boom(**kw):
            raise AssertionError("bootstrap was attempted a second time")

        monkeypatch.setattr(O, "bootstrap_mutation_runtime", _boom)

    def test_20_second_startup_after_success_refuses(self, journal_cwd,
                                                     monkeypatch):
        _seed()
        orc = _orc(monkeypatch)
        monkeypatch.setattr(Orchestrator, "_startup_components",
                            lambda self: None)
        orc._startup()
        try:
            self._no_second_helper(monkeypatch)
            with pytest.raises(RuntimeError, match="already attempted"):
                orc._startup()
        finally:
            orc._release_mutation_runtime()

    def test_21_second_startup_after_component_failure_refuses(
            self, journal_cwd, monkeypatch):
        _seed()
        orc = _orc(monkeypatch)
        monkeypatch.setattr(
            Orchestrator, "_startup_components",
            lambda self: (_ for _ in ()).throw(RuntimeError("boom")))
        with pytest.raises(RuntimeError):
            orc._startup()
        self._no_second_helper(monkeypatch)
        with pytest.raises(RuntimeError, match="already attempted"):
            orc._startup()

    def test_22_second_startup_after_reconciliation_refuses(self, journal_cwd,
                                                            monkeypatch):
        """No reclassification: the journal already answered this process."""
        _seed_unresolved()
        orc = _orc(monkeypatch)
        monkeypatch.setattr(Orchestrator, "_startup_components",
                            lambda self: None)
        with pytest.raises(RuntimeError, match="owes reconciliation"):
            orc._startup()
        self._no_second_helper(monkeypatch)
        with pytest.raises(RuntimeError, match="already attempted"):
            orc._startup()

    def test_23_second_startup_after_missing_journal_refuses(self, journal_cwd,
                                                             monkeypatch):
        """
        RESTART-REQUIRED SEMANTICS. Even a journal that was absent consumed
        the epoch -- otherwise a retry loop could race a provisioning run
        and adopt a journal this process was already refused.
        """
        orc = _orc(monkeypatch)
        monkeypatch.setattr(Orchestrator, "_startup_components",
                            lambda self: None)
        with pytest.raises(JournalNotFoundError):
            orc._startup()
        self._no_second_helper(monkeypatch)
        with pytest.raises(RuntimeError, match="already attempted"):
            orc._startup()

    def test_24_second_startup_after_live_refusal_refuses(self, journal_cwd,
                                                          monkeypatch):
        _seed()
        orc = _orc(monkeypatch, client=_Client(paper=False))
        monkeypatch.setattr(Orchestrator, "_startup_components",
                            lambda self: None)
        with pytest.raises(RuntimeError):
            orc._startup()
        self._no_second_helper(monkeypatch)
        with pytest.raises(RuntimeError, match="already attempted"):
            orc._startup()

    def test_25_a_pre_bootstrap_failure_does_not_consume_the_epoch(
            self, journal_cwd, monkeypatch):
        """
        THE DISTINCTION THAT MATTERS. A client that never built asked the
        journal nothing, so it must not burn the process's one attempt --
        otherwise an unrelated broker hiccup would force a restart.
        """
        _seed()
        orc = Orchestrator(config=_CONFIG, logger_instance=None, session_id="t")
        orc._dry_run = True
        monkeypatch.setattr(
            "core.alpaca_client.AlpacaClient",
            lambda *a, **k: (_ for _ in ()).throw(RuntimeError("no creds")))
        with pytest.raises(RuntimeError, match="no creds"):
            orc._startup()
        assert orc._mutation_bootstrap_attempted is False
        assert orc._mutation_runtime is None


# ===========================================================================
# 26-30  SHUTDOWN ORDERING AND OWNERSHIP
# ===========================================================================

class TestShutdownOwnership:

    def _live_orc(self, monkeypatch, order):
        orc = Orchestrator.__new__(Orchestrator)
        orc._shutdown_requested = False
        orc._dry_run = False
        orc.session_id = "t"
        orc.dashboard = None
        orc.market_data = None
        orc.tracker = None
        orc.client = None
        orc._save_snapshot = lambda: order.append("snapshot")
        orc._print_session_summary = lambda: order.append("summary")

        class _Exec:
            def cancel_all_orders(self_inner):
                order.append("cancel_all_orders")
                return 0

        class _Runtime:
            def close(self_inner):
                order.append("runtime.close")

        orc.order_executor = _Exec()
        orc._mutation_runtime = _Runtime()
        return orc

    def test_26_runtime_closes_after_the_shutdown_cancel(self, monkeypatch):
        """
        REWRITTEN FOR D8-A, ORDERING STILL PINNED. Shutdown no longer sends
        a bulk cancel at all: the executor's `cancel_all_orders` is never
        reached. What remains ordered is the operator warning, then the
        runtime close -- and the close still happens.
        """
        order = []
        orc = self._live_orc(monkeypatch, order)
        orc._warn_no_shutdown_cancellation = lambda: order.append(
            "no_cancel_warning")
        orc.shutdown()
        assert "cancel_all_orders" not in order
        assert order.index("no_cancel_warning") < order.index("runtime.close")
        assert orc._mutation_runtime is None

    def test_27_runtime_closes_before_the_snapshot(self, monkeypatch):
        """
        `_save_snapshot` and `_print_session_summary` are unguarded, so the
        close must not sit behind them.
        """
        order = []
        orc = self._live_orc(monkeypatch, order)
        orc.shutdown()
        assert order.index("runtime.close") < order.index("snapshot")

    def test_28_a_failing_snapshot_cannot_skip_the_close(self, monkeypatch):
        order = []
        orc = self._live_orc(monkeypatch, order)
        orc._save_snapshot = lambda: (_ for _ in ()).throw(
            RuntimeError("snapshot failed"))
        with pytest.raises(RuntimeError, match="snapshot failed"):
            orc.shutdown()
        assert "runtime.close" in order
        assert orc._mutation_runtime is None

    def test_29_a_failing_cancel_cannot_skip_the_close(self, monkeypatch):
        """
        REWRITTEN FOR D8-A. There is no cancel to fail any more: shutdown
        must not touch the executor at all -- an executor that raises on
        ANY attribute access is never reached -- and the close still runs.
        """
        order = []
        orc = self._live_orc(monkeypatch, order)

        class _Exec:
            def __getattribute__(self_inner, name):
                order.append("executor." + name)
                raise RuntimeError("executor touched: %s" % name)

        orc.order_executor = _Exec()
        orc.shutdown()
        assert not any(e.startswith("executor.") for e in order), order
        assert "runtime.close" in order
        assert orc._mutation_runtime is None

    def test_30_double_shutdown_does_not_resurrect_the_runtime(self,
                                                               monkeypatch):
        order = []
        orc = self._live_orc(monkeypatch, order)
        orc.shutdown()
        orc.shutdown()
        assert order.count("runtime.close") == 1
        assert orc._mutation_runtime is None

    def test_31_dry_run_skips_cancel_but_still_closes(self, monkeypatch):
        order = []
        orc = self._live_orc(monkeypatch, order)
        orc._dry_run = True
        orc.shutdown()
        assert "cancel_all_orders" not in order
        assert "runtime.close" in order
        assert orc._mutation_runtime is None


# ===========================================================================
# 32-38  STRUCTURAL ISOLATION
# ===========================================================================

class TestStructuralIsolation:

    def test_32_orchestrator_holds_no_raw_journal_authority(self):
        """
        THE INVARIANT `test_24_no_bootstrap_names_the_journal` PROTECTS,
        restated here so it is asserted from the wiring side too. The
        orchestrator consumes a reviewed helper; it does not gain the
        ability to open, create or name a journal.
        """
        code = _code_only("core/orchestrator.py")
        for forbidden in ("open_journal_session", "allow_create",
                          "JournalSession", "provision_paper_journal",
                          "mutation_journal_provisioning", "JournalMode",
                          "_paper"):
            assert forbidden not in code, forbidden

    def test_33_orchestrator_constructs_no_mutation_primitive(self):
        code = _code_only("core/orchestrator.py")
        tree = ast.parse(code)
        built = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                fn = node.func
                name = (fn.id if isinstance(fn, ast.Name)
                        else getattr(fn, "attr", None))
                if name:
                    built.add(name)
        for forbidden in ("MutationRuntime", "MutationAuthority",
                          "MutationLeaseManager", "SubmissionBoundary",
                          "SubmissionPermitRegistry",
                          "classify_replay_eligibility"):
            assert forbidden not in built, forbidden

    def test_34_orchestrator_imports_only_helper_and_verdict(self):
        """
        Exactly two F17 imports: the helper it calls, and the enum its
        startup policy compares against.
        """
        tree = ast.parse((_repo_root() / "core/orchestrator.py").read_text())
        f17 = sorted({n.module for n in ast.walk(tree)
                      if isinstance(n, ast.ImportFrom) and n.module
                      and ("mutation" in n.module
                           or "submission" in n.module)})
        assert f17 == ["core.mutation_bootstrap",
                       "core.mutation_replay_gate"], f17

    def test_35_order_executor_receives_exactly_two_f17_capabilities(self):
        """
        F17-6 WIRES THE MUTATION PATH, AND THIS PINS HOW NARROWLY.

        The previous slice asserted the executor gained nothing at all. It
        now receives the two objects a protected send actually needs -- the
        boundary that records and sends, and the manager that admits -- and
        must still receive nothing that would make it an owner: no
        `MutationRuntime` (it could close the journal or re-read the
        verdict), no raw `JournalSession`, and no separate authority
        reference that could drift from the one the lease manager re-checks.
        """
        tree = ast.parse(_code_only("core/orchestrator.py"))
        calls = [n for n in ast.walk(tree)
                 if isinstance(n, ast.Call)
                 and getattr(n.func, "id", None) == "OrderExecutor"]
        assert len(calls) == 1
        supplied = {k.arg for k in calls[0].keywords}
        assert {"submission_boundary", "mutation_lease_manager"} <= supplied
        for forbidden in ("mutation_authority", "mutation_runtime",
                          "mutation_context", "journal_session",
                          "permit_registry", "session"):
            assert forbidden not in supplied, forbidden

        # AND THE VALUES COME STRAIGHT OFF THE RETAINED RUNTIME. A wrapper or
        # a freshly-built object here would be a second safety stack, free to
        # disagree with the one this process's journal is bound to.
        sources = {k.arg: ast.unparse(k.value) for k in calls[0].keywords}
        assert sources["submission_boundary"] == "submission_boundary"
        assert sources["mutation_lease_manager"] == "mutation_lease_manager"
        assigned = {ast.unparse(n.targets[0]): ast.unparse(n.value)
                    for n in ast.walk(tree) if isinstance(n, ast.Assign)
                    and len(n.targets) == 1}
        assert assigned["submission_boundary"] == "runtime.submission_boundary"
        assert assigned["mutation_lease_manager"] == (
            "runtime.mutation_lease_manager")

    def test_36_main_py_gains_no_bootstrap(self):
        """No global bootstrap: offline modes must stay offline."""
        src = (_repo_root() / "main.py").read_text()
        for forbidden in ("mutation_bootstrap", "bootstrap_mutation_runtime",
                          "mutation_runtime"):
            assert forbidden not in src, forbidden

    def test_37_offline_entry_points_do_not_reach_startup(self):
        """
        Only `run_live` calls `_startup`, so backtest/train/stress/compare/
        dashboard/status cannot acquire a journal dependency from this
        change.
        """
        tree = ast.parse((_repo_root() / "core/orchestrator.py").read_text())
        cls = [n for n in tree.body if isinstance(n, ast.ClassDef)
               and n.name == "Orchestrator"][0]
        callers = []
        for m in cls.body:
            if isinstance(m, ast.FunctionDef) and "_startup()" in ast.unparse(m):
                callers.append(m.name)
        assert callers == ["run_live"], callers

    def test_38_the_bootstrap_call_supplies_only_the_client(self):
        tree = ast.parse(_code_only("core/orchestrator.py"))
        calls = [n for n in ast.walk(tree)
                 if isinstance(n, ast.Call)
                 and getattr(n.func, "id", None) == "bootstrap_mutation_runtime"]
        assert len(calls) == 1
        assert [k.arg for k in calls[0].keywords] == ["client"]
        assert calls[0].args == []
