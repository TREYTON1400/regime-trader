"""
tests/test_liquidation_permit.py -- circuit-breaker L2-C.

Liquidation CAPABILITY + single-use PERMIT + authority/lease composition,
pinned against real PAPER journal files, a real `MutationRuntime`, a real
`CircuitBreaker` and a real `RiskTripCoordinator`, with every broker mutator
and the network patched to explode. Nothing here contacts a venue.

  * provenance: the authoriser is composed FROM its owning runtime; a fake
    owner, a foreign or mismatched manager, a second authoriser over the
    same runtime and an unadopted authoriser are all refused;
  * execution policy: undeclared refuses, dry-run refuses even a replayed
    durable trip, the declaration is one-shot, and the orchestrator makes
    it before any component exists;
  * construction firewall: tokens cannot be minted, copied or pickled, and an
    equal-looking object is never accepted;
  * the permit comes only from the journal's durably accepted trip, by
    identity -- never a caller key, a pending TripEvent or a dry-run store;
  * lease composition: the authoriser owns the one acquisition, a permit
    dies with its lease, nesting is refused, a foreign thread is refused;
  * lifecycle: single use, deterministic concurrent double claim, unused
    expiry allows a fresh permit under a fresh lease, consumption is final;
  * restart: a fresh runtime shares nothing and needs a fresh lease;
  * structural censuses: no broker path, no RiskOffWorker access, no re-arm.

L2-C HAS NO BROKER-SEND PATH AND NO DURABLE LIQUIDATION-ATTEMPT STATE. Nothing
here is evidence that a broker liquidation may be sent, or re-sent.
"""
import ast
import copy
import datetime as dt
import inspect
import os
import pathlib
import pickle
import threading

import pytest

import core.liquidation_permit as LP
import core.mutation_journal as J
import core.mutation_journal_record as R
from core.liquidation_permit import (
    LiquidationAuthorizationError,
    LiquidationAuthorizer,
    LiquidationCapability,
    LiquidationExecutionPolicy,
    LiquidationPermit,
    LiquidationPermitState,
    LiquidationRefusal,
)
from core.mutation_authority import MutationAuthority, MutationHaltError
from core.mutation_journal_session import (
    JournalOrigin,
    JournalSession,
    open_journal_session,
)
from core.mutation_lease import MutationLeaseError, MutationLeaseManager
from core.mutation_runtime import MutationRuntime
from core.risk_manager import CircuitBreaker, CircuitBreakerStatus
from core.risk_trip_coordinator import (
    EphemeralTripStore,
    RiskTripCoordinator,
    trip_store_for,
)

import tests.f17_tripwire as tw

REPO = pathlib.Path(__file__).resolve().parent.parent
ACCOUNT = "acct-liq-permit-0001"
OTHER = "acct-liq-permit-9999"
PAPER = J.JournalMode.PAPER
RISK_CFG = {"risk": {"daily_dd_reduce": 0.02, "daily_dd_halt": 0.03,
                     "weekly_dd_reduce": 0.05, "weekly_dd_halt": 0.07,
                     "max_dd_from_peak": 0.10}}
JOIN = 10.0
TRADE_ID = "8a4c1f0e-2b7d-4c39-9e51-3f6a2d7b9c10"

#: (daily, weekly, peak) drawdowns that trip exactly one HALTED status.
TRIPS = {
    CircuitBreakerStatus.HALTED_DAILY: (-0.04, 0.0, -0.035),
    CircuitBreakerStatus.HALTED_WEEKLY: (-0.01, -0.08, -0.08),
    CircuitBreakerStatus.HALTED_PEAK: (-0.01, -0.02, -0.12),
}


# ---------------------------------------------------------------------------
# Zero broker mutation: every mutator explodes and is counted
# ---------------------------------------------------------------------------

BROKER_CALLS = []

_CLIENT_MUTATORS = ("cancel_all_orders", "cancel_order", "liquidate_all",
                    "_mutate_once", "_with_retry")
_EXECUTOR_MUTATORS = ("submit_order", "submit_bracket_order",
                      "close_position", "close_all_positions",
                      "submit_market_order", "submit_limit_order")
_SDK_MUTATORS = ("submit_order", "cancel_order_by_id", "cancel_orders",
                 "replace_order_by_id", "close_all_positions",
                 "close_position")


@pytest.fixture(autouse=True)
def _no_broker(monkeypatch):
    import socket

    import core.alpaca_client as AC
    import core.order_executor as OE

    BROKER_CALLS.clear()

    def _bomb(name):
        def _boom(*a, **k):
            BROKER_CALLS.append(name)
            raise AssertionError("broker mutation attempted: %s" % name)
        return _boom

    monkeypatch.setattr(socket, "create_connection",
                        _bomb("socket.create_connection"))
    for name in _CLIENT_MUTATORS:
        monkeypatch.setattr(AC.AlpacaClient, name, _bomb("client." + name))
    for name in _EXECUTOR_MUTATORS:
        monkeypatch.setattr(OE.OrderExecutor, name, _bomb("executor." + name))
    try:
        from alpaca.trading.client import TradingClient
    except Exception:                                   # pragma: no cover
        TradingClient = None
    if TradingClient is not None:
        for name in _SDK_MUTATORS:
            if hasattr(TradingClient, name):
                monkeypatch.setattr(TradingClient, name,
                                    _bomb("sdk." + name))
    yield
    assert BROKER_CALLS == [], BROKER_CALLS


# ---------------------------------------------------------------------------
# Real journals, real runtime, real breaker
# ---------------------------------------------------------------------------

def _path(base, account=ACCOUNT):
    return os.path.join(str(base), "mj", account, "paper", "journal.jsonl")


def open_session(base, *, account=ACCOUNT, create=True):
    pathlib.Path(base).mkdir(mode=0o700, parents=True, exist_ok=True)
    return open_journal_session(mode=PAPER, account_id=account,
                                base=str(base), path=_path(base, account),
                                allow_create=create)


def accepted_rows(base, account=ACCOUNT):
    return pathlib.Path(_path(base, account)).read_text().count(
        '"record_type":"risk_trip_accepted"')


def breaker(base, status=CircuitBreakerStatus.HALTED_DAILY):
    cb = CircuitBreaker(RISK_CFG, lock_file_path=str(base / "halt.lock"))
    assert cb.evaluate(*TRIPS[status]) is status
    assert cb.peek_trip() is not None
    return cb


def accept_trip(runtime, base, status=CircuitBreakerStatus.HALTED_DAILY):
    """Trip a real breaker and durably accept it through the coordinator."""
    cb = breaker(base, status)
    coordinator = RiskTripCoordinator(
        circuit_breaker=cb,
        store=trip_store_for(runtime.session, dry_run=False))
    assert coordinator.accept_pending_trip() is not None
    return cb, coordinator


def new_runtime(base, *, account=ACCOUNT, create=True, dry_run=False):
    """A real runtime whose lifecycle owner has declared its policy."""
    rt = MutationRuntime(session=open_session(base, account=account,
                                              create=create))
    rt.liquidation_authorizer.declare_execution_policy(dry_run=dry_run)
    return rt


@pytest.fixture
def runtime(tmp_path):
    rt = new_runtime(tmp_path)
    try:
        yield rt
    finally:
        rt.close()


@pytest.fixture
def tripped(runtime, tmp_path):
    """A SAFE runtime whose journal holds one durably accepted trip."""
    cb, coordinator = accept_trip(runtime, tmp_path)
    return runtime, cb, coordinator


def refusal(excinfo):
    return excinfo.value.refusal


def _forged_owner(*, session, authority, manager):
    """A MutationRuntime built by reflection, for provenance attacks."""
    owner = object.__new__(MutationRuntime)
    owner._session = session
    owner._mutation_authority = authority
    owner._mutation_lease_manager = manager
    owner._liquidation_authorizer = None
    owner._closed = False
    return owner


# ===========================================================================
# 1. Composition and provenance
# ===========================================================================

class TestProvenance:

    def test_01_a_safe_runtime_owns_exactly_one_authorizer(self, runtime):
        auth = runtime.liquidation_authorizer
        assert type(auth) is LiquidationAuthorizer
        assert runtime.liquidation_authorizer is auth
        with pytest.raises(AttributeError):
            runtime.liquidation_authorizer = object()

    def test_02_a_runtime_owing_reconciliation_has_none(self, tmp_path):
        from core.mutation_journal_record import (
            JournalOrderType, JournalSide, JournalTimeInForce,
            new_prepared_record)
        from core.order_intent import IntentKind, new_intent
        session = open_session(tmp_path)
        try:
            w = session.writer
            w.append_prepared(new_prepared_record(
                new_intent(TRADE_ID, IntentKind.ENTRY, 1),
                symbol="SPY", side=JournalSide.BUY,
                order_type=JournalOrderType.MARKET,
                time_in_force=JournalTimeInForce.DAY, qty=1.0,
                seq=w.next_seq,
                created_at=dt.datetime(2026, 9, 23, 14,
                                       tzinfo=dt.timezone.utc)))
        finally:
            session.close()
        rt = MutationRuntime(session=open_session(tmp_path, create=False))
        try:
            assert rt.mutation_lease_manager is None
            assert rt.liquidation_authorizer is None
        finally:
            rt.close()

    def test_03_supported_composition_reads_everything_from_the_owner(
            self, runtime):
        auth = runtime.liquidation_authorizer
        assert auth._owner is runtime
        assert auth._session is runtime.session
        assert auth._authority is runtime.mutation_authority
        assert auth._lease_manager is runtime.mutation_lease_manager
        params = inspect.signature(LiquidationAuthorizer.__init__).parameters
        assert list(params) == ["self", "owner"], list(params)

    def test_04_no_caller_can_supply_a_session_or_manager(self, runtime):
        with pytest.raises(TypeError):
            LiquidationAuthorizer(session=runtime.session,
                                  lease_manager=runtime.mutation_lease_manager)

    def test_05_a_fake_owner_and_fake_manager_are_refused(self, runtime):
        class FakeManager:
            authority = runtime.mutation_authority

            def acquire(self, timeout=None):
                raise AssertionError("never reached")

        class Duck:
            session = runtime.session
            mutation_authority = runtime.mutation_authority
            mutation_lease_manager = FakeManager()
            liquidation_authorizer = None

        class Sub(MutationRuntime):
            pass

        for bad in (Duck(), None, object(), object.__new__(Sub)):
            with pytest.raises(TypeError):
                LiquidationAuthorizer(owner=bad)

    def test_06_a_genuine_foreign_manager_is_refused(self, tmp_path):
        a = new_runtime(tmp_path / "a")
        b = new_runtime(tmp_path / "b", account=OTHER)
        try:
            owner = _forged_owner(session=a.session,
                                  authority=a.mutation_authority,
                                  manager=b.mutation_lease_manager)
            with pytest.raises(LiquidationAuthorizationError) as e:
                LiquidationAuthorizer(owner=owner)
            assert refusal(e) is LiquidationRefusal.FOREIGN_RUNTIME
        finally:
            a.close()
            b.close()

    def test_07_a_mismatched_session_manager_pair_is_refused(self, tmp_path):
        """
        The supported interface cannot express a mismatch at all: the
        authoriser reads every collaborator from its owner. A forged owner
        whose authority and manager disagree is refused at construction; a
        runtime whose composition is swapped after adoption is refused on
        use.
        """
        a = new_runtime(tmp_path / "a")
        b = new_runtime(tmp_path / "b", account=OTHER)
        try:
            owner = _forged_owner(session=a.session,
                                  authority=b.mutation_authority,
                                  manager=a.mutation_lease_manager)
            with pytest.raises(LiquidationAuthorizationError) as e:
                LiquidationAuthorizer(owner=owner)
            assert refusal(e) is LiquidationRefusal.FOREIGN_RUNTIME

            auth = a.liquidation_authorizer
            object.__setattr__(a, "_mutation_lease_manager",
                               b.mutation_lease_manager)
            object.__setattr__(a, "_mutation_authority",
                               b.mutation_authority)
            with pytest.raises(LiquidationAuthorizationError) as e:
                auth.issue_capability()
            assert refusal(e) is LiquidationRefusal.FOREIGN_RUNTIME
        finally:
            b.close()
            a._session.close()

    def test_08_a_second_authorizer_over_one_runtime_is_refused(self,
                                                                 runtime):
        with pytest.raises(LiquidationAuthorizationError) as e:
            LiquidationAuthorizer(owner=runtime)
        assert refusal(e) is LiquidationRefusal.FOREIGN_RUNTIME

    def test_09_an_unadopted_authorizer_mints_nothing_accepted(
            self, tmp_path):
        """
        Even a structurally valid authoriser that its runtime does not hold
        -- built over a forged owner -- refuses every operation, so it can
        mint no capability and no permit.
        """
        rt = new_runtime(tmp_path)
        try:
            accept_trip(rt, tmp_path)
            owner = _forged_owner(session=rt.session,
                                  authority=rt.mutation_authority,
                                  manager=rt.mutation_lease_manager)
            rogue = LiquidationAuthorizer(owner=owner)
            rogue.declare_execution_policy(dry_run=False)
            with pytest.raises(LiquidationAuthorizationError) as e:
                rogue.issue_capability()
            assert refusal(e) is LiquidationRefusal.FOREIGN_RUNTIME
            assert rt.mutation_lease_manager.active is False

            forged = object.__new__(LiquidationAuthorizer)
            for name, value in vars(rt.liquidation_authorizer).items():
                setattr(forged, name, value)
            # Same fields, different object: the owner does not hold it.
            with pytest.raises(LiquidationAuthorizationError) as e:
                forged.issue_capability()
            assert refusal(e) is LiquidationRefusal.FOREIGN_RUNTIME
        finally:
            rt.close()

    def test_10_two_runtimes_share_nothing(self, tmp_path):
        a = new_runtime(tmp_path / "a")
        b = new_runtime(tmp_path / "b", account=OTHER)
        try:
            assert a.liquidation_authorizer is not b.liquidation_authorizer
            assert (a.liquidation_authorizer.issue_capability()
                    is not b.liquidation_authorizer.issue_capability())
        finally:
            a.close()
            b.close()


# ===========================================================================
# 2. Execution policy: fail-closed, one-shot, dry-run refuses
# ===========================================================================

class TestExecutionPolicy:

    def test_15_undeclared_refuses_everything(self, tmp_path):
        rt = MutationRuntime(session=open_session(tmp_path))
        try:
            accept_trip(rt, tmp_path)
            auth = rt.liquidation_authorizer
            assert auth.execution_policy is \
                LiquidationExecutionPolicy.UNDECLARED
            with pytest.raises(LiquidationAuthorizationError) as e:
                auth.issue_capability()
            assert refusal(e) is LiquidationRefusal.POLICY_UNDECLARED
        finally:
            rt.close()

    def test_16_a_replayed_durable_trip_cannot_bypass_dry_run(self,
                                                              tmp_path):
        writer_rt = new_runtime(tmp_path)
        accept_trip(writer_rt, tmp_path)
        live_cap = writer_rt.liquidation_authorizer.issue_capability()
        writer_rt.close()

        rt = new_runtime(tmp_path, create=False, dry_run=True)
        try:
            assert rt.session.writer.accepted_risk_trip is not None
            auth = rt.liquidation_authorizer
            assert auth.execution_policy is LiquidationExecutionPolicy.DRY_RUN
            with pytest.raises(LiquidationAuthorizationError) as e:
                auth.issue_capability()
            assert refusal(e) is LiquidationRefusal.DRY_RUN
            with pytest.raises(LiquidationAuthorizationError) as e:
                with auth.authorize(capability=live_cap):
                    pass
            assert refusal(e) is LiquidationRefusal.DRY_RUN
            assert rt.mutation_lease_manager.active is False
            assert accepted_rows(tmp_path) == 1
        finally:
            rt.close()

    @pytest.mark.parametrize("first", [True, False])
    def test_17_the_declaration_is_one_shot(self, tmp_path, first):
        rt = MutationRuntime(session=open_session(tmp_path))
        try:
            auth = rt.liquidation_authorizer
            auth.declare_execution_policy(dry_run=first)
            for again in (True, False):
                with pytest.raises(LiquidationAuthorizationError) as e:
                    auth.declare_execution_policy(dry_run=again)
                assert refusal(e) is \
                    LiquidationRefusal.POLICY_ALREADY_DECLARED
            expected = (LiquidationExecutionPolicy.DRY_RUN if first
                        else LiquidationExecutionPolicy.MUTATION_CAPABLE)
            assert auth.execution_policy is expected
        finally:
            rt.close()

    @pytest.mark.parametrize("bad", [None, 0, 1, "false", "", object()])
    def test_18_a_non_bool_declaration_changes_nothing(self, tmp_path, bad):
        rt = MutationRuntime(session=open_session(tmp_path))
        try:
            auth = rt.liquidation_authorizer
            with pytest.raises(TypeError):
                auth.declare_execution_policy(dry_run=bad)
            assert auth.execution_policy is \
                LiquidationExecutionPolicy.UNDECLARED
        finally:
            rt.close()

    def test_19_a_dry_run_acceptance_authorises_nothing(self, runtime,
                                                        tmp_path):
        cb = breaker(tmp_path)
        store = trip_store_for(runtime.session, dry_run=True)
        assert type(store) is EphemeralTripStore
        coordinator = RiskTripCoordinator(circuit_breaker=cb, store=store)
        assert coordinator.accept_pending_trip() is not None
        auth = runtime.liquidation_authorizer
        with pytest.raises(LiquidationAuthorizationError) as e:
            with auth.authorize(capability=auth.issue_capability()):
                pass
        assert refusal(e) is LiquidationRefusal.NO_ACCEPTED_TRIP
        assert runtime.session.writer.accepted_risk_trip is None
        assert accepted_rows(tmp_path) == 0


class TestOrchestratorDeclaration:
    """The lifecycle owner declares the policy once, from `_dry_run`."""

    def _orc(self, runtime, dry_run):
        from core.orchestrator import Orchestrator
        orc = object.__new__(Orchestrator)
        orc._mutation_runtime = runtime
        orc._dry_run = dry_run
        return orc

    @pytest.mark.parametrize("dry_run", [True, False])
    def test_20_the_orchestrator_declares_its_own_dry_run(self, tmp_path,
                                                          dry_run):
        rt = MutationRuntime(session=open_session(tmp_path))
        try:
            self._orc(rt, dry_run)._declare_liquidation_policy()
            expected = (LiquidationExecutionPolicy.DRY_RUN if dry_run
                        else LiquidationExecutionPolicy.MUTATION_CAPABLE)
            assert rt.liquidation_authorizer.execution_policy is expected
            with pytest.raises(LiquidationAuthorizationError):
                self._orc(rt, False)._declare_liquidation_policy()
        finally:
            rt.close()

    def test_21_a_safe_runtime_without_an_authorizer_refuses_startup(self):
        import types
        orc = self._orc(types.SimpleNamespace(liquidation_authorizer=None),
                        False)
        with pytest.raises(RuntimeError, match="liquidation authoriser"):
            orc._declare_liquidation_policy()

    def test_22_startup_declares_once_before_any_component(self):
        tree = ast.parse(tw.source(tw.LIFECYCLE_OWNER_REL))
        startup = [n for n in ast.walk(tree)
                   if isinstance(n, ast.FunctionDef) and n.name == "_startup"]
        assert len(startup) == 1
        guarded = [t for t in ast.walk(startup[0]) if isinstance(t, ast.Try)
                   and any(isinstance(s, ast.Expr)
                           and "_startup_components" in ast.unparse(s)
                           for s in t.body)]
        assert len(guarded) == 1
        body = [ast.unparse(s) for s in guarded[0].body]
        # F17 K1 (reviewed intentional pin change): the read-only
        # acknowledged-order assessment is the first statement, still
        # before the one declaration and any component.
        # FULL D8 step 7a: the process epoch opens after K1 and BEFORE the
        # one declaration and any component.
        assert body == ["self._assess_acknowledged_orders()",
                        "self._open_process_epoch()",
                        "self._declare_liquidation_policy()",
                        "self._startup_components()"], body
        sites = [n.lineno for n in ast.walk(tree)
                 if isinstance(n, ast.Call)
                 and isinstance(n.func, ast.Attribute)
                 and n.func.attr in ("declare_execution_policy",
                                     "_declare_liquidation_policy")]
        assert len(sites) == 2, sites
        decl = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
                and isinstance(n.func, ast.Attribute)
                and n.func.attr == "declare_execution_policy"]
        assert [ast.unparse(k.value) for k in decl[0].keywords] == [
            "self._dry_run"]


# ===========================================================================
# 3. LiquidationCapability
# ===========================================================================

class TestCapability:

    def test_25_the_authorizer_issues_one_capability(self, runtime):
        auth = runtime.liquidation_authorizer
        cap = auth.issue_capability()
        assert type(cap) is LiquidationCapability
        assert auth.issue_capability() is cap
        assert cap.mode is PAPER
        assert cap.account_fingerprint == runtime.session.writer.fingerprint

    @pytest.mark.parametrize("key", [None, object(), "mint", True])
    def test_26_direct_construction_is_refused(self, key):
        with pytest.raises(TypeError):
            LiquidationCapability(_key=key, capability_id="x",
                                  account_fingerprint="f", mode=PAPER)
        with pytest.raises(TypeError):
            LiquidationCapability(capability_id="x",
                                  account_fingerprint="f", mode=PAPER)

    def test_27_a_reconstructed_capability_is_refused(self, tripped):
        runtime = tripped[0]
        auth = runtime.liquidation_authorizer
        real = auth.issue_capability()
        forged = object.__new__(LiquidationCapability)
        for name in LiquidationCapability.__slots__:
            object.__setattr__(forged, name, getattr(real, name))
        assert forged != real
        with pytest.raises(LiquidationAuthorizationError) as e:
            with auth.authorize(capability=forged):
                pass
        assert refusal(e) is LiquidationRefusal.FOREIGN_CAPABILITY
        assert runtime.mutation_lease_manager.active is False

    def test_28_a_capability_is_immutable_and_unserialisable(self, runtime):
        cap = runtime.liquidation_authorizer.issue_capability()
        with pytest.raises(AttributeError):
            cap.mode = J.JournalMode.LIVE
        with pytest.raises(AttributeError):
            del cap.capability_id
        for clone in (copy.copy, copy.deepcopy, pickle.dumps):
            with pytest.raises(TypeError):
                clone(cap)
        for name in ("to_dict", "from_dict", "_asdict", "as_dict",
                     "client", "session", "writer", "lease", "authority",
                     "lease_manager", "liquidate", "submit", "cancel"):
            assert not hasattr(cap, name), name

    @pytest.mark.parametrize("bad", [None, "cap", object(), 1])
    def test_29_a_non_capability_is_refused(self, tripped, bad):
        auth = tripped[0].liquidation_authorizer
        with pytest.raises(LiquidationAuthorizationError) as e:
            with auth.authorize(capability=bad):
                pass
        assert refusal(e) is LiquidationRefusal.INVALID_CAPABILITY

    def test_30_runtime_a_capability_is_refused_by_runtime_b(self, tmp_path):
        a = new_runtime(tmp_path / "a")
        b = new_runtime(tmp_path / "b", account=OTHER)
        try:
            accept_trip(b, tmp_path / "b")
            cap_a = a.liquidation_authorizer.issue_capability()
            with pytest.raises(LiquidationAuthorizationError) as e:
                with b.liquidation_authorizer.authorize(capability=cap_a):
                    pass
            assert refusal(e) is LiquidationRefusal.FOREIGN_CAPABILITY
        finally:
            a.close()
            b.close()

    def test_31_a_capability_whose_account_drifted_is_refused(self, tripped):
        auth = tripped[0].liquidation_authorizer
        cap = auth.issue_capability()
        object.__setattr__(cap, "account_fingerprint",
                           J.account_fingerprint(PAPER, OTHER))
        with pytest.raises(LiquidationAuthorizationError) as e:
            with auth.authorize(capability=cap):
                pass
        assert refusal(e) is LiquidationRefusal.WRONG_ACCOUNT

    def test_32_a_capability_whose_mode_drifted_is_refused(self, tripped):
        auth = tripped[0].liquidation_authorizer
        cap = auth.issue_capability()
        object.__setattr__(cap, "mode", J.JournalMode.LIVE)
        with pytest.raises(LiquidationAuthorizationError) as e:
            with auth.authorize(capability=cap):
                pass
        assert refusal(e) is LiquidationRefusal.WRONG_MODE

    def test_33_a_closed_runtime_issues_nothing(self, tmp_path):
        rt = new_runtime(tmp_path)
        auth = rt.liquidation_authorizer
        cap = auth.issue_capability()
        rt.close()
        assert auth.closed is True
        with pytest.raises(LiquidationAuthorizationError) as e:
            auth.issue_capability()
        assert refusal(e) is LiquidationRefusal.RUNTIME_CLOSED
        with pytest.raises(LiquidationAuthorizationError) as e:
            with auth.authorize(capability=cap):
                pass
        assert refusal(e) is LiquidationRefusal.RUNTIME_CLOSED

    def test_34_a_revoked_authority_issues_nothing(self, tripped):
        runtime = tripped[0]
        auth = runtime.liquidation_authorizer
        cap = auth.issue_capability()
        runtime.mutation_authority.revoke(reason="test")
        with pytest.raises(MutationHaltError):
            auth.issue_capability()
        with pytest.raises(MutationHaltError):
            with auth.authorize(capability=cap):
                pass
        assert runtime.mutation_lease_manager.active is False


# ===========================================================================
# 4. LIVE firewall
# ===========================================================================

class _LiveWriter:
    mode = J.JournalMode.LIVE
    fingerprint = "f" * 64
    accepted_risk_trip = None


class TestLiveFirewall:

    def test_35_a_live_journal_cannot_build_an_authorizer(self):
        authority = MutationAuthority(evidence="test")
        owner = _forged_owner(
            session=JournalSession(writer=_LiveWriter(),
                                   origin=JournalOrigin.CREATED, replay=None),
            authority=authority,
            manager=MutationLeaseManager(authority=authority))
        with pytest.raises(LiquidationAuthorizationError) as e:
            LiquidationAuthorizer(owner=owner)
        assert refusal(e) is LiquidationRefusal.WRONG_MODE

    def test_36_a_live_runtime_cannot_exist(self, tmp_path):
        """The runtime refuses a LIVE journal before any authority exists."""
        try:
            session = open_journal_session(
                mode=J.JournalMode.LIVE, account_id=ACCOUNT,
                base=str(tmp_path),
                path=os.path.join(str(tmp_path), "mj", "live",
                                  "journal.jsonl"),
                allow_create=True)
        except Exception:
            return          # LIVE cannot even be opened: stronger still.
        try:
            with pytest.raises(Exception):
                MutationRuntime(session=session)
        finally:
            session.close()

    def test_37_a_writer_mode_drift_to_live_refuses_everything(
            self, tripped, monkeypatch):
        runtime = tripped[0]
        auth = runtime.liquidation_authorizer
        cap = auth.issue_capability()
        monkeypatch.setattr(auth, "_writer", _LiveWriter())
        with pytest.raises(LiquidationAuthorizationError) as e:
            auth.issue_capability()
        assert refusal(e) is LiquidationRefusal.WRONG_MODE
        with pytest.raises(LiquidationAuthorizationError) as e:
            with auth.authorize(capability=cap):
                pass
        assert refusal(e) is LiquidationRefusal.WRONG_MODE


# ===========================================================================
# 5. LiquidationPermit: eligibility comes only from the durable trip
# ===========================================================================

class TestPermitIssuance:

    @pytest.mark.parametrize("status", list(TRIPS))
    def test_40_an_accepted_trip_supports_a_permit_with_its_exact_status(
            self, runtime, tmp_path, status):
        cb, _ = accept_trip(runtime, tmp_path, status)
        auth = runtime.liquidation_authorizer
        cap = auth.issue_capability()
        durable = runtime.session.writer.accepted_risk_trip
        with auth.authorize(capability=cap) as permit:
            assert type(permit) is LiquidationPermit
            assert permit.status is R.RiskTripStatus(status.value)
            assert permit.source_trip_key == durable.source_trip_key
            assert permit.trip_record_seq == durable.seq
            assert permit.mode is PAPER
            assert permit.account_fingerprint == durable.account_fingerprint
            assert auth.state(permit) is LiquidationPermitState.ISSUED
            assert runtime.mutation_lease_manager.active is True
        assert cb.status is status
        assert accepted_rows(tmp_path) == 1

    def test_41_a_pending_unaccepted_trip_cannot(self, runtime, tmp_path):
        cb = breaker(tmp_path)
        auth = runtime.liquidation_authorizer
        with pytest.raises(LiquidationAuthorizationError) as e:
            with auth.authorize(capability=auth.issue_capability()):
                pass
        assert refusal(e) is LiquidationRefusal.NO_ACCEPTED_TRIP
        assert cb.peek_trip() is not None, "the latch must stay pending"
        assert runtime.mutation_lease_manager.active is False

    def test_42_the_api_accepts_no_trip_key_record_or_event(self):
        params = inspect.signature(LiquidationAuthorizer.authorize).parameters
        assert list(params) == ["self", "capability", "timeout"]
        for p in list(params)[1:]:
            assert params[p].kind is inspect.Parameter.KEYWORD_ONLY

    def test_43_an_arbitrary_trip_key_mints_nothing(self, tripped):
        runtime = tripped[0]
        auth = runtime.liquidation_authorizer
        cap = auth.issue_capability()
        key = runtime.session.writer.accepted_risk_trip.source_trip_key
        with pytest.raises(TypeError):
            LiquidationPermit(_key=None, permit_id="p", source_trip_key=key,
                              status=R.RiskTripStatus.HALTED_DAILY,
                              trip_record_seq=1, account_fingerprint="f",
                              mode=PAPER)
        with auth.authorize(capability=cap) as real:
            forged = object.__new__(LiquidationPermit)
            for name in LiquidationPermit.__slots__:
                object.__setattr__(forged, name, getattr(real, name))
            with pytest.raises(LiquidationAuthorizationError) as e:
                auth.consume(forged, capability=cap)
            assert refusal(e) is LiquidationRefusal.FOREIGN_PERMIT
            assert auth.state(real) is LiquidationPermitState.ISSUED

    def test_44_the_permit_is_bound_to_the_very_durable_record(
            self, tripped, monkeypatch):
        runtime = tripped[0]
        writer = runtime.session.writer
        auth = runtime.liquidation_authorizer
        cap = auth.issue_capability()
        with auth.authorize(capability=cap) as permit:
            twin = writer.accepted_risk_trip._replace()
            assert twin == writer.accepted_risk_trip
            monkeypatch.setattr(writer, "_risk_trip", twin)
            with pytest.raises(LiquidationAuthorizationError) as e:
                auth.consume(permit, capability=cap)
            assert refusal(e) is LiquidationRefusal.WRONG_TRIP
            assert auth.state(permit) is LiquidationPermitState.ISSUED

    def test_45_a_permit_is_immutable_unserialisable_and_liquidation_only(
            self, tripped):
        auth = tripped[0].liquidation_authorizer
        with auth.authorize(capability=auth.issue_capability()) as permit:
            with pytest.raises(AttributeError):
                permit.status = R.RiskTripStatus.HALTED_PEAK
            for clone in (copy.copy, copy.deepcopy, pickle.dumps):
                with pytest.raises(TypeError):
                    clone(permit)
            for name in ("client_order_id", "symbol", "qty", "side",
                         "target_broker_order_id", "cancel_id", "to_dict",
                         "from_dict", "_asdict", "client", "session",
                         "writer", "lease", "authority", "reset", "rearm"):
                assert not hasattr(permit, name), name


# ===========================================================================
# 6. Lease composition
# ===========================================================================

class TestLeaseComposition:

    def test_50_the_authorizer_is_the_one_lease_owner(self, tripped):
        runtime = tripped[0]
        manager = runtime.mutation_lease_manager
        auth = runtime.liquidation_authorizer
        assert manager.active is False
        with auth.authorize(capability=auth.issue_capability()):
            assert manager.active is True
            with pytest.raises(MutationLeaseError):
                with manager.acquire():
                    pass
        assert manager.active is False

    def test_51_nesting_inside_a_held_lease_is_refused(self, tripped):
        runtime = tripped[0]
        auth = runtime.liquidation_authorizer
        cap = auth.issue_capability()
        with runtime.mutation_lease_manager.acquire():
            with pytest.raises(MutationLeaseError):
                with auth.authorize(capability=cap):
                    pass
        with auth.authorize(capability=cap) as permit:
            assert auth.state(permit) is LiquidationPermitState.ISSUED

    def test_52_context_exit_invalidates_an_unused_permit(self, tripped):
        auth = tripped[0].liquidation_authorizer
        cap = auth.issue_capability()
        with auth.authorize(capability=cap) as permit:
            pass
        assert auth.state(permit) is LiquidationPermitState.EXPIRED
        with pytest.raises(LiquidationAuthorizationError) as e:
            auth.consume(permit, capability=cap)
        assert refusal(e) is LiquidationRefusal.LEASE_INACTIVE

    def test_53_a_released_lease_cannot_be_spent_from_a_later_scope(
            self, tripped):
        auth = tripped[0].liquidation_authorizer
        cap = auth.issue_capability()
        with auth.authorize(capability=cap) as old:
            pass
        with auth.authorize(capability=cap) as new:
            assert new is not old
            with pytest.raises(LiquidationAuthorizationError) as e:
                auth.consume(old, capability=cap)
            assert refusal(e) is LiquidationRefusal.LEASE_INACTIVE
            assert auth.state(old) is LiquidationPermitState.EXPIRED
            assert auth.state(new) is LiquidationPermitState.ISSUED

    def test_54_a_thread_not_holding_the_lease_is_refused(self, tripped):
        auth = tripped[0].liquidation_authorizer
        cap = auth.issue_capability()
        seen = []
        with auth.authorize(capability=cap) as permit:
            def other():
                try:
                    auth.consume(permit, capability=cap)
                    seen.append("consumed")
                except LiquidationAuthorizationError as exc:
                    seen.append(exc.refusal)
            t = threading.Thread(target=other)
            t.start()
            t.join(JOIN)
            assert not t.is_alive()
            assert seen == [LiquidationRefusal.LEASE_FOREIGN]
            assert auth.state(permit) is LiquidationPermitState.ISSUED
            assert auth.consume(permit, capability=cap) is not None

    def test_55_a_bounded_wait_behind_another_mutation_refuses(self, tripped):
        runtime = tripped[0]
        auth = runtime.liquidation_authorizer
        cap = auth.issue_capability()
        held, release, out = threading.Event(), threading.Event(), []

        def holder():
            with runtime.mutation_lease_manager.acquire():
                held.set()
                release.wait(JOIN)
        t = threading.Thread(target=holder)
        t.start()
        try:
            assert held.wait(JOIN)
            with pytest.raises(MutationLeaseError):
                with auth.authorize(capability=cap, timeout=0):
                    out.append("entered")
        finally:
            release.set()
            t.join(JOIN)
        assert out == []

    def test_56_revocation_inside_the_lease_refuses_consumption(self,
                                                                tripped):
        runtime = tripped[0]
        auth = runtime.liquidation_authorizer
        cap = auth.issue_capability()
        with auth.authorize(capability=cap) as permit:
            runtime.mutation_authority.revoke(reason="test")
            with pytest.raises(MutationHaltError):
                auth.consume(permit, capability=cap)
            assert auth.state(permit) is LiquidationPermitState.ISSUED
        assert auth.state(permit) is LiquidationPermitState.EXPIRED
        with pytest.raises(MutationHaltError):
            with auth.authorize(capability=cap):
                pass

    def test_57_a_foreign_capability_cannot_spend_the_permit(self, tmp_path):
        a = new_runtime(tmp_path / "a")
        b = new_runtime(tmp_path / "b", account=OTHER)
        try:
            accept_trip(a, tmp_path / "a")
            auth = a.liquidation_authorizer
            cap = auth.issue_capability()
            cap_b = b.liquidation_authorizer.issue_capability()
            with auth.authorize(capability=cap) as permit:
                with pytest.raises(LiquidationAuthorizationError) as e:
                    auth.consume(permit, capability=cap_b)
                assert refusal(e) is LiquidationRefusal.FOREIGN_CAPABILITY
                assert auth.state(permit) is LiquidationPermitState.ISSUED
        finally:
            a.close()
            b.close()


# ===========================================================================
# 7. Single use and the local lifecycle
# ===========================================================================

class TestSingleUse:

    def test_60_first_consume_succeeds_second_is_refused(self, tripped):
        runtime = tripped[0]
        auth = runtime.liquidation_authorizer
        cap = auth.issue_capability()
        with auth.authorize(capability=cap) as permit:
            record = auth.consume(permit, capability=cap)
            assert record is runtime.session.writer.accepted_risk_trip
            assert auth.state(permit) is LiquidationPermitState.CONSUMED
            with pytest.raises(LiquidationAuthorizationError) as e:
                auth.consume(permit, capability=cap)
            assert refusal(e) is LiquidationRefusal.PERMIT_CONSUMED
        assert auth.state(permit) is LiquidationPermitState.CONSUMED

    def test_61_consumption_is_final_for_the_trip_in_this_runtime(
            self, tripped):
        runtime = tripped[0]
        auth = runtime.liquidation_authorizer
        cap = auth.issue_capability()
        with auth.authorize(capability=cap) as permit:
            auth.consume(permit, capability=cap)
        with pytest.raises(LiquidationAuthorizationError) as e:
            with auth.authorize(capability=cap):
                pass
        assert refusal(e) is LiquidationRefusal.TRIP_ALREADY_CONSUMED
        assert runtime.mutation_lease_manager.active is False

    def test_62_unused_expiry_allows_one_fresh_permit_never_two_live(
            self, tripped):
        """
        The obligation rule: an UNSPENT permit that expired with its lease
        authorised nothing, so the obligation stays open and a fresh permit
        may be issued under a fresh lease -- without a restart. The old
        permit is never revived, and at most one permit is ever ISSUED.
        """
        auth = tripped[0].liquidation_authorizer
        cap = auth.issue_capability()
        seen = []
        for _ in range(3):
            with auth.authorize(capability=cap) as permit:
                live = [p for p in seen
                        if auth.state(p) is LiquidationPermitState.ISSUED]
                assert live == []
                seen.append(permit)
        assert len({id(p) for p in seen}) == 3
        assert all(auth.state(p) is LiquidationPermitState.EXPIRED
                   for p in seen)
        with auth.authorize(capability=cap) as last:
            for p in seen:
                with pytest.raises(LiquidationAuthorizationError):
                    auth.consume(p, capability=cap)
            auth.consume(last, capability=cap)

    def test_63_a_concurrent_double_claim_has_exactly_one_winner(
            self, tripped, monkeypatch):
        """
        The registry transition itself, while retaining the real lease-holder
        and authority checks. The lock proxy records which threads actually
        entered the critical section. The two gates are reachable only when
        the consume lock is absent, so the lockless mutant is forced to let
        both callers pass the state check before either writes CONSUMED.
        """
        class _SameIdent:
            Lock = staticmethod(threading.Lock)

            @staticmethod
            def get_ident():
                return 424242

        monkeypatch.setattr(LP, "threading", _SameIdent)
        auth = tripped[0].liquidation_authorizer
        cap = auth.issue_capability()
        real_lock = auth._lock
        entered = set()

        class _TrackedLock:
            def __enter__(self):
                real_lock.acquire()
                entered.add(threading.get_ident())
                return self

            def __exit__(self, exc_type, exc, tb):
                entered.remove(threading.get_ident())
                real_lock.release()

        auth._lock = _TrackedLock()
        barrier = threading.Barrier(2)
        armed = threading.Event()
        real_entry_for = auth._entry_for_locked

        def entry_for(permit):
            entry = real_entry_for(permit)
            if armed.is_set() and threading.get_ident() not in entered:
                barrier.wait(JOIN)
            return entry

        monkeypatch.setattr(auth, "_entry_for_locked", entry_for)
        real_require_allowed = auth._authority.require_allowed

        def require_allowed():
            if armed.is_set() and threading.get_ident() not in entered:
                barrier.wait(JOIN)
            return real_require_allowed()

        monkeypatch.setattr(auth._authority, "require_allowed",
                            require_allowed)
        results = []
        errors = []
        lock = threading.Lock()

        with auth.authorize(capability=cap) as permit:
            armed.set()
            def claim():
                try:
                    auth.consume(permit, capability=cap)
                    out = "won"
                except LiquidationAuthorizationError as exc:
                    out = exc.refusal
                except BaseException as exc:
                    with lock:
                        errors.append(exc)
                    return
                with lock:
                    results.append(out)
            threads = [threading.Thread(target=claim) for _ in range(2)]
            for t in threads:
                t.start()
            for t in threads:
                t.join(JOIN)
            assert all(not t.is_alive() for t in threads)
            assert errors == []
        assert sorted(map(str, results)) == sorted(
            ["won", str(LiquidationRefusal.PERMIT_CONSUMED)]), results
        assert auth.state(permit) is LiquidationPermitState.CONSUMED

    def test_64_holder_and_intruder_race_one_winner(self, tripped):
        auth = tripped[0].liquidation_authorizer
        cap = auth.issue_capability()
        barrier = threading.Barrier(2)
        results = []
        with auth.authorize(capability=cap) as permit:
            def intruder():
                barrier.wait(JOIN)
                try:
                    auth.consume(permit, capability=cap)
                    results.append("intruder")
                except LiquidationAuthorizationError as exc:
                    results.append(exc.refusal)
            t = threading.Thread(target=intruder)
            t.start()
            barrier.wait(JOIN)
            try:
                auth.consume(permit, capability=cap)
                results.append("holder")
            except LiquidationAuthorizationError as exc:
                results.append(exc.refusal)
            t.join(JOIN)
        assert results.count("holder") == 1 and "intruder" not in results, \
            results

    def test_65_a_copy_or_equal_lookalike_is_not_a_second_credential(
            self, tripped):
        auth = tripped[0].liquidation_authorizer
        cap = auth.issue_capability()
        with auth.authorize(capability=cap) as permit:
            twin = object.__new__(LiquidationPermit)
            for name in LiquidationPermit.__slots__:
                object.__setattr__(twin, name, getattr(permit, name))
            assert twin != permit
            auth.consume(permit, capability=cap)
            with pytest.raises(LiquidationAuthorizationError) as e:
                auth.consume(twin, capability=cap)
            assert refusal(e) is LiquidationRefusal.FOREIGN_PERMIT

    @pytest.mark.parametrize("bad", [None, "permit", object(), 7])
    def test_66_a_non_permit_is_refused(self, tripped, bad):
        auth = tripped[0].liquidation_authorizer
        cap = auth.issue_capability()
        with auth.authorize(capability=cap):
            with pytest.raises(LiquidationAuthorizationError) as e:
                auth.consume(bad, capability=cap)
            assert refusal(e) is LiquidationRefusal.INVALID_PERMIT


# ===========================================================================
# 8. Runtime close and restart
# ===========================================================================

class TestCloseAndRestart:

    def test_70_close_during_an_active_scope_leaves_nothing_usable(
            self, tmp_path):
        rt = new_runtime(tmp_path)
        accept_trip(rt, tmp_path)
        auth = rt.liquidation_authorizer
        cap = auth.issue_capability()
        with auth.authorize(capability=cap) as permit:
            rt.close()
            assert auth.state(permit) is LiquidationPermitState.EXPIRED
            with pytest.raises(LiquidationAuthorizationError) as e:
                auth.consume(permit, capability=cap)
            assert refusal(e) is LiquidationRefusal.RUNTIME_CLOSED
        assert rt.mutation_lease_manager.active is False
        assert auth.state(permit) is LiquidationPermitState.EXPIRED
        for call in (auth.issue_capability,
                     lambda: auth.consume(permit, capability=cap)):
            with pytest.raises(LiquidationAuthorizationError) as e:
                call()
            assert refusal(e) is LiquidationRefusal.RUNTIME_CLOSED

    @pytest.mark.parametrize("spend", [True, False],
                             ids=["consumed", "issued_unused"])
    def test_71_old_credentials_are_worthless_after_restart(self, tmp_path,
                                                            spend):
        a = new_runtime(tmp_path)
        accept_trip(a, tmp_path, CircuitBreakerStatus.HALTED_WEEKLY)
        auth_a = a.liquidation_authorizer
        cap_a = auth_a.issue_capability()
        with auth_a.authorize(capability=cap_a) as permit_a:
            if spend:
                assert auth_a.consume(permit_a, capability=cap_a) is not None
            else:
                # Simulates a process that ends with an issued, unspent
                # permit still inside its scope.
                a.close()
        a.close()

        b = new_runtime(tmp_path, create=False)
        try:
            replayed = b.session.replay.accepted_risk_trip
            assert replayed is not None
            assert b.session.writer.accepted_risk_trip is replayed
            auth_b = b.liquidation_authorizer
            assert auth_b is not auth_a

            with pytest.raises(LiquidationAuthorizationError) as e:
                with auth_b.authorize(capability=cap_a):
                    pass
            assert refusal(e) is LiquidationRefusal.FOREIGN_CAPABILITY
            with pytest.raises(LiquidationAuthorizationError) as e:
                auth_b.state(permit_a)
            assert refusal(e) is LiquidationRefusal.FOREIGN_PERMIT
            assert b.mutation_lease_manager.active is False

            # Fresh authorisation exists only through B's own capability
            # and B's own lease, carrying the exact replayed HALT status.
            # This is NOT permission to resend a broker mutation: L2-C has
            # no send path and no durable attempt record.
            cap_b = auth_b.issue_capability()
            assert cap_b is not cap_a
            with auth_b.authorize(capability=cap_b) as permit_b:
                assert b.mutation_lease_manager.active is True
                assert permit_b is not permit_a
                assert permit_b.source_trip_key == permit_a.source_trip_key
                assert permit_b.status is R.RiskTripStatus.HALTED_WEEKLY
                with pytest.raises(LiquidationAuthorizationError) as e:
                    auth_b.consume(permit_a, capability=cap_b)
                assert refusal(e) is LiquidationRefusal.FOREIGN_PERMIT
                assert auth_b.consume(permit_b,
                                      capability=cap_b) is replayed
            assert accepted_rows(tmp_path) == 1
        finally:
            b.close()


# ===========================================================================
# 9. Zero broker mutation, zero durable writes, no re-arm
# ===========================================================================

class TestNoSideEffects:

    def test_80_the_whole_chain_mutates_nothing(self, tripped, tmp_path):
        runtime, cb, coordinator = tripped
        before = pathlib.Path(_path(tmp_path)).read_bytes()
        seq_before = runtime.session.writer.next_seq
        auth = runtime.liquidation_authorizer
        cap = auth.issue_capability()
        with auth.authorize(capability=cap) as permit:
            auth.state(permit)
            auth.consume(permit, capability=cap)
        assert BROKER_CALLS == []
        assert pathlib.Path(_path(tmp_path)).read_bytes() == before
        assert runtime.session.writer.next_seq == seq_before
        assert "liquidation" not in before.decode()
        # NOT A RE-ARM TOKEN: the halt and the accepted trip are untouched.
        assert cb.is_halted()
        assert cb.status is CircuitBreakerStatus.HALTED_DAILY
        assert coordinator.accepted_trip is not None
        assert coordinator.accept_pending_trip() is None

    def test_81_no_reset_or_rearm_surface_exists(self):
        for cls in (LiquidationAuthorizer, LiquidationPermit,
                    LiquidationCapability):
            for name in ("reset", "reset_daily", "reset_weekly", "rearm",
                         "re_arm", "clear", "resolve", "resume", "grant",
                         "restore", "liquidate", "submit", "cancel",
                         "replace", "send", "retry", "to_dict",
                         "from_dict", "redeclare", "enable", "disable"):
                assert not hasattr(cls, name), (cls.__name__, name)

    def test_82_the_public_surface_is_pinned(self):
        assert LP.__all__ == [
            "LiquidationRefusal", "LiquidationAuthorizationError",
            "LiquidationPermitState", "LiquidationExecutionPolicy",
            "LiquidationCapability", "LiquidationPermit",
            "LiquidationAuthorizer"]
        public = sorted(n for n in dir(LiquidationAuthorizer)
                        if not n.startswith("_"))
        assert public == ["authorize", "close", "closed", "consume",
                          "declare_execution_policy", "execution_policy",
                          "issue_capability", "state"], public

    def test_83_the_error_is_a_plain_runtime_error(self):
        assert issubclass(LiquidationAuthorizationError, RuntimeError)
        names = {c.__name__ for c in LiquidationAuthorizationError.__mro__}
        for forbidden in ("MutationHaltError", "MutationLeaseError",
                          "APIError", "HTTPError", "MutationJournalError"):
            assert forbidden not in names


# ===========================================================================
# 10. Structural censuses
# ===========================================================================

def _code(rel):
    return tw.code_only(tw.source(rel))


def _calls(tree, *names):
    return tw.construction_sites(tree, *names)


class TestStructure:

    MODULE = "core/liquidation_permit.py"

    def test_90_the_module_imports_exactly_three_project_modules(self):
        tree = tw.parse(REPO / self.MODULE)
        assert tw.imported_core_modules(tree) == {
            "core.mutation_journal_record", "core.mutation_journal_session",
            "core.mutation_runtime"}
        tops = tw.imported_top_levels(tree)
        assert tops <= {"__future__", "threading", "uuid", "contextlib",
                        "enum", "typing", "core"}, tops

    def test_91_the_runtime_import_is_the_one_lazy_type_lookup(self):
        """
        `core.mutation_runtime` is imported ONLY to resolve the owner's exact
        type, inside one function, and nothing from it is constructed.
        """
        tree = tw.parse(REPO / self.MODULE)
        sites = [n for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)
                 and n.module == "core.mutation_runtime"]
        assert len(sites) == 1
        assert [a.name for a in sites[0].names] == ["MutationRuntime"]
        fn = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)
              and n.name == "_runtime_type"][0]
        assert sites[0] in list(ast.walk(fn))
        assert _calls(tree, "MutationRuntime") == []

    def test_92_the_module_names_no_broker_or_lease_type(self):
        code = _code(self.MODULE)
        for token in ("AlpacaClient", "TradingClient", "OrderExecutor",
                      "submit_order", "cancel_order", "replace_order",
                      "close_all_positions", "close_position",
                      "liquidate_all", "cancel_all_orders", "requests",
                      "socket", "MutationLeaseManager", "MutationLease",
                      "MutationAuthority", "append_", "open_journal",
                      "resume_journal", "_replace", "reset_daily",
                      "reset_weekly", "revoke", "importlib", "__import__",
                      "getattr"):
            assert token not in code, token

    def test_93_the_writer_is_only_read(self):
        """
        THE SESSION-IMPORTER ADMISSION IS BOUNDED BY USE. The module retains
        the session's writer; every attribute it touches on it must be one
        of the three reads, never an append, a close or a private field.
        """
        tree = tw.parse(REPO / self.MODULE)
        used = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) \
                    and isinstance(node.value, ast.Attribute) \
                    and node.value.attr == "_writer":
                used.add(node.attr)
            if isinstance(node, ast.Attribute) \
                    and isinstance(node.value, ast.Name) \
                    and node.value.id == "writer":
                used.add(node.attr)
        # `state` joined in the lifecycle correction: a READ of the existing
        # public property, so a closed or poisoned journal refuses.
        assert used == {"mode", "fingerprint", "accepted_risk_trip",
                        "state"}, used
        session_reads = {n.attr for n in ast.walk(tree)
                         if isinstance(n, ast.Attribute)
                         and isinstance(n.value, ast.Name)
                         and n.value.id == "session"}
        assert session_reads == {"writer"}, session_reads

    def test_93a_the_record_model_is_vocabulary_only(self):
        """The record-consumer admission (test_107) is bounded here."""
        tree = tw.parse(REPO / self.MODULE)
        names = sorted(a.name for n in ast.walk(tree)
                       if isinstance(n, ast.ImportFrom)
                       and n.module == "core.mutation_journal_record"
                       for a in n.names)
        assert names == ["JournalMode", "RiskTripAcceptedRecord",
                         "RiskTripStatus"], names
        assert _calls(tree, "RiskTripAcceptedRecord", "RiskTripStatus",
                      "JournalMode") == []
        code = _code(self.MODULE)
        for token in ("serialize", "frame_record", "SEQ_UNASSIGNED"):
            assert token not in code, token
        session_names = sorted(a.name for n in ast.walk(tree)
                               if isinstance(n, ast.ImportFrom)
                               and n.module == "core.mutation_journal_session"
                               for a in n.names)
        assert session_names == ["JournalSession"], session_names
        assert _calls(tree, *tw.FORBIDDEN_SESSION_FACTORIES) == []

    def test_94_the_authority_and_lease_are_only_asked(self):
        tree = tw.parse(REPO / self.MODULE)
        auth_use, lease_use = set(), set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) \
                    and isinstance(node.value, ast.Attribute):
                if node.value.attr == "_authority":
                    auth_use.add(node.attr)
                if node.value.attr == "_lease_manager":
                    lease_use.add(node.attr)
        assert auth_use == {"require_allowed"}, auth_use
        assert lease_use == {"acquire"}, lease_use

    def test_95_only_the_composition_root_imports_or_builds_it(self):
        # L2-D2B: the boundary names `LiquidationAuthorizer` for its exact-
        # type check on the authoriser it reads from its owner, and builds
        # none of the three (pinned just below).
        offenders = tw.offending_importers(
            "liquidation_permit",
            {"liquidation_permit.py", tw.COMPOSITION_ROOT,
             "liquidation_boundary.py"})
        assert offenders == [], offenders
        for path in tw.production_paths():
            if path.name in (tw.COMPOSITION_ROOT, "liquidation_permit.py"):
                continue
            sites = _calls(tw.parse(path), "LiquidationAuthorizer",
                           "LiquidationCapability", "LiquidationPermit")
            assert sites == [], (path.name, sites)
        root = tw.parse(tw.composition_root_path())
        built = [n for n in ast.walk(root) if isinstance(n, ast.Call)
                 and getattr(n.func, "id", None) == "LiquidationAuthorizer"]
        assert len(built) == 1
        assert [(k.arg, ast.unparse(k.value)) for k in built[0].keywords] \
            == [("owner", "self")]

    def test_96_no_production_caller_issues_or_spends_authority(self):
        def named_calls(source, names):
            tree = ast.parse(source)
            return [(node.lineno, ast.unparse(node.func))
                    for node in ast.walk(tree)
                    if isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and node.func.attr in names]

        positive_controls = {
            "issue_capability": "alias.issue_capability()",
            "authorize": "alias.authorize(capability=cap)",
            "consume": "alias.consume(permit, capability=cap)",
        }
        for name, source in positive_controls.items():
            assert named_calls(source, {name}) == [(1, "alias." + name)]

        for path in tw.production_paths():
            if path.name in ("liquidation_permit.py", tw.COMPOSITION_ROOT):
                continue
            sites = named_calls(path.read_text(), {
                "issue_capability", "authorize", "consume"})
            if path.name == "liquidation_boundary.py":
                # L2-D2B: the protected boundary is the ONE sanctioned
                # spender -- one `authorize` (which opens the lease) and one
                # `consume`, on its own authoriser, and it never issues a
                # capability (the caller presents one). Nothing in
                # production calls the boundary itself.
                assert sorted(f for _, f in sites) == [
                    "self._authorizer.authorize",
                    "self._authorizer.consume"], sites
                continue
            assert sites == [], (path.name, sites)
            tree = tw.parse(path)
            refs = [n.lineno for n in ast.walk(tree)
                    if isinstance(n, ast.Attribute)
                    and n.attr == "liquidation_authorizer"]
            if path.name == tw.LIFECYCLE_OWNER:
                # Exactly the one policy declaration.
                assert len(refs) == 1, refs
            else:
                assert refs == [], (path.name, refs)

    def test_97_the_risk_off_worker_has_no_liquidation_or_broker_path(self):
        for rel in ("core/risk_off_worker.py", "core/risk_trip_coordinator.py"):
            tree = tw.parse(REPO / rel)
            for mod in ("liquidation_permit", "mutation_runtime",
                        "mutation_lease", "mutation_authority",
                        "alpaca_client", "order_executor"):
                assert tw.imports_module(tree, mod) == [], (rel, mod)
            code = _code(rel)
            for token in ("liquidation_authorizer", "LiquidationCapability",
                          "LiquidationPermit", "liquidate_all",
                          "close_all_positions", "submit_order",
                          "cancel_order", "lease_manager"):
                assert token not in code, (rel, token)
        from core.risk_off_worker import RiskOffWorker
        params = set(inspect.signature(RiskOffWorker.__init__).parameters)
        for name in params:
            assert "liquid" not in name and "lease" not in name \
                and "client" not in name and "executor" not in name, name

    def test_98_breaker_ownership_is_unchanged(self):
        evaluate, latch = [], []
        for path in tw.production_paths():
            tree = tw.parse(path)
            for node in ast.walk(tree):
                if isinstance(node, ast.Call) \
                        and isinstance(node.func, ast.Attribute):
                    receiver = node.func.value
                    name = getattr(receiver, "attr",
                                   getattr(receiver, "id", ""))
                    if node.func.attr == "evaluate" and "breaker" in name:
                        evaluate.append(path.name)
                    if node.func.attr in ("peek_trip", "consume_trip"):
                        latch.append(path.name)
        assert set(evaluate) == {"risk_off_worker.py"}, evaluate
        assert set(latch) == {"risk_trip_coordinator.py"}, latch

    def test_99_raw_liquidation_has_no_risk_trip_route(self):
        callers = []
        for path in tw.production_paths():
            tree = tw.parse(path)
            for node in ast.walk(tree):
                if isinstance(node, ast.Call) \
                        and isinstance(node.func, ast.Attribute) \
                        and node.func.attr in ("liquidate_all",
                                               "close_all_positions"):
                    callers.append((path.name, node.func.attr))
        # The SDK method inside AlpacaClient.liquidate_all is passed, not
        # called. L2-D2B: the only `liquidate_all` call is the protected
        # boundary's bound adapter; the executor wrapper is retired and
        # `close_all_positions` has no production call.
        assert callers == [("liquidation_boundary.py", "liquidate_all")], \
            callers

    def test_100_reset_is_still_unwired(self):
        for path in tw.production_paths():
            if path.name == "risk_manager.py":
                continue
            tree = tw.parse(path)
            sites = _calls(tree, "reset_daily", "reset_weekly",
                           "reset_daily_counters", "reset_weekly_counters")
            assert sites == [], (path.name, sites)

    def test_101_no_module_level_mutable_state(self):
        for name, value in vars(LP).items():
            if name.startswith("__"):
                continue
            assert not isinstance(value, (list, dict, set, bytearray)), name
            assert not isinstance(value, LiquidationAuthorizer), name
            assert not isinstance(value, type(threading.Lock())), name


# ===========================================================================
# 11. Journal lifecycle: a non-READY writer authorises nothing
# ===========================================================================

class TestJournalLifecycle:
    """
    Closing the journal directly -- `runtime.session.close()` or
    `writer.close()`, without `runtime.close()` -- must leave no usable
    authorisation, and a POISONED writer must refuse the same way.
    """

    @pytest.mark.parametrize("closer", ["session", "writer"])
    def test_110_direct_close_before_capability_issuance(self, tripped,
                                                         closer):
        runtime = tripped[0]
        getattr(runtime.session if closer == "session"
                else runtime.session.writer, "close")()
        auth = runtime.liquidation_authorizer
        assert auth.closed is False, "the runtime itself was not closed"
        with pytest.raises(LiquidationAuthorizationError) as e:
            auth.issue_capability()
        assert refusal(e) is LiquidationRefusal.JOURNAL_NOT_READY

    @pytest.mark.parametrize("closer", ["session", "writer"])
    def test_111_close_after_capability_before_authorisation(self, tripped,
                                                             closer):
        runtime = tripped[0]
        auth = runtime.liquidation_authorizer
        cap = auth.issue_capability()
        getattr(runtime.session if closer == "session"
                else runtime.session.writer, "close")()
        with pytest.raises(LiquidationAuthorizationError) as e:
            with auth.authorize(capability=cap):
                pass
        assert refusal(e) is LiquidationRefusal.JOURNAL_NOT_READY
        assert runtime.mutation_lease_manager.active is False

    @pytest.mark.parametrize("closer", ["session", "writer"])
    def test_112_close_inside_an_active_block_before_consumption(
            self, tripped, closer):
        runtime = tripped[0]
        auth = runtime.liquidation_authorizer
        cap = auth.issue_capability()
        with auth.authorize(capability=cap) as permit:
            getattr(runtime.session if closer == "session"
                    else runtime.session.writer, "close")()
            with pytest.raises(LiquidationAuthorizationError) as e:
                auth.consume(permit, capability=cap)
            assert refusal(e) is LiquidationRefusal.JOURNAL_NOT_READY
            assert auth.state(permit) is LiquidationPermitState.ISSUED
        assert auth.state(permit) is LiquidationPermitState.EXPIRED
        assert runtime.mutation_lease_manager.active is False

    def test_113_a_poisoned_writer_refuses_everything(self, tripped):
        runtime = tripped[0]
        writer = runtime.session.writer
        auth = runtime.liquidation_authorizer
        cap = auth.issue_capability()
        writer._poison()          # the writer's own POISONED transition
        assert writer.state.value == "poisoned"
        with pytest.raises(LiquidationAuthorizationError) as e:
            auth.issue_capability()
        assert refusal(e) is LiquidationRefusal.JOURNAL_NOT_READY
        with pytest.raises(LiquidationAuthorizationError) as e:
            with auth.authorize(capability=cap):
                pass
        assert refusal(e) is LiquidationRefusal.JOURNAL_NOT_READY

    def test_114_a_non_ready_writer_cannot_be_composed_over(self, tmp_path):
        session = open_session(tmp_path)
        try:
            session.writer.close()
            authority = MutationAuthority(evidence="test")
            owner = _forged_owner(
                session=session, authority=authority,
                manager=MutationLeaseManager(authority=authority))
            with pytest.raises(LiquidationAuthorizationError) as e:
                LiquidationAuthorizer(owner=owner)
            assert refusal(e) is LiquidationRefusal.JOURNAL_NOT_READY
        finally:
            session.close()

    def test_115_runtime_close_still_invalidates_first(self, tmp_path):
        rt = new_runtime(tmp_path)
        accept_trip(rt, tmp_path)
        auth = rt.liquidation_authorizer
        cap = auth.issue_capability()
        rt.close()
        with pytest.raises(LiquidationAuthorizationError) as e:
            with auth.authorize(capability=cap):
                pass
        assert refusal(e) is LiquidationRefusal.RUNTIME_CLOSED

    def test_116_a_ready_writer_keeps_working(self, tripped):
        runtime = tripped[0]
        assert runtime.session.writer.state.value == "ready"
        auth = runtime.liquidation_authorizer
        cap = auth.issue_capability()
        with auth.authorize(capability=cap) as permit:
            assert auth.consume(permit, capability=cap) is \
                runtime.session.writer.accepted_risk_trip

    def test_117_a_close_racing_a_consume_is_seen_by_any_later_check(
            self, tripped):
        """
        THE EXACT GUARANTEE: the readiness check is a read of the writer's
        state, not a hold of the writer's lock. A close that RETURNS before
        an operation's check begins is always seen. Here the close is made
        to land between the permit's issuance and its consumption by a
        second thread, deterministically ordered with events.
        """
        runtime = tripped[0]
        auth = runtime.liquidation_authorizer
        cap = auth.issue_capability()
        closed = threading.Event()
        errors = []

        def closer():
            try:
                runtime.session.close()
            except BaseException as exc:            # pragma: no cover
                errors.append(exc)
            finally:
                closed.set()

        with auth.authorize(capability=cap) as permit:
            t = threading.Thread(target=closer)
            t.start()
            assert closed.wait(JOIN)
            t.join(JOIN)
            assert not t.is_alive() and errors == []
            with pytest.raises(LiquidationAuthorizationError) as e:
                auth.consume(permit, capability=cap)
            assert refusal(e) is LiquidationRefusal.JOURNAL_NOT_READY


# ===========================================================================
# 12. Registration cleanup: no stale ISSUED permit or scope survives a fault
# ===========================================================================

class _FaultAfterAppend(list):
    """A permit list that registers the entry, THEN raises -- standing in
    for an exception that lands after registration and before the yield."""

    def __init__(self, items, exc):
        super().__init__(items)
        self.exc = exc
        self.armed = True

    def append(self, item):
        super().append(item)
        if self.armed:
            self.armed = False
            raise self.exc


def _fault_after_scope_publication(auth, exc):
    """Swap the authoriser's class for one whose `_active_scope` assignment
    completes and then raises -- the last statement before the yield."""
    base = type(auth)

    class _Faulting(base):
        armed = True

        def __setattr__(self, name, value):
            base.__setattr__(self, name, value)
            if name == "_active_scope" and value is not None \
                    and type(self).armed:
                type(self).armed = False
                raise exc

    auth.__class__ = _Faulting
    return base


class TestRegistrationCleanup:

    class Interrupt(BaseException):
        """Not an Exception: stands in for an asynchronous interrupt."""

    @pytest.mark.parametrize("where", ["after_append", "after_scope"])
    def test_120_a_fault_after_registration_leaves_nothing_live(
            self, tripped, where):
        runtime = tripped[0]
        auth = runtime.liquidation_authorizer
        cap = auth.issue_capability()
        fault = self.Interrupt("injected")
        if where == "after_append":
            auth._entries = _FaultAfterAppend(auth._entries, fault)
        else:
            base = _fault_after_scope_publication(auth, fault)
        entered = []
        with pytest.raises(self.Interrupt):
            with auth.authorize(capability=cap):
                entered.append(True)
        if where == "after_scope":
            auth.__class__ = base
        assert entered == [], "the body must not run"
        assert runtime.mutation_lease_manager.active is False, \
            "the lease must be released"
        assert auth._active_scope is None, "no active scope may remain"
        assert [e.state for e in auth._entries] == [
            LiquidationPermitState.EXPIRED], "no stale ISSUED permit"
        stale = auth._entries[0].permit
        # Under the established unused-expiry policy, a fresh permit may
        # now be issued under a fresh lease -- and the stale one stays dead.
        with auth.authorize(capability=cap) as fresh:
            assert fresh is not stale
            with pytest.raises(LiquidationAuthorizationError) as e:
                auth.consume(stale, capability=cap)
            assert refusal(e) is LiquidationRefusal.LEASE_INACTIVE
            assert auth.consume(fresh, capability=cap) is not None

    def test_121_a_fault_after_consumption_never_revives_the_permit(
            self, tripped):
        runtime = tripped[0]
        auth = runtime.liquidation_authorizer
        cap = auth.issue_capability()
        with pytest.raises(self.Interrupt):
            with auth.authorize(capability=cap) as permit:
                auth.consume(permit, capability=cap)
                raise self.Interrupt("after consume")
        assert auth.state(permit) is LiquidationPermitState.CONSUMED
        assert runtime.mutation_lease_manager.active is False
        assert auth._active_scope is None
        with pytest.raises(LiquidationAuthorizationError) as e:
            with auth.authorize(capability=cap):
                pass
        assert refusal(e) is LiquidationRefusal.TRIP_ALREADY_CONSUMED


# ===========================================================================
# LP1-LP3  F17 AUTH-1: LIQUIDATION ADMISSION CONSUMES THE LATCH
# ===========================================================================

class _SimulatedInterrupt(BaseException):
    """Stands in for an asynchronous interrupt; NOT an `Exception`."""


class TestLiquidationAdmissionConsumesTheLatch:
    """
    F17 AUTH-1. The three `LiquidationAuthorizer` admission checks
    (`issue_capability`, `authorize` via the lease, `consume`) all go through
    `require_allowed`, so each must refuse once `revoke` has stored the
    admission latch -- here with publication interrupted, so the PUBLISHED
    state still reads ALLOWED and only the latch can be what refuses.
    """

    class _InterruptOnEnter:
        def __init__(self, real):
            self.real = real
            self.fired = False

        def __enter__(self):
            if not self.fired:
                self.fired = True
                raise _SimulatedInterrupt("publication interrupted")
            return self.real.__enter__()

        def __exit__(self, *exc):
            return self.real.__exit__(*exc)

    @classmethod
    def _latch_without_publication(cls, authority):
        real = authority._lock
        authority._lock = cls._InterruptOnEnter(real)
        try:
            with pytest.raises(_SimulatedInterrupt):
                authority.revoke(reason="lost")
        finally:
            authority._lock = real
        assert authority.snapshot().reason is None

    def test_lp1_issue_capability_refuses_after_the_latch(self, runtime):
        auth = runtime.liquidation_authorizer
        self._latch_without_publication(runtime.mutation_authority)
        with pytest.raises(MutationHaltError):
            auth.issue_capability()

    def test_lp2_authorize_refuses_after_the_latch(self, tripped):
        runtime = tripped[0]
        auth = runtime.liquidation_authorizer
        cap = auth.issue_capability()
        self._latch_without_publication(runtime.mutation_authority)
        with pytest.raises(MutationHaltError):
            with auth.authorize(capability=cap):
                pass
        assert runtime.mutation_lease_manager.active is False

    def test_lp3_consume_refuses_after_the_latch(self, tripped):
        runtime = tripped[0]
        auth = runtime.liquidation_authorizer
        cap = auth.issue_capability()
        with auth.authorize(capability=cap) as permit:
            self._latch_without_publication(runtime.mutation_authority)
            with pytest.raises(MutationHaltError):
                auth.consume(permit, capability=cap)
            assert auth.state(permit) is not LiquidationPermitState.CONSUMED
        assert auth.state(permit) is not LiquidationPermitState.CONSUMED
