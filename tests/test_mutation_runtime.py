"""
test_mutation_runtime.py

The composition root: does it assemble the reviewed primitives around the
EXACT injected session, and does an authority exist iff replay said so?

THE TWO THINGS THAT MATTER HERE, and everything else is detail.

  1. IDENTITY. The session the runtime classifies, the session it stores and
     the session its boundary holds must be the same OBJECT. Three reviews
     of the tripwire model showed why: a substitute `JournalSession` that is
     internally coherent -- a subclass, or a `_replace`d clone with a CREATED
     origin -- turns a journal owing reconciliation into SAFE_TO_MUTATE, and
     `validate()` cannot tell, because such an object really is consistent.
     The tripwires remove the substitute from the SOURCE; these tests prove
     the runtime uses the right object at RUN TIME.

  2. THE IFF. An authority exists if and only if the gate said
     SAFE_TO_MUTATE. Asserting `is None` is not enough on its own -- a
     "construct then revoke" implementation satisfies it while having
     granted authority for an instant -- so the reconciliation tests also
     count constructor calls and require ZERO.

REAL JOURNALS, NOT MOCKS. Every fixture below drives the actual journal,
session and replay primitives under `tmp_path`, because the behaviour under
test is what the real replay gate says about real bytes. The only patched
things are the two constructors whose CALL COUNT is the assertion.

NO BROKER, NO NETWORK, NO MUTATION. Nothing here submits, cancels or
replaces anything, and the module under test cannot reach a broker at all.
"""
from __future__ import annotations

import ast
import datetime as dt
import pathlib

import pytest

from tests import f17_tripwire as tw

import core.mutation_runtime as mutation_runtime
from core.mutation_journal import JournalMode, MutationJournalWriter
from core.mutation_journal_record import (
    JournalOrderType,
    JournalSide,
    JournalTimeInForce,
    new_prepared_record,
)
from core.mutation_journal_session import (
    JournalOrigin,
    JournalSession,
    open_journal_session,
)
from core.mutation_authority import MutationAuthority, MutationAuthorityState
from core.mutation_lease import MutationLeaseManager
from core.mutation_replay_gate import (
    ReplayEligibility,
    classify_replay_eligibility,
)
from core.cancel_permit import CancelPermitState
from core.mutation_runtime import MutationRuntime
from core.order_intent import IntentKind, new_intent
from core.submission_boundary import SubmissionBoundary
from core.submission_permit import SubmissionPermitRegistry

MODULE = "core/mutation_runtime.py"

UTC = dt.timezone.utc
NOW = dt.datetime(2026, 9, 14, 17, 30, 0, tzinfo=UTC)
ACCOUNT = "acct-runtime-0001"
TRADE = "11111111-2222-4333-8444-555555555555"


# ---------------------------------------------------------------------------
# Offline guard
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    """Any socket use in this module is a bug; make it loud rather than slow."""
    import socket

    def _boom(*args, **kwargs):
        raise AssertionError("the composition root must not touch the network")

    monkeypatch.setattr(socket, "socket", _boom)
    monkeypatch.setattr(socket, "create_connection", _boom)


# ---------------------------------------------------------------------------
# Real-journal helpers
# ---------------------------------------------------------------------------

def _repo_root() -> pathlib.Path:
    return pathlib.Path(__file__).resolve().parent.parent


def _source(relpath: str = MODULE) -> str:
    return (_repo_root() / relpath).read_text()


def _code_only(relpath: str = MODULE) -> str:
    """
    The module's source with every docstring removed.

    THE MODULE DELIBERATELY NAMES WHAT IT DOES NOT DO -- it does not open a
    journal, does not choose `allow_create`, does not reach a broker. A
    whole-file substring ban would therefore fail on the EXPLANATION and
    pass on deleting it, which is precisely backwards. Every structural
    assertion below runs against code, matching the idiom the rest of this
    layer already uses.
    """
    tree = ast.parse(_source(relpath))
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


def _path(tmp_path) -> str:
    return str(tmp_path / "mj" / "paper" / "journal.jsonl")


def _create(tmp_path):
    """A brand-new journal: no history, so the gate reports SAFE."""
    return open_journal_session(
        mode=JournalMode.PAPER, account_id=ACCOUNT,
        base=str(tmp_path), path=_path(tmp_path), allow_create=True)


def _resume(tmp_path):
    return open_journal_session(
        mode=JournalMode.PAPER, account_id=ACCOUNT,
        base=str(tmp_path), path=_path(tmp_path), allow_create=False)


def _write_unresolved_prepared(tmp_path):
    """
    Leave one PREPARED intent with no outcome, then close.

    That is the canonical RECONCILIATION_REQUIRED witness: the crash window
    made durable, where local state cannot say whether the broker saw it.
    """
    session = _create(tmp_path)
    try:
        writer = session.writer
        record = new_prepared_record(
            new_intent(TRADE, IntentKind.ENTRY, 1),
            symbol="SPY", side=JournalSide.BUY,
            order_type=JournalOrderType.MARKET,
            time_in_force=JournalTimeInForce.DAY, qty=1.0,
            seq=writer.next_seq, created_at=NOW)
        writer.append_prepared(record)
    finally:
        session.close()
    return record


@pytest.fixture
def safe_session(tmp_path):
    """An exact JournalSession the gate classifies SAFE_TO_MUTATE."""
    session = _create(tmp_path)
    try:
        yield session
    finally:
        session.close()


@pytest.fixture
def blocked_session(tmp_path):
    """An exact JournalSession whose journal owes reconciliation."""
    _write_unresolved_prepared(tmp_path)
    session = _resume(tmp_path)
    try:
        yield session
    finally:
        session.close()


def _forged_subclass(session):
    """
    A COHERENT substitute: CREATED origin, no replay, same writer.

    Coherent is the point. `validate()` accepts it, so only the exact-type
    check can refuse it -- which is exactly the hole that made this class's
    own provenance check necessary.
    """
    class ForgedJournalSession(JournalSession):
        pass

    return ForgedJournalSession(session.writer, JournalOrigin.CREATED, None)


def _alias_forged_subclass(session):
    """The same substitute, declared through a tuple-unpack alias."""
    (_Base,) = (JournalSession,)

    class AliasForged(_Base):
        pass

    return AliasForged(session.writer, JournalOrigin.CREATED, None)


# ===========================================================================
# 1-4  EXACT-TYPE PROVENANCE
# ===========================================================================

class TestProvenance:

    def test_01_an_exact_session_is_accepted(self, safe_session):
        assert type(safe_session) is JournalSession
        runtime = MutationRuntime(session=safe_session)
        assert isinstance(runtime, MutationRuntime)

    def test_02_a_direct_subclass_is_refused(self, safe_session):
        """
        THE THIRD LAYER, PROVED INDEPENDENTLY OF THE OTHER TWO.

        `isinstance` accepts this object and `validate()` accepts it; the
        gate and the boundary would each refuse it on their own, but this
        test pins that the RUNTIME refuses it, so the container never
        depends on the order in which it happens to call its collaborators.
        """
        forged = _forged_subclass(safe_session)
        assert isinstance(forged, JournalSession), "isinstance accepts it"
        assert forged.validate() is forged, "and it is internally coherent"

        with pytest.raises(TypeError) as excinfo:
            MutationRuntime(session=forged)
        assert "exactly a JournalSession" in str(excinfo.value)

    def test_03_an_alias_bound_subclass_is_refused(self, safe_session):
        """Runtime semantics are independent of how the base was spelled."""
        with pytest.raises(TypeError):
            MutationRuntime(session=_alias_forged_subclass(safe_session))

    @pytest.mark.parametrize("bogus", [
        None, object(), "session", 42, (), [],
    ])
    def test_04_a_non_session_is_refused(self, bogus):
        with pytest.raises(TypeError):
            MutationRuntime(session=bogus)

    def test_05_a_lookalike_tuple_is_refused(self, safe_session):
        """A three-field tuple is not a session, however it is shaped."""
        with pytest.raises(TypeError):
            MutationRuntime(session=(safe_session.writer,
                                     JournalOrigin.CREATED, None))

    def test_06_session_is_keyword_only(self, safe_session):
        with pytest.raises(TypeError):
            MutationRuntime(safe_session)


# ===========================================================================
# 7-10  A SUBCLASS NEVER REACHES COMPOSITION
# ===========================================================================

class TestSubclassStopsAtTheDoor:

    def test_07_a_subclass_never_reaches_replay_classification(
            self, safe_session, monkeypatch):
        """
        OBLIGATION 3 FROM THE PUSHED MODEL, MADE EXECUTABLE.

        Rejecting late would still be rejecting -- but a substitute session
        that reaches the classifier has already been read, and the next
        refactor that moved the check one line further down would be
        invisible. So the classifier is spied on and required to be
        untouched.
        """
        calls = []
        real = mutation_runtime.classify_replay_eligibility

        def _spy(session):
            calls.append(session)
            return real(session)

        monkeypatch.setattr(mutation_runtime,
                            "classify_replay_eligibility", _spy)

        with pytest.raises(TypeError):
            MutationRuntime(session=_forged_subclass(safe_session))
        assert calls == [], "the substitute reached the replay gate"

    def test_08_a_subclass_never_produces_an_authority(
            self, safe_session, monkeypatch):
        """Obligation 4: no authority, and none even attempted."""
        built = []
        monkeypatch.setattr(
            mutation_runtime, "MutationAuthority",
            lambda **kw: built.append(kw) or MutationAuthority(**kw))

        with pytest.raises(TypeError):
            MutationRuntime(session=_forged_subclass(safe_session))
        assert built == []

    def test_09_a_subclass_never_produces_a_lease_manager(
            self, safe_session, monkeypatch):
        """Obligation 5."""
        built = []
        monkeypatch.setattr(
            mutation_runtime, "MutationLeaseManager",
            lambda **kw: built.append(kw) or MutationLeaseManager(**kw))

        with pytest.raises(TypeError):
            MutationRuntime(session=_forged_subclass(safe_session))
        assert built == []

    def test_10_a_refused_subclass_leaves_the_session_open(
            self, safe_session):
        """
        OWNERSHIP DOES NOT TRANSFER ON FAILURE. The caller still owns the
        session it passed, so a rejected construction must not close it --
        and the writer it carries must still be usable afterwards.
        """
        forged = _forged_subclass(safe_session)
        before = safe_session.writer.next_seq

        with pytest.raises(TypeError):
            MutationRuntime(session=forged)

        assert safe_session.writer.next_seq == before, "nothing was written"
        # The genuine session is still usable: it still composes.
        runtime = MutationRuntime(session=safe_session)
        assert runtime.session is safe_session


# ===========================================================================
# 11-16  IDENTITY: THE EXACT INJECTED OBJECT
# ===========================================================================

class TestIdentity:

    def test_11_the_runtime_holds_the_exact_session(self, safe_session):
        runtime = MutationRuntime(session=safe_session)
        assert runtime.session is safe_session

    def test_12_the_boundary_holds_the_exact_session(self, safe_session):
        """
        The obligation the pushed tripwire model recorded and could not
        execute. A boundary given any other session would append durable
        bytes through a writer this runtime never classified.
        """
        runtime = MutationRuntime(session=safe_session)
        assert runtime.submission_boundary.session is safe_session

    def test_13_the_boundary_holds_the_exact_registry(self, safe_session):
        runtime = MutationRuntime(session=safe_session)
        assert runtime.submission_boundary.registry is runtime.permit_registry

    def test_14_the_lease_manager_holds_the_exact_authority(
            self, safe_session):
        runtime = MutationRuntime(session=safe_session)
        assert (runtime.mutation_lease_manager.authority
                is runtime.mutation_authority)

    def test_15_properties_are_stable_across_reads(self, safe_session):
        """No lazy re-creation: the same object every time."""
        runtime = MutationRuntime(session=safe_session)
        for _ in range(3):
            assert runtime.session is runtime.session
            assert runtime.permit_registry is runtime.permit_registry
            assert runtime.submission_boundary is runtime.submission_boundary
            assert runtime.mutation_authority is runtime.mutation_authority
            assert (runtime.mutation_lease_manager
                    is runtime.mutation_lease_manager)
            assert runtime.replay_verdict is runtime.replay_verdict

    def test_16_two_runtimes_share_nothing(self, tmp_path):
        """
        Separate sessions, separate everything. A shared registry would make
        one runtime's sent identities invisible to the other.
        """
        a_dir = tmp_path / "a"
        b_dir = tmp_path / "b"
        a_dir.mkdir()
        b_dir.mkdir()
        sa = _create(a_dir)
        sb = _create(b_dir)
        try:
            ra = MutationRuntime(session=sa)
            rb = MutationRuntime(session=sb)
            assert ra.session is not rb.session
            assert ra.permit_registry is not rb.permit_registry
            assert ra.submission_boundary is not rb.submission_boundary
            assert ra.mutation_authority is not rb.mutation_authority
            assert ra.mutation_lease_manager is not rb.mutation_lease_manager
        finally:
            sa.close()
            sb.close()


# ===========================================================================
# 17-20  REPLAY CLASSIFICATION IS THE SOLE POLICY
# ===========================================================================

class TestReplayClassification:

    def test_17_the_verdict_matches_the_gate_for_a_safe_session(
            self, safe_session):
        expected = classify_replay_eligibility(safe_session)
        runtime = MutationRuntime(session=safe_session)
        assert runtime.replay_verdict == expected
        assert (runtime.replay_verdict.eligibility
                is ReplayEligibility.SAFE_TO_MUTATE)

    def test_18_the_verdict_matches_the_gate_for_a_blocked_session(
            self, blocked_session):
        expected = classify_replay_eligibility(blocked_session)
        runtime = MutationRuntime(session=blocked_session)
        assert runtime.replay_verdict == expected
        assert (runtime.replay_verdict.eligibility
                is ReplayEligibility.RECONCILIATION_REQUIRED)
        assert runtime.replay_verdict.blocking_client_order_ids != ()

    def test_19_the_gate_is_called_once_with_the_exact_session(
            self, safe_session, monkeypatch):
        """
        ONCE, AND ON THE INJECTED OBJECT. Classifying twice would be
        harmless but wasteful; classifying something else would be the
        forgery this whole layer exists to stop.
        """
        seen = []
        real = mutation_runtime.classify_replay_eligibility

        def _spy(session):
            seen.append(session)
            return real(session)

        monkeypatch.setattr(mutation_runtime,
                            "classify_replay_eligibility", _spy)
        MutationRuntime(session=safe_session)
        assert len(seen) == 1
        assert seen[0] is safe_session

    def test_20_the_verdict_cannot_be_supplied_by_a_caller(self,
                                                           safe_session):
        """
        THE IFF WOULD BECOME CALLER DISCIPLINE. A constructor that accepted
        a verdict would accept a forged SAFE_TO_MUTATE, so the parameter
        must not exist at all.
        """
        verdict = classify_replay_eligibility(safe_session)
        for kwargs in ({"replay_verdict": verdict},
                       {"eligibility": ReplayEligibility.SAFE_TO_MUTATE},
                       {"safe_to_mutate": True},
                       {"allow_mutation": True}):
            with pytest.raises(TypeError):
                MutationRuntime(session=safe_session, **kwargs)


# ===========================================================================
# 21-25  SAFE STATE: EXACTLY ONE OF EACH
# ===========================================================================

class TestSafeComposition:

    def test_21_a_safe_session_yields_authority_and_lease(self,
                                                          safe_session):
        runtime = MutationRuntime(session=safe_session)
        assert runtime.mutation_authority is not None
        assert runtime.mutation_lease_manager is not None

    def test_22_the_authority_starts_allowed(self, safe_session):
        runtime = MutationRuntime(session=safe_session)
        assert (runtime.mutation_authority.state
                is MutationAuthorityState.ALLOWED)

    def test_23_exactly_one_authority_and_one_lease_manager(
            self, safe_session, monkeypatch):
        authorities = []
        managers = []
        monkeypatch.setattr(
            mutation_runtime, "MutationAuthority",
            lambda **kw: authorities.append(kw) or MutationAuthority(**kw))
        monkeypatch.setattr(
            mutation_runtime, "MutationLeaseManager",
            lambda **kw: managers.append(kw) or MutationLeaseManager(**kw))

        MutationRuntime(session=safe_session)
        assert len(authorities) == 1
        assert len(managers) == 1

    def test_24_exactly_one_registry_and_one_boundary(self, safe_session,
                                                      monkeypatch):
        registries = []
        boundaries = []
        monkeypatch.setattr(
            mutation_runtime, "SubmissionPermitRegistry",
            lambda *a, **kw: registries.append(1) or SubmissionPermitRegistry())
        monkeypatch.setattr(
            mutation_runtime, "SubmissionBoundary",
            lambda *a, **kw: boundaries.append(1) or SubmissionBoundary(*a, **kw))

        MutationRuntime(session=safe_session)
        assert len(registries) == 1
        assert len(boundaries) == 1

    def test_25_the_authority_evidence_is_the_replay_verdict(
            self, safe_session, monkeypatch):
        """
        EVIDENCE IS THE VERDICT, not the session and not a bare token. It is
        the narrowest value that actually justified the grant, and it holds
        no writer, session or permit -- so passing it grants nothing.
        """
        captured = {}

        def _spy(**kwargs):
            captured.update(kwargs)
            return MutationAuthority(**kwargs)

        monkeypatch.setattr(mutation_runtime, "MutationAuthority", _spy)
        runtime = MutationRuntime(session=safe_session)
        assert captured["evidence"] == runtime.replay_verdict


# ===========================================================================
# 26-30  RECONCILIATION STATE: NO AUTHORITY EPOCH AT ALL
# ===========================================================================

class TestReconciliationComposition:

    def test_26_a_blocked_session_yields_no_authority(self, blocked_session):
        runtime = MutationRuntime(session=blocked_session)
        assert runtime.mutation_authority is None

    def test_27_a_blocked_session_yields_no_lease_manager(self,
                                                          blocked_session):
        runtime = MutationRuntime(session=blocked_session)
        assert runtime.mutation_lease_manager is None

    def test_28_no_authority_is_ever_constructed(self, blocked_session,
                                                 monkeypatch):
        """
        `is None` ALONE WOULD NOT PROVE THIS. A "construct then revoke"
        implementation satisfies the property while having granted an
        ALLOWED authority for an instant -- and an instant is enough, since
        another thread could have taken a lease against it. So the
        constructor is counted and required to be zero.
        """
        built = []
        monkeypatch.setattr(
            mutation_runtime, "MutationAuthority",
            lambda **kw: built.append(kw) or MutationAuthority(**kw))
        monkeypatch.setattr(
            mutation_runtime, "MutationLeaseManager",
            lambda **kw: built.append(kw) or MutationLeaseManager(**kw))

        runtime = MutationRuntime(session=blocked_session)
        assert built == [], "authority or lease was constructed then hidden"
        assert runtime.mutation_authority is None
        assert runtime.mutation_lease_manager is None

    def test_29_the_registry_and_boundary_still_exist(self, blocked_session):
        """
        THE CONTAINER IS STILL A CONTAINER. Reconciliation needs the journal
        and the boundary's record-keeping; what it must not have is
        admission machinery. They are inert precisely because no lease
        manager exists to admit anything.
        """
        runtime = MutationRuntime(session=blocked_session)
        assert isinstance(runtime.permit_registry, SubmissionPermitRegistry)
        assert isinstance(runtime.submission_boundary, SubmissionBoundary)
        assert runtime.submission_boundary.session is blocked_session
        assert runtime.submission_boundary.registry is runtime.permit_registry

    def test_30_no_source_path_revokes_an_authority(self):
        """
        STRUCTURAL: the module never calls `revoke`. That is what separates
        "no authority was granted" from "an authority was granted and taken
        away", and only the first is true here.
        """
        tree = ast.parse(_source())
        revokes = [n for n in ast.walk(tree)
                   if isinstance(n, ast.Call)
                   and getattr(n.func, "attr",
                               getattr(n.func, "id", "")) == "revoke"]
        # O6 (owner-approved): the blanket ban becomes EXACTLY ONE revoke,
        # of the EXISTING authority, inside open_process_epoch's failure
        # handler, with the trusted constant reason, after FAILED is set,
        # followed by a bare re-raise of the original. Constructor and
        # close() still never revoke; nothing restores or re-grants.
        assert len(revokes) == 1, [n.lineno for n in revokes]
        call = revokes[0]
        assert ast.unparse(call.func) == "self._mutation_authority.revoke"
        assert [(k.arg, ast.unparse(k.value)) for k in call.keywords] == [
            ("reason", "REVOKE_REASON_EPOCH_PROVENANCE_UNAVAILABLE")]
        assert call.args == []
        fn = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)
                  and n.name == "open_process_epoch")
        handlers = [h for t in ast.walk(fn) if isinstance(t, ast.Try)
                    for h in t.handlers
                    if any(n is call for n in ast.walk(h))]
        assert len(handlers) == 1
        h = handlers[0]
        assert ast.unparse(h.type) == "BaseException"
        src = ast.unparse(h)
        assert src.index("EpochState.FAILED") < src.index(".revoke(")
        assert isinstance(h.body[-1], ast.Raise) and h.body[-1].exc is None
        for name in ("__init__", "close"):
            f = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)
                     and n.name == name)
            assert not any(isinstance(n, ast.Call) and getattr(
                n.func, "attr", "") in ("revoke", "restore", "grant")
                for n in ast.walk(f)), name


# ===========================================================================
# 31-35  ONE EPOCH, READ-ONLY SURFACE
# ===========================================================================

class TestSurface:

    def test_31_the_public_surface_is_exactly_the_composed_objects(self):
        public = sorted(n for n in dir(MutationRuntime)
                        if not n.startswith("_"))
        # Owner-approved test contract: the D8 lifecycle runtime adds
        # exactly three shutdown-only methods. The list stays EXACT, so any
        # further public name still fails this pin.
        assert public == [
            "cancel_boundary",
            "close",
            "close_liquidation_admission_for_shutdown",
            # FULL D8: the coordinator (None without authority), the epoch
            # id/state diagnostics and the one-shot step-7a open.
            "d8_coordinator",
            "epoch_id",
            "epoch_state",
            "liquidation_authorizer",
            "liquidation_boundary",
            "liquidation_scopes_active",
            "mutation_authority",
            "mutation_lease_manager",
            "open_process_epoch",
            "permit_registry",
            "replay_verdict",
            "session",
            "submission_boundary",
            "wait_liquidation_drained",
        ], public

    @pytest.mark.parametrize("name", [
        "session", "replay_verdict", "permit_registry",
        "submission_boundary", "mutation_authority", "mutation_lease_manager",
    ])
    def test_32_every_composed_property_is_read_only(self, safe_session,
                                                     name):
        runtime = MutationRuntime(session=safe_session)
        with pytest.raises(AttributeError):
            setattr(runtime, name, object())

    def test_33_there_is_no_grant_or_reconcile_surface(self):
        """No re-grant, no rearm, no resume: one epoch or none."""
        for forbidden in ("grant", "revoke", "rearm", "reset", "resume",
                          "reconcile", "replace_authority", "new_epoch",
                          "submit", "cancel", "close_position",
                          "open_journal", "create_journal"):
            assert not hasattr(MutationRuntime, forbidden), forbidden

    def test_34_a_revoked_authority_is_not_replaced(self, safe_session):
        """
        THE EPOCH ENDS WHERE IT ENDS. After revocation the runtime keeps the
        same authority object and the same lease manager -- it does not
        quietly mint a replacement, and there is no method that could.
        """
        runtime = MutationRuntime(session=safe_session)
        authority = runtime.mutation_authority
        manager = runtime.mutation_lease_manager

        authority.revoke(reason="test")

        assert runtime.mutation_authority is authority
        assert runtime.mutation_lease_manager is manager
        assert authority.state is MutationAuthorityState.REVOKED
        assert manager.authority is authority

    def test_35_a_revoked_authority_refuses_a_lease(self, safe_session):
        """The composition is live: revocation really does close admission."""
        from core.mutation_authority import MutationHaltError

        runtime = MutationRuntime(session=safe_session)
        runtime.mutation_authority.revoke(reason="test")
        with pytest.raises(MutationHaltError):
            with runtime.mutation_lease_manager.acquire():
                pass


# ===========================================================================
# 36-40  LIFETIME
# ===========================================================================

class TestLifetime:

    def test_36_close_closes_the_owned_session(self, tmp_path):
        session = _create(tmp_path)
        runtime = MutationRuntime(session=session)
        runtime.close()

        from core.mutation_journal import WriterState
        assert session.writer.state is WriterState.CLOSED

    def test_37_close_is_idempotent(self, tmp_path):
        session = _create(tmp_path)
        runtime = MutationRuntime(session=session)
        runtime.close()
        runtime.close()
        runtime.close()

    def test_38_close_releases_the_journal_lock(self, tmp_path):
        """
        THE REAL PROOF THAT THE LOCK WENT. A second session can only resume
        the same journal if the first writer's `flock` was actually
        released -- otherwise `JournalLockError`.
        """
        session = _create(tmp_path)
        runtime = MutationRuntime(session=session)
        runtime.close()

        second = _resume(tmp_path)
        try:
            assert second.origin is JournalOrigin.RESUMED
        finally:
            second.close()

    def test_39_close_does_not_acquire_a_lease(self):
        """
        STRUCTURAL: `close` must not depend on the lease manager. A shutdown
        that waited on an in-flight mutation would add a second unbounded
        wait -- bounded only by the broker transport -- to the path that
        needs to end.
        """
        tree = ast.parse(_source())
        close_fn = [n for n in ast.walk(tree)
                    if isinstance(n, ast.FunctionDef) and n.name == "close"]
        assert len(close_fn) == 1, "close is missing or duplicated"
        body = ast.unparse(close_fn[0])
        for forbidden in ("acquire", "lease_manager", "_mutation_authority"):
            assert forbidden not in body, forbidden

    def test_40_close_does_not_revoke_or_reclassify(self, tmp_path):
        """Closing is resource release, not a safety transition."""
        session = _create(tmp_path)
        runtime = MutationRuntime(session=session)
        authority = runtime.mutation_authority
        runtime.close()
        assert authority.state is MutationAuthorityState.ALLOWED
        assert runtime.mutation_authority is authority


# ===========================================================================
# 41-48  STRUCTURAL: NO BOOTSTRAP, NO BROKER, NO CALLERS
# ===========================================================================

class TestStructure:

    def test_41_exactly_one_class_is_defined(self):
        tree = ast.parse(_source())
        names = sorted(n.name for n in ast.walk(tree)
                       if isinstance(n, ast.ClassDef))
        assert names == ["MutationRuntime"], names

    def test_42_only_the_approved_primitives_are_imported(self):
        tree = ast.parse(_source())
        core_imports = sorted({
            node.module for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom)
            and node.module and node.module.startswith("core")})
        assert core_imports == [
            "core.cancel_boundary",
            "core.cancel_permit",
            "core.d8_shutdown",
            "core.liquidation_boundary",
            "core.liquidation_permit",
            "core.mutation_authority",
            "core.mutation_journal_session",
            "core.mutation_lease",
            "core.mutation_replay_gate",
            "core.submission_boundary",
            "core.submission_permit",
        ], core_imports

    def test_43_no_journal_bootstrap_is_reachable(self):
        """Holding a session type is not authority to obtain one."""
        source = _code_only()
        for forbidden in ("open_journal_session", "resume_journal",
                          "MutationJournalWriter", "default_journal_path",
                          "resolve_paths", "allow_create",
                          "account_fingerprint"):
            assert forbidden not in source, forbidden

    def test_44_no_session_is_ever_fabricated(self):
        """
        No constructor, no clone, no rebuild. The runtime uses the object it
        was handed or it uses nothing.
        """
        tree = ast.parse(_source())
        calls = [n.lineno for n in ast.walk(tree)
                 if isinstance(n, ast.Call)
                 and getattr(n.func, "attr", getattr(n.func, "id", ""))
                 in ("JournalSession", "created", "resumed", "_replace",
                     "_make", "__new__", "__class__", "_asdict")]
        assert calls == [], calls

    def test_45_no_broker_network_or_filesystem(self):
        source = _code_only()
        for forbidden in ("AlpacaClient", "TradingClient", "requests",
                          "httpx", "socket", "submit_order", "cancel_order",
                          "close_position", "os.environ", "getenv",
                          "tempfile", "pathlib", "open("):
            assert forbidden not in source, forbidden

    def test_46_no_mode_account_or_config_policy(self):
        source = _code_only()
        for forbidden in ("ALPACA_PAPER", "LIVE_CONFIRMATION",
                          "paper_trading", "dry_run", "JournalMode",
                          "account_id", "load_config"):
            assert forbidden not in source, forbidden

    def test_47_replay_policy_is_not_duplicated(self):
        """
        THE GATE IS THE SOLE POLICY AUTHORITY. The runtime must not read
        `origin`, `replay` or the blocking identities to form a second
        opinion -- a duplicated policy is one free to disagree with the
        first after a state-model change.
        """
        tree = ast.parse(_source())
        reads = sorted({n.attr for n in ast.walk(tree)
                        if isinstance(n, ast.Attribute)
                        and n.attr in ("origin", "replay", "writer",
                                       "reconciliation",
                                       "blocking_client_order_ids")})
        assert reads == [], reads

    def test_48_zero_production_consumers(self):
        """
        DORMANT BY DESIGN. The module exists; nothing calls it. Wiring is a
        separately authorised unit, and this is what keeps that true.
        """
        root = _repo_root()
        paths = sorted((root / "core").glob("*.py"))
        paths += [root / "main.py", root / "streamlit_app.py"]
        offenders = []
        # The bootstrap helper is the one sanctioned consumer once it
        # exists; everything else must still be zero. Skipped by name
        # through the shared authority rather than by a pattern.
        sanctioned = {"mutation_runtime.py"}
        if tw.bootstrap_module_exists():
            sanctioned.add(tw.BOOTSTRAP_MODULE)
        # CIRCUIT-BREAKER L2-C: the owner-type check in `liquidation_permit`
        # (one lazy import, no construction, no call). See test_67 in
        # tests/test_mutation_authority.py for the same admission.
        sanctioned.add("liquidation_permit.py")
        # CIRCUIT-BREAKER L2-D2B: the boundary's owner-type check, on the
        # same terms (one lazy import, no construction, no call).
        sanctioned.add("liquidation_boundary.py")
        for path in paths:
            if not path.exists() or path.name in sanctioned:
                continue
            tree = ast.parse(path.read_text())
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.module \
                        and "mutation_runtime" in node.module:
                    offenders.append("%s:%d" % (path.name, node.lineno))
                elif isinstance(node, ast.Import):
                    for alias in node.names:
                        if "mutation_runtime" in alias.name:
                            offenders.append("%s:%d" % (path.name,
                                                        node.lineno))
                elif isinstance(node, ast.Name) and node.id == "MutationRuntime":
                    offenders.append("%s:%d" % (path.name, node.lineno))
                elif isinstance(node, ast.Attribute) \
                        and node.attr == "MutationRuntime":
                    offenders.append("%s:%d" % (path.name, node.lineno))
        assert offenders == [], offenders


# ===========================================================================
# The cancellation pair (Slice A)
#
# COMPOSED, NOT ACTIVE. This class proves the runtime OWNS one cancel
# registry and one cancel boundary, that both are paired to the session it
# classified, and that composing them reaches no venue and writes no record.
# It deliberately proves nothing about a protected cancellation path: no
# production module calls `cancel()` in this slice, and the guards that pin
# that live in `tests/test_cancel_boundary.py` and `tests/test_cancel_permit.py`.
# ===========================================================================

class TestCancellationComposition:

    def test_45_one_cancel_boundary_and_one_registry_per_runtime(self):
        """MR1/MR2. Built once, at construction, not on demand."""
        tree = ast.parse(_source())
        for symbol in ("CancelPermitRegistry", "CancelBoundary"):
            sites = [n for n in ast.walk(tree)
                     if isinstance(n, ast.Call)
                     and isinstance(n.func, ast.Name)
                     and n.func.id == symbol]
            assert len(sites) == 1, (symbol, [n.lineno for n in sites])

    def test_46_the_boundary_holds_the_runtime_s_own_registry(self, safe_session):
        """
        MR3. THE PAIRING IS THE PROPERTY. A boundary holding some other
        registry would know nothing of the permissions this process has
        already spent, and a one-shot permit that two boundaries disagree
        about is not one-shot at all.
        """
        runtime = MutationRuntime(session=safe_session)
        boundary = runtime.cancel_boundary
        assert boundary._registry is runtime._cancel_permit_registry

    def test_47_the_boundary_holds_the_session_the_runtime_classified(
            self, safe_session):
        """
        MR4. Not an equal session, THE session. A boundary over a different
        session would write durable bytes through a writer this runtime
        never classified.
        """
        runtime = MutationRuntime(session=safe_session)
        assert runtime.cancel_boundary._session is safe_session
        assert runtime.cancel_boundary._session is runtime.session

    def test_48_the_property_returns_the_same_object_every_time(
            self, safe_session):
        """
        MR5/MR7. NO PER-ACCESS CONSTRUCTION. A property that rebuilt the
        boundary would hand every caller a fresh registry, and a permit
        spent through one would mean nothing to the next.
        """
        runtime = MutationRuntime(session=safe_session)
        first = runtime.cancel_boundary
        assert all(runtime.cancel_boundary is first for _ in range(5))

    def test_49_the_registry_is_not_publicly_exposed(self, safe_session):
        """
        MR6. THE REGISTRY STAYS BEHIND THE BOUNDARY. A caller holding it
        could grant itself a permit and consume it with no durable PREPARED
        record behind it -- which is the exact ordering the boundary exists
        to enforce. Slice B needs the boundary, never the registry.
        """
        runtime = MutationRuntime(session=safe_session)
        assert not hasattr(runtime, "cancel_permit_registry")
        public = {n for n in dir(MutationRuntime) if not n.startswith("_")}
        assert "cancel_permit_registry" not in public, sorted(public)
        assert "cancel_boundary" in public

    def test_50_two_runtimes_share_no_cancellation_state(self, tmp_path):
        """MR6. Separate runtimes, separate registries and boundaries."""
        (tmp_path / "a").mkdir()
        (tmp_path / "b").mkdir()
        a = _create(tmp_path / "a")
        b = _create(tmp_path / "b")
        try:
            ra, rb = MutationRuntime(session=a), MutationRuntime(session=b)
            assert ra.cancel_boundary is not rb.cancel_boundary
            assert (ra._cancel_permit_registry
                    is not rb._cancel_permit_registry)
        finally:
            a.close()
            b.close()

    def test_51_construction_grants_consumes_and_writes_nothing(
            self, tmp_path):
        """
        MR8. COMPOSING IS NOT CANCELLING. No permit is granted or spent, no
        cancel record is appended and no broker callable exists to reach.
        The journal must hold exactly what it held before the runtime was
        built.
        """
        session = _create(tmp_path)
        try:
            journal = pathlib.Path(session.writer.path)
            before = journal.read_bytes()
            runtime = MutationRuntime(session=session)
            assert journal.read_bytes() == before, \
                "constructing the runtime wrote to the journal"
            # NO PERMIT EXISTS YET. The registry answers UNKNOWN for any id
            # until something grants one, and nothing here did.
            registry = runtime._cancel_permit_registry
            assert registry.state(TRADE) is CancelPermitState.UNKNOWN
        finally:
            session.close()

    def test_52_the_runtime_never_calls_the_boundary_or_the_registry(self):
        """
        MR8. SOURCE-LEVEL, so it holds for paths no fixture exercises. The
        composition root builds both and invokes neither.
        """
        tree = ast.parse(_source())
        called = [n.func.attr for n in ast.walk(tree)
                  if isinstance(n, ast.Call)
                  and isinstance(n.func, ast.Attribute)]
        for forbidden in ("cancel", "grant", "consume_before_cancel"):
            assert forbidden not in called, forbidden

    def test_53_a_paper_session_composes_and_a_live_one_is_refused(
            self, safe_session):
        """
        MR9/MR10. THE PAPER GATE IS NOT REPEATED HERE, IT IS RELIED ON. The
        runtime adds no mode branch of its own: `CancelBoundary` refuses a
        LIVE journal in its own constructor and that refusal is allowed to
        propagate, so a runtime cannot come into existence over a live
        session with a half-built cancellation stack.

        The production path cannot reach a live session at all --
        `bootstrap_mutation_runtime` refuses a live client before a runtime
        exists -- so this proves the second, structural layer only.
        """
        runtime = MutationRuntime(session=safe_session)
        assert runtime.cancel_boundary is not None
        assert safe_session.writer.mode is JournalMode.PAPER

        source = _code_only()
        assert "JournalMode.LIVE" not in source
        assert "is_paper" not in source, \
            "the root has no client to ask; the gate stays in the boundary"

    def test_54_no_cancel_reconciliation_or_replay_is_reachable(self):
        """
        THE SLICE'S OWN HONESTY. Composition is not reconciliation: the
        root names no cancel replay, no reconciler and no broker lookup.
        """
        source = _code_only()
        for forbidden in ("cancel_replay", "replay_cancel", "reconcil",
                          "lookup_order_by_broker_order_id",
                          "cancel_order", "CancelTargetLookup",
                          "CancelOutcome", "CancelDisposition"):
            assert forbidden not in source, forbidden

    def test_55_a_failed_cancel_composition_refuses_the_whole_runtime(
            self, safe_session, monkeypatch):
        """
        FAIL CLOSED, NEVER FALL BACK. A runtime that caught a boundary
        construction failure and stored `None` would come into existence
        with a half-assembled cancellation stack -- and the first consumer
        to ask for `cancel_boundary` would get nothing back at the moment
        it needed to protect a venue mutation. The refusal must take the
        whole runtime with it.

        FOUND BY SENSITIVITY. A mutant wrapping the construction in
        `try/except BaseException: cancel_boundary = None` survived the
        whole anchor set, which means nothing pinned this. It does now.
        """
        class _Boom(RuntimeError):
            pass

        def _raise(*args, **kwargs):
            raise _Boom("construction refused")

        for symbol in ("CancelPermitRegistry", "CancelBoundary"):
            monkeypatch.setattr(mutation_runtime, symbol, _raise)
            with pytest.raises(_Boom):
                MutationRuntime(session=safe_session)
            monkeypatch.undo()

    def test_56_the_cancellation_pair_is_built_outside_any_try(self):
        """
        THE STRUCTURAL HALF OF THE SAME RULE, so it holds on paths no
        fixture reaches. Neither construction may sit under a handler: an
        `except` around either one is the fallback this composition is not
        allowed to have.
        """
        tree = ast.parse(_source())
        guarded = []
        for node in ast.walk(tree):
            if not isinstance(node, ast.Try):
                continue
            for inner in ast.walk(node):
                if (isinstance(inner, ast.Call)
                        and isinstance(inner.func, ast.Name)
                        and inner.func.id in ("CancelPermitRegistry",
                                              "CancelBoundary")):
                    guarded.append((inner.func.id, inner.lineno))
        assert guarded == [], guarded

    def test_57_no_none_is_ever_stored_as_the_cancel_boundary(self):
        """
        THE OTHER SHAPE THE FALLBACK COULD TAKE. `Optional` here would make
        every future consumer's None-check a policy decision about whether
        to cancel unprotected. The authority and lease manager are
        deliberately Optional -- absence there means admission is
        impossible -- but a boundary that is absent must mean the runtime
        does not exist at all.
        """
        tree = ast.parse(_source())
        for node in ast.walk(tree):
            if isinstance(node, ast.AnnAssign) and isinstance(
                    node.target, ast.Attribute) and node.target.attr in (
                    "_cancel_boundary", "_cancel_permit_registry"):
                assert "Optional" not in ast.unparse(node.annotation), \
                    ast.unparse(node)
        assert "Optional[CancelBoundary]" not in _source()


# ===========================================================================
# Owner-approved test contract: the three additive shutdown methods.
# ===========================================================================

class TestShutdownSurfaceProposed:

    def test_31b_the_public_surface_is_source_derived(self):
        import inspect
        import core.mutation_runtime as MR
        tree = ast.parse(inspect.getsource(MR))
        klass = next(n for n in tree.body if isinstance(n, ast.ClassDef)
                     and n.name == "MutationRuntime")
        source_public = sorted(
            f.name for f in klass.body
            if isinstance(f, ast.FunctionDef) and not f.name.startswith("_"))
        runtime_public = sorted(n for n in dir(MutationRuntime)
                                if not n.startswith("_"))
        assert source_public == runtime_public
        assert {"close_liquidation_admission_for_shutdown",
                "liquidation_scopes_active",
                "wait_liquidation_drained"} <= set(source_public)

    def test_35_liquidation_admission_close_is_one_way_and_releases_nothing(
            self, tmp_path):
        import core.mutation_journal as J
        from core.liquidation_boundary import LiquidationAdmissionClosedError
        from tests.test_liquidation_boundary import build, cap
        rt, client = build(tmp_path)
        try:
            writer = rt.session.writer
            authority = rt.mutation_authority.state
            assert rt.liquidation_scopes_active() == 0
            assert rt.close_liquidation_admission_for_shutdown() == 0
            assert rt.close_liquidation_admission_for_shutdown() == 0
            with pytest.raises(LiquidationAdmissionClosedError):
                rt.liquidation_boundary.execute(capability=cap(rt))
            assert client.calls == 0
            assert writer.state is J.WriterState.READY
            assert rt.mutation_authority.state is authority
            assert rt._closed is False
            assert rt.wait_liquidation_drained(0.0) is True
        finally:
            rt.close()

    def test_36_the_drain_wait_is_bounded_and_admits_or_closes_nothing(
            self, tmp_path):
        import threading
        import time
        import core.mutation_journal as J
        from tests.test_liquidation_boundary import FakeClient, build, cap
        entered, release = threading.Event(), threading.Event()

        def on_call():
            entered.set()
            assert release.wait(10.0)
        rt, client = build(tmp_path, client=FakeClient(on_call=on_call))
        c = cap(rt)
        t = threading.Thread(
            target=lambda: rt.liquidation_boundary.execute(capability=c))
        t.start()
        try:
            assert entered.wait(10.0)
            writer = rt.session.writer
            assert rt.liquidation_scopes_active() == 1
            t0 = time.monotonic()
            assert rt.wait_liquidation_drained(0.2) is False
            assert 0.18 <= time.monotonic() - t0 < 2.0
            assert rt.wait_liquidation_drained(0.0) is False
            assert rt.liquidation_scopes_active() == 1
            assert writer.state is J.WriterState.READY and not rt._closed
            release.set()
            t.join(10.0)
            assert rt.wait_liquidation_drained(1.0) is True
            assert rt.liquidation_scopes_active() == 0
            assert client.calls == 1
            assert writer.state is J.WriterState.READY and not rt._closed
        finally:
            release.set()
            t.join(10.0)
            rt.close()
