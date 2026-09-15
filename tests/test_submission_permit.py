"""
tests/test_submission_permit.py — F17-5: process-local first-submit permission.

WHAT THIS PINS. One right per identity per process, spent once, before the
send. The dangerous failure is not an exception — it is a SECOND permit for an
identity this process has already permitted, because that is a duplicate broker
order under an id whose duplicate semantics Alpaca leaves undocumented.

NON-PERSISTENCE IS A TESTED PROPERTY, NOT A COMMENT. A permit that survived a
restart would recreate exactly the durable permission F17-3a forbids, so the
suite proves a fresh registry knows nothing and that the module imports no
storage, journal, broker or network dependency at all.

THE CONCURRENCY TEST IS THE SAFETY-CRITICAL ONE. Threads are released from a
barrier so they contend for real, and the assertion is that EXACTLY one wins —
never "at least one". No sleeps, no timing assumptions.

Fully offline: this module touches no file, socket, credential or broker.
"""
import ast
import threading
from pathlib import Path

import pytest

from core.order_intent import IntentKind, encode_client_order_id, new_intent
from core.submission_permit import (
    PermitState,
    SubmissionPermit,
    SubmissionPermitError,
    SubmissionPermitRegistry,
)
from tests import f17_tripwire as tw


TRADE_ID = "3f2504e0-4f89-11d3-9a0c-0305e82c3301"
CID = encode_client_order_id(new_intent(TRADE_ID, IntentKind.ENTRY, 1))
OTHER = encode_client_order_id(new_intent(TRADE_ID, IntentKind.CLOSE, 1))


@pytest.fixture
def registry():
    return SubmissionPermitRegistry()


# ---------------------------------------------------------------------------
# The state machine
# ---------------------------------------------------------------------------

class TestGrant:
    def test_01_first_grant_succeeds(self, registry):
        assert registry.state(CID) is PermitState.UNKNOWN
        permit = registry.grant(CID)
        assert isinstance(permit, SubmissionPermit)
        assert permit.client_order_id == CID
        assert registry.state(CID) is PermitState.GRANTED

    def test_02_duplicate_grant_refused(self, registry):
        registry.grant(CID)
        with pytest.raises(SubmissionPermitError) as exc:
            registry.grant(CID)
        assert exc.value.state is PermitState.GRANTED
        assert exc.value.client_order_id == CID
        assert registry.state(CID) is PermitState.GRANTED

    def test_03_refusal_carries_state_not_a_message_to_parse(self, registry):
        """
        Callers discriminate on `.state`; nothing may need the message.
        """
        registry.grant(CID)
        with pytest.raises(SubmissionPermitError) as exc:
            registry.grant(CID)
        assert isinstance(exc.value.state, PermitState)


class TestConsume:
    def test_04_consume_succeeds_once(self, registry):
        permit = registry.grant(CID)
        registry.consume_before_send(permit)
        assert registry.state(CID) is PermitState.CONSUMED

    def test_05_duplicate_consume_refused(self, registry):
        permit = registry.grant(CID)
        registry.consume_before_send(permit)
        with pytest.raises(SubmissionPermitError) as exc:
            registry.consume_before_send(permit)
        assert exc.value.state is PermitState.CONSUMED
        assert registry.state(CID) is PermitState.CONSUMED

    def test_06_consume_before_grant_refused(self, registry):
        with pytest.raises(SubmissionPermitError) as exc:
            registry.consume_before_send(SubmissionPermit(client_order_id=CID))
        assert exc.value.state is PermitState.UNKNOWN
        assert registry.state(CID) is PermitState.UNKNOWN

    def test_07_consumed_cannot_be_regranted(self, registry):
        """
        CONSUMED is terminal within a process. Re-granting here would be the
        duplicate submission the module exists to prevent.
        """
        permit = registry.grant(CID)
        registry.consume_before_send(permit)
        with pytest.raises(SubmissionPermitError) as exc:
            registry.grant(CID)
        assert exc.value.state is PermitState.CONSUMED
        assert registry.state(CID) is PermitState.CONSUMED

    def test_08_a_copied_permit_grants_no_extra_right(self, registry):
        """
        The right lives in the registry, never in the permit object, so a
        copy is not a second right.
        """
        permit = registry.grant(CID)
        copy = SubmissionPermit(client_order_id=permit.client_order_id)
        assert copy == permit
        registry.consume_before_send(copy)
        with pytest.raises(SubmissionPermitError):
            registry.consume_before_send(permit)
        assert registry.state(CID) is PermitState.CONSUMED

    def test_09_permit_is_frozen(self):
        permit = SubmissionPermit(client_order_id=CID)
        with pytest.raises(Exception):
            permit.client_order_id = "rt1-other-en-1"


class TestIdentityIndependence:
    def test_10_distinct_ids_are_independent(self, registry):
        a = registry.grant(CID)
        registry.consume_before_send(a)
        assert registry.state(OTHER) is PermitState.UNKNOWN
        b = registry.grant(OTHER)
        registry.consume_before_send(b)
        assert registry.state(CID) is PermitState.CONSUMED
        assert registry.state(OTHER) is PermitState.CONSUMED

    @pytest.mark.parametrize("a,b", [
        ("ABC", "abc"),
        ("abc", " abc "),
        ("abc", "abc "),
        ("rt1-x-en-1", "RT1-X-EN-1"),
    ])
    def test_11_keys_are_used_verbatim(self, registry, a, b):
        """
        No trim, case-fold or normalisation: a transformed key would track a
        different identity than the one the order was submitted under.
        """
        registry.grant(a)
        assert registry.state(a) is PermitState.GRANTED
        assert registry.state(b) is PermitState.UNKNOWN, (a, b)
        registry.grant(b)          # must not collide
        assert registry.state(b) is PermitState.GRANTED

    def test_12_real_f17_identity_round_trip(self, registry):
        cid = encode_client_order_id(
            new_intent(TRADE_ID, IntentKind.BOUNDED_BUY_RETRY, 7))
        permit = registry.grant(cid)
        assert permit.client_order_id == cid
        registry.consume_before_send(permit)
        assert registry.state(cid) is PermitState.CONSUMED
        assert cid.startswith("rt1-") and cid.endswith("-bq-7")


class TestInvalidInput:
    @pytest.mark.parametrize("bad", [None, "", 123, b"rt1-x", ["rt1-x"], 0, True])
    def test_13_invalid_identity_refused_without_state_change(
            self, registry, bad):
        with pytest.raises(ValueError, match="non-empty string"):
            registry.grant(bad)
        with pytest.raises(ValueError, match="non-empty string"):
            registry.state(bad)
        assert registry._states == {}, "registry state must not change"

    def test_14_consume_rejects_a_non_permit(self, registry):
        registry.grant(CID)
        with pytest.raises(ValueError, match="SubmissionPermit"):
            registry.consume_before_send(CID)          # the string, not a permit
        assert registry.state(CID) is PermitState.GRANTED

    def test_15_consume_rejects_a_permit_with_an_invalid_identity(
            self, registry):
        with pytest.raises(ValueError, match="non-empty string"):
            registry.consume_before_send(SubmissionPermit(client_order_id=""))
        assert registry._states == {}


# ---------------------------------------------------------------------------
# Non-persistence
# ---------------------------------------------------------------------------

class TestNonPersistence:
    def test_16_a_fresh_registry_knows_nothing(self):
        """
        The property that makes a restart destroy permission, leaving the
        durable PREPARED record to reconciliation.
        """
        first = SubmissionPermitRegistry()
        permit = first.grant(CID)
        first.consume_before_send(permit)
        assert first.state(CID) is PermitState.CONSUMED

        second = SubmissionPermitRegistry()
        assert second.state(CID) is PermitState.UNKNOWN
        second.grant(CID)                      # must be grantable again
        assert second.state(CID) is PermitState.GRANTED
        assert first.state(CID) is PermitState.CONSUMED

    def test_17_state_is_per_instance_not_class_level(self):
        a, b = SubmissionPermitRegistry(), SubmissionPermitRegistry()
        a.grant(CID)
        assert b.state(CID) is PermitState.UNKNOWN
        assert a._states is not b._states

    def test_18_module_has_no_persistence_or_io_dependency(self):
        """
        Structural: storing a permit anywhere durable would recreate the
        permission F17-3a forbids.
        """
        src = (Path(__file__).resolve().parents[1]
               / "core" / "submission_permit.py")
        tree = ast.parse(src.read_text())
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported |= {a.name.split(".")[0] for a in node.names}
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
        for forbidden in ("json", "pickle", "shelve", "sqlite3", "os", "io",
                          "pathlib", "socket", "requests", "httpx", "alpaca",
                          "csv", "configparser", "tempfile", "shutil"):
            assert forbidden not in imported, forbidden
        assert imported <= {"__future__", "threading", "dataclasses", "enum",
                            "typing"}, imported

        names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
        names |= {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
        for forbidden in ("open", "dump", "dumps", "load", "loads", "write",
                          "connect", "MutationJournalWriter", "JournalState",
                          "append_prepared", "append_transition",
                          "open_journal_session", "resume_journal",
                          "submit_order", "AlpacaClient", "TradingClient"):
            assert forbidden not in names, forbidden

    def test_19_no_module_level_mutable_state(self):
        src = (Path(__file__).resolve().parents[1]
               / "core" / "submission_permit.py")
        tree = ast.parse(src.read_text())
        for node in tree.body:
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        assert target.id == "__all__", target.id


# ---------------------------------------------------------------------------
# Concurrency -- the safety-critical property
# ---------------------------------------------------------------------------

class TestConcurrency:
    THREADS = 16
    ROUNDS = 25

    def test_20_exactly_one_thread_wins_the_same_identity(self):
        """
        EXACTLY ONE, never "at least one". Threads are released together from
        a barrier, so they genuinely contend; there are no sleeps and no
        timing assumptions.
        """
        for round_no in range(self.ROUNDS):
            registry = SubmissionPermitRegistry()
            cid = encode_client_order_id(
                new_intent(TRADE_ID, IntentKind.ENTRY, round_no + 1))
            barrier = threading.Barrier(self.THREADS)
            granted, refused = [], []
            lock = threading.Lock()

            def contend():
                barrier.wait()
                try:
                    permit = registry.grant(cid)
                except SubmissionPermitError as exc:
                    with lock:
                        refused.append(exc.state)
                    return
                with lock:
                    granted.append(permit)

            threads = [threading.Thread(target=contend)
                       for _ in range(self.THREADS)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()

            assert len(granted) == 1, (round_no, len(granted))
            assert len(refused) == self.THREADS - 1, (round_no, len(refused))
            assert all(isinstance(s, PermitState) for s in refused)
            assert registry.state(cid) is PermitState.GRANTED

    def test_21_exactly_one_consume_wins_under_contention(self):
        for round_no in range(self.ROUNDS):
            registry = SubmissionPermitRegistry()
            cid = encode_client_order_id(
                new_intent(TRADE_ID, IntentKind.CLOSE, round_no + 1))
            permit = registry.grant(cid)
            barrier = threading.Barrier(self.THREADS)
            ok, refused = [], []
            lock = threading.Lock()

            def contend():
                barrier.wait()
                try:
                    registry.consume_before_send(permit)
                except SubmissionPermitError as exc:
                    with lock:
                        refused.append(exc.state)
                    return
                with lock:
                    ok.append(True)

            threads = [threading.Thread(target=contend)
                       for _ in range(self.THREADS)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()

            assert len(ok) == 1, (round_no, len(ok))
            assert len(refused) == self.THREADS - 1
            assert registry.state(cid) is PermitState.CONSUMED

    def test_22_distinct_identities_do_not_collide_concurrently(self):
        registry = SubmissionPermitRegistry()
        ids = [encode_client_order_id(
            new_intent(TRADE_ID, IntentKind.REBALANCE_LEG, i + 1))
            for i in range(self.THREADS)]
        barrier = threading.Barrier(self.THREADS)
        results = {}
        lock = threading.Lock()

        def work(cid):
            barrier.wait()
            permit = registry.grant(cid)
            registry.consume_before_send(permit)
            with lock:
                results[cid] = registry.state(cid)

        threads = [threading.Thread(target=work, args=(c,)) for c in ids]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert len(results) == self.THREADS
        assert all(s is PermitState.CONSUMED for s in results.values())

    def test_23_a_refusal_does_not_leave_the_lock_held(self, registry):
        """A raise happens under the lock; the lock must still be released."""
        registry.grant(CID)
        with pytest.raises(SubmissionPermitError):
            registry.grant(CID)
        assert registry.state(CID) is PermitState.GRANTED   # would hang if held
        assert not registry._lock.locked()

    def test_23b_every_transition_happens_while_the_lock_is_held(self):
        """
        DETERMINISTIC, BECAUSE A TIMING TEST CANNOT PROVE THIS. Measured:
        with the lock removed entirely, 16 threads racing one identity across
        50 rounds still produced exactly one winner per round under CPython's
        default switch interval — the GIL makes `dict.get` then `dict[k] = v`
        look atomic often enough that a race test passes a broken
        implementation. Relying on that would be relying on an interpreter
        detail that free-threaded builds remove.

        So the lock is asserted structurally instead: the registry's own
        storage reports whether the lock was held at the moment each write
        happened. Moving a write outside the `with` block, or replacing the
        lock with a no-op, fails here immediately and without any timing
        assumption.
        """
        registry = SubmissionPermitRegistry()
        held = []

        class _Probe(dict):
            def __setitem__(self, key, value):
                held.append(registry._lock.locked())
                super().__setitem__(key, value)

        registry._states = _Probe()
        permit = registry.grant(CID)
        registry.consume_before_send(permit)

        assert held == [True, True], held
        assert registry.state(CID) is PermitState.CONSUMED


# ---------------------------------------------------------------------------
# Unwired
# ---------------------------------------------------------------------------

class TestUnwired:
    #: F17-5's unwired submission boundary is the one module authorised to
    #: hold a registry, because it is the one that grants and consumes. It
    #: CONSTRUCTS none -- a private registry would know nothing of what the
    #: process had already sent -- and has zero production callers, both
    #: pinned in tests/test_submission_boundary.py. The third entry is the
    #: one reviewed composition root, which must construct the process's
    #: single registry and hand that exact object to the boundary.
    PERMIT_HOLDING_PRODUCTION = ("submission_permit.py",
                                 "submission_boundary.py",
                                 tw.COMPOSITION_ROOT)

    #: The only production module that may CONSTRUCT a registry. This test
    #: is NEW: nothing in production has ever built one, so the old suite
    #: had no construction census to narrow. Adding it now is the point at
    #: which "one registry per process" stops being a docstring and becomes
    #: a structural fact -- `submission_boundary.py` in particular is
    #: forbidden from building a private one, which its own docstring says
    #: would silently re-grant every identity.
    PERMIT_CONSTRUCTION_SITES = frozenset({tw.COMPOSITION_ROOT})

    def test_24_only_the_composition_root_imports_the_registry(self):
        offenders = tw.offending_importers(
            "submission_permit", self.PERMIT_HOLDING_PRODUCTION)
        assert offenders == [], offenders

    def test_24a_only_the_composition_root_constructs_a_registry(self):
        offenders = tw.offending_construction_sites(
            self.PERMIT_CONSTRUCTION_SITES, "SubmissionPermitRegistry")
        assert offenders == [], offenders

    def test_24b_the_permit_allowlists_are_pinned_by_value(self):
        assert self.PERMIT_HOLDING_PRODUCTION == (
            "submission_permit.py", "submission_boundary.py",
            "mutation_runtime.py"), self.PERMIT_HOLDING_PRODUCTION
        assert self.PERMIT_CONSTRUCTION_SITES == frozenset(
            {"mutation_runtime.py"}), self.PERMIT_CONSTRUCTION_SITES
        for entry in (set(self.PERMIT_HOLDING_PRODUCTION)
                      | self.PERMIT_CONSTRUCTION_SITES):
            assert entry.endswith(".py")
            assert "*" not in entry and "?" not in entry, "no globbing"

    def test_25_module_names_no_broker_or_journal_symbol(self):
        src = (Path(__file__).resolve().parents[1]
               / "core" / "submission_permit.py")
        tree = ast.parse(src.read_text())
        calls = {n.func.attr for n in ast.walk(tree)
                 if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)}
        for forbidden in ("submit_order", "cancel_order_by_id",
                          "replace_order_by_id", "close_position",
                          "liquidate_all", "append_prepared",
                          "append_transition", "resume_journal"):
            assert forbidden not in calls, forbidden
