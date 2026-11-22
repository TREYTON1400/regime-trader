"""
tests/test_mutation_lease.py -- F17-5: the mutation-spanning lease.

WHAT THESE TESTS ARE ACTUALLY FOR. The module's value is a concurrency
argument, so most of what matters here cannot be seen by calling methods in
sequence. The load-bearing cases are the ordered ones: a thread that waits and
then wakes, a revocation that lands while someone is queued, a holder that
revokes its own authority. Those are coordinated with `Barrier` and `Event`,
never with `sleep`, and every thread is joined with a timeout and checked with
`is_alive()` so a deadlocking regression FAILS instead of hanging the suite.

The structural tests exist for the properties a behavioural test cannot reach:
that no broker, journal or permit dependency was introduced, that nothing in
production imports this yet, and that the public surface did not grow.
"""

from __future__ import annotations

import ast
import inspect
import pathlib
import threading
import time

import pytest

from core.mutation_authority import (
    MutationAuthority,
    MutationAuthorityState,
    MutationHaltError,
)
from core.mutation_lease import (
    MutationLease,
    MutationLeaseError,
    MutationLeaseManager,
)
from tests import f17_tripwire as tw


MODULE = "core/mutation_lease.py"

#: Every thread join in this file uses this bound. A correct implementation
#: finishes in milliseconds; a deadlocking one fails on the `is_alive` check
#: that follows rather than wedging the run.
JOIN_TIMEOUT = 10.0


def _repo_root():
    return pathlib.Path(__file__).resolve().parent.parent


def _source(relpath=MODULE):
    return (_repo_root() / relpath).read_text()


def _code_only(relpath=MODULE):
    """
    The module's source with every docstring removed.

    The module deliberately NAMES what it does not do -- it does not revoke,
    persist, or know about reads, journals or permits. A whole-file substring
    ban would fail on the explanation and pass on deleting it, so structural
    assertions run against CODE.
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


def _authority():
    return MutationAuthority(evidence="test evidence")


def _manager(authority=None):
    return MutationLeaseManager(authority=authority or _authority())


def _revoked_pair():
    """
    An authority that is REVOKED, plus a manager over it.

    THERE IS NO OTHER WAY TO BUILD ONE. `MutationAuthority` has no re-grant
    path and starts ALLOWED, so a revoked authority can only be produced by
    revoking a live one. That is a property of the design, not a workaround.
    """
    authority = _authority()
    authority.revoke(reason="test revocation")
    return authority, MutationLeaseManager(authority=authority)


def _join_all(threads):
    for t in threads:
        t.join(timeout=JOIN_TIMEOUT)
    stuck = [t.name for t in threads if t.is_alive()]
    assert not stuck, "threads did not finish (deadlock): %s" % stuck


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    """This primitive must never reach a socket. Make it impossible."""
    import socket

    def _refuse(*args, **kwargs):
        raise AssertionError("the mutation lease must not touch the network")

    monkeypatch.setattr(socket.socket, "connect", _refuse, raising=False)
    monkeypatch.setattr(socket.socket, "connect_ex", _refuse, raising=False)


# ===========================================================================
# B1-B17  BASIC CONTRACT
# ===========================================================================

class TestConstruction:

    def test_01_an_exact_authority_is_required(self):
        authority = _authority()
        assert MutationLeaseManager(authority=authority).authority is authority

    def test_02_a_subclass_authority_is_refused(self):
        """
        B2. EXACT TYPE, NOT `isinstance`. A subclass can override
        `require_allowed` to return unconditionally, which would turn the
        manager into an elaborate way of always saying yes.
        """
        class _AlwaysAllowed(MutationAuthority):
            def require_allowed(self):
                return

        impostor = _AlwaysAllowed(evidence="x")
        impostor.revoke(reason="revoked, but it lies about it")
        assert isinstance(impostor, MutationAuthority), "the premise"
        with pytest.raises(TypeError):
            MutationLeaseManager(authority=impostor)

    @pytest.mark.parametrize("bad", [
        None, object(), "authority", 42, [], {},
        MutationAuthorityState.ALLOWED,
    ], ids=["none", "object", "str", "int", "list", "dict", "enum"])
    def test_03_duck_typed_authority_is_refused(self, bad):
        with pytest.raises(TypeError):
            MutationLeaseManager(authority=bad)

    def test_04_a_stand_in_that_always_allows_is_refused(self):
        class _Duck:
            def require_allowed(self):
                return

        with pytest.raises(TypeError):
            MutationLeaseManager(authority=_Duck())

    def test_05_authority_is_keyword_only_and_required(self):
        with pytest.raises(TypeError):
            MutationLeaseManager()
        with pytest.raises(TypeError):
            MutationLeaseManager(_authority())

    def test_06_the_manager_never_constructs_an_authority(self):
        """
        B3. Constructing one would be manufacturing permission. Pinned
        structurally because a behavioural test cannot see it.
        """
        code = _code_only()
        assert "MutationAuthority(" not in code, \
            "the manager must receive an authority, never build one"

    def test_07_the_authority_cannot_be_replaced(self):
        """B4. Swapping it would invalidate the synchronisation argument."""
        authority = _authority()
        manager = MutationLeaseManager(authority=authority)
        with pytest.raises(AttributeError):
            manager.authority = _authority()
        assert manager.authority is authority

    def test_08_the_manager_does_not_revoke(self):
        """Deciding WHEN to revoke needs an outcome this class never sees."""
        code = _code_only()
        assert ".revoke(" not in code
        assert "revoke" not in {
            m for m in dir(MutationLeaseManager) if not m.startswith("_")}


class TestBasicAdmission:

    def test_09_an_allowed_authority_admits(self):
        manager = _manager()
        with manager.acquire() as lease:
            assert isinstance(lease, MutationLease)

    def test_10_a_revoked_authority_refuses(self):
        """B6. The halt error, not the lease error: this is a safety stop."""
        _, manager = _revoked_pair()
        with pytest.raises(MutationHaltError):
            with manager.acquire():
                pytest.fail("a revoked authority admitted a mutation")

    def test_11_release_permits_the_next_acquisition(self):
        manager = _manager()
        for _ in range(5):
            with manager.acquire():
                pass
        with manager.acquire():
            pass

    def test_12_active_is_accurate(self):
        manager = _manager()
        assert manager.active is False
        with manager.acquire():
            assert manager.active is True
        assert manager.active is False

    def test_13_active_is_read_only(self):
        manager = _manager()
        with pytest.raises(AttributeError):
            manager.active = True

    def test_14_a_refusal_leaves_the_manager_inactive(self):
        _, manager = _revoked_pair()
        with pytest.raises(MutationHaltError):
            with manager.acquire():
                pass
        assert manager.active is False

    def test_15_separate_managers_over_one_authority_are_distinct_locks(self):
        authority = _authority()
        a = MutationLeaseManager(authority=authority)
        b = MutationLeaseManager(authority=authority)
        assert a._execution_lock is not b._execution_lock

    def test_16_separate_authorities_are_isolated(self):
        """B11. Revoking one must not disturb the other."""
        auth_a, auth_b = _authority(), _authority()
        man_a = MutationLeaseManager(authority=auth_a)
        man_b = MutationLeaseManager(authority=auth_b)
        auth_a.revoke(reason="only a")
        with pytest.raises(MutationHaltError):
            with man_a.acquire():
                pass
        with man_b.acquire():
            pass
        assert auth_b.state is MutationAuthorityState.ALLOWED


# ===========================================================================
# C1-C10  CONCURRENCY -- the reason this module exists
# ===========================================================================

class TestConcurrency:

    def test_c1_a_waiter_proceeds_after_an_ordinary_release(self):
        """
        C1. The baseline: serialisation delays a mutation, it does not
        cancel one. Without this, every later refusal test could pass
        trivially by refusing everything.
        """
        manager = _manager()
        b_entered = threading.Event()
        holder_in = threading.Event()
        release = threading.Event()
        outcome = {}

        def holder():
            with manager.acquire():
                holder_in.set()
                release.wait(JOIN_TIMEOUT)

        def waiter():
            try:
                with manager.acquire():
                    b_entered.set()
                outcome["b"] = "admitted"
            except BaseException as exc:      # noqa: BLE001
                outcome["b"] = type(exc).__name__

        t1 = threading.Thread(target=holder, name="holder")
        t1.start()
        assert holder_in.wait(JOIN_TIMEOUT), "holder never entered"
        t2 = threading.Thread(target=waiter, name="waiter")
        t2.start()
        # B must NOT be inside while A holds the lease.
        assert not b_entered.wait(0.2), "two lease bodies ran concurrently"
        release.set()
        _join_all([t1, t2])
        assert outcome["b"] == "admitted"

    def test_c2_a_waiter_refuses_after_revocation(self):
        """
        C2. THE CENTRAL CASE. B is already queued when authority is revoked.
        It must re-ask on waking and refuse -- never act on the verdict that
        was true when it started waiting.
        """
        authority = _authority()
        manager = MutationLeaseManager(authority=authority)
        holder_in = threading.Event()
        waiting = threading.Event()
        outcome = {}
        entered = []

        def holder():
            with manager.acquire():
                holder_in.set()
                assert waiting.wait(JOIN_TIMEOUT)
                # Revoke while B is demonstrably queued behind us.
                authority.revoke(reason="ambiguous outcome")

        def waiter():
            waiting.set()
            try:
                with manager.acquire():
                    entered.append("b")
                outcome["b"] = "admitted"
            except MutationHaltError:
                outcome["b"] = "refused"
            except BaseException as exc:      # noqa: BLE001
                outcome["b"] = type(exc).__name__

        t1 = threading.Thread(target=holder, name="holder")
        t1.start()
        assert holder_in.wait(JOIN_TIMEOUT)
        t2 = threading.Thread(target=waiter, name="waiter")
        t2.start()
        _join_all([t1, t2])
        assert outcome["b"] == "refused", outcome
        assert entered == [], "the waiter entered the lease body after revoke"

    def test_c3_every_waiter_refuses_after_revocation(self):
        """
        C3. Three waiters, not one. An implementation that re-checked only
        the first waiter would pass `test_c2` and fail here.
        """
        authority = _authority()
        manager = MutationLeaseManager(authority=authority)
        holder_in = threading.Event()
        all_waiting = threading.Barrier(4)      # 3 waiters + holder
        outcomes = []
        entered = []
        lock = threading.Lock()

        def holder():
            with manager.acquire():
                holder_in.set()
                all_waiting.wait(JOIN_TIMEOUT)
                authority.revoke(reason="ambiguous outcome")

        def waiter():
            all_waiting.wait(JOIN_TIMEOUT)
            try:
                with manager.acquire():
                    with lock:
                        entered.append(threading.get_ident())
                with lock:
                    outcomes.append("admitted")
            except MutationHaltError:
                with lock:
                    outcomes.append("refused")
            except BaseException as exc:      # noqa: BLE001
                with lock:
                    outcomes.append(type(exc).__name__)

        t1 = threading.Thread(target=holder, name="holder")
        t1.start()
        assert holder_in.wait(JOIN_TIMEOUT)
        waiters = [threading.Thread(target=waiter, name="w%d" % i)
                   for i in range(3)]
        for t in waiters:
            t.start()
        _join_all([t1] + waiters)
        assert outcomes == ["refused"] * 3, outcomes
        assert entered == [], "a waiter inherited a stale ALLOWED verdict"

    def test_c4_revocation_before_acquisition_refuses(self):
        _, manager = _revoked_pair()
        entered = []
        with pytest.raises(MutationHaltError):
            with manager.acquire():
                entered.append(1)
        assert entered == []

    def test_c5_an_admitted_lease_survives_a_later_revocation(self):
        """
        C5. A request on the wire cannot be recalled, so an already-admitted
        mutation completes. What must stop is every mutation AFTER it.
        """
        authority = _authority()
        manager = MutationLeaseManager(authority=authority)
        finished_inside = []

        with manager.acquire():
            authority.revoke(reason="revoked mid-flight")
            # Still inside, still legitimately running.
            finished_inside.append(True)

        assert finished_inside == [True]
        with pytest.raises(MutationHaltError):
            with manager.acquire():
                pytest.fail("admitted after revocation")

    def test_c6_the_holder_can_revoke_without_deadlocking(self):
        """
        C6. The expected production shape: classify an AMBIGUOUS outcome and
        revoke from inside the body. The holder owns the execution lock;
        `revoke` needs only the authority's state lock, so the two are
        disjoint.
        """
        authority = _authority()
        manager = MutationLeaseManager(authority=authority)
        done = threading.Event()

        def holder():
            with manager.acquire():
                authority.revoke(reason="ambiguous", client_order_id="rt1-x",
                                 exception_type="TimeoutError")
            done.set()

        t = threading.Thread(target=holder, name="self-revoker")
        t.start()
        _join_all([t])
        assert done.is_set()
        assert authority.state is MutationAuthorityState.REVOKED
        with pytest.raises(MutationHaltError):
            with manager.acquire():
                pass

    def test_c7_authority_reads_work_while_a_lease_is_held(self):
        """
        C7. The manager must not hold the authority's state lock across the
        body. If it did, this would deadlock -- and reconciliation, which
        reads exactly when authority is gone, would be impossible.
        """
        authority = _authority()
        manager = MutationLeaseManager(authority=authority)
        results = {}
        inside = threading.Event()
        release = threading.Event()

        def reader():
            assert inside.wait(JOIN_TIMEOUT)
            results["state"] = authority.state
            results["snapshot"] = authority.snapshot()
            release.set()

        t = threading.Thread(target=reader, name="reader")
        t.start()
        with manager.acquire():
            inside.set()
            assert release.wait(JOIN_TIMEOUT), "reads blocked behind the lease"
        _join_all([t])
        assert results["state"] is MutationAuthorityState.ALLOWED
        assert results["snapshot"].state is MutationAuthorityState.ALLOWED

    def test_c8_two_independent_pairs_hold_leases_simultaneously(self):
        """
        C8. Serialisation is per manager, not process-wide. A module-level
        lock would make these two block each other.
        """
        man_a, man_b = _manager(), _manager()
        both_inside = threading.Barrier(2)
        errors = []

        def hold(manager):
            try:
                with manager.acquire():
                    # Deadlocks here if the two share a lock.
                    both_inside.wait(timeout=5)
            except BaseException as exc:      # noqa: BLE001
                errors.append(type(exc).__name__)

        threads = [threading.Thread(target=hold, args=(m,), name=n)
                   for m, n in ((man_a, "a"), (man_b, "b"))]
        for t in threads:
            t.start()
        _join_all(threads)
        assert errors == [], errors

    def test_c9_at_most_one_lease_body_runs_at_a_time(self):
        """C9. The invariant itself, measured under real contention."""
        manager = _manager()
        start = threading.Barrier(12)
        counter = {"inside": 0, "max": 0}
        guard = threading.Lock()
        errors = []

        def worker():
            try:
                start.wait(JOIN_TIMEOUT)
                for _ in range(25):
                    with manager.acquire():
                        with guard:
                            counter["inside"] += 1
                            counter["max"] = max(counter["max"],
                                                 counter["inside"])
                        time.sleep(0)     # yield, encouraging overlap
                        with guard:
                            counter["inside"] -= 1
            except BaseException as exc:  # noqa: BLE001
                errors.append(type(exc).__name__)

        threads = [threading.Thread(target=worker, name="w%d" % i)
                   for i in range(12)]
        for t in threads:
            t.start()
        _join_all(threads)
        assert errors == [], errors
        assert counter["inside"] == 0
        assert counter["max"] == 1, \
            "%d lease bodies ran concurrently" % counter["max"]

    def test_c10_revoke_returns_while_a_lease_is_still_held(self):
        """
        C10. PROVES `revoke` DOES NOT NEED THE EXECUTION LOCK. If it did,
        revocation would queue behind the broker call it is trying to stop --
        and with no HTTP timeout on the SDK, that wait could be unbounded.
        """
        authority = _authority()
        manager = MutationLeaseManager(authority=authority)
        holder_in = threading.Event()
        revoked = threading.Event()
        release = threading.Event()
        order = []

        def holder():
            with manager.acquire():
                holder_in.set()
                # Do not leave until revoke has demonstrably returned.
                assert revoked.wait(JOIN_TIMEOUT), \
                    "revoke blocked behind the active lease"
                order.append("holder-exit")
                release.set()

        def revoker():
            assert holder_in.wait(JOIN_TIMEOUT)
            authority.revoke(reason="while active")
            order.append("revoke-returned")
            revoked.set()

        t1 = threading.Thread(target=holder, name="holder")
        t2 = threading.Thread(target=revoker, name="revoker")
        t1.start(); t2.start()
        _join_all([t1, t2])
        assert order == ["revoke-returned", "holder-exit"], order


# ===========================================================================
# R1-R4  REENTRANCY
# ===========================================================================

class TestReentrancy:

    def test_r1_nested_acquisition_raises_instead_of_deadlocking(self):
        """
        R1. A non-reentrant lock would hang here forever and silently. The
        watchdog turns a regression into a failure rather than a wedged run.
        """
        manager = _manager()
        result = {}

        def nest():
            with manager.acquire():
                try:
                    with manager.acquire():
                        result["r"] = "*** NESTED ADMITTED ***"
                except MutationLeaseError:
                    result["r"] = "refused"
                except BaseException as exc:      # noqa: BLE001
                    result["r"] = type(exc).__name__

        t = threading.Thread(target=nest, name="nester", daemon=True)
        t.start()
        _join_all([t])
        assert result["r"] == "refused", result

    def test_r2_a_refused_nested_acquire_leaves_the_outer_lease_intact(self):
        manager = _manager()
        with manager.acquire():
            with pytest.raises(MutationLeaseError):
                with manager.acquire():
                    pass
            assert manager.active is True
        assert manager.active is False

    def test_r3_the_same_thread_may_acquire_again_after_release(self):
        manager = _manager()
        with manager.acquire():
            pass
        with manager.acquire():
            assert manager.active is True

    def test_r4_a_different_thread_is_not_treated_as_reentrant(self):
        """
        R4. The check compares thread identity, so another thread must WAIT,
        not be rejected as a nested call.
        """
        manager = _manager()
        holder_in = threading.Event()
        release = threading.Event()
        outcome = {}

        def holder():
            with manager.acquire():
                holder_in.set()
                release.wait(JOIN_TIMEOUT)

        def other():
            assert holder_in.wait(JOIN_TIMEOUT)
            release.set()
            try:
                with manager.acquire():
                    outcome["o"] = "admitted"
            except BaseException as exc:      # noqa: BLE001
                outcome["o"] = type(exc).__name__

        t1 = threading.Thread(target=holder, name="holder")
        t2 = threading.Thread(target=other, name="other")
        t1.start(); t2.start()
        _join_all([t1, t2])
        assert outcome["o"] == "admitted", outcome


# ===========================================================================
# T1-T7  TIMEOUT -- refusal only, never admission
# ===========================================================================

class TestTimeout:

    def test_t1_none_waits_normally(self):
        manager = _manager()
        with manager.acquire(timeout=None):
            pass

    def test_t2_zero_timeout_refuses_immediately_when_occupied(self):
        manager = _manager()
        holder_in = threading.Event()
        release = threading.Event()
        outcome = {}

        def holder():
            with manager.acquire():
                holder_in.set()
                release.wait(JOIN_TIMEOUT)

        t = threading.Thread(target=holder, name="holder")
        t.start()
        assert holder_in.wait(JOIN_TIMEOUT)
        try:
            with manager.acquire(timeout=0):
                outcome["r"] = "*** ADMITTED ***"
        except MutationLeaseError:
            outcome["r"] = "refused"
        release.set()
        _join_all([t])
        assert outcome["r"] == "refused"

    def test_t3_a_small_timeout_refuses_when_occupied(self):
        manager = _manager()
        holder_in = threading.Event()
        release = threading.Event()
        outcome = {}

        def holder():
            with manager.acquire():
                holder_in.set()
                release.wait(JOIN_TIMEOUT)

        t = threading.Thread(target=holder, name="holder")
        t.start()
        assert holder_in.wait(JOIN_TIMEOUT)
        began = time.monotonic()
        with pytest.raises(MutationLeaseError):
            with manager.acquire(timeout=0.05):
                outcome["r"] = "*** ADMITTED ***"
        elapsed = time.monotonic() - began
        release.set()
        _join_all([t])
        assert "r" not in outcome
        # Broad bound only: it must have waited, and not forever.
        assert elapsed < 5.0, elapsed

    def test_t4_a_timeout_does_not_alter_authority(self):
        authority = _authority()
        manager = MutationLeaseManager(authority=authority)
        holder_in = threading.Event()
        release = threading.Event()

        def holder():
            with manager.acquire():
                holder_in.set()
                release.wait(JOIN_TIMEOUT)

        t = threading.Thread(target=holder, name="holder")
        t.start()
        assert holder_in.wait(JOIN_TIMEOUT)
        with pytest.raises(MutationLeaseError):
            with manager.acquire(timeout=0):
                pass
        assert authority.state is MutationAuthorityState.ALLOWED
        release.set()
        _join_all([t])
        assert authority.snapshot().reason is None

    def test_t5_a_timed_out_waiter_does_not_become_the_owner(self):
        manager = _manager()
        holder_in = threading.Event()
        release = threading.Event()

        def holder():
            with manager.acquire():
                holder_in.set()
                release.wait(JOIN_TIMEOUT)

        t = threading.Thread(target=holder, name="holder")
        t.start()
        assert holder_in.wait(JOIN_TIMEOUT)
        with pytest.raises(MutationLeaseError):
            with manager.acquire(timeout=0):
                pass
        # Still owned by the holder, not by the thread that gave up.
        assert manager.active is True
        release.set()
        _join_all([t])
        assert manager.active is False

    def test_t6_the_manager_works_normally_after_a_timeout(self):
        manager = _manager()
        holder_in = threading.Event()
        release = threading.Event()

        def holder():
            with manager.acquire():
                holder_in.set()
                release.wait(JOIN_TIMEOUT)

        t = threading.Thread(target=holder, name="holder")
        t.start()
        assert holder_in.wait(JOIN_TIMEOUT)
        with pytest.raises(MutationLeaseError):
            with manager.acquire(timeout=0):
                pass
        release.set()
        _join_all([t])
        with manager.acquire():
            assert manager.active is True

    @pytest.mark.parametrize("bad", [-1, -0.001, float("inf"), float("nan")],
                             ids=["negative-int", "negative-float",
                                  "infinity", "nan"])
    def test_t7a_unusable_timeout_values_are_refused(self, bad):
        manager = _manager()
        with pytest.raises(ValueError):
            with manager.acquire(timeout=bad):
                pass

    @pytest.mark.parametrize("bad", [True, False, "1", b"1", object(), []],
                             ids=["true", "false", "str", "bytes",
                                  "object", "list"])
    def test_t7b_unusable_timeout_types_are_refused(self, bad):
        """
        `bool` is rejected explicitly: it is an `int` subclass, so
        `timeout=True` would silently mean "one second".
        """
        manager = _manager()
        with pytest.raises(TypeError):
            with manager.acquire(timeout=bad):
                pass

    def test_t7c_a_refused_timeout_never_admits_or_wedges(self):
        manager = _manager()
        with pytest.raises(TypeError):
            with manager.acquire(timeout="nope"):
                pass
        assert manager.active is False
        with manager.acquire():
            pass


# ===========================================================================
# RELEASE / MISUSE
# ===========================================================================

class TestReleaseAndMisuse:

    def test_20_an_exception_in_the_body_still_releases(self):
        manager = _manager()

        class _Boom(Exception):
            pass

        with pytest.raises(_Boom):
            with manager.acquire():
                raise _Boom()
        assert manager.active is False
        with manager.acquire():
            assert manager.active is True

    @pytest.mark.parametrize("exc", [KeyboardInterrupt, SystemExit,
                                     GeneratorExit, MemoryError],
                             ids=["kbint", "sysexit", "genexit", "memory"])
    def test_21_a_base_exception_in_the_body_still_releases(self, exc):
        """
        `BaseException` subclasses do not unwind through `except Exception`.
        The release lives in `finally`, so they must not leak the lock.
        """
        manager = _manager()
        with pytest.raises(exc):
            with manager.acquire():
                raise exc()
        assert manager.active is False
        with manager.acquire():
            pass

    def test_22_a_refused_acquisition_does_not_leak_the_lock(self):
        """
        The refusal path releases the execution lock before raising. If it
        did not, the SECOND attempt would hang instead of refusing.
        """
        _, manager = _revoked_pair()
        for _ in range(3):
            with pytest.raises(MutationHaltError):
                with manager.acquire(timeout=1.0):
                    pass
        assert manager.active is False

    def test_23_no_public_release_surface_exists(self):
        public = {m for m in dir(MutationLeaseManager)
                  if not m.startswith("_")}
        # PROPOSAL PR-1 (owner-authorized scratch expansion): exactly one
        # added operation, VALIDATION ONLY. Still no release/grant surface.
        assert public == {"authority", "active", "acquire",
                          "lease_matches"}, public
        for forbidden in ("release", "grant", "revoke", "restore", "reset",
                          "clear", "force", "override", "submit", "cancel",
                          "reconcile"):
            assert not hasattr(MutationLeaseManager, forbidden), forbidden

    def test_24_a_forged_lease_grants_nothing(self):
        """
        Admission is POSITIONAL. Holding or fabricating a `MutationLease`
        confers no capability, so a forged one cannot be presented for entry.
        """
        _, manager = _revoked_pair()
        forged = MutationLease(owner_ident=threading.get_ident(),
                               acquired_at=time.monotonic())
        assert not hasattr(forged, "release")
        for field in forged._fields:
            value = getattr(forged, field)
            assert not hasattr(value, "require_allowed")
            assert not hasattr(value, "acquire")
        with pytest.raises(MutationHaltError):
            with manager.acquire():
                pass

    def test_25_the_lease_is_immutable(self):
        manager = _manager()
        with manager.acquire() as lease:
            with pytest.raises(AttributeError):
                lease.owner_ident = 0
        assert lease._fields == ("owner_ident", "acquired_at")

    def test_26_the_lease_carries_no_capability(self):
        manager = _manager()
        with manager.acquire() as lease:
            for field in lease._fields:
                value = getattr(lease, field)
                assert isinstance(value, (int, float))
                assert value is not manager
                assert value is not manager.authority

    def test_27_a_lease_is_inert_after_its_block(self):
        manager = _manager()
        with manager.acquire() as lease:
            captured = lease
        assert manager.active is False
        assert captured.owner_ident == threading.get_ident()
        # Holding it does not keep or re-open anything.
        with manager.acquire():
            assert manager.active is True

    def test_28_the_owner_is_cleared_on_every_exit_path(self):
        manager = _manager()
        with manager.acquire():
            pass
        assert manager._owner_ident is None
        try:
            with manager.acquire():
                raise ValueError()
        except ValueError:
            pass
        assert manager._owner_ident is None


# ===========================================================================
# STRUCTURAL BOUNDARIES
# ===========================================================================

class TestBoundaries:

    def test_30_the_module_imports_only_stdlib_and_the_authority(self):
        tree = ast.parse(_source())
        modules = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                modules.update(a.name for a in node.names)
            elif isinstance(node, ast.ImportFrom):
                modules.add(node.module or "")
        project = {m for m in modules if m.startswith("core")}
        assert project == {"core.mutation_authority"}, project
        assert modules <= {"__future__", "threading", "time", "contextlib",
                           "typing", "core.mutation_authority"}, modules

    @pytest.mark.parametrize("forbidden", [
        "JournalSession", "MutationJournalWriter", "JournalState",
        "PreparedRecord", "TransitionRecord", "ReplayEligibility",
        "SubmissionPermitRegistry", "SubmissionPermit", "PermitState",
        "SubmissionBoundary", "OrderExecutor", "AlpacaClient",
        "TradingClient", "APIError", "requests", "httpx", "socket",
    ])
    def test_31_no_forbidden_dependency(self, forbidden):
        assert forbidden not in _code_only()

    @pytest.mark.parametrize("token", [
        "PREPARED", "ACKNOWLEDGED", "REJECTED", "AMBIGUOUS",
        "UNRESOLVED", "CLOSED", "LOOKUP_REPORTED_ABSENT",
    ])
    def test_32_no_journal_outcome_policy(self, token):
        """
        Outcome policy belongs to the wiring that can see a broker response.
        Docstrings may EXPLAIN it; code may not encode it.
        """
        assert token not in _code_only()

    @pytest.mark.parametrize("token", [
        "open(", "Path", "json", "pickle", "sqlite", "tempfile",
        "os.environ", "getenv", "shutil",
    ])
    def test_33_no_persistence_or_environment(self, token):
        assert token not in _code_only()

    def test_34_construct_and_use_writes_nothing_to_disk(self, tmp_path):
        import os
        before = sorted(os.listdir(tmp_path))
        cwd = os.getcwd()
        os.chdir(tmp_path)
        try:
            authority = _authority()
            manager = MutationLeaseManager(authority=authority)
            with manager.acquire():
                pass
            authority.revoke(reason="done")
            with pytest.raises(MutationHaltError):
                with manager.acquire():
                    pass
        finally:
            os.chdir(cwd)
        assert sorted(os.listdir(tmp_path)) == before

    @pytest.mark.parametrize("token", [
        "paper", "live", "dry_run", "ALPACA_PAPER", "LIVE_CONFIRMATION",
    ])
    def test_35_no_paper_or_live_policy(self, token):
        assert token not in _code_only()

    @pytest.mark.parametrize("token", [
        "get_account", "get_positions", "get_position", "get_orders",
        "get_open_orders", "get_order_history", "get_order_by_id",
        "lookup_order_by_client_order_id", "RWLock", "read_lock",
    ])
    def test_36_no_read_policy_is_encoded(self, token):
        """
        The lease does not know what a read is. Reads must keep working
        while authority is revoked -- that is when reconciliation needs them.
        """
        assert token not in _code_only()

    @pytest.mark.parametrize("token", [
        "submit", "cancel", "replace", "liquidate", "close_position",
        "close_all", "order", "position", "quote",
    ])
    def test_37_no_broker_operation_policy(self, token):
        assert token not in _code_only()

    def test_38_exactly_one_execution_lock_per_instance(self):
        code = _code_only()
        assert code.count("threading.Lock()") == 2, \
            "expected exactly the execution lock and the leaf owner lock"
        a, b = _manager(), _manager()
        assert a._execution_lock is not b._execution_lock
        assert a._owner_lock is not b._owner_lock

    def test_39_no_module_level_mutable_state(self):
        import core.mutation_lease as mod
        for name, value in vars(mod).items():
            if name.startswith("__"):
                continue
            assert not isinstance(value, (list, dict, set, bytearray)), name
            assert not isinstance(value, MutationLeaseManager), name
            assert not isinstance(value, MutationAuthority), name
            assert not isinstance(value, type(threading.Lock())), name

    def test_40_no_class_level_lock_or_state(self):
        assert "_execution_lock" not in vars(MutationLeaseManager)
        assert "_owner_lock" not in vars(MutationLeaseManager)
        assert "_owner_ident" not in vars(MutationLeaseManager)


# ===========================================================================
# ORDERING / SURFACE / CALLER CENSUS
# ===========================================================================

class TestOrderingAndSurface:

    def test_45_the_authority_check_follows_lock_acquisition(self):
        """
        THE LOAD-BEARING ORDER, PINNED STRUCTURALLY. Checking authority
        before acquiring the execution lock is exactly the race this module
        removes: a thread would wait holding a verdict formed before it
        waited.
        """
        tree = ast.parse(_source())
        fn = None
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name == "acquire":
                fn = node
        assert fn is not None

        acquires = [n.lineno for n in ast.walk(fn)
                    if isinstance(n, ast.Call)
                    and "_execution_lock.acquire" in ast.unparse(n.func)]
        checks = [n.lineno for n in ast.walk(fn)
                  if isinstance(n, ast.Call)
                  and "require_allowed" in ast.unparse(n.func)]
        assert acquires, "no execution-lock acquisition found"
        assert checks, "no authority check found"
        assert min(acquires) < min(checks), (
            "require_allowed() must be called AFTER the execution lock is "
            "acquired, never before")

    def test_46_the_release_is_in_a_finally(self):
        tree = ast.parse(_source())
        fn = [n for n in ast.walk(tree)
              if isinstance(n, ast.FunctionDef) and n.name == "acquire"][0]
        in_finally = []
        for node in ast.walk(fn):
            if isinstance(node, ast.Try):
                for stmt in node.finalbody:
                    if "_execution_lock.release" in ast.unparse(stmt):
                        in_finally.append(node.lineno)
        assert in_finally, "the execution lock must release in a finally"

    def test_47_the_owner_lock_is_never_held_across_a_blocking_call(self):
        """
        The owner lock is a LEAF. If an execution-lock acquisition ever
        appeared inside a `with self._owner_lock:` block, the two could form
        a cycle and deadlock.
        """
        tree = ast.parse(_source())
        for node in ast.walk(tree):
            if isinstance(node, ast.With):
                ctx = " ".join(ast.unparse(i.context_expr)
                               for i in node.items)
                if "_owner_lock" in ctx:
                    body = " ".join(ast.unparse(s) for s in node.body)
                    assert "_execution_lock" not in body, (
                        "execution lock acquired while holding the owner "
                        "lock -- that is a lock cycle")
                    assert "require_allowed" not in body

    def test_47a_the_execution_lock_is_released_exactly_once_per_path(self):
        """
        L13, CAUGHT STRUCTURALLY RATHER THAN BY LUCK.

        A mutant that appends a second, swallowed release --

            self._execution_lock.release()
            try:
                self._execution_lock.release()
            except RuntimeError:
                pass

        -- is almost always a no-op, because releasing an unlocked `Lock`
        raises. But if a waiter acquires between the two calls, the second
        frees a lock that waiter believes it holds, and two mutation bodies
        run at once. A stress test cannot be trusted to find that window: it
        is scheduler-dependent, and failing to reproduce it proves nothing.

        So the invariant is counted, not raced. Exactly TWO releases exist
        in `acquire`, on MUTUALLY EXCLUSIVE paths: one in the refusal
        handler, one in the cleanup `finally`. Any third -- nested inside
        either, or anywhere else -- fails here deterministically.
        """
        tree = ast.parse(_source())
        fn = [n for n in ast.walk(tree)
              if isinstance(n, ast.FunctionDef) and n.name == "acquire"][0]

        def releases(nodes):
            found = []
            for node in nodes:
                for inner in ast.walk(node):
                    if (isinstance(inner, ast.Call)
                            and "_execution_lock.release"
                            in ast.unparse(inner.func)):
                        found.append(inner.lineno)
            return found

        in_finally, in_handler = [], []
        for node in ast.walk(fn):
            if isinstance(node, ast.Try):
                in_finally += releases(node.finalbody)
                for handler in node.handlers:
                    in_handler += releases(handler.body)

        every = releases([fn])

        assert len(in_finally) == 1, (
            "expected exactly one execution-lock release in a finally, "
            "found %d at %s" % (len(in_finally), in_finally))
        assert len(in_handler) == 1, (
            "expected exactly one execution-lock release in the refusal "
            "handler, found %d at %s" % (len(in_handler), in_handler))
        assert len(every) == 2, (
            "expected exactly two execution-lock releases in acquire (one "
            "refusal, one cleanup), found %d at %s" % (len(every), every))
        assert sorted(in_finally + in_handler) == sorted(every), (
            "a release exists outside both the refusal handler and the "
            "cleanup finally: %s" % every)

    def test_47b_the_timeout_path_releases_nothing(self):
        """
        A TIMED-OUT WAITER NEVER OWNED THE LOCK, so it must not release one.
        Releasing there would free a lock held by the ACTIVE mutation and
        admit a second body -- the same defect as a double release, reached
        from the other direction.
        """
        tree = ast.parse(_source())
        fn = [n for n in ast.walk(tree)
              if isinstance(n, ast.FunctionDef) and n.name == "acquire"][0]

        guards = [n for n in ast.walk(fn)
                  if isinstance(n, ast.If)
                  and "admitted" in ast.unparse(n.test)
                  and "not" in ast.unparse(n.test)]
        assert guards, "no `if not admitted:` timeout guard found"
        for guard in guards:
            body = " ".join(ast.unparse(s) for s in guard.body)
            assert "_execution_lock.release" not in body, (
                "the timeout path releases a lock it never acquired")
            assert "MutationLeaseError" in body, (
                "the timeout path must refuse")

    def test_47c_no_helper_indirection_hides_a_release(self):
        """
        The cardinality count above reads `acquire` directly, so a release
        moved into a helper would escape it. Pinned: the module has exactly
        one place that releases the execution lock, and it is `acquire`.
        """
        tree = ast.parse(_source())
        owners = set()
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for inner in ast.walk(node):
                    if (isinstance(inner, ast.Call)
                            and "_execution_lock.release"
                            in ast.unparse(inner.func)):
                        owners.add(node.name)
        assert owners == {"acquire"}, (
            "the execution lock is released outside acquire: %s" % owners)

    def test_47d_the_owner_lock_is_released_only_by_its_with_blocks(self):
        """
        The leaf lock is used exclusively through `with`, so it cannot be
        left held by an early return or an exception. A bare
        `_owner_lock.acquire()` would reintroduce exactly that risk.
        """
        code = _code_only()
        assert "_owner_lock.acquire" not in code
        assert "_owner_lock.release" not in code
        assert code.count("with self._owner_lock") >= 3

    def test_48_public_surface_is_exactly_pinned(self):
        import core.mutation_lease as mod
        assert mod.__all__ == ["MutationLeaseError", "MutationLease",
                               "MutationLeaseManager"]
        public = {m for m in dir(MutationLeaseManager)
                  if not m.startswith("_")}
        # PROPOSAL PR-1: exact set plus an exact signature pin for the one
        # added validation operation (keyword-only `lease`, no default).
        assert public == {"authority", "active", "acquire", "lease_matches"}
        params = inspect.signature(
            MutationLeaseManager.lease_matches).parameters
        assert list(params) == ["self", "lease"]
        assert params["lease"].kind is inspect.Parameter.KEYWORD_ONLY
        assert params["lease"].default is inspect.Parameter.empty

    def test_49_the_constructor_signature_is_pinned(self):
        params = inspect.signature(MutationLeaseManager.__init__).parameters
        assert list(params) == ["self", "authority"]
        assert params["authority"].kind is inspect.Parameter.KEYWORD_ONLY
        assert params["authority"].default is inspect.Parameter.empty

    def test_50_acquire_takes_only_a_keyword_timeout(self):
        params = inspect.signature(MutationLeaseManager.acquire).parameters
        assert list(params) == ["self", "timeout"]
        assert params["timeout"].kind is inspect.Parameter.KEYWORD_ONLY
        assert params["timeout"].default is None

    def test_51_the_error_types_are_distinct_and_correctly_based(self):
        assert issubclass(MutationLeaseError, RuntimeError)
        assert not issubclass(MutationLeaseError, MutationHaltError)
        assert not issubclass(MutationHaltError, MutationLeaseError)

    #: The only production modules that may so much as NAME this module's
    #: types. `mutation_lease.py` defines them; `mutation_runtime.py` is the
    #: one reviewed composition root, which must name `MutationLeaseManager`
    #: to construct it and to annotate the field that holds it.
    LEASE_NAMING_MODULES = frozenset({"mutation_lease.py",
                                      tw.COMPOSITION_ROOT})

    #: The only production module that may CONSTRUCT a lease manager.
    LEASE_CONSTRUCTION_SITES = frozenset({tw.COMPOSITION_ROOT})

    def test_52_only_the_composition_root_names_the_lease(self):
        """
        NARROWED, NOT DELETED. The old rule was "no production module names
        these types at all", which is why it caught a bare type annotation
        as readily as a construction -- deliberate breadth, since naming a
        type is how a module starts depending on it. That breadth is kept;
        only the allowlist changed, from nothing to the one reviewed
        composition root. Every other production module, including every
        runtime owner, is still refused.

        THE NAME WALK MATCHES QUALIFIED FORMS. `_m.MutationLeaseManager`
        after `import core.mutation_lease as _m` is an `ast.Attribute`, and
        the previous walk checked `ast.Name` only -- so the aliased form was
        an open door through a test whose entire purpose was to close it.
        """
        targets = ("MutationLeaseManager", "MutationLeaseError",
                   "MutationLease")
        # PROPOSAL PR-2: d8_shutdown may name EXACTLY `MutationLeaseError`
        # (to map a lease refusal to the approved not-run reason) and
        # nothing else from this module; both allowlists stay pinned.
        d8 = frozenset(self.LEASE_NAMING_MODULES | {"d8_shutdown.py"})
        offenders = tw.offending_importers("mutation_lease", d8)
        offenders += tw.offending_references(
            self.LEASE_NAMING_MODULES, "MutationLeaseManager",
            "MutationLease")
        offenders += tw.offending_references(d8, "MutationLeaseError")
        assert sorted(offenders) == [], sorted(offenders)
        import pathlib as _p
        d8_src = _p.Path("core/d8_shutdown.py")
        named = tw.referenced_names(tw.parse(d8_src), "MutationLeaseManager",
                                    "MutationLease")
        assert named == [], named

    def test_53_only_the_composition_root_constructs_a_lease_manager(self):
        offenders = tw.offending_construction_sites(
            self.LEASE_CONSTRUCTION_SITES, "MutationLeaseManager")
        assert offenders == [], offenders

    def test_53a_the_lease_allowlists_are_pinned_by_value(self):
        """
        A WIDENED ALLOWLIST IS ITSELF THE REGRESSION. Replacing either exact
        name with a pattern would re-admit every module these two censuses
        refuse, and would do it by letting a new file grant itself the
        exemption.
        """
        assert self.LEASE_NAMING_MODULES == frozenset(
            {"mutation_lease.py", "mutation_runtime.py"}), \
            self.LEASE_NAMING_MODULES
        assert self.LEASE_CONSTRUCTION_SITES == frozenset(
            {"mutation_runtime.py"}), self.LEASE_CONSTRUCTION_SITES
        for entry in self.LEASE_NAMING_MODULES | self.LEASE_CONSTRUCTION_SITES:
            assert entry.endswith(".py")
            assert "*" not in entry and "?" not in entry, "no globbing"

    def test_54_mutation_authority_is_untouched_by_this_slice(self):
        """
        The lease composes the pushed primitive through its PUBLIC API only.
        Reaching for `_lock` or `_state` would couple to internals that the
        authority's own review deliberately left private.
        """
        code = _code_only()
        assert "_lock" not in code.replace("_execution_lock", "").replace(
            "_owner_lock", ""), "no private authority lock access"
        assert "._state" not in code
        assert "authority._" not in code


# ===========================================================================
# L1-L4  F17 AUTH-1: THE LEASE CONSUMES THE ADMISSION LATCH
# ===========================================================================

class _SimulatedInterrupt(BaseException):
    """Stands in for an asynchronous interrupt; NOT an `Exception`."""


class TestLeaseConsumesTheAdmissionLatch:
    """
    F17 AUTH-1. `MutationLeaseManager.acquire` admits only through
    `require_allowed`, so it must refuse as soon as `revoke` has stored the
    admission latch -- even when publication has not happened and even when
    the authority's own lock is held -- while a lease admitted BEFORE the
    latch still completes. Coordinated by `Event` and bounded joins only.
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
        assert authority.snapshot().state is MutationAuthorityState.ALLOWED

    def test_l1_latched_authority_refuses_acquire_without_its_lock(self):
        authority = _authority()
        manager = _manager(authority)
        self._latch_without_publication(authority)
        box = {}

        def contender():
            try:
                with manager.acquire(timeout=JOIN_TIMEOUT):
                    box["result"] = "admitted"
            except MutationHaltError:
                box["result"] = "refused"

        assert authority._lock.acquire(timeout=1)
        try:
            t = threading.Thread(target=contender, name="latched-contender")
            t.start()
            t.join(timeout=JOIN_TIMEOUT)
            finished = not t.is_alive()
        finally:
            authority._lock.release()
        _join_all([t])
        assert finished, "lease admission waited for the authority lock"
        assert box["result"] == "refused"
        assert manager.active is False

    def test_l2_a_lease_admitted_before_the_latch_completes(self):
        authority = _authority()
        manager = _manager(authority)
        inside, release, done = (threading.Event(), threading.Event(),
                                 threading.Event())
        sent = []

        def holder():
            with manager.acquire():
                inside.set()
                release.wait(JOIN_TIMEOUT)
                sent.append("holder-send")
            done.set()

        t = threading.Thread(target=holder, name="admitted-holder")
        t.start()
        assert inside.wait(JOIN_TIMEOUT)
        authority.revoke(reason="revoked while a lease is held")
        assert authority.state is MutationAuthorityState.REVOKED
        release.set()
        _join_all([t])
        assert done.is_set() and sent == ["holder-send"], (
            "an already-admitted lease must run to completion")
        with pytest.raises(MutationHaltError):
            with manager.acquire(timeout=JOIN_TIMEOUT):
                pass

    def test_l3_a_queued_waiter_is_refused_after_the_latch(self):
        authority = _authority()
        manager = _manager(authority)
        inside, release = threading.Event(), threading.Event()
        box = {}

        def holder():
            with manager.acquire():
                inside.set()
                release.wait(JOIN_TIMEOUT)

        def waiter():
            try:
                with manager.acquire(timeout=JOIN_TIMEOUT):
                    box["result"] = "admitted"
            except MutationHaltError:
                box["result"] = "refused"

        h = threading.Thread(target=holder, name="holder")
        h.start()
        assert inside.wait(JOIN_TIMEOUT)
        w = threading.Thread(target=waiter, name="queued-waiter")
        w.start()
        threading.Event().wait(0.05)
        authority.revoke(reason="revoked while a waiter is queued")
        release.set()
        _join_all([h, w])
        assert box["result"] == "refused"

    def test_l4_revoke_inside_a_held_lease_latches_without_deadlock(self):
        authority = _authority()
        manager = _manager(authority)
        box = {}

        def own_lease_revoker():
            with manager.acquire():
                authority.revoke(reason="holder revokes its own authority")
                box["state_inside"] = authority.state
            try:
                with manager.acquire(timeout=JOIN_TIMEOUT):
                    box["next"] = "admitted"
            except MutationHaltError:
                box["next"] = "refused"

        t = threading.Thread(target=own_lease_revoker, name="self-revoker")
        t.start()
        _join_all([t])
        assert box["state_inside"] is MutationAuthorityState.REVOKED
        assert box["next"] == "refused"
