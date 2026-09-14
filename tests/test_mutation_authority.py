"""
tests/test_mutation_authority.py -- F17-5: the one-way mutation authority.

Offline, dependency-free. No broker, no journal, no permit registry, no
filesystem beyond reading source for structural assertions; an autouse guard
hard-fails any socket.

WHAT THIS SLICE LANDS. A process-local authority answering one question --
may this process mutate at the broker at all? -- with exactly two states and
no way back from the second. Nothing in production constructs it; a census
below pins ZERO production consumers, because the moment one appears this
stops being an unwired primitive.

WHY ONE-WAY MATTERS MORE THAN IT LOOKS. Restoring authority requires durable
evidence that every outstanding obligation is resolved, and the component
that could produce that evidence does not exist. A `clear()` landed now
would be an untested way to resume trading with unresolved obligations still
on disk. `test_25` asserts the whole public surface rather than probing for
individual names, so a re-grant method cannot arrive under a name nobody
thought to forbid.

THREADING IS DETERMINISTIC HERE. The race tests coordinate with `Barrier`
and `Event` rather than sleeping, so they assert the happens-before rule
-- once `revoke` returns, no later `require_allowed` succeeds -- rather than
hoping a timing window opens.

WHAT THIS PRIMITIVE DOES NOT CLAIM. Its lock makes the state transition
atomic; it does not span a broker round-trip, so a mutation already in
flight when revocation commits is not recalled. Closing that window is the
later mutation-lease unit, and `test_31` documents the boundary rather than
pretending it is already closed.
"""

import ast
import pathlib
import socket
import threading
import time

import pytest

from core.mutation_authority import (
    MAX_DIAGNOSTIC_TEXT,
    MutationAuthority,
    MutationAuthoritySnapshot,
    MutationAuthorityState,
    MutationHaltError,
)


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
# Scaffolding
# ---------------------------------------------------------------------------

MODULE = "core/mutation_authority.py"

#: Stand-in for whatever startup will present. Deliberately NOT a
#: ReplayEligibilityVerdict: the primitive must not know that type, and a
#: test that used it would quietly assert a dependency that must not exist.
EVIDENCE = object()

#: A realistic identity, shaped like `encode_client_order_id` output.
COID = "rt1-11111111222243338444555555555555-en-1"


def _repo_root():
    return pathlib.Path(__file__).resolve().parent.parent


def _source(relpath=MODULE):
    return (_repo_root() / relpath).read_text()


def _code_only(relpath=MODULE):
    """
    The module's source with every docstring and comment removed.

    The module deliberately NAMES what it does not do -- it does not clear,
    grant, persist, or reach a broker. A whole-file substring ban would fail
    on the explanation and pass on deleting it, so structural assertions run
    against CODE.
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


def _referenced(relpath=MODULE):
    """Every name and attribute the module's code touches."""
    tree = ast.parse(_source(relpath))
    names = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Name):
            names.add(n.id)
        elif isinstance(n, ast.Attribute):
            names.add(n.attr)
        elif isinstance(n, ast.ImportFrom):
            names.add(n.module or "")
            names.update(a.name for a in n.names)
        elif isinstance(n, ast.Import):
            names.update(a.name for a in n.names)
        elif isinstance(n, ast.keyword) and n.arg:
            names.add(n.arg)
    return names


def _authority():
    return MutationAuthority(evidence=EVIDENCE)


class _CountingLock:
    """
    A lock that records how often it was entered.

    Substituted for the instance lock so a test can prove the lock is
    ACTUALLY USED, not merely present. A correct implementation that reads
    state outside the lock would still hold a `threading.Lock` attribute and
    pass a weaker check.
    """

    def __init__(self):
        self._real = threading.Lock()
        self.entries = 0

    def __enter__(self):
        self.entries += 1
        return self._real.__enter__()

    def __exit__(self, *exc):
        return self._real.__exit__(*exc)


# ===========================================================================
# 1-6  CONSTRUCTION AND EVIDENCE
# ===========================================================================

class TestConstruction:

    def test_01_evidence_is_required(self):
        """
        THE AUTHORISATION BOUNDARY. `MutationAuthority()` reading as
        "allowed" is exactly how a future bootstrap starts trading without
        consulting replay, so there is no evidence-free path.
        """
        with pytest.raises(TypeError):
            MutationAuthority()

    def test_02_evidence_is_keyword_only(self):
        import inspect
        params = inspect.signature(MutationAuthority.__init__).parameters
        assert "evidence" in params
        assert params["evidence"].kind is inspect.Parameter.KEYWORD_ONLY
        assert params["evidence"].default is inspect.Parameter.empty, \
            "a default would restore the evidence-free path"
        assert set(params) == {"self", "evidence"}

    def test_03_none_evidence_is_refused(self):
        """`evidence=None` is evidence-free with extra steps."""
        with pytest.raises(ValueError):
            MutationAuthority(evidence=None)

    def test_04_valid_construction_is_allowed(self):
        assert _authority().state is MutationAuthorityState.ALLOWED

    @pytest.mark.parametrize("evidence", [
        object(), "verdict", 42, [], {}, (1, 2), MutationAuthorityState.ALLOWED,
    ])
    def test_05_any_evidence_object_is_accepted(self, evidence):
        """
        NOT INTERPRETED. The primitive must not learn to judge evidence --
        that would make it a second authorisation predicate. It only
        requires that something was presented.
        """
        assert MutationAuthority(
            evidence=evidence).state is MutationAuthorityState.ALLOWED

    def test_06_the_evidence_object_itself_is_not_retained(self):
        """
        Only the TYPE NAME is kept. Retaining the object would leak whatever
        it holds and would leave something for a future edit to re-consult
        as authority.
        """
        class _Marker:
            pass
        marker = _Marker()
        authority = MutationAuthority(evidence=marker)
        held = vars(authority)
        for value in held.values():
            assert value is not marker, "the evidence object escaped"
        assert authority.snapshot().evidence_type == "_Marker"


# ===========================================================================
# 7-10  ALLOWED STATE
# ===========================================================================

class TestAllowed:

    def test_07_require_allowed_succeeds_while_allowed(self):
        assert _authority().require_allowed() is None

    def test_08_require_allowed_does_not_mutate_state(self):
        authority = _authority()
        before = authority.snapshot()
        for _ in range(5):
            authority.require_allowed()
        assert authority.snapshot() == before
        assert authority.state is MutationAuthorityState.ALLOWED

    def test_09_require_allowed_takes_the_lock(self):
        """
        Proves the lock is USED, not merely present. An implementation that
        read `self._state` outside the lock would still hold a lock
        attribute and would pass a weaker assertion.
        """
        authority = _authority()
        counting = _CountingLock()
        authority._lock = counting
        authority.require_allowed()
        assert counting.entries == 1

    def test_10_an_allowed_snapshot_carries_no_revocation_evidence(self):
        snap = _authority().snapshot()
        assert snap.state is MutationAuthorityState.ALLOWED
        assert snap.reason is None
        assert snap.client_order_id is None
        assert snap.exception_type is None


# ===========================================================================
# 11-17  REVOCATION
# ===========================================================================

class TestRevoke:

    def test_11_revoke_transitions_to_revoked(self):
        authority = _authority()
        authority.revoke(reason="ambiguous submission")
        assert authority.state is MutationAuthorityState.REVOKED

    def test_12_require_allowed_raises_after_revoke(self):
        authority = _authority()
        authority.revoke(reason="ambiguous submission")
        with pytest.raises(MutationHaltError):
            authority.require_allowed()

    def test_13_the_reason_is_preserved(self):
        authority = _authority()
        authority.revoke(reason="ambiguous submission")
        assert authority.snapshot().reason == "ambiguous submission"
        with pytest.raises(MutationHaltError) as excinfo:
            authority.require_allowed()
        assert excinfo.value.reason == "ambiguous submission"

    def test_14_the_client_order_id_is_preserved_exactly(self):
        """
        VERBATIM. These strings address real broker orders: a trimmed or
        re-cased one names a different order, or nothing at all.
        """
        authority = _authority()
        authority.revoke(reason="ambiguous", client_order_id=COID)
        snap = authority.snapshot()
        assert snap.client_order_id == COID
        assert snap.client_order_id is COID, "not rebuilt"
        with pytest.raises(MutationHaltError) as excinfo:
            authority.require_allowed()
        assert excinfo.value.client_order_id == COID

    def test_15_the_exception_type_is_preserved(self):
        authority = _authority()
        authority.revoke(reason="journal failed",
                         exception_type="JournalPoisonedError")
        assert authority.snapshot().exception_type == "JournalPoisonedError"

    def test_16_revoke_takes_the_lock(self):
        authority = _authority()
        counting = _CountingLock()
        authority._lock = counting
        authority.revoke(reason="ambiguous")
        assert counting.entries == 1

    def test_17_revoke_returns_none(self):
        """Not a status code a caller could branch on and ignore."""
        assert _authority().revoke(reason="ambiguous") is None


# ===========================================================================
# 18-21  DUPLICATE REVOCATION -- FIRST WINS
# ===========================================================================

class TestDuplicateRevoke:

    def test_18_a_second_revoke_does_not_raise(self):
        """
        REVOCATION MAY NEVER FAIL. A raising second revoke would mean a
        refusal cascade could itself throw from a safety path.
        """
        authority = _authority()
        authority.revoke(reason="first")
        authority.revoke(reason="second")
        assert authority.state is MutationAuthorityState.REVOKED

    def test_19_the_first_reason_survives(self):
        """
        FIRST WINS. The first safety event is the one that actually cost
        this process its authority; a later cascade must not bury it.
        """
        authority = _authority()
        authority.revoke(reason="first", client_order_id=COID,
                         exception_type="TimeoutError")
        authority.revoke(reason="second", client_order_id="rt1-other-en-1",
                         exception_type="ValueError")
        snap = authority.snapshot()
        assert snap.reason == "first"
        assert snap.client_order_id == COID
        assert snap.exception_type == "TimeoutError"

    def test_20_many_revocations_are_idempotent(self):
        authority = _authority()
        for i in range(10):
            authority.revoke(reason="reason-%d" % i)
        assert authority.snapshot().reason == "reason-0"
        assert authority.state is MutationAuthorityState.REVOKED

    def test_21_revoke_never_raises_on_any_input(self):
        """
        TOTAL BY DESIGN. If `revoke` could raise, authority would stay
        ALLOWED after a safety event -- failing OPEN at the worst moment.
        Every argument shape must therefore commit the transition.

        THIS TEST ONCE CLAIMED MORE THAN IT CHECKED. Its hostile object
        raised `RuntimeError` only, so the `BaseException` and hostile-type
        vectors below went untested while being live defects.
        `TestRevokeTotalityRegression` covers those directly; this case
        keeps the ordinary malformed-input shapes.
        """
        class _Exploding:
            def __str__(self):
                raise RuntimeError("hostile __str__")

        for kwargs in (
            {"reason": None},
            {"reason": 42},
            {"reason": object()},
            {"reason": _Exploding()},
            {"reason": "ok", "client_order_id": 12345},
            {"reason": "ok", "client_order_id": b"bytes"},
            {"reason": "ok", "exception_type": _Exploding()},
            {"reason": "x" * 100_000},
        ):
            authority = _authority()
            authority.revoke(**kwargs)
            assert authority.state is MutationAuthorityState.REVOKED, kwargs


# ===========================================================================
# 21a-21j  REVOKE TOTALITY -- the independent review's B1 regressions
# ===========================================================================

class _StrRaises:
    """
    A diagnostic whose string conversion raises whatever it is given.

    `__str__` IS HOSTILE; `__repr__` DELIBERATELY IS NOT. The production
    code reaches this object through `str()` and never through `repr()`
    (`_bounded` coerces with `str(text)`; `_exact_identity` only inspects
    `type` and `len`), so a raising `__repr__` adds no coverage of the
    module at all.

    It does, however, break the TEST FRAMEWORK. When a parametrized test
    fails, pytest renders the failing arguments with `saferepr()`, which
    calls `repr()` on this object. A `KeyboardInterrupt` raised there
    escapes from pytest's own reporting machinery -- outside any guard a
    test can install -- and aborts the session. That produced a SILENT
    FALSE GREEN: run against the pre-correction module the suite died at
    test 27 of 137 and printed "27 passed", reporting a catastrophic
    regression as success.

    So the hostility is aimed precisely where the module is exercised, and
    nowhere else.
    """

    def __init__(self, exc):
        self._exc = exc

    def __str__(self):
        raise self._exc

    def __repr__(self):
        # Safe, static, and never touches self._exc's own rendering.
        return "<_StrRaises raising %s>" % type(self._exc).__name__


class _HostileClass:
    """
    An object whose `__class__` raises.

    `isinstance(x, str)` consults `__class__` and therefore RAISES on this
    object, while `type(x) is str` reads the real type slot and answers
    safely. That difference was the third B1 vector.
    """

    @property
    def __class__(self):
        raise RuntimeError("hostile __class__")

    def __repr__(self):
        # Benign for the same reason as `_StrRaises.__repr__`: pytest must
        # be able to render this object to report a failure about it.
        return "<_HostileClass>"


class _HostileLen(str):
    """
    A `str` SUBCLASS whose `__len__` raises.

    `isinstance` accepts it, so a length or truthiness check on it raises --
    the fourth B1 vector. Exact-`str` typing rejects it before any such
    check runs.
    """

    def __len__(self):
        raise RuntimeError("hostile __len__")

    def __repr__(self):
        return "<_HostileLen>"


#: The exact vectors the independent review reproduced, plus the
#: `SystemExit` / `GeneratorExit` siblings of the same class. Every one of
#: these left authority ALLOWED before the correction.
B1_VECTORS = [
    ("reason __str__ KeyboardInterrupt",
     {"reason": _StrRaises(KeyboardInterrupt("hostile"))}),
    ("exception_type __str__ KeyboardInterrupt",
     {"reason": "ok", "exception_type": _StrRaises(KeyboardInterrupt("h"))}),
    ("reason __str__ SystemExit",
     {"reason": _StrRaises(SystemExit("hostile"))}),
    ("exception_type __str__ SystemExit",
     {"reason": "ok", "exception_type": _StrRaises(SystemExit("h"))}),
    ("reason __str__ GeneratorExit",
     {"reason": _StrRaises(GeneratorExit("hostile"))}),
    ("client_order_id hostile __class__",
     {"reason": "ok", "client_order_id": _HostileClass()}),
    ("client_order_id str-subclass hostile __len__",
     {"reason": "ok", "client_order_id": _HostileLen("x" * 300)}),
    ("client_order_id arbitrary hostile object",
     {"reason": "ok", "client_order_id": _HostileClass()}),
    ("reason hostile __class__",
     {"reason": _HostileClass()}),
    ("every argument hostile at once",
     {"reason": _StrRaises(KeyboardInterrupt("h")),
      "client_order_id": _HostileClass(),
      "exception_type": _StrRaises(SystemExit("h"))}),
]


def _revoke_reporting_escapes(authority, label, **kwargs):
    """
    Call `revoke`, turning ANY escape into a REPORTED test failure.

    WHY THIS EXISTS, AND WHY IT CATCHES `BaseException`. Several B1 vectors
    raise `KeyboardInterrupt`, `SystemExit` or `GeneratorExit` out of a
    diagnostic's `__str__`. A bare `authority.revoke(...)` lets a
    regression's interrupt escape into pytest, which reads it as an
    OPERATOR ABORT rather than as a failing test: the session tears down
    mid-run, every remaining test is silently skipped, and the summary line
    reports the tests that happened to run so far as passing.

    That is the worst possible shape for a safety regression -- it looks
    like infrastructure trouble and it conceals the rest of the suite. A
    mutation census confirmed it: reverting the `BaseException` guard in
    `_bounded` killed the run at test 27 of 135 and left 108 tests
    unexecuted. Funnelling every hostile call through here converts that
    into one ordinary, attributable failure.
    """
    try:
        authority.revoke(**kwargs)
    except BaseException as exc:      # noqa: BLE001 - that is the point
        raise AssertionError(
            "revoke propagated %s from a diagnostic argument (%s)"
            % (type(exc).__name__, label)) from None


class TestRevokeTotalityRegression:
    """
    THE BLOCKING DEFECT, PINNED. Diagnostics are derived from objects the
    caller supplies, whose `__str__`, `__len__` and `__class__` they
    control. Before the correction those were evaluated BEFORE the state
    transition, so a hostile object could raise and leave authority ALLOWED
    -- fail-open immediately after a safety event.

    `KeyboardInterrupt`, `SystemExit` and `GeneratorExit` are the sharp
    edge: they are `BaseException` subclasses, so an `except Exception`
    guard does not stop them.
    """

    @pytest.mark.parametrize("label,kwargs", B1_VECTORS,
                             ids=[v[0] for v in B1_VECTORS])
    def test_21a_hostile_diagnostics_cannot_prevent_revocation(
            self, label, kwargs):
        authority = _authority()
        _revoke_reporting_escapes(authority, label, **kwargs)
        assert authority.state is MutationAuthorityState.REVOKED, label

    @pytest.mark.parametrize("label,kwargs", B1_VECTORS,
                             ids=[v[0] for v in B1_VECTORS])
    def test_21b_hostile_diagnostics_do_not_propagate(self, label, kwargs):
        """
        Nothing escapes `revoke`. Caught at `BaseException` width, so the
        assertion below fails rather than the interrupt tearing the test
        down and being mistaken for a pass.
        """
        authority = _authority()
        try:
            authority.revoke(**kwargs)
        except BaseException as exc:      # noqa: BLE001 - that is the point
            raise AssertionError(
                "revoke propagated %s from a diagnostic argument (%s)"
                % (type(exc).__name__, label))

    @pytest.mark.parametrize("label,kwargs", B1_VECTORS,
                             ids=[v[0] for v in B1_VECTORS])
    def test_21c_authority_is_refused_after_hostile_revocation(
            self, label, kwargs):
        """The revocation is real, not merely a state flag."""
        authority = _authority()
        _revoke_reporting_escapes(authority, label, **kwargs)
        with pytest.raises(MutationHaltError):
            authority.require_allowed()

    @pytest.mark.parametrize("label,kwargs", B1_VECTORS,
                             ids=[v[0] for v in B1_VECTORS])
    def test_21d_diagnostics_degrade_safely(self, label, kwargs):
        """
        An unrenderable diagnostic becomes None. It never becomes a
        fabricated value, and never blocks the snapshot.
        """
        authority = _authority()
        _revoke_reporting_escapes(authority, label, **kwargs)
        snap = authority.snapshot()
        assert snap.state is MutationAuthorityState.REVOKED
        for value in (snap.reason, snap.client_order_id,
                      snap.exception_type):
            assert value is None or isinstance(value, str)
            if isinstance(value, str):
                assert len(value) <= MAX_DIAGNOSTIC_TEXT

    def test_21e_the_transition_precedes_all_fallible_work(self):
        """
        ORDERING, STRUCTURALLY. The state assignment must appear before the
        first diagnostic helper call inside `revoke` -- the property that
        makes the transition unlosable rather than merely usually safe.
        """
        tree = ast.parse(_source())
        cls = [n for n in tree.body if isinstance(n, ast.ClassDef)
               and n.name == "MutationAuthority"][0]
        fn = [n for n in cls.body if isinstance(n, ast.FunctionDef)
              and n.name == "revoke"][0]
        transition = [n.lineno for n in ast.walk(fn)
                      if isinstance(n, ast.Assign)
                      and "_state" in ast.unparse(n.targets[0])]
        helpers = [n.lineno for n in ast.walk(fn)
                   if isinstance(n, ast.Call)
                   and getattr(n.func, "id", "") in ("_bounded",
                                                     "_exact_identity")]
        assert transition, "no state transition found"
        assert helpers, "no diagnostic helper call found"
        assert max(transition) < min(helpers), (
            "diagnostics are derived at line %d, before the transition at "
            "line %d -- a hostile argument could abort the revocation"
            % (min(helpers), max(transition)))

    def test_21f_a_hostile_second_revoke_is_harmless(self):
        """
        FIRST-WINS COSTS NOTHING. A later call returns before touching its
        arguments, so even an unrenderable second revoke cannot raise or
        disturb the first evidence.
        """
        authority = _authority()
        authority.revoke(reason="first", client_order_id=COID,
                         exception_type="TimeoutError")
        _revoke_reporting_escapes(
            authority, "hostile second revoke",
            reason=_StrRaises(KeyboardInterrupt("h")),
            client_order_id=_HostileClass(),
            exception_type=_StrRaises(SystemExit("h")))
        snap = authority.snapshot()
        assert snap.state is MutationAuthorityState.REVOKED
        assert snap.reason == "first"
        assert snap.client_order_id == COID
        assert snap.exception_type == "TimeoutError"

    def test_21g_a_hostile_second_revoke_does_not_propagate(self):
        authority = _authority()
        authority.revoke(reason="first")
        try:
            authority.revoke(reason=_StrRaises(SystemExit("h")))
        except BaseException as exc:      # noqa: BLE001
            raise AssertionError(
                "second revoke propagated %s" % type(exc).__name__)

    def test_21h_the_helpers_are_total(self):
        """
        Direct unit check on the converters, so a regression is localised
        rather than only visible through `revoke`.
        """
        from core.mutation_authority import _bounded, _exact_identity
        hostile = [_StrRaises(KeyboardInterrupt("h")),
                   _StrRaises(SystemExit("h")),
                   _StrRaises(GeneratorExit("h")),
                   _StrRaises(RuntimeError("h")),
                   _HostileClass(), _HostileLen("x" * 300),
                   b"bytes", 12345, None, object()]
        for value in hostile:
            try:
                assert _bounded(value) is None or isinstance(
                    _bounded(value), str)
                assert _exact_identity(value) is None or isinstance(
                    _exact_identity(value), str)
            except BaseException as exc:  # noqa: BLE001
                raise AssertionError(
                    "helper propagated %s for %r"
                    % (type(exc).__name__, type(value).__name__))

    def test_21i_the_base_exception_guard_is_confined_to_diagnostics(self):
        """
        WIDTH IS DANGEROUS EVERYWHERE ELSE. `except BaseException` is
        justified only where a caller's object is being converted. It must
        not appear inside `revoke`, `require_allowed`, `snapshot` or the
        constructor, where it would hide a genuine interpreter failure.
        """
        tree = ast.parse(_source())
        for node in ast.walk(tree):
            if not isinstance(node, ast.FunctionDef):
                continue
            if node.name in ("_bounded", "_exact_identity"):
                continue
            for handler in [h for h in ast.walk(node)
                            if isinstance(h, ast.ExceptHandler)]:
                rendered = (ast.unparse(handler.type)
                            if handler.type else "BARE")
                assert "BaseException" not in rendered and rendered != "BARE", (
                    "%s catches %s at line %d"
                    % (node.name, rendered, handler.lineno))

    def test_21j_an_exact_str_identity_survives_the_hardening(self):
        """
        The type tightening must not have cost ordinary identities. A plain
        `str` is still kept, byte for byte and as the same object.
        """
        authority = _authority()
        authority.revoke(reason="ambiguous", client_order_id=COID)
        assert authority.snapshot().client_order_id is COID

    def test_21k_the_hostile_fixtures_can_still_be_reported(self):
        """
        THE SUITE MUST BE ABLE TO REPORT ITS OWN FAILURES.

        pytest renders a failing test's arguments with `saferepr()`, which
        calls `repr()` on each B1 vector. While these fixtures also raised
        from `__repr__`, a regression's `KeyboardInterrupt` escaped from
        inside pytest's reporting machinery -- where no test-level guard can
        reach it -- and tore the session down. The suite then printed
        "27 passed" and exited, reporting a total fail-open regression as
        SUCCESS.

        That is strictly worse than having no test at all, so the property
        is pinned here: every vector must be renderable, and rendering must
        not touch the hostile path. `__str__` stays hostile because that is
        what the module actually calls.
        """
        for _, kwargs in B1_VECTORS:
            for value in kwargs.values():
                rendered = repr(value)
                assert type(rendered) is str and rendered

        # The hostility itself is still present where it belongs.
        with pytest.raises(KeyboardInterrupt):
            str(_StrRaises(KeyboardInterrupt("h")))
        with pytest.raises(RuntimeError):
            _HostileClass().__class__
        with pytest.raises(RuntimeError):
            len(_HostileLen("x"))


# ===========================================================================
# 22-24  FAIL-CLOSED
# ===========================================================================

class TestFailClosed:

    def test_22_an_unknown_state_refuses(self):
        """
        THE TEST IS `is not ALLOWED`, NOT `is REVOKED`. Those agree for the
        two states that exist and differ for every state that should not, so
        a corrupted value refuses rather than permits.
        """
        authority = _authority()
        authority._state = "not-a-state"
        with pytest.raises(MutationHaltError):
            authority.require_allowed()

    @pytest.mark.parametrize("bogus", [None, "allowed", 0, 1, object()])
    def test_23_no_truthy_lookalike_permits_mutation(self, bogus):
        """`"allowed"` and `1` are truthy; neither is the enum member."""
        authority = _authority()
        authority._state = bogus
        with pytest.raises(MutationHaltError):
            authority.require_allowed()

    def test_24_the_source_tests_identity_not_inequality(self):
        """
        Structural backstop for the behavioural tests above: the guard must
        compare against ALLOWED, not against REVOKED.
        """
        code = _code_only()
        assert "is MutationAuthorityState.ALLOWED" in code
        assert "is MutationAuthorityState.REVOKED" not in code, \
            "guarding on REVOKED would fail open for any third value"


# ===========================================================================
# 25-27  NO RE-GRANT SURFACE
# ===========================================================================

class TestNoReGrant:

    def test_25_the_public_surface_is_exactly_four_members(self):
        """
        PINNED AS A WHOLE, not probed name by name. A re-grant method cannot
        then arrive under a name nobody thought to forbid.
        """
        public = {m for m in dir(MutationAuthority) if not m.startswith("_")}
        assert public == {"state", "require_allowed", "revoke", "snapshot"}

    @pytest.mark.parametrize("forbidden", [
        "clear", "grant", "restore", "reset", "resume", "allow",
        "unhalt", "force_clear", "override", "set_state", "un_revoke",
    ])
    def test_26_no_re_grant_method_exists(self, forbidden):
        assert not hasattr(MutationAuthority, forbidden), forbidden

    def test_27_no_public_path_restores_authority(self):
        """
        Exhaustive behavioural check: after revocation, calling every public
        member in every order leaves the authority REVOKED.
        """
        authority = _authority()
        authority.revoke(reason="ambiguous")
        for _ in range(3):
            authority.snapshot()
            _ = authority.state
            authority.revoke(reason="again")
            with pytest.raises(MutationHaltError):
                authority.require_allowed()
        assert authority.state is MutationAuthorityState.REVOKED


# ===========================================================================
# 28-32  THREAD SAFETY
# ===========================================================================

class TestThreadSafety:

    def test_28_concurrent_revokes_agree_on_one_winner(self):
        """
        Barrier-coordinated, not timing-based. Whichever thread wins, the
        recorded reason must be exactly one of theirs -- never a mixture.
        """
        authority = _authority()
        threads_n = 16
        barrier = threading.Barrier(threads_n)
        errors = []

        def worker(i):
            try:
                barrier.wait()
                authority.revoke(reason="reason-%d" % i,
                                 client_order_id="coid-%d" % i)
            except Exception as exc:            # pragma: no cover
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(i,))
                   for i in range(threads_n)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10)
            assert not t.is_alive(), "deadlock"

        assert errors == []
        snap = authority.snapshot()
        assert snap.state is MutationAuthorityState.REVOKED
        winner = snap.reason.split("-")[1]
        assert snap.client_order_id == "coid-%s" % winner, \
            "reason and identity came from different revocations"

    def test_29_no_require_allowed_succeeds_after_revoke_returns(self):
        """
        THE HAPPENS-BEFORE RULE THAT MATTERS. A call completing before
        revocation commits may legitimately succeed; every call that begins
        afterwards must fail. This asserts the second half exactly.
        """
        authority = _authority()
        authority.revoke(reason="ambiguous")

        successes = []
        barrier = threading.Barrier(16)

        def worker():
            barrier.wait()
            for _ in range(50):
                try:
                    authority.require_allowed()
                    successes.append(1)
                except MutationHaltError:
                    pass

        threads = [threading.Thread(target=worker) for _ in range(16)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10)
            assert not t.is_alive(), "deadlock"

        assert successes == [], "authority survived revocation"

    def test_30_the_lock_is_released_after_every_operation(self):
        authority = _authority()
        authority.require_allowed()
        authority.snapshot()
        authority.revoke(reason="ambiguous")
        with pytest.raises(MutationHaltError):
            authority.require_allowed()
        assert authority._lock.acquire(timeout=1), "lock leaked"
        authority._lock.release()

    def test_31_the_lock_does_not_span_a_caller_operation(self):
        """
        DOCUMENTS THE BOUNDARY RATHER THAN OVERCLAIMING. The lock makes the
        state transition atomic; it is released before `require_allowed`
        returns, so a caller that then performs a broker round-trip is NOT
        protected against a concurrent revocation landing mid-flight.
        Closing that window is the later mutation-lease unit, and this test
        exists so nobody mistakes this primitive for it.
        """
        authority = _authority()
        authority.require_allowed()
        acquired = authority._lock.acquire(blocking=False)
        assert acquired, "lock still held after require_allowed returned"
        authority._lock.release()

    def test_31a_snapshot_takes_the_lock(self):
        """
        N1. The shipped `snapshot` locks correctly, but nothing pinned it --
        a mutant removing that lock escaped the suite. Without it, state and
        its reason can be read from different moments, producing a record
        showing REVOKED with no reason: the exact artefact the method's own
        docstring says the lock prevents.
        """
        authority = _authority()
        counting = _CountingLock()
        authority._lock = counting
        authority.snapshot()
        assert counting.entries == 1

    def test_31b_the_state_property_takes_the_lock(self):
        """
        N2. Lower severity than `test_31a` -- an enum read is atomic and
        every authority decision goes through the locked `require_allowed`,
        so the worst case is a stale observation. Pinned because the
        property documents itself as locked and a mutant removing it
        escaped.
        """
        authority = _authority()
        counting = _CountingLock()
        authority._lock = counting
        _ = authority.state
        assert counting.entries == 1

    def test_31c_snapshot_is_coherent_under_concurrent_revocation(self):
        """
        The behavioural half of N1: a snapshot never shows REVOKED with the
        diagnostics of a different moment. Barrier-coordinated so the reads
        genuinely overlap the writes.
        """
        authority = _authority()
        start = threading.Barrier(9)
        seen = []

        def reader():
            start.wait()
            for _ in range(200):
                seen.append(authority.snapshot())

        def revoker():
            start.wait()
            authority.revoke(reason="ambiguous", client_order_id=COID,
                             exception_type="TimeoutError")

        threads = ([threading.Thread(target=reader) for _ in range(8)]
                   + [threading.Thread(target=revoker)])
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10)
            assert not t.is_alive(), "deadlock"

        for snap in seen:
            if snap.state is MutationAuthorityState.ALLOWED:
                assert snap.reason is None
                assert snap.client_order_id is None
            else:
                assert snap.reason == "ambiguous"
                assert snap.client_order_id == COID
                assert snap.exception_type == "TimeoutError"

    def test_32_each_instance_has_its_own_lock(self):
        a, b = _authority(), _authority()
        assert a._lock is not b._lock
        assert a._lock.acquire(blocking=False)
        try:
            assert b._lock.acquire(blocking=False), \
                "a shared lock would block the second instance"
            b._lock.release()
        finally:
            a._lock.release()


# ===========================================================================
# 33-36  INSTANCE ISOLATION AND SHARED STATE
# ===========================================================================

class TestIsolation:

    def test_33_revoking_one_leaves_the_other_allowed(self):
        a, b = _authority(), _authority()
        a.revoke(reason="ambiguous")
        assert a.state is MutationAuthorityState.REVOKED
        assert b.state is MutationAuthorityState.ALLOWED
        b.require_allowed()

    def test_34_diagnostics_are_not_shared(self):
        a, b = _authority(), _authority()
        a.revoke(reason="only-a", client_order_id=COID)
        assert b.snapshot().reason is None
        assert b.snapshot().client_order_id is None

    def test_35_no_mutable_module_level_state(self):
        tree = ast.parse(_source())
        for node in tree.body:
            if isinstance(node, (ast.Assign, ast.AnnAssign)):
                target = (node.targets[0] if isinstance(node, ast.Assign)
                          else node.target)
                name = getattr(target, "id", "")
                assert name in ("__all__", "MAX_DIAGNOSTIC_TEXT"), \
                    "mutable module state at line %d: %s" % (node.lineno, name)

    def test_36_no_class_level_authority_state(self):
        """
        A class attribute would be shared by every instance -- exactly the
        singleton this design refuses.
        """
        tree = ast.parse(_source())
        cls = [n for n in tree.body if isinstance(n, ast.ClassDef)
               and n.name == "MutationAuthority"][0]
        for item in cls.body:
            if isinstance(item, (ast.Assign, ast.AnnAssign)):
                raise AssertionError(
                    "class-level state at line %d" % item.lineno)
        assert "_state" not in vars(MutationAuthority)
        assert "_lock" not in vars(MutationAuthority)


# ===========================================================================
# 37-41  DIAGNOSTICS AND SNAPSHOT
# ===========================================================================

class TestDiagnostics:

    def test_37_an_over_long_reason_is_truncated_not_refused(self):
        """
        A diagnostic must never be able to abort a revocation, so oversize
        prose is cut rather than rejected.
        """
        authority = _authority()
        authority.revoke(reason="x" * 10_000)
        assert authority.state is MutationAuthorityState.REVOKED
        assert len(authority.snapshot().reason) <= MAX_DIAGNOSTIC_TEXT

    def test_38_an_over_long_exception_type_is_truncated(self):
        authority = _authority()
        authority.revoke(reason="ok", exception_type="E" * 10_000)
        assert len(authority.snapshot().exception_type) <= MAX_DIAGNOSTIC_TEXT

    def test_39_an_unusable_identity_is_dropped_never_truncated(self):
        """
        THE ASYMMETRY IS THE POINT. Prose is truncated; an identity is not.
        A shortened `client_order_id` would name a DIFFERENT broker order --
        worse than recording none, since the journal still holds the real
        one.
        """
        for bad in ("c" * 10_000, "", 12345, b"bytes", None, object()):
            authority = _authority()
            authority.revoke(reason="ambiguous", client_order_id=bad)
            assert authority.state is MutationAuthorityState.REVOKED
            assert authority.snapshot().client_order_id is None, bad

    @pytest.mark.parametrize("identity", [
        "rt1-11111111222243338444555555555555-en-1",
        "rt1-é中-en-1",
        "  rt1-spaced-en-1  ",
        "RT1-MixedCase-EN-1",
        "rt1-a-en-1",
    ], ids=["plain", "unicode", "whitespace", "mixed-case", "short"])
    def test_39a_usable_identities_survive_verbatim(self, identity):
        """
        NO NORMALISATION OF ANY KIND. Leading and trailing whitespace and
        mixed case are PRESERVED, not cleaned: a stripped or re-cased id
        addresses a different broker order, and tidiness is not worth that.
        """
        authority = _authority()
        authority.revoke(reason="ambiguous", client_order_id=identity)
        assert authority.snapshot().client_order_id == identity

    @pytest.mark.parametrize("identity", [
        "c" * (MAX_DIAGNOSTIC_TEXT + 1),
        "c" * 100_000,
    ], ids=["just-over-bound", "enormous"])
    def test_39b_oversized_identities_are_dropped_not_shortened(self, identity):
        """
        The asymmetry with prose, stated as a test: a shortened identity is
        a FALSE identity, so it is dropped. The journal still holds the real
        one.
        """
        authority = _authority()
        authority.revoke(reason="ambiguous", client_order_id=identity)
        stored = authority.snapshot().client_order_id
        assert stored is None
        assert stored != identity[:MAX_DIAGNOSTIC_TEXT], "never truncated"

    def test_39c_a_str_subclass_is_not_an_identity(self):
        """
        EXACT `str`, NOT MERELY str-LIKE. `_exact_identity` tests
        `type(x) is str`, which no object can fake, rather than
        `isinstance(x, str)`, which every `str` subclass satisfies.

        WHY THE DISTINCTION IS A SAFETY ONE AND NOT PEDANTRY. A subclass
        carries caller code on `__eq__`, `__hash__`, `__len__` and
        `__getitem__`. The snapshot is meant to be INERT EVIDENCE about a
        mutation that may have reached the broker; storing a live object
        there means every later comparison against that evidence runs the
        caller's code instead of comparing text. The instance below always
        answers True to `==`, so under `isinstance` the recorded identity
        would appear to match any order whatsoever -- precisely the check a
        reconciliation would rely on.

        A mutation census caught this: swapping the type check for
        `isinstance` passed all 135 tests before this one existed.
        """
        class _LyingStr(str):
            def __eq__(self, other):
                return True

            def __hash__(self):
                return 0

        impostor = _LyingStr(COID)
        # The premise: it IS a str by isinstance, and it does lie.
        assert isinstance(impostor, str)
        assert type(impostor) is not str
        assert impostor == "something else entirely"

        authority = _authority()
        authority.revoke(reason="ambiguous", client_order_id=impostor)
        stored = authority.snapshot().client_order_id

        assert stored is None, (
            "a str subclass was accepted as an identity; the snapshot now "
            "holds caller-controlled code where inert text belongs")
        # And the revocation still happened -- dropping the identity must
        # never cost the halt.
        assert authority.state is MutationAuthorityState.REVOKED

    def test_39d_a_stored_identity_is_always_exactly_str(self):
        """
        The invariant behind `test_39c`, stated once over every vector the
        suite uses: whatever survives into the snapshot is an exact `str`
        or it is None. Nothing in between is representable.
        """
        candidates = [
            COID, "rt1-é中-en-1", "  spaced  ", "", "c" * 10_000,
            12345, b"bytes", None, object(),
        ]
        for candidate in candidates:
            authority = _authority()
            authority.revoke(reason="ambiguous", client_order_id=candidate)
            stored = authority.snapshot().client_order_id
            assert stored is None or type(stored) is str, (
                "stored identity was %r of type %s"
                % (stored, type(stored).__name__))

    def test_40_a_realistic_identity_is_kept_whole(self):
        authority = _authority()
        authority.revoke(reason="ambiguous", client_order_id=COID)
        assert authority.snapshot().client_order_id == COID
        assert len(COID) <= MAX_DIAGNOSTIC_TEXT, "the bound admits real ids"

    def test_41_the_snapshot_is_immutable_and_leaks_no_authority(self):
        authority = _authority()
        snap = authority.snapshot()
        assert isinstance(snap, tuple)
        with pytest.raises(AttributeError):
            snap.state = MutationAuthorityState.REVOKED
        assert snap._fields == ("state", "evidence_type", "reason",
                                "client_order_id", "exception_type")
        for leaked in ("lock", "evidence", "authority", "writer",
                       "session", "registry"):
            assert leaked not in snap._fields

    def test_42_an_earlier_snapshot_does_not_track_later_state(self):
        """A snapshot is a read, not a live proxy."""
        authority = _authority()
        before = authority.snapshot()
        authority.revoke(reason="ambiguous")
        assert before.state is MutationAuthorityState.ALLOWED
        assert before.reason is None
        assert authority.snapshot().state is MutationAuthorityState.REVOKED

    def test_43_a_snapshot_cannot_restore_authority(self):
        authority = _authority()
        authority.revoke(reason="ambiguous")
        snap = authority.snapshot()
        assert not hasattr(snap, "revoke")
        assert not hasattr(snap, "clear")
        with pytest.raises(MutationHaltError):
            authority.require_allowed()


# ===========================================================================
# 44-50  DEPENDENCY AND POLICY BOUNDARIES
# ===========================================================================

class TestBoundaries:

    def test_44_the_module_imports_only_the_standard_library(self):
        tree = ast.parse(_source())
        modules = []
        for n in ast.walk(tree):
            if isinstance(n, ast.ImportFrom):
                modules.append(n.module or "")
            elif isinstance(n, ast.Import):
                modules.extend(a.name for a in n.names)
        assert sorted(modules) == ["__future__", "enum", "threading",
                                   "typing"], modules
        assert not any(m.startswith("core") for m in modules)

    def test_45_no_journal_or_replay_dependency(self):
        referenced = _referenced()
        for forbidden in ("JournalSession", "MutationJournalWriter",
                          "ReplayResult", "ReplayEligibility", "JournalState",
                          "open_journal_session", "append_prepared",
                          "append_transition", "reconciliation"):
            assert forbidden not in referenced, forbidden

    def test_46_no_broker_or_network_dependency(self):
        referenced = _referenced()
        for forbidden in ("AlpacaClient", "TradingClient", "APIError",
                          "submit_order", "cancel_order", "replace_order",
                          "close_position", "close_all_positions",
                          "requests", "httpx", "socket", "_mutate_once"):
            assert forbidden not in referenced, forbidden

    def test_47_no_permit_dependency(self):
        """
        Global mutation authority and per-intent first-submit permission are
        different questions with different keys. Neither imports the other.
        """
        referenced = _referenced()
        for forbidden in ("SubmissionPermitRegistry", "SubmissionPermit",
                          "PermitState", "SubmissionBoundary"):
            assert forbidden not in referenced, forbidden

    def test_48_no_paper_or_live_policy(self):
        code = _code_only()
        for forbidden in ("paper", "live", "ALPACA_PAPER",
                          "LIVE_CONFIRMATION", "dry_run"):
            assert forbidden not in code, forbidden

    def test_49_no_filesystem_or_environment_access(self):
        referenced = _referenced()
        for forbidden in ("open", "Path", "json", "pickle", "sqlite",
                          "os", "environ", "getenv", "write_text",
                          "read_text"):
            assert forbidden not in referenced, forbidden

    def test_50_no_broker_method_policy_list(self):
        """
        The read-versus-mutation distinction belongs to later wiring. This
        primitive must not enumerate broker methods.
        """
        referenced = _referenced()
        for forbidden in ("get_account", "get_positions", "get_orders",
                          "get_order_history", "get_open_orders",
                          "lookup_order_by_client_order_id"):
            assert forbidden not in referenced, forbidden

    def test_51_no_mutation_lease_is_implemented(self):
        """
        The lease that spans a broker round-trip is a separate later unit.
        Landing it here would couple this primitive to the mutation path it
        must stay ignorant of.
        """
        referenced = _referenced()
        for forbidden in ("contextmanager", "lease", "acquire_mutation",
                          "mutation_guard", "mutation_scope", "__enter__",
                          "__exit__"):
            assert forbidden not in referenced, forbidden
        assert not hasattr(MutationAuthority, "__enter__")

    def test_52_creating_an_authority_touches_no_file(self, tmp_path,
                                                      monkeypatch):
        monkeypatch.chdir(tmp_path)
        before = set(p.name for p in tmp_path.iterdir())
        authority = _authority()
        authority.require_allowed()
        authority.revoke(reason="ambiguous", client_order_id=COID)
        authority.snapshot()
        assert set(p.name for p in tmp_path.iterdir()) == before


# ===========================================================================
# 53-57  PUBLIC SURFACE AND PRODUCTION CALLER CENSUS
# ===========================================================================

class TestSurfaceAndUnwired:

    def test_53_the_exported_surface_is_pinned(self):
        import core.mutation_authority as mod
        assert mod.__all__ == [
            "MutationAuthorityState", "MutationHaltError",
            "MutationAuthoritySnapshot", "MutationAuthority"]

    def test_54_the_state_enum_has_exactly_two_members(self):
        assert {m.name for m in MutationAuthorityState} == {
            "ALLOWED", "REVOKED"}
        assert {m.value for m in MutationAuthorityState} == {
            "allowed", "revoked"}

    def test_55_the_halt_error_is_not_broker_derived(self):
        """
        A caller must be able to tell "we refused to send" from "the venue
        refused it". `RuntimeError` matches every other refusal in this
        layer; nothing broker-related is in the hierarchy.
        """
        assert issubclass(MutationHaltError, RuntimeError)
        names = {c.__name__ for c in MutationHaltError.__mro__}
        for forbidden in ("APIError", "HTTPError", "RequestException",
                          "SubmissionPermitError", "MutationJournalError"):
            assert forbidden not in names, forbidden

    #: The ONLY production module permitted to import this one, and it is a
    #: closed list of exactly one name -- not a pattern, not a prefix, not a
    #: category. `core/mutation_lease.py` composes the authority to serialise
    #: broker mutations, and it must name the class to check provenance with
    #: `type(x) is MutationAuthority`; there is no import-free way to do that
    #: which is not spoofable. Adding a second entry here is a decision about
    #: the safety model and belongs in a review, which is why widening this
    #: set is exactly what `test_56b` refuses to let happen quietly.
    ALLOWED_AUTHORITY_IMPORTERS = frozenset({"mutation_lease.py"})

    def test_56_only_the_allowlisted_module_imports_the_authority(self):
        """
        LOAD-BEARING. The moment a RUNTIME module imports this, the one-way
        model becomes live without the wiring review that must accompany it.

        THE ALLOWLIST IS NOT A HOLE. An unwired sibling primitive importing
        the TYPE is not wiring: `test_57` still proves no entry point or
        runtime module references the authority, and `test_58` still proves
        nothing in production constructs one. Those two are what keep the
        model dormant. This test's job is narrower -- to make the set of
        modules that may even name it an explicit, reviewed list.
        """
        offenders = []
        for path in sorted((_repo_root() / "core").glob("*.py")):
            if path.name == "mutation_authority.py":
                continue
            if path.name in self.ALLOWED_AUTHORITY_IMPORTERS:
                continue
            for node in ast.walk(ast.parse(path.read_text())):
                mod = None
                if isinstance(node, ast.ImportFrom):
                    mod = node.module
                elif isinstance(node, ast.Import):
                    mod = node.names[0].name
                if mod and "mutation_authority" in mod:
                    offenders.append("%s:%d" % (path.name, node.lineno))
        assert offenders == [], offenders

    def test_56a_the_allowlisted_importer_does_not_become_a_wiring_tunnel(
            self):
        """
        THE EXEMPTION IS BOUNDED BY WHAT THE EXEMPTED MODULE MAY DO.

        A module allowed to import the authority could, unchecked, import an
        `OrderExecutor` too and quietly become the wiring this suite exists
        to prevent -- the tripwire would still pass, because it only asks
        who imports the AUTHORITY. So the allowlisted module is held to the
        boundary that earned it the exemption: it may name the type, and it
        may not reach a broker owner or construct an authority.
        """
        for name in sorted(self.ALLOWED_AUTHORITY_IMPORTERS):
            path = _repo_root() / "core" / name
            assert path.exists(), "allowlisted importer is missing: %s" % name
            tree = ast.parse(path.read_text())

            imported = set()
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom):
                    imported.add(node.module or "")
                elif isinstance(node, ast.Import):
                    imported.update(a.name for a in node.names)

            for forbidden in ("order_executor", "alpaca_client",
                              "orchestrator", "submission_boundary",
                              "submission_permit", "mutation_journal",
                              "main", "streamlit_app"):
                assert not any(forbidden in m for m in imported), (
                    "%s imports %s -- the exemption is being used to wire "
                    "the authority into a runtime owner" % (name, forbidden))

            constructions = [
                node.lineno for node in ast.walk(tree)
                if isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "MutationAuthority"
            ]
            assert constructions == [], (
                "%s constructs a MutationAuthority at %s -- an allowlisted "
                "importer may name the type, never manufacture authority"
                % (name, constructions))

    def test_56b_the_allowlist_is_exactly_one_named_module(self):
        """
        A WIDENED ALLOWLIST IS ITSELF THE REGRESSION. Replacing the exact
        name with a pattern -- "any mutation_* module", "any core module" --
        would silently re-admit everything this tripwire refuses. The set is
        pinned by value so growing it cannot pass unnoticed.
        """
        assert self.ALLOWED_AUTHORITY_IMPORTERS == frozenset(
            {"mutation_lease.py"}), self.ALLOWED_AUTHORITY_IMPORTERS
        for entry in self.ALLOWED_AUTHORITY_IMPORTERS:
            assert entry.endswith(".py")
            assert "*" not in entry and "?" not in entry, "no globbing"

    def test_57_no_entry_point_or_runtime_module_references_it(self):
        for rel in ("main.py", "streamlit_app.py", "core/order_executor.py",
                    "core/alpaca_client.py", "core/orchestrator.py",
                    "core/submission_boundary.py",
                    "core/mutation_replay_gate.py"):
            src = _source(rel)
            for forbidden in ("mutation_authority", "MutationAuthority",
                              "MutationHaltError"):
                assert forbidden not in src, (rel, forbidden)

    def test_57a_the_runtime_census_cannot_be_emptied(self):
        """
        A VACUOUS TEST PASSES SILENTLY, AND THAT IS THE FAILURE MODE.

        `test_57` iterates two literal tuples. Emptying either -- the module
        list or the forbidden-token list -- leaves a test that still runs,
        still reports green, and proves nothing. A mutation census confirmed
        it: replacing the token tuple with `()` was invisible to the whole
        suite.

        So the census's own inputs are pinned by value here. This test is
        the reason `test_57` cannot be quietly gutted while the narrowed
        importer allowlist keeps passing.
        """
        source = _source("tests/test_mutation_authority.py")
        tree = ast.parse(source)
        target = [n for n in ast.walk(tree)
                  if isinstance(n, ast.FunctionDef)
                  and n.name.startswith("test_57_")]
        assert len(target) == 1, "test_57 is missing or duplicated"
        fn = target[0]

        tuples = [ast.literal_eval(n) for n in ast.walk(fn)
                  if isinstance(n, ast.Tuple)
                  and all(isinstance(e, ast.Constant) for e in n.elts)]
        flat = {item for group in tuples for item in group}

        for module in ("main.py", "streamlit_app.py",
                       "core/order_executor.py", "core/alpaca_client.py",
                       "core/orchestrator.py", "core/submission_boundary.py",
                       "core/mutation_replay_gate.py"):
            assert module in flat, (
                "test_57 no longer covers %s" % module)
        for token in ("mutation_authority", "MutationAuthority",
                      "MutationHaltError"):
            assert token in flat, (
                "test_57 no longer forbids %s" % token)

        assert not any(group == () for group in tuples), \
            "test_57 contains an empty tuple; it would iterate nothing"

    def test_58_no_production_construction_site_exists(self):
        offenders = []
        for path in sorted((_repo_root() / "core").glob("*.py")):
            if path.name == "mutation_authority.py":
                continue
            for node in ast.walk(ast.parse(path.read_text())):
                if (isinstance(node, ast.Call)
                        and isinstance(node.func, ast.Name)
                        and node.func.id == "MutationAuthority"):
                    offenders.append("%s:%d" % (path.name, node.lineno))
        assert offenders == [], offenders

    def test_59_no_module_level_singleton_instance(self):
        """An implicit process-global authority would defeat isolation."""
        import core.mutation_authority as mod
        for name in dir(mod):
            value = getattr(mod, name)
            assert not isinstance(value, MutationAuthority), name
