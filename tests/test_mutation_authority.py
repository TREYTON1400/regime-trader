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
from tests import f17_tripwire as tw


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


def _orchestrator_code_outside_backup_revoke(src):
    """
    G2-L C3 (OWNER-AUTHORIZED, ONE PINNED SITE). The D8 lifecycle keeps its
    approved backup revocation on an unproven shutdown closure in EXACTLY
    one method, `Orchestrator._ensure_revoked`, which may reach the runtime's
    authority ONLY as `getattr(runtime, 'mutation_authority', None)` and may
    revoke it exactly once. It imports no authority type, names no
    `MutationHaltError`, and stores no authority on the orchestrator.
    The site is validated here and removed; the REST of the module is
    returned for the unchanged general census in `test_57`. Any second
    site anywhere -- or a second reference inside the pinned method --
    therefore fails.
    """
    tree = ast.parse(src)
    klass = [n for n in tree.body if isinstance(n, ast.ClassDef)
             and n.name == "Orchestrator"]
    assert len(klass) == 1, "Orchestrator class missing or duplicated"
    sites = [f for f in klass[0].body if isinstance(f, ast.FunctionDef)
             and f.name == "_ensure_revoked"]
    assert len(sites) == 1, "the pinned revoke site is missing or duplicated"
    fn = sites[0]
    body = list(fn.body)
    if (body and isinstance(body[0], ast.Expr)
            and isinstance(body[0].value, ast.Constant)
            and isinstance(body[0].value.value, str)):
        body = body[1:]
    fn_code = "\n".join(ast.unparse(s) for s in body)
    assert fn_code.count("mutation_authority") == 1, fn_code
    assert "getattr(runtime, 'mutation_authority', None)" in fn_code
    assert fn_code.count(".revoke(") == 1, fn_code
    for forbidden in ("MutationAuthority", "MutationHaltError", "import",
                      "self._authority", "self.authority",
                      "self.mutation_authority", "lease_manager"):
        assert forbidden not in fn_code, forbidden
    for node in ast.walk(fn):
        if isinstance(node, (ast.Assign, ast.AugAssign, ast.AnnAssign)):
            targets = (node.targets if isinstance(node, ast.Assign)
                       else [node.target])
            for t in targets:
                assert not (isinstance(t, ast.Attribute)
                            and isinstance(t.value, ast.Name)
                            and t.value.id == "self"), ast.unparse(t)
    klass[0].body.remove(fn)
    return tw.code_only(ast.unparse(tree))


def _strip_docstring(fn):
    """
    One function's source with its docstring removed.

    THE SAME HAZARD, TWICE OVER. These meta-tests prove a guard still DOES
    something by looking for matcher names in its source -- and the guard's
    own docstring explains what it does, naming those same matchers. An
    unparse that keeps the docstring therefore reports green over a body
    that has been emptied. That happened once already in this layer; a
    later review found the pattern had crept back into `test_74b`. It is
    stripped in one place now so it cannot creep back a third time.
    """
    stripped = ast.FunctionDef(
        name=fn.name, args=fn.args, decorator_list=[], returns=None,
        body=list(fn.body), type_comment=None)
    first = stripped.body[0] if stripped.body else None
    if (isinstance(first, ast.Expr)
            and isinstance(first.value, ast.Constant)
            and isinstance(first.value.value, str)):
        stripped.body.pop(0)
    return ast.unparse(ast.fix_missing_locations(stripped))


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

    #: CATEGORY A-ADJACENT: may NAME the type, may never manufacture one.
    #: `core/mutation_lease.py` composes serialisation AROUND an injected
    #: authority, and it must name the class to check provenance with
    #: `type(x) is MutationAuthority` -- there is no import-free way to do
    #: that which is not spoofable. Its permissions stop there, and
    #: `test_56a` is what holds them there.
    AUTHORITY_TYPE_ONLY_IMPORTERS = frozenset({"mutation_lease.py"})

    #: CATEGORY B: the ONE reviewed unwired composition root, which may both
    #: name the type and construct one, because assembling the safety stack
    #: is the whole of its job. Kept as a SEPARATE set rather than folded
    #: into the one above, because merging them would silently hand
    #: `mutation_lease.py` the right to manufacture authority -- the exact
    #: permission `test_56a` exists to deny it.
    AUTHORITY_COMPOSITION_IMPORTERS = frozenset({tw.COMPOSITION_ROOT})

    #: CATEGORY C (owner-approved, FULL D8 row 37): the shutdown coordinator.
    #: Kept SEPARATE from the type-only set (whose test_56a rules and
    #: by-value pin are unchanged) with its OWN exact rules in test_56:
    #: names exactly {MutationAuthorityState, MutationHaltError}, never
    #: constructs or revokes, and touches `.authority` only through
    #: `require_allowed()` and `state`.
    AUTHORITY_D8_IMPORTERS = frozenset({"d8_shutdown.py"})

    #: Production modules that may CONSTRUCT a `MutationAuthority`. Exactly
    #: the composition root, and nothing else -- narrower than deleting the
    #: census, not wider.
    AUTHORITY_CONSTRUCTION_SITES = frozenset({tw.COMPOSITION_ROOT})

    def test_56_only_the_allowlisted_module_imports_the_authority(self):
        """
        LOAD-BEARING. The moment a RUNTIME module imports this, the one-way
        model becomes live without the wiring review that must accompany it.

        THE ALLOWLIST IS NOT A HOLE, AND IT IS NOW TWO CATEGORIES. An
        unwired sibling primitive naming the TYPE is not wiring, and neither
        is the reviewed composition root assembling the stack: `test_57`
        still proves no entry point or runtime module references the
        authority, `test_58` still proves only the composition root may
        construct one, and the composition-root tests below still prove
        nothing calls IT. Those are what keep the model dormant. This test's
        job is narrower -- to make the set of modules that may even name it
        an explicit, reviewed list.

        THE IMPORT WALK MATCHES ALIASES. `import core.mutation_authority as
        _m` names the module just as much as `from core.mutation_authority
        import ...` does, and the previous walk read only `node.names[0]`
        for the `Import` form, so a second alias on one line was invisible.
        """
        allowed = (self.AUTHORITY_TYPE_ONLY_IMPORTERS
                   | self.AUTHORITY_COMPOSITION_IMPORTERS
                   | self.AUTHORITY_D8_IMPORTERS
                   | {"mutation_authority.py"})
        assert tw.offending_importers("mutation_authority", allowed) == []
        # CATEGORY C rules, exercised on the real module (no extra
        # authority access, no construction, no revocation).
        assert self.AUTHORITY_D8_IMPORTERS == frozenset({"d8_shutdown.py"})
        assert not (self.AUTHORITY_D8_IMPORTERS & (
            self.AUTHORITY_TYPE_ONLY_IMPORTERS
            | self.AUTHORITY_COMPOSITION_IMPORTERS))
        tree = ast.parse((_repo_root() / "core" / "d8_shutdown.py").read_text())
        names = {a.name for n in ast.walk(tree)
                 if isinstance(n, ast.ImportFrom)
                 and n.module == "core.mutation_authority" for a in n.names}
        assert names == {"MutationAuthorityState", "MutationHaltError"}, names
        assert not [n for n in ast.walk(tree) if isinstance(n, ast.Import)
                    and any("mutation_authority" in a.name for a in n.names)]
        assert tw.construction_sites(tree, "MutationAuthority") == []
        called = {n.func.attr for n in ast.walk(tree) if isinstance(n, ast.Call)
                  and isinstance(n.func, ast.Attribute)}
        assert not called & {"revoke", "restore", "grant", "reset",
                             "_publish_revocation"}, called
        access = {n.attr for n in ast.walk(tree)
                  if isinstance(n, ast.Attribute)
                  and ast.unparse(n.value).endswith(".authority")}
        assert access == {"require_allowed", "state"}, access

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

        THIS APPLIES TO THE TYPE-ONLY SET ONLY, AND DELIBERATELY SO. The
        composition root's whole purpose is to import the boundary and the
        permit registry and to construct an authority, so holding it to
        these rules would forbid the architecture that was reviewed. It is
        held to its OWN, stricter-in-other-directions contract in
        `TestCompositionRoot` below -- no broker, no journal bootstrap, no
        network, and zero callers.
        """
        for name in sorted(self.AUTHORITY_TYPE_ONLY_IMPORTERS):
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
                              "mutation_runtime",
                              "main", "streamlit_app"):
                assert not any(forbidden in m for m in imported), (
                    "%s imports %s -- the exemption is being used to wire "
                    "the authority into a runtime owner" % (name, forbidden))

            constructions = tw.construction_sites(tree, "MutationAuthority")
            assert constructions == [], (
                "%s constructs a MutationAuthority at %s -- a type-only "
                "importer may name the type, never manufacture authority"
                % (name, constructions))

    def test_56b_the_allowlist_is_exactly_one_named_module_per_category(self):
        """
        A WIDENED ALLOWLIST IS ITSELF THE REGRESSION. Replacing an exact
        name with a pattern -- "any mutation_* module", "any core module",
        "anything ending in _runtime.py" -- would silently re-admit
        everything these tripwires refuse, and would do it by letting a NEW
        file grant itself the exemption. Both sets are pinned by value, and
        their disjointness is pinned too: merging them is how the type-only
        importer would quietly acquire the right to construct.
        """
        assert self.AUTHORITY_TYPE_ONLY_IMPORTERS == frozenset(
            {"mutation_lease.py"}), self.AUTHORITY_TYPE_ONLY_IMPORTERS
        assert self.AUTHORITY_COMPOSITION_IMPORTERS == frozenset(
            {"mutation_runtime.py"}), self.AUTHORITY_COMPOSITION_IMPORTERS
        assert self.AUTHORITY_CONSTRUCTION_SITES == frozenset(
            {"mutation_runtime.py"}), self.AUTHORITY_CONSTRUCTION_SITES
        assert not (self.AUTHORITY_TYPE_ONLY_IMPORTERS
                    & self.AUTHORITY_COMPOSITION_IMPORTERS), (
            "a module cannot be both type-only and a composition root")
        for entry in (self.AUTHORITY_TYPE_ONLY_IMPORTERS
                      | self.AUTHORITY_COMPOSITION_IMPORTERS
                      | self.AUTHORITY_CONSTRUCTION_SITES):
            assert entry.endswith(".py")
            assert "*" not in entry and "?" not in entry, "no globbing"

    def test_57_no_entry_point_or_runtime_module_references_it(self):
        for rel in ("main.py", "streamlit_app.py", "core/order_executor.py",
                    "core/alpaca_client.py", "core/orchestrator.py",
                    "core/submission_boundary.py",
                    "core/mutation_replay_gate.py"):
            code = tw.code_only(_source(rel))
            if rel == "core/orchestrator.py":
                # G2-L C3: the one owner-authorized backup-revoke site is
                # validated and excluded; the general census below then
                # applies, unchanged, to every other line of the module.
                code = _orchestrator_code_outside_backup_revoke(_source(rel))
            if rel == tw.PROTECTED_SUBMIT_OWNER_REL:
                # F17-6. THE ONE MODULE THAT MAY REACH AN AUTHORITY, AND ONLY
                # THROUGH THE LEASE MANAGER THAT SERIALISES AGAINST IT.
                # Revocation must happen inside the lease body, so the owner
                # of the protected send necessarily revokes. What it must not
                # do is hold its own reference: a second one could drift from
                # the authority the manager re-checks after admission, and a
                # revoke against the wrong object would release a waiter into
                # a mutation nothing permits.
                assert "lease_manager.authority.revoke(" in code, rel
                for forbidden in ("mutation_authority", "MutationAuthority",
                                  "MutationHaltError",
                                  "self._authority", "authority ="):
                    assert forbidden not in code, (rel, forbidden)
                continue
            for forbidden in ("mutation_authority", "MutationAuthority",
                              "MutationHaltError"):
                assert forbidden not in code, (rel, forbidden)

    def test_57b_the_backup_revoke_exception_is_exactly_one_site(self):
        """
        G2-L C3 NEGATIVE CONTROLS. The pinned exception must not widen: an
        authority reference anywhere else in the orchestrator, a second one
        inside the pinned method, a stored authority, or an authority type
        import is each REJECTED.
        """
        src = _source("core/orchestrator.py")
        forbidden = ("mutation_authority", "MutationAuthority",
                     "MutationHaltError")
        real = _orchestrator_code_outside_backup_revoke(src)
        assert not any(t in real for t in forbidden)

        anchor_def = "    def _ensure_revoked(self, record: dict) -> None:\n"
        anchor_get = 'getattr(runtime, "mutation_authority", None))'
        anchor_rt = '        runtime = self.__dict__.get("_mutation_runtime")\n'
        assert src.count(anchor_def) == 1 and src.count(anchor_get) == 1

        # (a) an extra authority-access site in ANOTHER method
        extra = src.replace(anchor_def,
                            "    def _extra_site(self):\n"
                            "        rt = self.__dict__.get('_mutation_runtime')\n"
                            "        return getattr(rt, 'mutation_authority')\n\n"
                            + anchor_def)
        code = _orchestrator_code_outside_backup_revoke(extra)
        assert "mutation_authority" in code      # => test_57 rejects it

        # (b) a second reference inside the pinned method
        second = src.replace(anchor_get, anchor_get[:-1]
                             + ' or getattr(runtime, "mutation_authority",'
                             ' None))')
        with pytest.raises(AssertionError):
            _orchestrator_code_outside_backup_revoke(second)

        # (c)/(d) a stored authority, or an authority type import, inside it
        start = src.index(anchor_def)
        at = src.index(anchor_rt, start) + len(anchor_rt)
        for injected in ("        self._authority = None\n",
                         "        from core.mutation_authority import "
                         "MutationAuthority\n"):
            bad = src[:at] + injected + src[at:]
            with pytest.raises(AssertionError):
                _orchestrator_code_outside_backup_revoke(bad)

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

    def test_58_only_the_composition_root_constructs_an_authority(self):
        """
        NARROWED, NOT DELETED. The old rule was "nowhere in production", and
        the new one is "exactly `core/mutation_runtime.py`, and nowhere
        else". That is a stronger statement than removing the census would
        have been: every runtime module this suite has ever guarded is still
        guarded, and the one module now permitted to construct is held to
        `TestCompositionRoot`'s contract and proved to have no callers.

        THE CALL WALK MATCHES QUALIFIED FORMS. `_m.MutationAuthority(...)`
        after `import core.mutation_authority as _m` is an `ast.Attribute`,
        not an `ast.Name`, and the previous walk saw only the latter -- so
        two lines of perfectly ordinary Python would have manufactured
        authority anywhere in `core/` while this test reported green.
        """
        offenders = tw.offending_construction_sites(
            self.AUTHORITY_CONSTRUCTION_SITES, "MutationAuthority")
        assert offenders == [], offenders

    def test_59_no_module_level_singleton_instance(self):
        """An implicit process-global authority would defeat isolation."""
        import core.mutation_authority as mod
        for name in dir(mod):
            value = getattr(mod, name)
            assert not isinstance(value, MutationAuthority), name


# ===========================================================================
# 60-73  THE UNWIRED COMPOSITION ROOT
# ===========================================================================

class TestCompositionRoot:
    """
    What `core/mutation_runtime.py` may be, and what must still be true of
    everything around it.

    THE CATEGORY IS NEW; THE GUARANTEE IS NOT. Before this model existed,
    dormancy was proved by "no core module composes these primitives". That
    sentence is now false by design, so it is replaced -- not dropped -- by
    a pair of stronger ones: exactly one reviewed module composes them, and
    NOTHING CALLS THAT MODULE. `test_68` and `test_69` are that replacement,
    and they are the load-bearing tests in this class. If either ever went
    vacuous, the composition root would have become wiring while every other
    test in this file still reported green.

    THE CONTRACT IS TWO-SIDED. The tests above bound what may reach IN to
    the composition root (only it may construct an authority). The tests
    here bound what it may reach OUT to: no broker, no network, no journal
    bootstrap, no filesystem creation, no mode policy. Permission to
    assemble the safety stack is not permission to acquire its inputs.

    ABSENT IS NOT GREEN. The module does not exist yet, so the tests that
    inspect it SKIP rather than pass -- a pass would be a claim about a file
    that was never read. The policy those tests will apply is pinned by
    value in `test_73`, which does not depend on the file existing, so the
    model cannot be quietly emptied during the interval.
    """

    #: The complete project import surface. An EXACT dotted set, not a
    #: substring rule: `"mutation_journal" in "core.mutation_journal_
    #: session"` is true, and those are two primitives with two different
    #: permissions -- holding a session type is not authority to open one.
    #:
    #: THE CANCELLATION PAIR JOINED IT WHEN THE ROOT BEGAN BUILDING THEM,
    #: and they are admitted for the same reason the submission pair is:
    #: the composition root's whole job is to own one registry and one
    #: boundary per mutation kind. Admitting them grants nothing to any
    #: other module -- `FORBIDDEN_PROJECT_MODULES` below still names every
    #: broker-facing and wiring module individually, and the cancellation
    #: boundary still has no production caller.
    #:
    #: THE LIQUIDATION AUTHORISER JOINED IT IN CIRCUIT-BREAKER L2-C, on the
    #: same terms: the root owns one per runtime, built over its own session
    #: and lease manager iff authority exists. It reaches no venue and has
    #: no production caller; `tests/test_liquidation_permit.py` pins that.
    #:
    #: THE LIQUIDATION BOUNDARY AND ITS LIFECYCLE GATE JOINED IN L2-D2B: the
    #: root owns one gate always and one boundary iff authority exists and
    #: the bootstrap bound an adapter. No production module calls
    #: `execute`; `tests/test_liquidation_boundary.py` pins that.
    ALLOWED_PROJECT_IMPORTS = frozenset({
        "core.cancel_boundary",
        "core.cancel_permit",
        # FULL D8: the composition root builds the shutdown coordinator.
        "core.d8_shutdown",
        "core.liquidation_boundary",
        "core.liquidation_permit",
        "core.mutation_authority",
        "core.mutation_journal_session",
        "core.mutation_lease",
        "core.mutation_replay_gate",
        "core.submission_boundary",
        "core.submission_permit",
    })

    #: Named individually as well, so emptying the allowed set above cannot
    #: silently admit these. The two rules overlap on purpose.
    FORBIDDEN_PROJECT_MODULES = (
        "alpaca_client", "order_executor", "orchestrator", "market_data",
        "risk_manager", "strategy", "position_tracker", "config",
        "mutation_journal", "mutation_journal_replay",
    )

    #: Transport. The composition root assembles objects; it never speaks.
    FORBIDDEN_TOP_LEVEL_IMPORTS = (
        "requests", "httpx", "socket", "urllib", "urllib3", "http",
        "alpaca", "alpaca_trade_api", "websockets", "aiohttp", "ssl",
    )

    #: Journal BOOTSTRAP, which is a separate authority slice. Receiving an
    #: open `JournalSession` must never imply the right to obtain one.
    FORBIDDEN_JOURNAL_APIS = (
        "open_journal_session", "default_journal_path", "resolve_paths",
        "resume_journal", "MutationJournalWriter",
    )

    #: Broker surface, by name. None of these may be so much as mentioned.
    FORBIDDEN_BROKER_OPS = (
        "AlpacaClient", "TradingClient", "submit_order", "cancel_order",
        "cancel_order_by_id", "cancel_orders", "replace_order",
        "replace_order_by_id", "close_position", "close_all_positions",
        "get_account", "account_identity",
        "lookup_order_by_client_order_id",
    )

    #: Mode and environment policy, which the injected journal already
    #: carries in its own header fingerprint.
    FORBIDDEN_MODE_POLICY = (
        "ALPACA_PAPER", "LIVE_CONFIRMATION", "paper_trading", "dry_run",
        "environ", "getenv", "load_dotenv",
    )

    #: Filesystem creation and mutation, by CALL name. `close` is
    #: deliberately absent: closing the session it owns is the one lifecycle
    #: duty it has.
    #:
    #: WHAT THIS GUARANTEES, PRECISELY: no journal, bootstrap marker or other
    #: PERSISTENT file is created or written through these names. It is NOT a
    #: claim that the module cannot touch the filesystem at all -- an
    #: independent review showed `tempfile.NamedTemporaryFile()` passes, and
    #: that is left alone deliberately. A scratch file is not a journal and
    #: cannot become one without a name from `FORBIDDEN_SESSION_FACTORIES` or
    #: `FORBIDDEN_JOURNAL_APIS`, both of which are closed. Claiming a total
    #: filesystem sandbox here would be a safety claim this list cannot back.
    FORBIDDEN_FILESYSTEM_CALLS = (
        "open", "mkdir", "makedirs", "unlink", "remove", "rename",
        "fdopen", "touch", "write_text", "write_bytes",
    )

    # -- the module's own contract, once it exists ----------------------

    def _tree(self):
        tree = tw.composition_root_tree()
        if tree is None:
            pytest.skip(
                "%s does not exist yet; its policy is pinned by test_73"
                % tw.COMPOSITION_ROOT_REL)
        return tree

    def test_60_only_approved_primitive_modules_are_imported(self):
        """The composition root composes primitives and nothing else."""
        tree = self._tree()
        assert self.ALLOWED_PROJECT_IMPORTS, "the allowed set was emptied"
        extra = tw.imported_core_modules(tree) - self.ALLOWED_PROJECT_IMPORTS
        assert extra == set(), (
            "%s imports unapproved project modules: %s"
            % (tw.COMPOSITION_ROOT, sorted(extra)))

    def test_61_no_runtime_or_broker_module_is_imported(self):
        """
        THE TUNNEL TEST, IN ITS COMPOSITION-ROOT FORM. A module permitted to
        assemble the safety stack could, unchecked, import an
        `OrderExecutor` and become the wiring this whole suite exists to
        defer. Naming these individually means emptying
        `ALLOWED_PROJECT_IMPORTS` does not quietly admit them.
        """
        tree = self._tree()
        assert self.FORBIDDEN_PROJECT_MODULES != (), "the list was emptied"
        for forbidden in self.FORBIDDEN_PROJECT_MODULES:
            assert tw.imports_module(tree, forbidden) == [], (
                "%s imports %s" % (tw.COMPOSITION_ROOT, forbidden))

    def test_62_no_network_dependency(self):
        """Construction and close make zero network calls; so does import."""
        tree = self._tree()
        assert self.FORBIDDEN_TOP_LEVEL_IMPORTS != (), "the list was emptied"
        tops = tw.imported_top_levels(tree)
        for forbidden in self.FORBIDDEN_TOP_LEVEL_IMPORTS:
            assert forbidden not in tops, (
                "%s imports %s" % (tw.COMPOSITION_ROOT, forbidden))

    def test_63_no_journal_bootstrap_authority(self):
        """
        HOLDING A SESSION TYPE IS NOT AUTHORITY TO OPEN ONE, and this is the
        test that keeps those two apart. `allow_create` policy -- whether a
        missing journal may be created at all -- is a later, separately
        reviewed slice, and permitting the `JournalSession` IMPORT here must
        not smuggle it in early.
        """
        tree = self._tree()
        assert self.FORBIDDEN_JOURNAL_APIS != (), "the list was emptied"
        offenders = tw.referenced_names(tree, *self.FORBIDDEN_JOURNAL_APIS)
        assert offenders == [], (
            "%s names a journal bootstrap API at %s"
            % (tw.COMPOSITION_ROOT, offenders))

    def test_63a_no_journal_session_may_be_fabricated(self):
        """
        THE BLOCKING FINDING FROM INDEPENDENT REVIEW, CLOSED.

        `core.mutation_journal_session` is the one journal module this root
        MUST import, because it needs the `JournalSession` TYPE. Left
        unbounded, that single permission was enough to defeat the container
        outright: given a genuine session whose replay carries an unresolved
        PREPARED intent,

            classify_replay_eligibility(JournalSession.created(session.writer))

        returns SAFE_TO_MUTATE. A fabricated CREATED session carries
        `replay=None`, the gate reads that as "a journal with no history"
        -- which is TRUE of a real created journal and a lie about this one
        -- and an ALLOWED `MutationAuthority` is constructed over a journal
        that owes reconciliation. One line, no forbidden import, and every
        other tripwire in this file still green. The review demonstrated it
        against a real journal, not on paper.

        CALLS ONLY, WHICH IS THE WHOLE CRAFT OF THIS TEST. The root must keep
        naming `JournalSession` -- in the `session:` annotation and in
        `type(session) is JournalSession` -- so a name-level ban would forbid
        the architecture instead of the forgery. `construction_sites` matches
        `ast.Call` alone, so naming stays legal and MAKING stays illegal, in
        every direct, aliased and fully-qualified form.
        """
        tree = self._tree()
        assert tw.FORBIDDEN_SESSION_FACTORIES != (), "the list was emptied"
        assert tw.FORBIDDEN_SESSION_MUTATOR_METHODS != (), "the list was emptied"
        assert tw.FORBIDDEN_RECONSTRUCTION_IMPORTS != (), "the list was emptied"

        # 1. NAME-ROOTED factories: JournalSession(...), .created, .resumed,
        #    and the writer-level equivalents, in every aliased form.
        offenders = tw.construction_sites(
            tree, *tw.FORBIDDEN_SESSION_FACTORIES)

        # 2. ATTRIBUTE-ONLY rebuilders, on ANY receiver. This is the half the
        #    first correction missed: `session._replace(...)` names no class
        #    at all, so nothing rooted in `JournalSession` could ever see it.
        offenders += tw.construction_sites(
            tree, *tw.FORBIDDEN_SESSION_MUTATOR_METHODS)

        # 3. CALLING THE RESULT OF A CALL: `type(session)(...)` reaches the
        #    constructor through the type object, naming neither the class
        #    nor a method.
        offenders += tw.indirect_construction_sites(tree)

        # 4. Modules that exist to reproduce objects.
        for module in tw.FORBIDDEN_RECONSTRUCTION_IMPORTS:
            offenders += tw.imports_module(tree, module)

        assert sorted(offenders) == [], (
            "%s fabricates a JournalSession at %s -- the replay verdict must "
            "come from the EXACT injected session, never a substitute"
            % (tw.COMPOSITION_ROOT, sorted(offenders)))

    def test_63b_no_dynamic_import_or_reflection(self):
        """
        A STRING-RESOLVED DEPENDENCY DEFEATS EVERY IMPORT CENSUS AT ONCE.

        `importlib.import_module("core.alpaca_client")` and
        `__import__(...)` both reach a broker module without an `Import` node
        for any census to see, and `getattr(module, "MutationAuthority")()`
        constructs without a `Call` this file can match. No static AST rule
        can follow a name computed at run time -- so the answer is not to
        chase it but to refuse the tools outright.

        THAT REFUSAL IS CHEAP HERE, AND ONLY HERE. This module's dependency
        graph is six imports long, fully enumerated in
        `ALLOWED_PROJECT_IMPORTS`, and assembled once at construction. It has
        no plugin surface, no configuration-driven backend and no optional
        dependency, so `getattr` and friends buy it nothing. The ban is
        scoped to the composition root alone; nothing else in the repository
        is held to it, because elsewhere the trade-off is different.
        """
        tree = self._tree()
        assert tw.FORBIDDEN_DYNAMIC_IMPORT_NAMES != (), "the list was emptied"
        offenders = tw.referenced_names(
            tree, *tw.FORBIDDEN_DYNAMIC_IMPORT_NAMES)
        assert offenders == [], (
            "%s uses dynamic import or reflection at %s"
            % (tw.COMPOSITION_ROOT, offenders))

    def test_63c_no_star_import(self):
        """
        A SAFETY COMPOSITION MODULE IMPORTS WHAT IT USES, BY NAME.

        `from core.mutation_authority import *` is caught by the import
        census, so this is not closing an evasion -- it is refusing a habit.
        A star import binds whatever the source happens to export TODAY, so
        the root's dependency surface would change silently when a primitive
        adds a name, and a reviewer reading the import block would no longer
        be able to see what the module actually depends on.
        """
        tree = self._tree()
        stars = [n.lineno for n in ast.walk(tree)
                 if isinstance(n, ast.ImportFrom)
                 and any(a.name == "*" for a in n.names)]
        assert stars == [], (
            "%s uses a star import at %s -- imports here are explicit"
            % (tw.COMPOSITION_ROOT, stars))

    def test_63d_no_journal_session_subclass_or_dynamic_class(self):
        """
        A SUBSTITUTE TYPE, NOT A SUBSTITUTE OBJECT -- and that is why every
        guard above missed it.

        `classify_replay_eligibility` checks provenance with `isinstance`,
        so a SUBCLASS of `JournalSession` is accepted as one. An independent
        re-review demonstrated the consequence against a real journal
        carrying an unresolved PREPARED intent:

            class F(JournalSession): pass
            classify_replay_eligibility(F(session.writer, CREATED, None))
            -> SAFE_TO_MUTATE

        No factory is called. `F` is a NEW TYPE that inherits one, so the
        complete factory census in `test_63a` could not see it: a class base
        is an `ast.Name` or `ast.Attribute`, never an `ast.Call`.

        DEFINING THE SUBCLASS IS THE OFFENCE, NOT INSTANTIATING IT. The
        check is on the `ClassDef`, so the substitute type is refused before
        anything can be built from it -- and the root has no legitimate use
        for one. A repository-wide census found no `JournalSession` subclass
        in `core/`, `tests/` or the entry points, so nothing in use is
        affected.

        DYNAMIC CLASS CREATION IS REFUSED TOO, because `type("F",
        (JournalSession,), {})` produces the same subclass with no
        `ClassDef` at all. The one-argument `type(session)` form stays
        legal: it is the exact-provenance check the root is required to
        perform.
        """
        tree = self._tree()
        assert tw.FORBIDDEN_BASE_TYPES != (), "the list was emptied"

        subclasses = tw.subclass_sites(tree, *tw.FORBIDDEN_BASE_TYPES)
        assert subclasses == [], (
            "%s subclasses %s at %s -- a subclass satisfies the replay "
            "gate's isinstance check and can carry a forged origin/replay"
            % (tw.COMPOSITION_ROOT, list(tw.FORBIDDEN_BASE_TYPES),
               subclasses))

        dynamic = tw.dynamic_class_factory_sites(tree)
        assert dynamic == [], (
            "%s creates a class at run time at %s -- that is a subclass the "
            "ClassDef scan cannot see" % (tw.COMPOSITION_ROOT, dynamic))

    def test_63e_only_the_container_class_is_defined(self):
        """
        THE CLASS-DEFINITION AXIS, SWITCHED FROM ENUMERATION TO ALLOWLIST.

        `test_63d` above asks "is this base a JournalSession?" and resolves
        aliases to find out. Four reviews walked that enumeration forward --
        direct base, import alias, module alias, package alias, one-hop
        assignment, two-hop assignment -- and the last one found

            (_B,) = (JournalSession,)
            class _Forged(_B): pass

        which binds the alias through a tuple target the resolver does not
        read. Extending it again would buy one more form and leave starred
        targets, `for` targets, walrus and `globals()` untouched. An
        enumeration of binding syntax has no last entry.

        SO THE QUESTION CHANGES. The composition root assembles six reviewed
        primitives and needs exactly one class; it has no helper types, no
        local value types and no private exceptions. "Is this base a
        JournalSession?" needs dataflow. "Is this class MutationRuntime?"
        needs a name -- and refusing every other name closes every subclass
        binding form at once, including the ones not yet invented.

        NESTED CLASSES COUNT. `ast.walk` descends into class bodies, so a
        helper tucked inside the container is caught like any other: a
        nested class is still a new type, and a new type is still something
        the replay gate's `isinstance` might accept.

        THIS DOES NOT REPLACE `test_63d`. That guard states the semantic
        intent -- no JournalSession subclass, ever -- and would still object
        if this allowlist were widened to admit a second class. Dynamic
        creation stays with `test_63d` too, since `type("F", (JS,), {})`
        produces no `ClassDef` for this census to see.
        """
        tree = self._tree()
        assert tw.COMPOSITION_ROOT_ALLOWED_CLASSES != (), "the set was emptied"

        defined = tw.class_definition_names(tree)
        assert defined == list(tw.COMPOSITION_ROOT_ALLOWED_CLASSES), (
            "%s defines %s; the composition root may define exactly %s and "
            "nothing else -- a second class is a substitute type waiting to "
            "happen, whatever it inherits from"
            % (tw.COMPOSITION_ROOT, defined,
               list(tw.COMPOSITION_ROOT_ALLOWED_CLASSES)))

    def test_64_no_broker_operation_is_named(self):
        tree = self._tree()
        assert self.FORBIDDEN_BROKER_OPS != (), "the list was emptied"
        offenders = tw.referenced_names(tree, *self.FORBIDDEN_BROKER_OPS)
        assert offenders == [], (
            "%s names a broker operation at %s"
            % (tw.COMPOSITION_ROOT, offenders))

    def test_65_no_mode_or_environment_policy(self):
        """Mode and account binding live in the injected journal's header."""
        tree = self._tree()
        assert self.FORBIDDEN_MODE_POLICY != (), "the list was emptied"
        offenders = tw.referenced_names(tree, *self.FORBIDDEN_MODE_POLICY)
        assert offenders == [], (
            "%s reads mode or environment policy at %s"
            % (tw.COMPOSITION_ROOT, offenders))

    def test_66_no_filesystem_creation(self):
        tree = self._tree()
        assert self.FORBIDDEN_FILESYSTEM_CALLS != (), "the list was emptied"
        called = tw.called_names(tree)
        offenders = sorted(called & frozenset(self.FORBIDDEN_FILESYSTEM_CALLS))
        assert offenders == [], (
            "%s performs filesystem work: %s"
            % (tw.COMPOSITION_ROOT, offenders))

    # -- dormancy: the replacement for the old "nobody composes" proof ---

    def test_67_no_production_module_consumes_the_composition_root(self):
        """
        LOAD-BEARING, AND THE REASON THE CATEGORY IS SAFE. Composition is
        permitted; being CALLED is not. The moment any production module
        imports `mutation_runtime` or names `MutationRuntime`, the safety
        stack stops being dormant and becomes live without the wiring review
        that must accompany it.

        This is absence-safe by construction: with no composition root, no
        module can import one, and the census still sweeps every production
        path rather than short-circuiting.
        """
        # THE BOOTSTRAP HELPER IS THE ONE SANCTIONED CONSUMER, and only
        # once it exists. `MutationRuntime` deliberately cannot obtain its
        # own session, so something must open an existing journal and hand
        # one over; that module necessarily imports and constructs the
        # runtime. Admitted by name through the shared authority, so a
        # SECOND consumer still fires this census.
        allowed = {tw.COMPOSITION_ROOT}
        if tw.bootstrap_module_exists():
            allowed.add(tw.BOOTSTRAP_MODULE)
        # CIRCUIT-BREAKER L2-C: `liquidation_permit` names `MutationRuntime`
        # ONLY to require that its owner is exactly one -- one lazy import
        # inside `_runtime_type`, never a construction, never a call into
        # the runtime's lifecycle. The runtime is its sole constructor and
        # passes itself. Pinned in tests/test_liquidation_permit.py
        # (test_91, test_95), and `test_68` still forbids construction.
        allowed.add("liquidation_permit.py")
        # CIRCUIT-BREAKER L2-D2B: the boundary's owner-type check, the same
        # one lazy import and nothing more (test_liquidation_boundary.py).
        allowed.add("liquidation_boundary.py")
        importers = tw.offending_importers("mutation_runtime", allowed)
        assert importers == [], importers
        namers = tw.offending_references(allowed, "MutationRuntime")
        assert namers == [], namers

    def test_68_no_production_construction_site_for_the_runtime(self):
        """
        Zero, INCLUDING inside the composition root itself -- a module that
        instantiated its own container would be a production construction
        site wearing a different hat.
        """
        # THE BOOTSTRAP HELPER IS THE ONE SANCTIONED CONSTRUCTION SITE once
        # it exists -- composing the runtime is its entire purpose. The
        # composition root itself is still forbidden from instantiating one.
        allowed = set()
        if tw.bootstrap_module_exists():
            allowed.add(tw.BOOTSTRAP_MODULE)
        offenders = tw.offending_construction_sites(
            frozenset(allowed), "MutationRuntime")
        assert offenders == [], offenders

    def test_69_the_named_runtime_wiring_modules_are_clean(self):
        """
        Named explicitly, so a later edit to any one of them fires here
        rather than relying on a rule about where files live.
        """
        assert tw.RUNTIME_WIRING_MODULES != (), "the census was emptied"
        for rel in tw.RUNTIME_WIRING_MODULES:
            if rel == tw.LIFECYCLE_OWNER_REL:
                # THE OWNER MAY NAME WHAT IT OWNS. It holds a
                # `MutationRuntime` for the process lifetime, so the field
                # and its cleanup helper necessarily spell the name. What
                # it still may not do -- import the runtime module or
                # CONSTRUCT one -- is asserted in `test_70` and `test_68`,
                # which is where the real category-C floor lives.
                continue
            code = tw.code_only(_source(rel))
            for forbidden in ("mutation_runtime", "MutationRuntime"):
                assert forbidden not in code, (rel, forbidden)

    def test_70_no_runtime_wiring_module_touches_the_safety_stack(self):
        """
        THE CATEGORY C FLOOR, RESTATED IN ONE PLACE. Each primitive suite
        pins its own version of this; stating it here too means a reviewer
        reading the composition-root model can see, without leaving the
        file, that admitting category B admitted nothing for category C.
        """
        assert tw.RUNTIME_WIRING_MODULES != (), "the census was emptied"
        for rel in tw.RUNTIME_WIRING_MODULES:
            tree = ast.parse(_source(rel))
            primitives = ["mutation_authority", "mutation_lease",
                          "submission_boundary", "submission_permit",
                          "mutation_replay_gate", "mutation_runtime"]
            if rel == tw.LIFECYCLE_OWNER_REL:
                # THE OWNER READS THE VERDICT ENUM, AND ONLY THAT. Startup
                # policy -- continue, or fail closed -- now lives with the
                # lifecycle owner, and deciding it against a string instead
                # of `ReplayEligibility` is exactly the drift this suite
                # exists to prevent. Every other primitive import stays
                # banned for it, and so does constructing any of them.
                primitives.remove("mutation_replay_gate")
            for primitive in primitives:
                assert tw.imports_module(tree, primitive) == [], (
                    rel, primitive)
            constructions = tw.construction_sites(
                tree, "MutationAuthority", "MutationLeaseManager",
                "SubmissionBoundary", "SubmissionPermitRegistry",
                "MutationRuntime")
            assert constructions == [], (rel, constructions)

    # -- meta -----------------------------------------------------------

    def test_71_the_composition_root_is_one_pinned_literal(self):
        """
        NO WILDCARD, AND NO DISCOVERY. `endswith("_runtime.py")` or "any
        core module that imports two primitives" would let a NEW file grant
        itself the exemption, which is the one thing a reviewed category
        must never do. The name is pinned by value here, and pinned again
        as an `ast.Constant` in the helper's own source below.
        """
        assert tw.COMPOSITION_ROOT == "mutation_runtime.py"
        assert tw.COMPOSITION_ROOT_REL == "core/mutation_runtime.py"
        assert "*" not in tw.COMPOSITION_ROOT
        assert "?" not in tw.COMPOSITION_ROOT

        tree = ast.parse(_source("tests/f17_tripwire.py"))
        assigned = [n for n in ast.walk(tree)
                    if isinstance(n, ast.Assign)
                    and any(isinstance(t, ast.Name)
                            and t.id == "COMPOSITION_ROOT" for t in n.targets)]
        assert len(assigned) == 1, "COMPOSITION_ROOT is not assigned once"
        assert isinstance(assigned[0].value, ast.Constant), (
            "COMPOSITION_ROOT is computed rather than pinned -- a discovered "
            "root is a root that can grant itself the exemption")
        assert assigned[0].value.value == "mutation_runtime.py"

    def test_71a_the_admitted_module_literals_are_pinned(self):
        """
        THE SAME DISCIPLINE `test_71` GIVES THE COMPOSITION ROOT, EXTENDED
        TO THE TWO MODULES ADMITTED SINCE. Each of those constants sanctions
        one production module by name -- provisioning to create a journal,
        bootstrap to compose a runtime, the orchestrator to own one. An
        unpinned constant could be REPOINTED at another module, which would
        sanction that module without any census noticing the substitution.

        Pinned by value, as a single literal assignment, with no wildcard
        character, so repointing is a visible edit to a reviewed test rather
        than a one-word change in a helper.
        """
        for name, expected in (("PROVISIONING_MODULE",
                                "mutation_journal_provisioning.py"),
                               ("BOOTSTRAP_MODULE", "mutation_bootstrap.py"),
                               ("LIFECYCLE_OWNER", "orchestrator.py")):
            value = getattr(tw, name)
            assert value == expected, (name, value)
            assert "*" not in value and "?" not in value, name
            rel = getattr(tw, name + "_REL")
            assert rel == "core/" + expected, (name, rel)

        tree = ast.parse(_source("tests/f17_tripwire.py"))
        for name in ("PROVISIONING_MODULE", "BOOTSTRAP_MODULE",
                     "LIFECYCLE_OWNER"):
            assigned = [n for n in ast.walk(tree)
                        if isinstance(n, ast.Assign)
                        and any(isinstance(t, ast.Name) and t.id == name
                                for t in n.targets)]
            assert len(assigned) == 1, ("%s is not assigned once" % name)
            assert isinstance(assigned[0].value, ast.Constant), name

    def test_71b_the_admitted_modules_are_distinct_and_real(self):
        """
        Three different files, each of which exists. A constant quietly
        aliased to another admitted module would double one module's
        permissions while the census still read as three named entries.
        """
        names = [tw.PROVISIONING_MODULE, tw.BOOTSTRAP_MODULE,
                 tw.LIFECYCLE_OWNER]
        assert len(set(names)) == 3, names
        for rel in (tw.PROVISIONING_MODULE_REL, tw.BOOTSTRAP_MODULE_REL,
                    tw.LIFECYCLE_OWNER_REL):
            assert (_repo_root() / rel).is_file(), rel

    def test_72_the_runtime_wiring_census_cannot_be_emptied(self):
        """
        A VACUOUS CENSUS PASSES SILENTLY, AND THAT IS THE FAILURE MODE.
        `test_69` and `test_70` iterate a shared tuple; emptying it leaves
        two tests that still run, still report green, and prove nothing.
        """
        assert tw.RUNTIME_WIRING_MODULES != ()
        for module in ("core/orchestrator.py", "core/order_executor.py",
                       "core/alpaca_client.py", "main.py",
                       "streamlit_app.py"):
            assert module in tw.RUNTIME_WIRING_MODULES, module
        assert tw.ENTRY_POINTS == ("main.py", "streamlit_app.py")

    def test_73_the_composition_root_policy_cannot_be_emptied(self):
        """
        THE POLICY IS PINNED WHILE THE FILE IS ABSENT. Every test above that
        inspects the module skips today, so without this test the entire
        contract could be deleted during the interval and the suite would
        stay green. Each tuple is required to be non-empty and to contain
        the entries that carry the actual safety meaning.
        """
        assert self.ALLOWED_PROJECT_IMPORTS == frozenset({
            "core.cancel_boundary",
            "core.cancel_permit",
            "core.d8_shutdown",       # FULL D8 row 36 (consequential)
            "core.liquidation_boundary",
            "core.liquidation_permit",
            "core.mutation_authority",
            "core.mutation_journal_session",
            "core.mutation_lease",
            "core.mutation_replay_gate",
            "core.submission_boundary",
            "core.submission_permit",
        }), self.ALLOWED_PROJECT_IMPORTS

        required = {
            "FORBIDDEN_PROJECT_MODULES": ("alpaca_client", "order_executor",
                                          "orchestrator", "mutation_journal"),
            "FORBIDDEN_TOP_LEVEL_IMPORTS": ("requests", "socket", "httpx"),
            "FORBIDDEN_JOURNAL_APIS": ("open_journal_session",
                                       "default_journal_path",
                                       "MutationJournalWriter"),
            "FORBIDDEN_BROKER_OPS": ("AlpacaClient", "submit_order",
                                     "close_position"),
            "FORBIDDEN_MODE_POLICY": ("ALPACA_PAPER", "LIVE_CONFIRMATION",
                                      "environ"),
            "FORBIDDEN_FILESYSTEM_CALLS": ("open", "mkdir", "makedirs"),
        }
        for attribute, must_contain in required.items():
            values = getattr(self, attribute)
            assert values != (), "%s was emptied" % attribute
            for entry in must_contain:
                assert entry in values, (attribute, entry)

    def test_74_the_session_factory_policy_is_pinned_by_value(self):
        """
        THE BLOCKING FINDING'S POLICY, PINNED SO IT CANNOT DRIFT BACK.

        Every name here is a production surface that RETURNS a
        `JournalSession` or the writer inside one -- taken from a census of
        `core/`, not from the three forms the review happened to
        demonstrate. Dropping any one of them reopens the forgery through a
        different door, so the set is pinned by value and `test_63a`
        additionally refuses to run against an emptied one.
        """
        assert tw.FORBIDDEN_SESSION_FACTORIES == (
            "JournalSession",
            "created",
            "resumed",
            "ResumedJournal",
            "_adopt",
            "open_journal_session",
            "resume_journal",
        ), tw.FORBIDDEN_SESSION_FACTORIES

        # The three forms the review proved, named individually so that a
        # reordering or partial deletion cannot pass the tuple check above
        # by accident.
        for entry in ("JournalSession", "created", "resumed"):
            assert entry in tw.FORBIDDEN_SESSION_FACTORIES, entry

    def test_74a_the_fabrication_guard_cannot_be_gutted(self):
        """
        PINNING THE CONSTANT IS NOT PINNING THE TEST THAT USES IT.

        A sensitivity control found this directly: `test_74` proves
        `FORBIDDEN_SESSION_FACTORIES` still holds every name, and `test_63a`
        proves the composition root is clean -- but replacing `test_63a`'s
        body with `offenders = []` satisfies both while checking nothing, and
        the forgery walks straight back in. `test_63a` is the SOLE guard for
        session fabrication, so unlike the tripwires that overlap each other,
        nothing else would notice.

        So its body is pinned structurally, the way `test_57a` pins
        `test_57`: the guard must still call the matcher, and must still pass
        it the reviewed policy tuple.
        """
        tree = ast.parse(_source("tests/test_mutation_authority.py"))
        target = [n for n in ast.walk(tree)
                  if isinstance(n, ast.FunctionDef)
                  and n.name.startswith("test_63a_")]
        assert len(target) == 1, "test_63a is missing or duplicated"
        fn = target[0]

        # CODE ONLY. The docstring above explains the guard and NAMES
        # `construction_sites` while doing so, so an unparse that kept it
        # would find the word and report green over a gutted body -- which
        # is exactly what happened when this test was first written. The
        # repository already treats this hazard as load-bearing: every
        # structural assertion in this layer runs against stripped source.
        code = _strip_docstring(fn)

        assert "assert sorted(offenders) == []" in code, (
            "test_63a no longer asserts on what it collected")

        # STRUCTURAL, NOT SUBSTRING. A sensitivity control showed why: the
        # guard opens with `assert tw.FORBIDDEN_SESSION_MUTATOR_METHODS !=
        # ()`, so the NAME survives in the code even after the line that
        # actually USES it is deleted -- and a substring check reports green
        # over a half-gutted guard. Same false-green shape as the docstring
        # bug above, one level in. So the policy tuples must appear as
        # arguments to a matcher CALL, which deleting the call removes.
        called_with = set()
        matchers = set()
        for node in ast.walk(ast.parse(code)):
            if not isinstance(node, ast.Call):
                continue
            fname = getattr(node.func, "attr", getattr(node.func, "id", ""))
            matchers.add(fname)
            for arg in node.args:
                target = arg.value if isinstance(arg, ast.Starred) else arg
                name = getattr(target, "attr", getattr(target, "id", ""))
                if name:
                    called_with.add(name)

        assert "construction_sites" in matchers, (
            "test_63a no longer calls the call-site matcher")
        assert "indirect_construction_sites" in matchers, (
            "test_63a no longer catches type(session)(...)")
        assert "imports_module" in matchers, (
            "test_63a no longer checks reconstruction-module imports")
        for pinned in ("FORBIDDEN_SESSION_FACTORIES",
                       "FORBIDDEN_SESSION_MUTATOR_METHODS"):
            assert pinned in called_with, (
                "test_63a names %s but no longer passes it to a matcher"
                % pinned)

        # THE SUBCLASS GUARD IS CHECKED FROM TWO PLACES ON PURPOSE.
        # `test_74b` also requires it, and a sensitivity control showed why
        # one is not enough: hollowing `test_74b`'s subclass section left
        # NOTHING objecting to `test_63d` being deleted afterwards. Two
        # independent meta-guards mean that takes two coordinated edits
        # rather than one.
        tree = ast.parse(_source("tests/test_mutation_authority.py"))
        guard = [n for n in ast.walk(tree)
                 if isinstance(n, ast.FunctionDef)
                 and n.name.startswith("test_63d_")]
        assert len(guard) == 1, "the subclass guard is missing or duplicated"
        gcode = _strip_docstring(guard[0])
        assert "subclass_sites" in gcode, (
            "the subclass guard no longer looks for a substitute TYPE")

        # CHECKED FROM TWO PLACES, for the reason given above. `test_74b`
        # also requires this one; a sensitivity control showed that a single
        # meta-guard leaves the guard it protects deletable in a second
        # edit that nothing then objects to.
        census = [n for n in ast.walk(tree)
                  if isinstance(n, ast.FunctionDef)
                  and n.name.startswith("test_63e_")]
        assert len(census) == 1, (
            "the class-definition guard is missing or duplicated")
        assert "class_definition_names" in _strip_docstring(census[0]), (
            "the class-definition guard no longer censuses class names")

    def test_74b_the_new_forgery_guards_cannot_be_deleted(self):
        """
        THE SAME PROTECTION, EXTENDED TO THE GUARDS ADDED WITH THEM.

        `test_74a` exists because `test_63a` is the sole guard for its class
        and nothing else would notice it being hollowed out. The runtime-
        surface census (`test_78`) and the expression table (`test_76b`) are
        in exactly that position: each is the only test asserting what it
        asserts, so renaming or emptying either is invisible. Sensitivity
        controls confirmed both escaped before this test existed.
        """
        tree = ast.parse(_source("tests/test_mutation_authority.py"))
        functions = {n.name: n for n in ast.walk(tree)
                     if isinstance(n, ast.FunctionDef)}

        table = functions.get("test_76b_every_known_session_factory"
                              "_expression_is_detected")
        assert table is not None, "the forgery expression table is gone"
        literals = [ast.literal_eval(n) for n in ast.walk(table)
                    if isinstance(n, ast.Tuple)
                    and n.elts
                    and all(isinstance(e, ast.Constant) for e in n.elts)]
        entries = max((len(t) for t in literals), default=0)
        assert entries >= 19, (
            "the forgery table shrank to %d entries; every known way to "
            "obtain a JournalSession must stay in it" % entries)
        assert any(isinstance(n, ast.For) for n in ast.walk(table)), (
            "the forgery table no longer iterates its own entries")
        assert any(isinstance(n, ast.Assert) for n in ast.walk(table)), (
            "the forgery table no longer asserts anything")

        census = functions.get("test_78_the_runtime_session_surface"
                               "_is_covered")
        assert census is not None, "the runtime-surface census is gone"
        code = _strip_docstring(census)
        assert "SESSION_RECONSTRUCTION_MEMBERS" in code
        assert "hasattr" in code, (
            "the census no longer asks the runtime type anything")

        # The subclass guard, held to the same standard. It is the only test
        # that can see a substitute TYPE -- every construction matcher in
        # this file is blind to a class base by construction.
        guard = functions.get("test_63d_no_journal_session_subclass"
                              "_or_dynamic_class")
        assert guard is not None, "the subclass guard is gone"
        gcode = _strip_docstring(guard)
        for required in ("subclass_sites", "dynamic_class_factory_sites",
                         "FORBIDDEN_BASE_TYPES"):
            assert required in gcode, (
                "the subclass guard no longer uses %s" % required)
        assert gcode.count("assert ") >= 3, (
            "the subclass guard no longer asserts on what it collected")

        # The class-definition allowlist. It is the guard that closes every
        # subclass BINDING form at once, so hollowing it reopens the whole
        # class -- tuple-unpack, starred targets, walrus and the rest.
        census = functions.get("test_63e_only_the_container_class_is_defined")
        assert census is not None, "the class-definition guard is gone"
        ccode = _strip_docstring(census)
        for required in ("class_definition_names",
                         "COMPOSITION_ROOT_ALLOWED_CLASSES"):
            assert required in ccode, (
                "the class-definition guard no longer uses %s" % required)
        assert "assert defined ==" in ccode, (
            "the class-definition guard no longer compares what it collected")

    def test_75_the_dynamic_import_policy_is_pinned_by_value(self):
        assert tw.FORBIDDEN_DYNAMIC_IMPORT_NAMES == (
            "importlib",
            "import_module",
            "__import__",
            "load_module",
            "exec_module",
            "getattr",
            "globals",
            "vars",
            "eval",
            "exec",
        ), tw.FORBIDDEN_DYNAMIC_IMPORT_NAMES
        for entry in ("importlib", "__import__", "getattr"):
            assert entry in tw.FORBIDDEN_DYNAMIC_IMPORT_NAMES, entry

    def test_76_naming_the_session_type_stays_legal(self):
        """
        THE GUARD MUST NOT OVERCORRECT INTO FORBIDDING THE ARCHITECTURE.

        The composition root's contract REQUIRES it to name `JournalSession`
        -- once in the `session:` annotation, once in the exact-type
        provenance check. A name-level ban would have closed the forgery by
        making the reviewed design impossible, which is not a fix. This test
        pins the distinction from the other side: the pattern the root is
        supposed to contain must be judged clean by the same matcher that
        judges the forgery guilty.
        """
        legal = ast.parse(
            "from core.mutation_journal_session import JournalSession\n"
            "def __init__(self, *, session: JournalSession) -> None:\n"
            "    if type(session) is not JournalSession:\n"
            "        raise TypeError('no')\n"
            "    self._session = session\n")
        assert tw.construction_sites(
            legal, *tw.FORBIDDEN_SESSION_FACTORIES) == [], (
            "annotating and type-checking JournalSession must stay legal")

        forged = ast.parse(
            "from core.mutation_journal_session import JournalSession\n"
            "v = classify(JournalSession.created(session.writer))\n")
        assert tw.construction_sites(
            forged, *tw.FORBIDDEN_SESSION_FACTORIES) != [], (
            "fabricating a JournalSession must be caught")

    def test_76a_every_import_form_is_detected(self):
        """
        THE MATCHER'S CONTRACT, PINNED INDEPENDENTLY OF THE TREE.

        A sensitivity control found this: reverting `_dotted_modules` to its
        pre-review behaviour -- dropping the package-form resolution -- was
        caught by NOTHING, because the only witness is a violation that does
        not exist in a clean tree. Every import census in this repository
        would have silently stopped seeing

            from core import mutation_authority as ma

        again, and the suite would have stayed green the whole time. Pinning
        the fix by behaviour rather than by witness is what closes that.

        THE FOURTH CASE IS THE ONE THAT MUST NOT REGRESS IN EITHER
        DIRECTION. A symbol import must yield the MODULE it came from and
        never a fictional child module named after the symbol; a package
        import must yield the child. Getting either backwards breaks a
        different census, so both are asserted here.
        """
        def modules(src):
            return {d for d, _ in tw._dotted_modules(ast.parse(src))}

        # plain, dotted-alias and package forms all name the module
        for src in ("from core.mutation_authority import MutationAuthority",
                    "import core.mutation_authority",
                    "import core.mutation_authority as ma",
                    "from core import mutation_authority",
                    "from core import mutation_authority as ma"):
            assert tw.imports_module(ast.parse(src), "mutation_authority"), src

        # every alias on one line, not just the first
        multi = ast.parse(
            "from core import mutation_authority as ma, mutation_lease as ml")
        assert tw.imports_module(multi, "mutation_authority"), multi
        assert tw.imports_module(multi, "mutation_lease"), multi
        multi_plain = ast.parse(
            "import core.mutation_lease as ml, core.mutation_authority as ma")
        assert tw.imports_module(multi_plain, "mutation_authority")

        # a SYMBOL import stays the module it came from
        assert modules("from core.mutation_authority import MutationAuthority") \
            == {"core.mutation_authority"}

        # whole-segment matching: these two are different primitives
        session = ast.parse(
            "from core.mutation_journal_session import JournalSession")
        assert tw.imports_module(session, "mutation_journal_session")
        assert not tw.imports_module(session, "mutation_journal"), (
            "substring matching has returned: the journal writer and the "
            "session type are two primitives with two sets of permissions")

    def test_76b_every_known_session_factory_expression_is_detected(self):
        """
        THE POLICY, CHECKED AGAINST EXPRESSIONS RATHER THAN AGAINST STRINGS.

        Pinning a tuple by value proves the tuple did not change. It does NOT
        prove the tuple is sufficient, and that is precisely how two
        successive corrections shipped an incomplete list: each pinned
        exactly what it had thought of. So every known way to obtain a
        `JournalSession` is written out here as real source and run through
        the real matcher. A future form that is added to this table but not
        to the policy fails immediately.

        EVERY ENTRY WAS EXECUTED, NOT REASONED ABOUT. Each expression below
        was run against a real journal carrying one unresolved PREPARED
        intent and observed to turn `reconciliation_required` into
        `safe_to_mutate`.
        """
        forgeries = (
            "v = JournalSession(w, JournalOrigin.CREATED, None)",
            "v = JournalSession.created(session.writer)",
            "v = JournalSession.resumed(session.writer, session.replay)",
            "v = JournalSession._make((w, JournalOrigin.CREATED, None))",
            "v = JournalSession.__new__(JournalSession, w, o, None)",
            "v = session._replace(origin=JournalOrigin.CREATED, replay=None)",
            "v = JS._make((w, o, None))",
            "v = mjs.JournalSession.__new__(mjs.JournalSession, w, o, None)",
            "v = session.__class__(w, JournalOrigin.CREATED, None)",
            "v = type(session)(w, JournalOrigin.CREATED, None)",
            "v = JournalSession(**dict(session._asdict(), replay=None))",
            "v = copy.copy(session)._replace(replay=None)",
            # SUBSTITUTE TYPES. No factory is called in any of these -- the
            # replay gate's `isinstance` accepts a subclass, so a new type
            # is all that is needed.
            # Each carries its own import, because a bare-name base can
            # only be resolved against the aliases the module itself binds
            # -- which is exactly how the real guard reads a real module.
            "from core.mutation_journal_session import JournalSession\n"
            "class F(JournalSession):\n    pass",
            "from core.mutation_journal_session import JournalSession as JS\n"
            "class F(JS):\n    pass",
            "from core.mutation_journal_session import JournalSession\n"
            "Base = JournalSession\n"
            "class F(Base):\n    pass",
            "import core.mutation_journal_session as mjs\n"
            "class F(mjs.JournalSession):\n    pass",
            "from core import mutation_journal_session as mjs\n"
            "class F(mjs.JournalSession):\n    pass",
            "from core.mutation_journal_session import JournalSession\n"
            "F = type('F', (JournalSession,), {})",
            "import types\n"
            "F = types.new_class('F', (JournalSession,))",
            # Bindings the ALIAS RESOLVER deliberately does not chase. These
            # are caught by the class-name allowlist instead, which is the
            # whole point of changing the axis.
            "from core.mutation_journal_session import JournalSession\n"
            "(_B,) = (JournalSession,)\n"
            "class _Forged(_B):\n    pass",
            "from core.mutation_journal_session import JournalSession\n"
            "A = JournalSession\nB = A\nC = B\n"
            "class _Forged(C):\n    pass",
            # Not a JournalSession at all -- refused anyway, because a second
            # class in this module is the thing being refused.
            "class MutationRuntime:\n    pass\nclass _Helper:\n    pass",
            "class MutationRuntime:\n    class Helper:\n        pass",
            "class MutationRuntimeError(Exception):\n    pass",
        )
        for src in forgeries:
            tree = ast.parse(src)
            hit = (tw.construction_sites(tree, *tw.FORBIDDEN_SESSION_FACTORIES)
                   or tw.construction_sites(
                       tree, *tw.FORBIDDEN_SESSION_MUTATOR_METHODS)
                   or tw.indirect_construction_sites(tree)
                   or tw.subclass_sites(tree, *tw.FORBIDDEN_BASE_TYPES)
                   or tw.dynamic_class_factory_sites(tree)
                   or (tw.class_definition_names(tree)
                       not in ([], list(tw.COMPOSITION_ROOT_ALLOWED_CLASSES))))
            assert hit, "UNDETECTED session forgery: %s" % src

        # THE OTHER DIRECTION. The conforming module shape -- exactly one
        # class, named MutationRuntime -- must NOT be flagged by the same
        # rule that condemns every entry above.
        conforming = ast.parse("class MutationRuntime:\n    pass")
        assert (tw.class_definition_names(conforming)
                == list(tw.COMPOSITION_ROOT_ALLOWED_CLASSES))

    def test_76c_safe_session_use_is_not_banned(self):
        """
        THE OTHER HALF, AND THE ONE THAT KEEPS THIS FROM BEING A BLANKET BAN.

        The mutator list contains dunder and underscore names, so it would be
        easy to close the forgery by forbidding "anything underscored" and
        forbid the architecture along with it. The composition root must
        still read the session's fields, call `validate()`, check its exact
        type and pass it on. Those are asserted clean by the same matchers
        that judge the table above guilty.
        """
        legal = ast.parse(
            "from core.mutation_journal_session import JournalSession\n"
            "def __init__(self, *, session: JournalSession) -> None:\n"
            "    if type(session) is not JournalSession:\n"
            "        raise TypeError('no')\n"
            "    session.validate()\n"
            "    self._session = session\n"
            "    self._writer = session.writer\n"
            "    self._origin = session.origin\n"
            "    self._replay = session.replay\n"
            "    v = classify_replay_eligibility(session)\n"
            "    b = SubmissionBoundary(session, registry)\n"
            "    session.close()\n")
        assert tw.construction_sites(
            legal, *tw.FORBIDDEN_SESSION_MUTATOR_METHODS) == []
        assert tw.indirect_construction_sites(legal) == []
        assert tw.construction_sites(
            legal, *tw.FORBIDDEN_SESSION_FACTORIES) == []
        assert tw.subclass_sites(legal, *tw.FORBIDDEN_BASE_TYPES) == []
        # `type(session) is JournalSession` is the required provenance
        # check; the class-factory guard must never mistake it for one.
        assert tw.dynamic_class_factory_sites(legal) == []

    def test_78_the_runtime_session_surface_is_covered(self):
        """
        THE CENSUS METHOD ITSELF, PINNED -- because the method was the defect.

        Two corrections enumerated `JournalSession`'s factories by reading
        production source. `JournalSession` is a `typing.NamedTuple`, so
        `_make`, `_replace`, `__new__` and the pickle helpers are INHERITED
        and appear in no production file. A source census cannot see them,
        and both times it did not.

        So this test asks the TYPE, at run time, instead of asking the
        repository. Each member a runtime census identified as able to
        produce or reproduce a session must still exist on the class -- if
        one disappears, the pin is stale and should be revisited -- and must
        be covered by one of the two policy groups.

        IT ALSO PINS THE NAMEDTUPLE SHAPE, so that a future Python or
        `typing` release adding another reconstruction helper shows up as a
        failure here rather than as a silently widened surface.
        """
        from core.mutation_journal_session import JournalSession

        assert tw.SESSION_RECONSTRUCTION_MEMBERS != (), "the pin was emptied"
        covered = (frozenset(tw.FORBIDDEN_SESSION_FACTORIES)
                   | frozenset(tw.FORBIDDEN_SESSION_MUTATOR_METHODS))
        for member in tw.SESSION_RECONSTRUCTION_MEMBERS:
            assert hasattr(JournalSession, member), (
                "%s no longer exists on JournalSession; the runtime census "
                "is stale and must be redone" % member)
            assert member in covered, (
                "%s can produce a JournalSession and is not forbidden in the "
                "composition root" % member)

        # The NamedTuple surface itself. A new `_`-prefixed factory arriving
        # from a future typing release must force a review, not slip in.
        namedtuple_api = {n for n in dir(JournalSession)
                          if n.startswith("_") and not n.startswith("__")}
        assert namedtuple_api == {"_fields", "_field_defaults", "_make",
                                  "_replace", "_asdict"}, (
            "JournalSession's NamedTuple surface changed: %s"
            % sorted(namedtuple_api))
        assert JournalSession._fields == ("writer", "origin", "replay")

    def test_78a_the_mutator_policy_is_pinned_by_value(self):
        assert tw.FORBIDDEN_SESSION_MUTATOR_METHODS == (
            "_replace", "_make", "__new__", "__class__", "_asdict",
            "__getnewargs__", "__reduce__", "__reduce_ex__",
            "copy", "deepcopy", "replace", "loads", "dumps",
        ), tw.FORBIDDEN_SESSION_MUTATOR_METHODS
        assert tw.FORBIDDEN_RECONSTRUCTION_IMPORTS == (
            "copy", "pickle", "copyreg", "marshal"
        ), tw.FORBIDDEN_RECONSTRUCTION_IMPORTS
        assert tw.SESSION_RECONSTRUCTION_MEMBERS == (
            "__new__", "_make", "_replace", "_asdict", "__getnewargs__",
            "__reduce__", "__reduce_ex__", "__class__",
        ), tw.SESSION_RECONSTRUCTION_MEMBERS
        # The three the re-review demonstrated, named individually so a
        # reordering cannot pass the tuple check by accident.
        for entry in ("_replace", "_make", "__new__"):
            assert entry in tw.FORBIDDEN_SESSION_MUTATOR_METHODS, entry

    def test_78b_the_subclass_policy_is_pinned_by_value(self):
        """
        SUBCLASSING IS A SEPARATE MODEL FROM THE FACTORY CENSUS, and both
        must stay pinned. Emptying this tuple would make `test_63d` ask
        about nothing while still running -- so the tuple is pinned here and
        `test_63d` additionally refuses an emptied one.
        """
        assert tw.FORBIDDEN_BASE_TYPES == ("JournalSession",), \
            tw.FORBIDDEN_BASE_TYPES
        assert tw.FORBIDDEN_BASE_TYPES != ()

    def test_78d_the_allowed_class_set_is_pinned_by_value(self):
        """
        ONE CLASS, PINNED AS A LITERAL.

        Widening this set is the single edit that reopens every subclass
        binding form the allowlist closes -- so it is pinned by value, and
        `test_63e` additionally refuses an emptied one. No wildcard, no
        prefix, no suffix, no discovery: a rule that let a new class name
        admit itself would be the enumeration problem again, wearing the
        allowlist's clothes.

        A SECOND ENTRY IS AN ARCHITECTURE DECISION. If the container ever
        genuinely needs a helper type, that is a change to what the
        composition root IS, and it belongs in a review rather than in a
        passing diff.
        """
        assert tw.COMPOSITION_ROOT_ALLOWED_CLASSES == ("MutationRuntime",), \
            tw.COMPOSITION_ROOT_ALLOWED_CLASSES
        assert tw.COMPOSITION_ROOT_ALLOWED_CLASSES != ()
        assert len(tw.COMPOSITION_ROOT_ALLOWED_CLASSES) == 1
        for entry in tw.COMPOSITION_ROOT_ALLOWED_CLASSES:
            assert "*" not in entry and "?" not in entry, "no globbing"
            assert entry.isidentifier(), "must be a plain class name"

    def test_78c_the_future_obligation_list_is_pinned(self):
        """
        `test_77` CHECKS A LIST AGAINST THE FILE THAT CONTAINS IT, so it is
        satisfied by its own source and cannot notice an entry being
        deleted. A sensitivity control confirmed that: removing
        `"type(session) is JournalSession"` from its required tuple escaped
        every test in this suite.

        The obligations are therefore pinned HERE, by value, against the
        parsed literal -- so shrinking the list is a visible edit to a
        second test rather than a silent one.
        """
        tree = ast.parse(_source("tests/test_mutation_authority.py"))
        target = [n for n in ast.walk(tree)
                  if isinstance(n, ast.FunctionDef)
                  and n.name.startswith("test_77_")]
        assert len(target) == 1, "test_77 is missing or duplicated"

        entries = set()
        for node in ast.walk(target[0]):
            if (isinstance(node, ast.Tuple)
                    and node.elts
                    and all(isinstance(e, ast.Constant) for e in node.elts)):
                entries.update(ast.literal_eval(node))

        for required in ("runtime.replay_verdict",
                         "runtime.session is session",
                         "runtime.submission_boundary.session is session",
                         "type(session) is JournalSession",
                         "MutationRuntime(session=subclass_instance)",
                         "subclass must raise TypeError"):
            assert required in entries, (
                "test_77 no longer requires the implementation to prove: %s"
                % required)

    def test_77_the_replay_verdict_must_derive_from_the_injected_session(self):
        """
        WHAT THIS MODEL CAN AND CANNOT PROVE, STATED HONESTLY.

        The invariant the container exists for is an IDENTITY one:

            classify_replay_eligibility(self._session)

        must be called on the EXACT object that was injected -- the same one
        stored on the runtime and handed to the `SubmissionBoundary`. A
        structural tripwire cannot prove object identity; it can only close
        every route by which a substitute `JournalSession` could come into
        existence in the first place, which is what `test_63a` does.

        THE REMAINING HALF IS AN IMPLEMENTATION-TEST OBLIGATION, recorded
        here so the next unit cannot land without it. `tests/
        test_mutation_runtime.py` must assert, against a real session:

            runtime.replay_verdict == classify_replay_eligibility(session)
            runtime.session is session
            runtime.submission_boundary.session is session

        -- the first of which is the one the review showed is NOT implied by
        the other two. A root can classify a forgery while storing and
        passing the genuine article, so a same-session test alone would have
        reported green on the exact defect that blocked this model.

        EXACT TYPE, NOT `isinstance` -- THE SECOND HALF OF THE OBLIGATION.
        The replay gate validates provenance with `isinstance`, so it
        accepts a SUBCLASS of `JournalSession` as one. A re-review proved
        the consequence: a subclass carrying a forged origin turns an
        unresolved journal into SAFE_TO_MUTATE. `test_63d` removes the
        subclass from the composition root's source, but the runtime check
        is the container's own, and `tests/test_mutation_runtime.py` must
        prove all five of these:

            1. `type(session) is JournalSession` at construction --
               `isinstance` is NOT sufficient.
            2. `MutationRuntime(session=subclass_instance)` raises
               TypeError: the subclass must raise TypeError, never be
               accepted.
            3. a subclass never reaches `classify_replay_eligibility`.
            4. a subclass never results in a constructed MutationAuthority.
            5. a subclass never results in a constructed
               MutationLeaseManager.

        This test asserts only that the obligation is written down where the
        next implementer will read it.
        """
        source = _source("tests/test_mutation_authority.py")
        for required in ("runtime.replay_verdict",
                         "runtime.session is session",
                         "runtime.submission_boundary.session is session",
                         # EXACT TYPE, NOT isinstance. The replay gate
                         # accepts a subclass, so the container is the layer
                         # that must refuse one -- and its tests must prove
                         # the refusal, not merely the acceptance.
                         "type(session) is JournalSession",
                         "MutationRuntime(session=subclass_instance)",
                         "subclass must raise TypeError"):
            assert required in source, required


# ===========================================================================
# 79-90  F17 AUTH-1: THE ADMISSION LATCH
# ===========================================================================

class _SimulatedInterrupt(BaseException):
    """Stands in for an asynchronous interrupt; NOT an `Exception`."""


class TestAdmissionLatch:
    """
    F17 AUTH-1 (owner decisions RD-11 A, RD-14 a, RD-15 a, RD-16 a).

    `revoke` closes admission at its FIRST INSTRUCTION -- the store of the
    one-way `_admission_closed` latch -- and `require_allowed` refuses on the
    latch without the lock. These nodes pin that linearisation, its
    consumers, and the two accepted residuals EXACTLY as residuals: a
    failure before the first instruction (U1) leaves authority ALLOWED, and
    a held lock can still block `snapshot` (RD-16). A residual pinned here
    is a documented limit, never a pass of the safety claim.

    Coordination is by `Event` and bounded `join` only; `time.sleep` is
    patched to a no-op by this file's offline fixture.
    """

    JOIN = 10.0

    # -- helpers -----------------------------------------------------------

    class _InterruptOnEnter:
        """The real lock, except that the FIRST `__enter__` raises."""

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
    def _latch_without_publication(cls, authority, reason="lost"):
        """Latch set, publication interrupted: `_state` stays ALLOWED."""
        real = authority._lock
        authority._lock = cls._InterruptOnEnter(real)
        try:
            with pytest.raises(_SimulatedInterrupt):
                authority.revoke(reason=reason)
        finally:
            authority._lock = real

    @staticmethod
    def _revoke_lines():
        import dis
        code = MutationAuthority.revoke.__code__
        lines = [i.starts_line for i in dis.get_instructions(code)
                 if i.starts_line is not None]
        return lines[0], sorted(set(lines[1:]))

    @staticmethod
    def _line_of_store(attr):
        import dis
        line = None
        for ins in dis.get_instructions(MutationAuthority.revoke.__code__):
            if ins.starts_line is not None:
                line = ins.starts_line
            if ins.opname == "STORE_ATTR" and ins.argval == attr:
                return line
        raise AssertionError("no store of %s in revoke" % attr)

    @staticmethod
    def _inject(line, authority):
        """Raise `_SimulatedInterrupt` before `line` of `revoke` runs."""
        import sys
        code = MutationAuthority.revoke.__code__
        fired = []

        def local(frame, event, arg):
            if event == "line" and frame.f_lineno == line and not fired:
                fired.append(line)
                raise _SimulatedInterrupt("injected at line %d" % line)
            return local

        def global_(frame, event, arg):
            return local if frame.f_code is code else None

        previous = sys.gettrace()
        sys.settrace(global_)
        try:
            authority.revoke(reason="injected")
        except _SimulatedInterrupt:
            pass
        finally:
            sys.settrace(previous)
        assert fired == [line], "the injection did not fire at %d" % line

    def _refused_promptly(self, authority):
        """`require_allowed` from another thread: (refused, finished)."""
        box = {}

        def call():
            try:
                authority.require_allowed()
                box["result"] = "admitted"
            except MutationHaltError:
                box["result"] = "refused"

        t = threading.Thread(target=call)
        t.start()
        t.join(timeout=self.JOIN)
        return box.get("result"), not t.is_alive()

    # -- 79-81: structure and census --------------------------------------

    def test_79_revoke_linearises_at_its_first_instruction(self):
        import dis
        ins = [i for i in dis.get_instructions(MutationAuthority.revoke)
               if i.opname not in ("RESUME", "NOP", "CACHE")][:3]
        assert [(i.opname, i.argval) for i in ins] == [
            ("LOAD_CONST", True), ("LOAD_FAST", "self"),
            ("STORE_ATTR", "_admission_closed")], ins

    def test_80_the_latch_assignments_are_exactly_two(self):
        tree = ast.parse(_source())
        cls = [n for n in tree.body if isinstance(n, ast.ClassDef)
               and n.name == "MutationAuthority"][0]
        found = []
        for fn in [n for n in cls.body if isinstance(n, ast.FunctionDef)]:
            for node in ast.walk(fn):
                targets = (node.targets if isinstance(node, ast.Assign)
                           else [node.target]
                           if isinstance(node, (ast.AnnAssign,
                                                ast.AugAssign)) else [])
                for t in targets:
                    if isinstance(t, ast.Attribute) \
                            and t.attr == "_admission_closed":
                        found.append((fn.name,
                                      ast.literal_eval(node.value)))
        assert sorted(found) == [("__init__", False), ("revoke", True)]
        revoke = [n for n in cls.body if isinstance(n, ast.FunctionDef)
                  and n.name == "revoke"][0]
        first = revoke.body[1]          # body[0] is the docstring
        assert isinstance(first, ast.Assign)
        assert ast.unparse(first) == "self._admission_closed = True"
        code = _code_only()
        for forbidden in ("setattr(", "delattr(", "__dict__"):
            assert forbidden not in code, forbidden

    def test_81_every_admission_path_calls_require_allowed(self):
        root = _repo_root()
        paths = sorted((root / "core").glob("*.py")) + [
            root / "main.py", root / "streamlit_app.py"]
        sites = set()
        for path in paths:
            rel = path.relative_to(root).as_posix()
            if rel == MODULE:
                continue
            tree = ast.parse(path.read_text())
            for cls in [n for n in tree.body if isinstance(n, ast.ClassDef)]:
                for fn in [n for n in cls.body
                           if isinstance(n, ast.FunctionDef)]:
                    for node in ast.walk(fn):
                        if (isinstance(node, ast.Call)
                                and isinstance(node.func, ast.Attribute)
                                and node.func.attr == "require_allowed"):
                            sites.add((rel, cls.name + "." + fn.name))
        assert sites == {
            ("core/mutation_lease.py", "MutationLeaseManager.acquire"),
            ("core/liquidation_permit.py",
             "LiquidationAuthorizer.issue_capability"),
            ("core/liquidation_permit.py", "LiquidationAuthorizer.authorize"),
            ("core/liquidation_permit.py", "LiquidationAuthorizer.consume"),
            # FULL D8: selection check 8 and the per-attempt grant (L_A),
            # both inside the coordinator lock, both AFTER the lease.
            ("core/d8_shutdown.py",
             "D8ShutdownCoordinator.require_selection_admissible"),
            ("core/d8_shutdown.py", "D8ShutdownCoordinator._grant_locked"),
        }, sorted(sites)

    # -- 82-84, 88, 90: lock-free refusal and publication ------------------

    def test_82_a_latched_authority_refuses_without_taking_the_lock(self):
        authority = _authority()
        authority.revoke(reason="ambiguous", client_order_id=COID)
        assert authority._lock.acquire(timeout=1)
        try:
            result, finished = self._refused_promptly(authority)
        finally:
            authority._lock.release()
        assert finished, "refusal waited for the authority lock"
        assert result == "refused"

    def test_83_state_reports_revoked_once_latched(self):
        authority = _authority()
        self._latch_without_publication(authority)
        assert authority.state is MutationAuthorityState.REVOKED
        with pytest.raises(MutationHaltError) as excinfo:
            authority.require_allowed()
        assert excinfo.value.reason is None, "nothing was published"

    def test_84_snapshot_stays_the_coherent_published_view(self):
        """
        THE DOCUMENTED DIVERGENCE. With the latch set but publication
        interrupted, the published record still says ALLOWED with no
        reason while admission is already refused. It is coherent (no
        REVOKED-without-reason), and it is never a permission predicate.
        """
        authority = _authority()
        self._latch_without_publication(authority)
        snap = authority.snapshot()
        assert snap.state is MutationAuthorityState.ALLOWED
        assert snap.reason is None and snap.client_order_id is None
        with pytest.raises(MutationHaltError):
            authority.require_allowed()
        authority.revoke(reason="published", client_order_id=COID)
        snap = authority.snapshot()
        assert snap.state is MutationAuthorityState.REVOKED
        assert snap.reason == "published"
        assert snap.client_order_id == COID

    def test_88_first_published_reason_wins_after_an_unpublished_commit(
            self):
        authority = _authority()
        self._latch_without_publication(authority, reason="lost")
        authority.revoke(reason="later")
        authority.revoke(reason="ignored")
        assert authority.snapshot().reason == "later"
        with pytest.raises(MutationHaltError) as excinfo:
            authority.require_allowed()
        assert excinfo.value.reason == "later"

    def test_90_a_held_lock_does_not_reopen_or_block_admission(self):
        """
        The N-9 model: the lock is held while a revocation is publishing.
        Admission refusal and `state` answer at once; `snapshot` WAITS --
        that wait is the accepted RD-16 residual, pinned as such.
        """
        authority = _authority()
        assert authority._lock.acquire(timeout=1)
        revoker = threading.Thread(
            target=lambda: authority.revoke(reason="blocked publication"))
        snapper_box = {}
        snapper = threading.Thread(
            target=lambda: snapper_box.setdefault(
                "snap", authority.snapshot()))
        try:
            revoker.start()
            latched = threading.Event()
            # POLLED WITHOUT THE LOCK. This thread holds the lock, and
            # `state` takes it until the latch is stored, so polling `state`
            # here could deadlock this thread on itself.
            for _ in range(10_000):
                if getattr(authority, "_admission_closed", False) is True:
                    latched.set()
                    break
                threading.Event().wait(0.001)
            assert latched.is_set(), "the latch was never stored"
            result, finished = self._refused_promptly(authority)
            assert finished and result == "refused"
            snapper.start()
            snapper.join(timeout=0.3)
            assert snapper.is_alive(), (
                "snapshot no longer waits on a held lock -- update the "
                "RD-16 residual documentation")
        finally:
            authority._lock.release()
        revoker.join(timeout=self.JOIN)
        snapper.join(timeout=self.JOIN)
        assert not revoker.is_alive() and not snapper.is_alive()
        assert snapper_box["snap"].state is MutationAuthorityState.REVOKED
        assert authority.snapshot().reason == "blocked publication"

    # -- 85-87: injected failures around the linearisation point -----------

    def test_85_an_interrupt_after_the_first_instruction_cannot_reopen_admission(  # noqa: E501
            self):
        import sys
        first, _ = self._revoke_lines()
        code = MutationAuthority.revoke.__code__
        executed = []

        def local(frame, event, arg):
            if event == "line":
                executed.append(frame.f_lineno)
            return local

        previous = sys.gettrace()
        sys.settrace(lambda f, e, a: local if f.f_code is code else None)
        try:
            _authority().revoke(reason="trace a fresh revocation")
        finally:
            sys.settrace(previous)
        assert executed and executed[0] == first, executed
        later = sorted(set(executed[1:]))
        assert len(later) >= 5, executed     # with, check, state, 3 diagnostics
        for line in later:
            authority = _authority()
            self._inject(line, authority)
            result, finished = self._refused_promptly(authority)
            assert finished and result == "refused", line
            assert authority.state is MutationAuthorityState.REVOKED, line

    def test_86_an_interrupt_before_the_first_instruction_is_the_documented_residual(  # noqa: E501
            self):
        """
        U1, PINNED AS A RESIDUAL (RD-11). A failure delivered before the
        latch store leaves authority ALLOWED; it propagates to the caller.
        If this ever starts refusing, the residual documentation is stale.
        """
        first, _ = self._revoke_lines()
        assert first == self._line_of_store("_admission_closed")
        authority = _authority()
        self._inject(first, authority)
        assert authority.state is MutationAuthorityState.ALLOWED
        authority.require_allowed()

    def test_87_no_single_allocation_failure_after_the_latch_reopens_admission(  # noqa: E501
            self):
        """
        Warm frame and a pre-bound method, so only `revoke`'s own body is
        under test: failing any ONE allocation k=0..29 must never leave
        admission open. Pre-call allocations are the accepted U1 residual
        (RD-15 a) and are deliberately excluded here.
        """
        _testcapi = pytest.importorskip("_testcapi")
        if not hasattr(_testcapi, "set_nomemory"):
            pytest.skip("_testcapi.set_nomemory unavailable")
        _authority().revoke(reason="warm")
        opened = []
        for k in range(30):
            authority = _authority()
            revoke = authority.revoke
            raised = False
            try:
                _testcapi.set_nomemory(k, k + 1)
                try:
                    revoke(reason="r")
                finally:
                    _testcapi.remove_mem_hooks()
            except MemoryError:
                raised = True
            if authority._admission_closed is not True:
                opened.append((k, raised))
        assert opened == []

    # -- 89: controlled-boundary concurrency --------------------------------

    def test_89_concurrent_admission_at_controlled_boundaries(self):
        import sys
        first, _ = self._revoke_lines()
        state_line = self._line_of_store("_state")
        code = MutationAuthority.revoke.__code__
        cases = {first: "admitted", state_line: "refused"}
        for line, expected in cases.items():
            authority = _authority()
            reached, gate = threading.Event(), threading.Event()

            def local(frame, event, arg, line=line):
                if event == "line" and frame.f_lineno == line:
                    reached.set()
                    gate.wait(self.JOIN)
                return local

            def revoker():
                sys.settrace(lambda f, e, a: local
                             if f.f_code is code else None)
                try:
                    authority.revoke(reason="paused")
                finally:
                    sys.settrace(None)

            t = threading.Thread(target=revoker)
            t.start()
            try:
                assert reached.wait(self.JOIN), line
                result, finished = self._refused_promptly(authority)
            finally:
                gate.set()
                t.join(timeout=self.JOIN)
            assert not t.is_alive()
            assert finished, "admission blocked at line %d" % line
            assert result == expected, (line, result)
            assert authority.snapshot().reason == "paused"
            with pytest.raises(MutationHaltError):
                authority.require_allowed()

    # -- 91-92: the locked recheck and lock-free `state` (review 710970a2) --

    @staticmethod
    def _line_of_lock_entry(func):
        """The source line whose instructions enter `func`'s `with` block."""
        import dis
        line = None
        for ins in dis.get_instructions(func.__code__):
            if ins.starts_line is not None:
                line = ins.starts_line
            if ins.opname in ("SETUP_WITH", "BEFORE_WITH"):
                return line
        raise AssertionError("no `with` block in %s" % func.__name__)

    @classmethod
    def _paused_thread(cls, call, func, line, box):
        """
        A daemon thread running `call()`, paused ONCE before `line` of
        `func` runs: `(thread, reached, gate)`. `box["result"]` becomes
        `call()`'s value, "refused" on `MutationHaltError`, or "raised ...".
        """
        import sys
        code = func.__code__
        reached, gate = threading.Event(), threading.Event()

        def local(frame, event, arg):
            if (event == "line" and frame.f_lineno == line
                    and not reached.is_set()):
                reached.set()
                gate.wait(cls.JOIN)
            return local

        def run():
            sys.settrace(lambda f, e, a: local if f.f_code is code else None)
            try:
                box["result"] = call()
            except MutationHaltError:
                box["result"] = "refused"
            except BaseException as exc:      # reported, never swallowed
                box["result"] = "raised %r" % (exc,)
            finally:
                sys.settrace(None)

        return threading.Thread(target=run, daemon=True), reached, gate

    def test_91_an_admission_that_read_the_latch_open_is_refused_under_the_lock(  # noqa: E501
            self):
        """
        THE LOCKED RECHECK, ISOLATED. An admitting thread passes the
        lock-free check while the latch is still OPEN and is paused before
        it takes the lock; revocation then commits; on resume it must be
        refused by the decision made under the lock -- never admitted on
        the open latch it read earlier.

        Both resumption orders are forced, not raced:
          * committed, UNPUBLISHED -- `revoke` is paused after its latch
            store and before its own lock, so `_state` (and `snapshot`)
            still say ALLOWED and only the latch re-check can refuse;
          * committed and published -- `revoke` has returned.
        Reaching the pause line proves the admitter took the locked path,
        so a pass cannot come from the early fast-path refusal.
        """
        admit_line = self._line_of_lock_entry(
            MutationAuthority.require_allowed)
        revoke_line = self._line_of_lock_entry(MutationAuthority.revoke)
        first, _ = self._revoke_lines()
        assert first < revoke_line, "the pause must follow the latch store"
        for published in (False, True):
            authority = _authority()
            abox, rbox = {}, {}

            def admit(authority=authority):
                authority.require_allowed()
                return "admitted"

            def revoke(authority=authority):
                authority.revoke(reason="race")
                return "returned"

            admitter, a_reached, a_gate = self._paused_thread(
                admit, MutationAuthority.require_allowed, admit_line, abox)
            revoker, r_reached, r_gate = self._paused_thread(
                revoke, MutationAuthority.revoke, revoke_line, rbox)
            try:
                admitter.start()
                assert a_reached.wait(self.JOIN), (
                    "admission never passed its open-latch check")
                assert authority.state is MutationAuthorityState.ALLOWED
                if published:
                    r_gate.set()
                    revoker.start()
                    revoker.join(timeout=self.JOIN)
                    assert not revoker.is_alive(), "revoke did not return"
                    assert (authority.snapshot().state
                            is MutationAuthorityState.REVOKED)
                else:
                    revoker.start()
                    assert r_reached.wait(self.JOIN), "revoke never latched"
                    # Committed, unpublished: the stale pre-lock state.
                    assert authority.state is MutationAuthorityState.REVOKED
                    snap = authority.snapshot()
                    assert snap.state is MutationAuthorityState.ALLOWED
                    assert snap.reason is None
                a_gate.set()
                admitter.join(timeout=self.JOIN)
                assert not admitter.is_alive(), "admission hung on resume"
                assert abox.get("result") == "refused", (published, abox)
            finally:
                a_gate.set()
                r_gate.set()
                admitter.join(timeout=self.JOIN)
                revoker.join(timeout=self.JOIN)
            assert not admitter.is_alive() and not revoker.is_alive()
            assert rbox.get("result") == "returned", rbox
            assert authority.snapshot().reason == "race"
            with pytest.raises(MutationHaltError):
                authority.require_allowed()

    def test_92_state_answers_revoked_while_the_lock_is_held(self):
        """
        `state` IS LOCK-FREE ONCE LATCHED. With the lock held (the N-9
        model), `revoke` stores its latch and then cannot publish. `state`,
        read on another thread, must answer REVOKED WITHOUT waiting for the
        lock; since nothing can be published while the lock is held, that
        answer can only come from the latch.

        Latch publication is observed through an `Event` set inside
        `revoke` after its first instruction, never by polling a lock-taking
        property. Every worker is a bounded daemon and the lock is released
        in `finally`, so a regression fails this node instead of hanging
        the run.
        """
        import sys
        revoke_line = self._line_of_lock_entry(MutationAuthority.revoke)
        code = MutationAuthority.revoke.__code__
        authority = _authority()
        latched = threading.Event()
        box = {}

        def local(frame, event, arg):
            if event == "line" and frame.f_lineno == revoke_line:
                latched.set()
            return local

        def revoker():
            sys.settrace(lambda f, e, a: local if f.f_code is code else None)
            try:
                authority.revoke(reason="publication behind a held lock")
            finally:
                sys.settrace(None)

        def read_state():
            box["state"] = authority.state

        r = threading.Thread(target=revoker, daemon=True)
        s = threading.Thread(target=read_state, daemon=True)
        assert authority._lock.acquire(timeout=1)
        try:
            r.start()
            assert latched.wait(self.JOIN), "revoke never reached its latch"
            s.start()
            s.join(timeout=self.JOIN)
            state_finished = not s.is_alive()
            refused, refusal_finished = self._refused_promptly(authority)
        finally:
            authority._lock.release()
        s.join(timeout=self.JOIN)
        r.join(timeout=self.JOIN)
        assert not s.is_alive() and not r.is_alive(), "a worker never ended"
        assert state_finished, "state waited for the authority lock"
        assert box["state"] is MutationAuthorityState.REVOKED
        assert refusal_finished and refused == "refused"
        snap = authority.snapshot()
        assert snap.state is MutationAuthorityState.REVOKED
        assert snap.reason == "publication behind a held lock"
