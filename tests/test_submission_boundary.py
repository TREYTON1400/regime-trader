"""
tests/test_submission_boundary.py -- F17-5: the unwired submission boundary.

Offline only. Real journal under `tmp_path`, real permit registry, fake
mutation callables; an autouse guard hard-fails any socket.

WHAT THIS SLICE LANDS. `SubmissionBoundary` sequences one broker mutation:
derive the identity through `new_prepared_record` alone, stamp it on the
caller's request, prove the request still matches, write PREPARED durably,
grant the one first-submit permit, spend it, prove the request STILL
matches, call the injected callable exactly once, and record exactly one
outcome transition. Nothing in production constructs it -- a census below
pins ZERO production consumers, because the moment one appears this stops
being an unwired slice.

WHY THE COLLABORATORS ARE REAL. The load-bearing property is an ORDERING
one, and ordering is only provable against things that actually enforce
their own contracts. A fake registry would happily grant twice; a fake
writer would accept any sequence number. So the journal and the registry
are real and only the broker is fake -- which is also the only collaborator
that cannot be exercised offline.

THE MUTATION CALLABLE IS THE SEAM. Every broker outcome in this file is a
fake `mutate` that returns or raises. That is what lets a 504, a reset and
an identity mismatch all be tested deterministically, with no venue and no
network.
"""

import ast
import pathlib
import socket
import time
from datetime import datetime, timezone

import pytest

from core.mutation_journal import MutationJournalWriter, WriterState
from core.mutation_journal_record import (
    JournalOrderType,
    JournalRecordError,
    JournalSide,
    JournalState,
    JournalTimeInForce,
    Observation,
)
from core.mutation_journal_session import JournalOrigin, JournalSession
from core.order_intent import IntentKind, new_intent
from core.submission_boundary import (
    DRIFT_CHECKED_FIELDS,
    RequestDriftError,
    SUBMISSION_REJECTED_STATUSES,
    SubmissionBoundary,
    SubmissionBoundaryError,
    SubmissionOutcome,
)
from core.submission_permit import (
    PermitState,
    SubmissionPermitError,
    SubmissionPermitRegistry,
)
from tests.conftest import journal_session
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

UTC = timezone.utc
NOW = datetime(2026, 9, 14, 17, 30, 0, tzinfo=UTC)

TRADE_A = "11111111-2222-4333-8444-555555555555"
TRADE_B = "66666666-7777-4888-8999-aaaaaaaaaaaa"


def _repo_root():
    return pathlib.Path(__file__).resolve().parent.parent


def _source(relpath):
    return (_repo_root() / relpath).read_text()


def _code_only(relpath="core/submission_boundary.py"):
    """
    The module's source with every docstring and comment removed.

    WHY NOT A PLAIN SUBSTRING BAN ON THE WHOLE FILE, which is what the older
    tripwires use. Those work because the modules they guard never NAME the
    things they must not do. This module does the opposite deliberately: its
    docstrings explain at length why it does not open a journal, does not
    call `encode_client_order_id`, does not reconcile and does not return a
    `FillResult`. A whole-file ban would fail on the explanation and pass on
    the deletion of it -- exactly backwards.

    So the structural assertions below run against CODE, which is what they
    actually mean, and are correspondingly stronger: a word may be discussed
    freely and still never executed.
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


def _called(relpath="core/submission_boundary.py"):
    """Every function/method name the module actually calls."""
    tree = ast.parse(_source(relpath))
    return {n.func.id if isinstance(n.func, ast.Name)
            else getattr(n.func, "attr", "")
            for n in ast.walk(tree) if isinstance(n, ast.Call)}


def _referenced(relpath="core/submission_boundary.py"):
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


class _Request:
    """
    A stand-in for an Alpaca order request.

    MUTABLE ON PURPOSE, and that is not a convenience: `LimitOrderRequest`
    is a pydantic model with no frozen config, so `request.qty = 999`
    succeeds on the real thing. A frozen fake would quietly make the drift
    tests vacuous -- they would pass because nothing could drift, not
    because the boundary caught it. `test_45` pins the real SDK object
    against this assumption.
    """

    def __init__(self, *, symbol="SPY", side="buy", time_in_force="day",
                 type="limit", qty=10.0, notional=None, limit_price=100.05):
        self.symbol = symbol
        self.side = side
        self.time_in_force = time_in_force
        self.type = type
        self.qty = qty
        self.notional = notional
        self.limit_price = limit_price
        self.client_order_id = None


class _MarketRequest:
    """A request with NO `limit_price` attribute at all, like the SDK's."""

    def __init__(self, *, symbol="BTC/USD", side="buy", time_in_force="gtc",
                 notional=100.0):
        self.symbol = symbol
        self.side = side
        self.time_in_force = time_in_force
        self.type = "market"
        self.qty = None
        self.notional = notional
        self.client_order_id = None


class _Order:
    """What a successful broker call returns."""

    def __init__(self, client_order_id, order_id="broker-1"):
        self.client_order_id = client_order_id
        self.id = order_id


class _APIError(Exception):
    """An alpaca-py-shaped error: `status_code`, and a parsing `code`."""

    def __init__(self, status_code=None, code=None, message="boom"):
        super().__init__(message)
        self.status_code = status_code
        self._code = code

    @property
    def code(self):
        if self._code is None:
            raise ValueError("body is not JSON")
        return self._code


def _entry(trade_id=TRADE_A, kind=IntentKind.ENTRY, ordinal=1):
    return new_intent(trade_id, kind, ordinal)


def _params(**over):
    """The record parameters matching `_Request`'s defaults."""
    base = dict(symbol="SPY", side=JournalSide.BUY,
                order_type=JournalOrderType.LIMIT,
                time_in_force=JournalTimeInForce.DAY,
                now=NOW, qty=10.0, limit_price=100.05)
    base.update(over)
    return base


def _ok(request):
    """A mutation callable that acknowledges whatever it is given."""
    return _Order(request.client_order_id)


class _Recorder:
    """
    Records the order of every collaborator call.

    WRAPS THE REAL OBJECTS rather than replacing them, so the sequence being
    asserted is the sequence that really happened against a real journal and
    a real registry.
    """

    def __init__(self, session, registry):
        self.calls = []
        self._session = session
        self._registry = registry

    def wrap(self):
        writer = self._session.writer
        registry = self._registry
        calls = self.calls

        # PATCHED ON THE ATOMIC METHODS, because those are what the boundary
        # calls now. The wrappers RETURN what the real methods return: the
        # atomic appends hand back the durable record carrying the sequence
        # the journal assigned, and the boundary rebinds to it. A wrapper
        # that swallowed the return value would feed the boundary `None` and
        # make every ordering test vacuous in a way that still passed.
        real_prepared = writer.append_prepared_at_next_seq
        real_transition = writer.append_transition_at_next_seq
        real_grant = registry.grant
        real_consume = registry.consume_before_send

        def prepared(record):
            calls.append("append_prepared")
            return real_prepared(record)

        def transition(record):
            calls.append("append_transition")
            return real_transition(record)

        def grant(coid):
            calls.append("grant")
            return real_grant(coid)

        def consume(permit):
            calls.append("consume")
            return real_consume(permit)

        writer.append_prepared_at_next_seq = prepared
        writer.append_transition_at_next_seq = transition
        registry.grant = grant
        registry.consume_before_send = consume
        return self

    def mutate(self, request):
        self.calls.append("mutate")
        return _ok(request)


class _Counter:
    """A mutation callable that counts calls and optionally raises."""

    def __init__(self, raises=None, returns=None):
        self.count = 0
        self.seen = []
        self._raises = raises
        self._returns = returns

    def __call__(self, request):
        self.count += 1
        self.seen.append(request.client_order_id)
        if self._raises is not None:
            raise self._raises
        if self._returns is not None:
            return self._returns(request)
        return _ok(request)


def _boundary(tmp_path_session, registry=None):
    return SubmissionBoundary(tmp_path_session,
                              registry or SubmissionPermitRegistry())


# ===========================================================================
# 1-6  CONSTRUCTOR AND PROVENANCE
# ===========================================================================

class TestConstruction:

    def test_01_valid_dependencies_are_accepted(self, tmp_path):
        with journal_session(tmp_path) as session:
            b = SubmissionBoundary(session, SubmissionPermitRegistry())
            assert b.session is session

    def test_02_the_exact_objects_are_preserved(self, tmp_path):
        """
        IDENTITY, not equality. A copied session would be a second handle on
        one exclusive authority; a copied registry would know nothing of
        what the process has already sent.
        """
        with journal_session(tmp_path) as session:
            registry = SubmissionPermitRegistry()
            b = SubmissionBoundary(session, registry)
            assert b.session is session
            assert b.registry is registry

    @pytest.mark.parametrize("bogus", [
        object(), "session", 42, [], None,
    ])
    def test_03_a_wrong_session_type_is_refused(self, bogus):
        with pytest.raises(TypeError):
            SubmissionBoundary(bogus, SubmissionPermitRegistry())

    def test_04_a_bare_writer_is_refused_as_a_session(self, tmp_path):
        with journal_session(tmp_path) as session:
            with pytest.raises(TypeError):
                SubmissionBoundary(session.writer, SubmissionPermitRegistry())

    @pytest.mark.parametrize("bogus", [object(), "registry", 42, [], None])
    def test_05_a_wrong_registry_type_is_refused(self, tmp_path, bogus):
        with journal_session(tmp_path) as session:
            with pytest.raises(TypeError):
                SubmissionBoundary(session, bogus)

    def test_06_a_three_field_lookalike_session_is_refused(self, tmp_path):
        with journal_session(tmp_path) as session:
            with pytest.raises(TypeError):
                SubmissionBoundary((session.writer, None, None),
                                   SubmissionPermitRegistry())


class TestProvenance:
    """
    The deferred F17-5 injection finding, closed where it starts to matter.
    """

    def test_07_a_forged_session_is_refused_by_validate(self, tmp_path):
        """
        `isinstance` ACCEPTS THIS OBJECT. `JournalSession` is a NamedTuple,
        so a CREATED session carrying a replay can be built directly and
        passes every type check. `validate()` is the only thing that refuses
        it, and this boundary is the first consumer for which that matters.
        """
        with journal_session(tmp_path) as session:
            forged = JournalSession(writer=session.writer,
                                    origin=JournalOrigin.CREATED,
                                    replay=object())
            assert isinstance(forged, JournalSession), "isinstance accepts it"
            with pytest.raises(Exception) as excinfo:
                SubmissionBoundary(forged, SubmissionPermitRegistry())
            assert not isinstance(excinfo.value, TypeError), \
                "validate must be what refuses it, not the type check"

    def test_08_a_forged_session_writes_nothing(self, tmp_path):
        with journal_session(tmp_path) as session:
            before = session.writer.next_seq
            forged = JournalSession(writer=session.writer,
                                    origin=JournalOrigin.RESUMED, replay=None)
            with pytest.raises(Exception):
                SubmissionBoundary(forged, SubmissionPermitRegistry())
            assert session.writer.next_seq == before, "no record was written"

    def test_08a_a_direct_subclass_is_refused_by_type(self, tmp_path):
        """
        `validate()` CANNOT BE WHAT REFUSES A SUBCLASS, which is why the
        type check has to be exact.

        `test_07` builds a NamedTuple whose origin and replay disagree, and
        `validate()` catches it. A subclass needs no such inconsistency: it
        can be built CREATED with `replay=None` -- perfectly coherent, and
        `validate()` returns it happily. The only thing that distinguishes
        it from the session the journal handed out is its TYPE.
        """
        with journal_session(tmp_path) as session:
            class ForgedJournalSession(JournalSession):
                pass

            forged = ForgedJournalSession(session.writer,
                                          JournalOrigin.CREATED, None)
            assert isinstance(forged, JournalSession), (
                "isinstance accepts the subclass -- that is the point")
            assert forged.validate() is forged, (
                "the subclass is coherent; validate() cannot refuse it")

            with pytest.raises(TypeError) as excinfo:
                SubmissionBoundary(forged, SubmissionPermitRegistry())
            assert "exactly a JournalSession" in str(excinfo.value)

    def test_08b_an_alias_bound_subclass_is_refused(self, tmp_path):
        """
        THE BINDING SPELLING IS IRRELEVANT AT RUNTIME. A tuple-unpack alias
        defeats static base-resolution; `type(...) is` never looks at how
        the base was named, so the whole family is refused by one rule.
        """
        with journal_session(tmp_path) as session:
            (_Base,) = (JournalSession,)

            class AliasForged(_Base):
                pass

            forged = AliasForged(session.writer, JournalOrigin.CREATED, None)
            assert isinstance(forged, JournalSession)
            with pytest.raises(TypeError):
                SubmissionBoundary(forged, SubmissionPermitRegistry())

    def test_08c_a_refused_subclass_is_never_retained(self, tmp_path):
        """
        REJECTION HAPPENS BEFORE THE SESSION IS STORED OR USED. The type
        check is the first statement in `__init__`, so a refused subclass
        never becomes `self._session` and never reaches the writer -- no
        record is appended and the sequence does not move.
        """
        with journal_session(tmp_path) as session:
            before = session.writer.next_seq

            class ForgedJournalSession(JournalSession):
                pass

            forged = ForgedJournalSession(session.writer,
                                          JournalOrigin.CREATED, None)
            with pytest.raises(TypeError):
                SubmissionBoundary(forged, SubmissionPermitRegistry())
            assert session.writer.next_seq == before, "no record was written"

    def test_08d_the_exact_session_is_still_accepted(self, tmp_path):
        """
        THE OTHER DIRECTION. Tightening provenance must not narrow the
        accepted case: the genuine session is still taken, and taken
        BY IDENTITY, not by copy.
        """
        with journal_session(tmp_path) as session:
            registry = SubmissionPermitRegistry()
            boundary = SubmissionBoundary(session, registry)
            assert boundary.session is session
            assert boundary.registry is registry
            assert type(boundary.session) is JournalSession

    def test_09_validate_is_called_in_the_constructor(self):
        """Structural: `validate` is called, and inside `__init__`."""
        assert "validate" in _called()
        tree = ast.parse(_source("core/submission_boundary.py"))
        cls = [n for n in tree.body if isinstance(n, ast.ClassDef)
               and n.name == "SubmissionBoundary"][0]
        init = [n for n in cls.body
                if isinstance(n, ast.FunctionDef) and n.name == "__init__"][0]
        assert "validate" in {getattr(c.func, "attr", "")
                              for c in ast.walk(init)
                              if isinstance(c, ast.Call)}

    def test_10_no_writer_state_precheck_is_added(self):
        """
        The writer enforces its own state under the same lock as the write,
        so a pre-check would be redundant and immediately stale.
        """
        referenced = _referenced()
        for forbidden in ("WriterState", "_require_ready", "POISONED"):
            assert forbidden not in referenced, forbidden


# ===========================================================================
# 11-15  ORDERING -- the load-bearing group
# ===========================================================================

class TestOrdering:

    def test_11_the_happy_path_order_is_exact(self, tmp_path):
        with journal_session(tmp_path) as session:
            registry = SubmissionPermitRegistry()
            rec = _Recorder(session, registry).wrap()
            b = SubmissionBoundary(session, registry)
            out = b.submit(_entry(), _Request(), mutate=rec.mutate, **_params())
            assert out.state is JournalState.ACKNOWLEDGED
            assert rec.calls == ["append_prepared", "grant", "consume",
                                 "mutate", "append_transition"]

    def test_12_prepared_precedes_grant(self, tmp_path):
        with journal_session(tmp_path) as session:
            registry = SubmissionPermitRegistry()
            rec = _Recorder(session, registry).wrap()
            SubmissionBoundary(session, registry).submit(
                _entry(), _Request(), mutate=rec.mutate, **_params())
            assert rec.calls.index("append_prepared") < rec.calls.index("grant")

    def test_13_grant_precedes_consume(self, tmp_path):
        with journal_session(tmp_path) as session:
            registry = SubmissionPermitRegistry()
            rec = _Recorder(session, registry).wrap()
            SubmissionBoundary(session, registry).submit(
                _entry(), _Request(), mutate=rec.mutate, **_params())
            assert rec.calls.index("grant") < rec.calls.index("consume")

    def test_14_consume_precedes_mutate(self, tmp_path):
        with journal_session(tmp_path) as session:
            registry = SubmissionPermitRegistry()
            rec = _Recorder(session, registry).wrap()
            SubmissionBoundary(session, registry).submit(
                _entry(), _Request(), mutate=rec.mutate, **_params())
            assert rec.calls.index("consume") < rec.calls.index("mutate")

    def test_15_nothing_collaborates_between_consume_and_mutate(self, tmp_path):
        """
        ADJACENCY, not merely ordering. The only thing permitted between the
        permit being spent and the request going out is the final drift
        check, which touches no collaborator.
        """
        with journal_session(tmp_path) as session:
            registry = SubmissionPermitRegistry()
            rec = _Recorder(session, registry).wrap()
            SubmissionBoundary(session, registry).submit(
                _entry(), _Request(), mutate=rec.mutate, **_params())
            i = rec.calls.index("consume")
            assert rec.calls[i + 1] == "mutate"


# ===========================================================================
# 16-23  FAILURE GATES -- nothing is sent
# ===========================================================================

def _break_append_prepared(session, exc):
    """
    Make the REAL writer's `append_prepared_at_next_seq` raise *exc*.

    THE WRITER CANNOT BE WRAPPED. `JournalSession.validate()` requires
    `writer` to be a `MutationJournalWriter` instance, so a proxy object
    never survives construction -- `test_71` pins that. Patching the bound
    method on the real writer keeps the session genuine and still lets the
    append fail on demand.
    """
    def _raise(_record):
        raise exc
    session.writer.append_prepared_at_next_seq = _raise


class TestFailureGates:

    def test_16_append_prewrite_failure_sends_nothing(self, tmp_path):
        """
        A pre-write failure (bad seq, size bound, serialization) leaves the
        journal untouched and the writer usable -- and must leave no permit.
        """
        from core.mutation_journal import MutationJournalError
        with journal_session(tmp_path) as session:
            registry = SubmissionPermitRegistry()
            counter = _Counter()
            b = SubmissionBoundary(session, registry)
            _break_append_prepared(session, MutationJournalError("seq diverged"))
            with pytest.raises(MutationJournalError):
                b.submit(_entry(), _Request(), mutate=counter, **_params())
            assert counter.count == 0
            intent_id = "rt1-%s-en-1" % TRADE_A.replace("-", "")
            assert registry.state(intent_id) is PermitState.UNKNOWN

    def test_17_append_poisoning_failure_sends_nothing(self, tmp_path):
        from core.mutation_journal import JournalPoisonedError
        with journal_session(tmp_path) as session:
            registry = SubmissionPermitRegistry()
            counter = _Counter()
            b = SubmissionBoundary(session, registry)
            _break_append_prepared(session, JournalPoisonedError("poisoned"))
            with pytest.raises(JournalPoisonedError):
                b.submit(_entry(), _Request(), mutate=counter, **_params())
            assert counter.count == 0
            assert registry._states == {}, "no permit was created"

    def test_18_append_failure_writes_no_transition(self, tmp_path):
        from core.mutation_journal import MutationJournalError
        with journal_session(tmp_path) as session:
            before = session.writer.next_seq
            b = SubmissionBoundary(session, SubmissionPermitRegistry())
            _break_append_prepared(session, MutationJournalError("nope"))
            with pytest.raises(MutationJournalError):
                b.submit(_entry(), _Request(), mutate=_Counter(), **_params())
            assert session.writer.next_seq == before

    def test_19_grant_failure_sends_nothing(self, tmp_path):
        """
        The identity was already granted, so this flow may not have it. The
        durable PREPARED stands as the obligation.
        """
        with journal_session(tmp_path) as session:
            registry = SubmissionPermitRegistry()
            counter = _Counter()
            b = SubmissionBoundary(session, registry)
            registry.grant("rt1-%s-en-1" % TRADE_A.replace("-", ""))
            with pytest.raises(SubmissionPermitError):
                b.submit(_entry(), _Request(), mutate=counter, **_params())
            assert counter.count == 0

    def test_20_consume_failure_sends_nothing(self, tmp_path):
        with journal_session(tmp_path) as session:
            registry = SubmissionPermitRegistry()
            counter = _Counter()

            real_grant = registry.grant

            def grant_then_steal(coid):
                permit = real_grant(coid)
                registry.consume_before_send(permit)   # spend it underneath
                return permit

            registry.grant = grant_then_steal
            with pytest.raises(SubmissionPermitError):
                SubmissionBoundary(session, registry).submit(
                    _entry(), _Request(), mutate=counter, **_params())
            assert counter.count == 0

    def test_21_a_malformed_record_sends_nothing(self, tmp_path):
        """A LIMIT order with no price never reaches the journal."""
        with journal_session(tmp_path) as session:
            registry = SubmissionPermitRegistry()
            counter = _Counter()
            before = session.writer.next_seq
            with pytest.raises(JournalRecordError):
                SubmissionBoundary(session, registry).submit(
                    _entry(), _Request(limit_price=None),
                    mutate=counter, **_params(limit_price=None))
            assert counter.count == 0
            assert session.writer.next_seq == before
            assert registry._states == {}

    def test_22_a_non_callable_mutate_sends_nothing(self, tmp_path):
        with journal_session(tmp_path) as session:
            registry = SubmissionPermitRegistry()
            before = session.writer.next_seq
            with pytest.raises(TypeError):
                SubmissionBoundary(session, registry).submit(
                    _entry(), _Request(), mutate="not callable", **_params())
            assert session.writer.next_seq == before
            assert registry._states == {}

    def test_23_an_unstampable_request_sends_nothing(self, tmp_path):
        """
        The identity must reach the request BEFORE the record is durable.
        A request that refuses it is refused, with nothing written.
        """
        class _Frozen:
            symbol = "SPY"
            side = "buy"
            time_in_force = "day"
            type = "limit"
            qty = 10.0
            notional = None
            limit_price = 100.05

            def __setattr__(self, *_a):
                raise AttributeError("frozen")

        with journal_session(tmp_path) as session:
            registry = SubmissionPermitRegistry()
            counter = _Counter()
            before = session.writer.next_seq
            with pytest.raises(SubmissionBoundaryError) as excinfo:
                SubmissionBoundary(session, registry).submit(
                    _entry(), _Frozen(), mutate=counter, **_params())
            assert excinfo.value.prepared is False
            assert counter.count == 0
            assert session.writer.next_seq == before


# ===========================================================================
# 24-29  REQUEST DRIFT
# ===========================================================================

def _drift_on_append(session, request, field, value):
    """
    Mutate *request* the instant PREPARED becomes durable.

    This is the window that matters: the record is already on disk, so only
    a check made after the append -- and this boundary makes one immediately
    before the send -- can still catch it. Patches the real writer's bound
    method, because a proxy writer would not survive `validate()`.
    """
    real = session.writer.append_prepared_at_next_seq

    def _then_drift(record):
        # The durable record must still be returned: the boundary rebinds to
        # it, and the final pre-send drift check compares the REQUEST against
        # that record. Dropping the return value here would compare against
        # `None` and the test would stop proving anything.
        result = real(record)
        setattr(request, field, value)
        return result

    session.writer.append_prepared_at_next_seq = _then_drift


class TestRequestDrift:

    @pytest.mark.parametrize("field,value", [
        ("qty", 999.0),
        ("limit_price", 1.0),
        ("client_order_id", "rt1-deadbeef-en-1"),
        ("symbol", "TSLA"),
        ("side", "sell"),
        ("time_in_force", "gtc"),
    ])
    def test_24_drift_after_prepared_refuses_to_send(self, tmp_path,
                                                     field, value):
        """
        Mutated AFTER the record is durable, so only the final pre-send
        check can catch it. The broker must never be called.
        """
        with journal_session(tmp_path) as session:
            registry = SubmissionPermitRegistry()
            request = _Request()
            counter = _Counter()
            b = SubmissionBoundary(session, registry)
            _drift_on_append(session, request, field, value)
            with pytest.raises(RequestDriftError) as excinfo:
                b.submit(_entry(), request, mutate=counter, **_params())
            assert counter.count == 0, "no broker call"
            assert excinfo.value.prepared is True
            assert field in str(excinfo.value)

    def test_25_drift_before_prepared_writes_nothing(self, tmp_path):
        """A request that never matched costs nothing: no record, no permit."""
        with journal_session(tmp_path) as session:
            registry = SubmissionPermitRegistry()
            counter = _Counter()
            before = session.writer.next_seq
            with pytest.raises(RequestDriftError) as excinfo:
                SubmissionBoundary(session, registry).submit(
                    _entry(), _Request(qty=1.0), mutate=counter,
                    **_params(qty=10.0))
            assert excinfo.value.prepared is False
            assert counter.count == 0
            assert session.writer.next_seq == before
            assert registry._states == {}

    def test_26_drift_creates_no_second_permission(self, tmp_path):
        with journal_session(tmp_path) as session:
            registry = SubmissionPermitRegistry()
            request = _Request()
            b = SubmissionBoundary(session, registry)
            _drift_on_append(session, request, "qty", 999.0)
            with pytest.raises(RequestDriftError):
                b.submit(_entry(), request, mutate=_Counter(), **_params())
            coid = "rt1-%s-en-1" % TRADE_A.replace("-", "")
            assert registry.state(coid) is PermitState.CONSUMED
            with pytest.raises(SubmissionPermitError):
                registry.grant(coid)

    def test_27_the_request_is_not_silently_corrected(self, tmp_path):
        with journal_session(tmp_path) as session:
            request = _Request()
            b = SubmissionBoundary(session, SubmissionPermitRegistry())
            _drift_on_append(session, request, "qty", 999.0)
            with pytest.raises(RequestDriftError):
                b.submit(_entry(), request, mutate=_Counter(), **_params())
            assert request.qty == 999.0, "drifted value left alone"

    def test_28_a_market_request_without_limit_price_is_fine(self, tmp_path):
        """
        `MarketOrderRequest` has NO `limit_price` attribute, so the drift
        check must read defensively rather than crash on a market order.
        """
        with journal_session(tmp_path) as session:
            b = _boundary(session)
            out = b.submit(
                _entry(kind=IntentKind.MARKET), _MarketRequest(), mutate=_ok,
                symbol="BTC/USD", side=JournalSide.BUY,
                order_type=JournalOrderType.MARKET,
                time_in_force=JournalTimeInForce.GTC,
                now=NOW, notional=100.0)
            assert out.state is JournalState.ACKNOWLEDGED

    def test_29_every_record_semantic_field_is_checked(self):
        """The checked set covers identity plus every semantic field."""
        assert set(DRIFT_CHECKED_FIELDS) == {
            "client_order_id", "symbol", "side", "time_in_force", "type",
            "qty", "notional", "limit_price"}


# ===========================================================================
# 30-38  OUTCOME CLASSIFICATION
# ===========================================================================

def _transitions(path):
    """Every transition record in the journal at *path*, in order."""
    import json
    out = []
    for line in pathlib.Path(path).read_text().splitlines():
        payload = json.loads(line).get("payload", {})
        if payload.get("record_type") == "transition":
            out.append(payload)
    return out


class TestOutcomes:

    def test_30_matching_identity_acknowledges(self, tmp_path):
        with journal_session(tmp_path) as session:
            out = _boundary(session).submit(
                _entry(), _Request(), mutate=_ok, **_params())
            assert out.state is JournalState.ACKNOWLEDGED
            assert out.broker_order_id == "broker-1"
            assert out.exception is None
            rows = _transitions(session.writer.path)
            assert len(rows) == 1
            assert rows[0]["state"] == "acknowledged"
            assert rows[0]["prev_state"] == "prepared"

    def test_31_mismatched_identity_is_ambiguous(self, tmp_path):
        """
        Not REJECTED: the call SUCCEEDED, so something was applied. Not
        ACKNOWLEDGED: not provably ours.
        """
        with journal_session(tmp_path) as session:
            counter = _Counter(
                returns=lambda r: _Order("rt1-someoneelse-en-1", "broker-9"))
            out = _boundary(session).submit(
                _entry(), _Request(), mutate=counter, **_params())
            assert out.state is JournalState.AMBIGUOUS
            note = out.observation.note
            assert out.client_order_id in note
            assert "rt1-someoneelse-en-1" in note
            rows = _transitions(session.writer.path)
            assert len(rows) == 1 and rows[0]["state"] == "ambiguous"
            assert rows[0]["broker_order_id"] is None

    def test_32_a_matching_identity_with_no_order_id_is_ambiguous(self,
                                                                 tmp_path):
        """
        ACKNOWLEDGED requires a broker_order_id -- recording it without one
        "would discard the only handle on that order". No id is fabricated.
        """
        with journal_session(tmp_path) as session:
            counter = _Counter(
                returns=lambda r: _Order(r.client_order_id, order_id=None))
            out = _boundary(session).submit(
                _entry(), _Request(), mutate=counter, **_params())
            assert out.state is JournalState.AMBIGUOUS
            assert out.broker_order_id is None

    @pytest.mark.parametrize("status", [400, 401, 403, 422])
    def test_33_definitive_statuses_reject(self, tmp_path, status):
        with journal_session(tmp_path) as session:
            exc = _APIError(status_code=status)
            out = _boundary(session).submit(
                _entry(), _Request(), mutate=_Counter(raises=exc), **_params())
            assert out.state is JournalState.REJECTED
            assert out.exception is exc
            assert out.observation.http_status == status

    @pytest.mark.parametrize("status", [409, 429, 500, 502, 503, 504])
    def test_34_ambiguous_statuses_are_ambiguous(self, tmp_path, status):
        with journal_session(tmp_path) as session:
            exc = _APIError(status_code=status)
            out = _boundary(session).submit(
                _entry(), _Request(), mutate=_Counter(raises=exc), **_params())
            assert out.state is JournalState.AMBIGUOUS
            assert out.observation.http_status == status

    @pytest.mark.parametrize("exc", [
        TimeoutError("read timed out"),
        ConnectionResetError("reset by peer"),
        OSError("network unreachable"),
        ValueError("something unexpected"),
    ])
    def test_35_network_and_unexpected_failures_are_ambiguous(self, tmp_path,
                                                              exc):
        with journal_session(tmp_path) as session:
            out = _boundary(session).submit(
                _entry(), _Request(), mutate=_Counter(raises=exc), **_params())
            assert out.state is JournalState.AMBIGUOUS
            assert out.exception is exc
            assert out.observation.http_status is None
            assert out.observation.exception_type == type(exc).__name__

    def test_36_every_outcome_appends_exactly_one_transition(self, tmp_path):
        cases = [
            ("ok", _Counter()),
            ("reject", _Counter(raises=_APIError(status_code=400))),
            ("ambiguous", _Counter(raises=_APIError(status_code=503))),
            ("mismatch", _Counter(
                returns=lambda r: _Order("rt1-other-en-1", "b-2"))),
        ]
        for i, (_label, mutate) in enumerate(cases):
            sub = tmp_path / str(i)
            sub.mkdir()
            with journal_session(sub) as session:
                _boundary(session).submit(
                    _entry(), _Request(), mutate=mutate, **_params())
                assert len(_transitions(session.writer.path)) == 1

    def test_37_the_original_exception_is_not_translated(self, tmp_path):
        with journal_session(tmp_path) as session:
            exc = _APIError(status_code=503, message="upstream")
            out = _boundary(session).submit(
                _entry(), _Request(), mutate=_Counter(raises=exc), **_params())
            assert out.exception is exc, "same object, not a copy"

    def test_38_a_body_that_will_not_parse_does_not_break_classification(
            self, tmp_path):
        """`APIError.code` raises on an HTML body; that must mean 'no code'."""
        with journal_session(tmp_path) as session:
            exc = _APIError(status_code=503, code=None)
            out = _boundary(session).submit(
                _entry(), _Request(), mutate=_Counter(raises=exc), **_params())
            assert out.state is JournalState.AMBIGUOUS
            assert out.observation.broker_code is None


class TestFourOhFour:
    """
    The one classification this slice deliberately departs on.
    """

    def test_39_a_submission_404_is_ambiguous_not_rejected(self, tmp_path):
        """
        `PERMANENT_HTTP_STATUSES` contains 404 because F15 classified READS,
        where "resource does not exist" answers a GET. It is not evidence
        about a POST. REJECTED is terminal and asserts no order exists and
        none will, so a wrong REJECTED can never be corrected; AMBIGUOUS
        can. Where the evidence is thin the recoverable answer is the safe
        one.
        """
        with journal_session(tmp_path) as session:
            out = _boundary(session).submit(
                _entry(), _Request(),
                mutate=_Counter(raises=_APIError(status_code=404)),
                **_params())
            assert out.state is JournalState.AMBIGUOUS

    def test_40_the_boundary_set_excludes_404(self):
        assert 404 not in SUBMISSION_REJECTED_STATUSES
        assert SUBMISSION_REJECTED_STATUSES == frozenset({400, 401, 403, 422})

    def test_41_the_global_read_path_constant_is_unchanged(self):
        """This slice narrows its own rule; it does not edit F15's."""
        from core.alpaca_client import PERMANENT_HTTP_STATUSES
        assert PERMANENT_HTTP_STATUSES == frozenset({400, 401, 403, 404, 422})


# ===========================================================================
# 42-46  SINGLE ATTEMPT
# ===========================================================================

class TestSingleAttempt:

    @pytest.mark.parametrize("exc", [
        _APIError(status_code=429),
        _APIError(status_code=503),
        TimeoutError("timed out"),
        RuntimeError("unexpected"),
    ])
    def test_42_a_raising_callable_is_invoked_exactly_once(self, tmp_path, exc):
        with journal_session(tmp_path) as session:
            counter = _Counter(raises=exc)
            _boundary(session).submit(
                _entry(), _Request(), mutate=counter, **_params())
            assert counter.count == 1

    def test_43_a_successful_callable_is_invoked_exactly_once(self, tmp_path):
        with journal_session(tmp_path) as session:
            counter = _Counter()
            _boundary(session).submit(
                _entry(), _Request(), mutate=counter, **_params())
            assert counter.count == 1

    def test_44_no_retry_machinery_exists(self):
        called = _called()
        referenced = _referenced()
        for forbidden in ("_with_retry", "sleep", "_mutate_once"):
            assert forbidden not in called, forbidden
        assert "time" not in referenced
        # Scoped to the methods that reach the broker. `_describe_drift`
        # legitimately loops over the checked fields; what must never loop
        # is the send itself.
        tree = ast.parse(_source("core/submission_boundary.py"))
        cls = [n for n in tree.body if isinstance(n, ast.ClassDef)
               and n.name == "SubmissionBoundary"][0]
        for method in cls.body:
            if not isinstance(method, ast.FunctionDef):
                continue
            for node in ast.walk(method):
                if isinstance(node, (ast.For, ast.While, ast.AsyncFor)):
                    raise AssertionError(
                        "a loop in %s at line %d could resend a mutation"
                        % (method.name, node.lineno))
        # And the callable is invoked from exactly one place.
        submit = [n for n in cls.body
                  if isinstance(n, ast.FunctionDef) and n.name == "submit"][0]
        sends = [n for n in ast.walk(submit)
                 if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                 and n.func.id == "mutate"]
        assert len(sends) == 1, "exactly one call site for the mutation"

    def test_45_the_real_sdk_request_is_mutable(self):
        """
        PINS THE ASSUMPTION THE DRIFT TESTS REST ON. If a future alpaca-py
        froze its request models, `_Request` would no longer represent them
        and the drift tests would be guarding a hazard that no longer
        exists -- worth knowing either way.
        """
        from alpaca.trading.requests import LimitOrderRequest
        from alpaca.trading.enums import OrderSide, TimeInForce
        req = LimitOrderRequest(symbol="SPY", qty=1, side=OrderSide.BUY,
                                time_in_force=TimeInForce.DAY,
                                limit_price=100.0)
        req.qty = 999
        assert float(req.qty) == 999.0
        assert "client_order_id" in type(req).model_fields

    def test_46_sdk_and_journal_enum_values_agree(self):
        """What makes a value-based drift comparison correct."""
        from alpaca.trading.enums import OrderSide, TimeInForce, OrderType
        assert OrderSide.BUY.value == JournalSide.BUY.value
        assert OrderSide.SELL.value == JournalSide.SELL.value
        assert TimeInForce.DAY.value == JournalTimeInForce.DAY.value
        assert TimeInForce.GTC.value == JournalTimeInForce.GTC.value
        assert OrderType.LIMIT.value == JournalOrderType.LIMIT.value
        assert OrderType.MARKET.value == JournalOrderType.MARKET.value


# ===========================================================================
# 47-52  IDENTITY AND SEQUENCE
# ===========================================================================

class TestIdentity:

    def test_47_one_identity_is_used_everywhere(self, tmp_path):
        """
        The `PreparedRecord` is the authority. The test does not encode an
        id of its own to compare against -- that would be a second
        derivation path, which is the very thing being prevented.
        """
        import json
        with journal_session(tmp_path) as session:
            registry = SubmissionPermitRegistry()
            granted = []
            consumed = []
            real_grant, real_consume = (registry.grant,
                                        registry.consume_before_send)
            registry.grant = lambda c: (granted.append(c), real_grant(c))[1]
            registry.consume_before_send = lambda p: (
                consumed.append(p.client_order_id), real_consume(p))[1]

            request = _Request()
            out = SubmissionBoundary(session, registry).submit(
                _entry(), request, mutate=_ok, **_params())

            rows = [json.loads(l)["payload"]
                    for l in pathlib.Path(session.writer.path)
                    .read_text().splitlines()]
            prepared = [r for r in rows if r.get("record_type") == "prepared"][0]
            transition = [r for r in rows
                          if r.get("record_type") == "transition"][0]

            authority = prepared["client_order_id"]
            assert request.client_order_id == authority
            assert granted == [authority]
            assert consumed == [authority]
            assert transition["client_order_id"] == authority
            assert out.client_order_id == authority

    def test_48_encode_client_order_id_is_never_called_directly(self):
        """
        `new_prepared_record` is the sole derivation authority, and it takes
        no `client_order_id` parameter precisely so no caller can compute
        one another way.
        """
        assert "encode_client_order_id" not in _called()
        assert "encode_client_order_id" not in _referenced()
        assert "encode_client_order_id" not in _code_only()

    def test_49_submit_accepts_no_client_order_id_parameter(self):
        import inspect
        params = inspect.signature(SubmissionBoundary.submit).parameters
        assert "client_order_id" not in params

    def test_50_two_intents_get_distinct_identities_and_seqs(self, tmp_path):
        """
        No cached sequence or identity may bleed between submissions.
        """
        import json
        with journal_session(tmp_path) as session:
            b = _boundary(session)
            b.submit(_entry(TRADE_A), _Request(), mutate=_ok, **_params())
            b.submit(_entry(TRADE_B), _Request(), mutate=_ok, **_params())
            rows = [json.loads(l)["payload"]
                    for l in pathlib.Path(session.writer.path)
                    .read_text().splitlines()]
            records = [r for r in rows if "record_type" in r]
            seqs = [r["seq"] for r in records]
            assert seqs == sorted(seqs), "sequence numbers advance"
            assert len(set(seqs)) == len(seqs), "no duplicate seq"
            prepared = [r for r in records if r["record_type"] == "prepared"]
            assert len(prepared) == 2
            assert prepared[0]["client_order_id"] != \
                prepared[1]["client_order_id"]
            assert prepared[1]["seq"] == prepared[0]["seq"] + 2, \
                "one PREPARED and one transition between them"

    def test_51_each_intent_is_granted_and_consumed_exactly_once(self,
                                                                 tmp_path):
        with journal_session(tmp_path) as session:
            registry = SubmissionPermitRegistry()
            rec = _Recorder(session, registry).wrap()
            b = SubmissionBoundary(session, registry)
            b.submit(_entry(TRADE_A), _Request(), mutate=rec.mutate,
                     **_params())
            b.submit(_entry(TRADE_B), _Request(), mutate=rec.mutate,
                     **_params())
            assert rec.calls.count("grant") == 2
            assert rec.calls.count("consume") == 2
            assert rec.calls.count("mutate") == 2
            assert rec.calls.count("append_transition") == 2

    def test_52_the_journal_assigns_every_sequence(self, tmp_path):
        """
        WAS "next_seq is read live, not cached", with a source pin REQUIRING
        at least two `writer.next_seq` reads here. That pattern is exactly
        what lost a legitimate submission whenever two threads read the same
        value, so the pin is inverted: this boundary must now read the
        journal's sequence ZERO times and let the writer assign it under the
        lock that orders the append.

        AST, NOT TEXT. `next_seq` still appears in this module's prose,
        explaining why it is not read; a text count would fail on the
        explanation and pass on the deletion of it.
        """
        import ast

        tree = ast.parse(_source("core/submission_boundary.py"))
        reads = [n for n in ast.walk(tree)
                 if isinstance(n, ast.Attribute) and n.attr == "next_seq"]
        assert reads == [], "the boundary must not read the journal sequence"

        called = _called()
        assert "append_prepared_at_next_seq" in called
        assert "append_transition_at_next_seq" in called
        for raw in ("append_prepared", "append_transition"):
            assert raw not in called, (
                f"{raw} is the exact-sequence primitive; business logic must "
                f"use the atomic form so the journal owns allocation")

        with journal_session(tmp_path) as session:
            b = _boundary(session)
            for trade in (TRADE_A, TRADE_B):
                b.submit(_entry(trade), _Request(), mutate=_ok, **_params())
            # FIRST_RECORD_SEQ is 2, so four records occupy 2..5.
            assert session.writer.next_seq == 6, "2 x (prepared + transition)"


# ===========================================================================
# 53-58  RESOURCE OWNERSHIP AND NON-CREATION
# ===========================================================================

class TestOwnership:

    def test_53_the_boundary_does_not_close_the_session(self, tmp_path):
        with journal_session(tmp_path) as session:
            b = _boundary(session)
            b.submit(_entry(), _Request(), mutate=_ok, **_params())
            assert session.writer.state is WriterState.READY

    def test_54_no_close_is_reachable(self):
        assert "close" not in _called()
        assert not hasattr(SubmissionBoundary, "close")

    def test_55_nothing_is_cached(self, tmp_path):
        """
        Only the two injected dependencies and the logger are held. A cached
        writer, state or replay would report a health this object no longer
        has.
        """
        from core.mutation_journal_replay import ReplayResult
        with journal_session(tmp_path) as session:
            registry = SubmissionPermitRegistry()
            b = SubmissionBoundary(session, registry)
            b.submit(_entry(), _Request(), mutate=_ok, **_params())
            held = vars(b)
            assert set(held) == {"_session", "_registry", "_logger"}
            assert held["_session"] is session
            assert held["_registry"] is registry
            for name, value in held.items():
                assert not isinstance(
                    value, (WriterState, MutationJournalWriter,
                            ReplayResult)), name

    def test_56_the_boundary_creates_no_dependency(self):
        called = _called()
        for forbidden in ("open_journal_session", "resume_journal",
                          "MutationJournalWriter", "SubmissionPermitRegistry",
                          "JournalSession", "created", "resumed"):
            assert forbidden not in called, forbidden
        assert "allow_create" not in _referenced()
        assert "allow_create" not in _code_only()

    def test_57_no_module_or_class_level_state(self):
        """A shared registry would silently re-grant every identity."""
        tree = ast.parse(_source("core/submission_boundary.py"))
        boundary = [n for n in tree.body if isinstance(n, ast.ClassDef)
                    and n.name == "SubmissionBoundary"][0]
        for item in boundary.body:
            if isinstance(item, (ast.Assign, ast.AnnAssign)):
                raise AssertionError(
                    "class-level state at line %d would be shared by every "
                    "instance" % item.lineno)

    def test_58_replay_is_never_read(self):
        """
        F12 S4 NARROWED, NOT REMOVED. The boundary may now describe its own
        session (`provenance_binding`), which reads exactly two scalar facts
        of the verified replay: `mode` and `account_fingerprint`. Nothing
        else of the replay is read anywhere, and nothing replay-shaped is
        imported or named: no `ReplayResult`, no `IntentReplayState`, no
        `reconciliation`, no `intents`, no `next_seq`.
        """
        referenced = _referenced()
        for forbidden in ("ReplayResult", "IntentReplayState",
                          "reconciliation", "intents", "next_seq"):
            assert forbidden not in referenced, forbidden
        assert _replay_read_violations(
            _source("core/submission_boundary.py")) == []

    #: Each probe injects ONE forbidden replay read into an otherwise
    #: unchanged module; the detector must name it.
    _REPLAY_PROBES = (
        ("intents read in provenance_binding",
         "        writer = session.writer\n",
         "        writer = session.writer\n        _ = replay.intents\n",
         "replay.intents"),
        ("next_seq read in provenance_binding",
         "        writer = session.writer\n",
         "        writer = session.writer\n        _ = replay.next_seq\n",
         "replay.next_seq"),
        ("replay passed on whole",
         "        writer = session.writer\n",
         "        writer = session.writer\n        print(replay)\n",
         "bare replay"),
        ("replay read outside provenance_binding",
         "    def _log(self, level: str, message: str, *args: object) -> None:\n",
         "    def _log(self, level: str, message: str, *args: object) -> None:\n"
         "        _ = self._session.replay\n",
         "replay outside provenance_binding: _log"),
    )

    @pytest.mark.parametrize("label,anchor,injected,expected",
                             _REPLAY_PROBES,
                             ids=[p[0] for p in _REPLAY_PROBES])
    def test_58b_replay_read_detector_is_not_vacuous(
            self, label, anchor, injected, expected):
        src = _source("core/submission_boundary.py")
        assert src.count(anchor) == 1, label
        mutated = src.replace(anchor, injected)
        assert mutated != src
        violations = _replay_read_violations(mutated)
        assert any(expected in v for v in violations), (label, violations)

    def test_58c_injected_replay_result_name_is_caught(self):
        src = _source("core/submission_boundary.py")
        anchor = "        writer = session.writer\n"
        assert src.count(anchor) == 1
        tree = ast.parse(src.replace(
            anchor, anchor + "        _ = ReplayResult\n"))
        names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
        assert "ReplayResult" in names


#: F12 S4: the only replay attributes the boundary may read.
_REPLAY_ALLOWED_ATTRS = frozenset({"mode", "account_fingerprint"})


def _replay_read_violations(src):
    """
    Every read of a journal replay in `src`, other than the two scalar reads
    `provenance_binding` is allowed. `session.replay` may be taken only
    inside `SubmissionBoundary.provenance_binding`; there, the local `replay`
    may only be compared with `None` or have `mode` / `account_fingerprint`
    read from it.
    """
    tree = ast.parse(src)
    parent = {}
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            parent[child] = node

    def owner(node):
        chain = []
        while node in parent:
            node = parent[node]
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                chain.append(node.name)
            elif isinstance(node, ast.ClassDef):
                chain.append(node.name)
        return ".".join(reversed(chain))

    allowed_owner = "SubmissionBoundary.provenance_binding"
    out = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr == "replay":
            where = owner(node)
            if where != allowed_owner:
                out.append("replay outside provenance_binding: %s"
                           % where.split(".")[-1])
        if isinstance(node, ast.Name) and node.id == "replay":
            where = owner(node)
            if where != allowed_owner:
                out.append("replay outside provenance_binding: %s"
                           % where.split(".")[-1])
                continue
            if isinstance(node.ctx, ast.Store):
                continue
            up = parent[node]
            if isinstance(up, ast.Attribute) and up.value is node:
                if up.attr not in _REPLAY_ALLOWED_ATTRS:
                    out.append("replay.%s" % up.attr)
                continue
            if (isinstance(up, ast.Compare) and up.left is node
                    and len(up.ops) == 1 and isinstance(up.ops[0], ast.Is)
                    and isinstance(up.comparators[0], ast.Constant)
                    and up.comparators[0].value is None):
                continue
            out.append("bare replay at line %d" % node.lineno)
    return out


# ===========================================================================
# 59-63  RECONCILIATION AND CALLER BOUNDARIES
# ===========================================================================

class TestNoReconciliation:

    def test_59_no_lookup_is_performed(self):
        referenced = _referenced()
        for forbidden in ("lookup_order_by_client_order_id",
                          "OrderLookupOutcome", "OrderLookupResult",
                          "core.alpaca_client", "AlpacaClient",
                          "TradingClient"):
            assert forbidden not in referenced, forbidden
        assert "alpaca" not in _code_only()

    def test_60_no_reconciliation_state_is_emitted(self):
        referenced = _referenced()
        for forbidden in ("LOOKUP_REPORTED_ABSENT", "UNRESOLVED", "CLOSED"):
            assert forbidden not in referenced, forbidden

    def test_61_only_three_outcome_states_are_reachable(self, tmp_path):
        cases = [_Counter(),
                 _Counter(raises=_APIError(status_code=400)),
                 _Counter(raises=_APIError(status_code=503))]
        seen = set()
        for i, mutate in enumerate(cases):
            sub = tmp_path / str(i)
            sub.mkdir()
            with journal_session(sub) as session:
                out = _boundary(session).submit(
                    _entry(), _Request(), mutate=mutate, **_params())
                seen.add(out.state)
        assert seen == {JournalState.ACKNOWLEDGED, JournalState.REJECTED,
                        JournalState.AMBIGUOUS}

    def test_62_the_outcome_is_not_a_fill_result(self):
        referenced = _referenced()
        for forbidden in ("FillResult", "OrderRecord", "core.order_executor",
                          "filled_qty", "filled_avg_price"):
            assert forbidden not in referenced, forbidden
        assert issubclass(SubmissionOutcome, tuple), "immutable value object"

    def test_63_no_startup_or_shutdown_concepts(self):
        referenced = _referenced()
        for forbidden in ("orchestrator", "risk_manager", "RiskDecision",
                          "TradeSignal", "quote_fetcher", "dry_run"):
            assert forbidden not in referenced, forbidden


# ===========================================================================
# 64-67  PRODUCTION CALLER CENSUS
# ===========================================================================

class TestUnwired:

    #: The boundary defines the ordering contract; the one reviewed
    #: composition root is the only production module that may hold one.
    BOUNDARY_IMPORTERS = frozenset({"submission_boundary.py",
                                    tw.COMPOSITION_ROOT})

    #: The only production module that may CONSTRUCT a boundary -- which is
    #: how the boundary is guaranteed to receive the same session and the
    #: same registry the container itself owns.
    BOUNDARY_CONSTRUCTION_SITES = frozenset({tw.COMPOSITION_ROOT})

    def test_64_only_the_composition_root_imports_the_boundary(self):
        """
        NARROWED, NOT DELETED. The moment a RUNTIME module imports this, the
        ordering contract becomes live without review -- and every runtime
        module is still refused. Only the reviewed container, which has no
        callers of its own, may hold one.
        """
        offenders = tw.offending_importers(
            "submission_boundary", self.BOUNDARY_IMPORTERS)
        assert offenders == [], offenders

    def test_65_no_entry_point_imports_the_boundary(self):
        for rel in ("main.py", "streamlit_app.py"):
            assert "submission_boundary" not in _source(rel), rel

    def test_66_the_named_submission_modules_are_clean(self):
        """Named explicitly, so a later edit to any of them is caught here."""
        # F17-6 MOVES TWO OF THESE FROM "CLEAN" TO "SANCTIONED CONSUMER",
        # and keeps the third absolutely clean. The executor performs the
        # protected send and the orchestrator hands it the capability; the
        # broker client must never learn that journals exist.
        src = _source("core/alpaca_client.py")
        for forbidden in ("submission_boundary", "SubmissionBoundary",
                          "SubmissionOutcome"):
            assert forbidden not in src, ("core/alpaca_client.py", forbidden)

        # The two sanctioned modules may NAME the capability and must not
        # CONSTRUCT one -- `test_67` pins the composition root as the only
        # constructor, and this pins that neither of these two became a
        # second one.
        for rel in (tw.PROTECTED_SUBMIT_OWNER_REL, tw.LIFECYCLE_OWNER_REL):
            tree = ast.parse(_source(rel))
            built = [n.lineno for n in ast.walk(tree)
                     if isinstance(n, ast.Call)
                     and isinstance(n.func, ast.Name)
                     and n.func.id in ("SubmissionBoundary",
                                       "SubmissionPermitRegistry",
                                       "MutationLeaseManager",
                                       "MutationAuthority")]
            assert built == [], (rel, built)
            # ...and neither imports the classes it is not allowed to build.
            imported = {alias.name for n in ast.walk(tree)
                        if isinstance(n, ast.ImportFrom)
                        for alias in n.names}
            assert not (imported & {"SubmissionBoundary",
                                    "SubmissionPermitRegistry",
                                    "MutationLeaseManager",
                                    "MutationAuthority"}), (rel, sorted(imported))

    def test_67_only_the_composition_root_constructs_a_boundary(self):
        """
        THE SWEEP STILL INCLUDES `submission_boundary.py` ITSELF. It never
        constructed one and must not start: a module that builds its own
        boundary has decided which session and which registry that boundary
        gets, and those are exactly the two things the container exists to
        keep identical to its own.
        """
        offenders = tw.offending_construction_sites(
            self.BOUNDARY_CONSTRUCTION_SITES, "SubmissionBoundary")
        assert offenders == [], offenders

    def test_67a_the_boundary_allowlists_are_pinned_by_value(self):
        assert self.BOUNDARY_IMPORTERS == frozenset(
            {"submission_boundary.py", "mutation_runtime.py"}), \
            self.BOUNDARY_IMPORTERS
        assert self.BOUNDARY_CONSTRUCTION_SITES == frozenset(
            {"mutation_runtime.py"}), self.BOUNDARY_CONSTRUCTION_SITES
        for entry in self.BOUNDARY_IMPORTERS | self.BOUNDARY_CONSTRUCTION_SITES:
            assert entry.endswith(".py")
            assert "*" not in entry and "?" not in entry, "no globbing"


# ===========================================================================
# 68-70  EXISTING BEHAVIOUR FREEZE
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


class TestExistingBehaviourFrozen:

    def test_68_retry_topology_is_unchanged(self):
        # (with_retry sites, with_retry mutations, mutate_once sites,
        #  mutate_once reads). The third figure fell from 11 to 9 in F17-7
        # when both retry sends moved behind the one shared protected core;
        # the two ZEROES are the invariants and must never move.
        # 21 since the exact order-read primitive: one new bounded READ
        # site (`lookup_order_by_broker_order_id`). No mutation site moved.
        # FIVE mutate_once sites since F17 legacy-submission containment
        # retired four routes' own sends; both zeroes are unchanged.
        # FOUR since F17 close-position containment retired the
        # per-position close's raw send; both zeroes are unchanged.
        # 22 since F17 S1 Stage 1: one more bounded READ (named below); the
        # mutate_once figures and both zeroes are unchanged.
        # 23 since F12 S3: one more bounded READ (named below); the
        # mutate_once figures and both zeroes are unchanged.
        assert _topology() == (23, 0, 4, 0)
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

    def test_69_sdk_retry_codes_remain_empty(self):
        from core.alpaca_client import SDK_RETRY_CODES
        assert SDK_RETRY_CODES == []

    def test_70_production_requests_still_send_no_client_order_id(self):
        """
        The boundary stamps an identity onto a request the TEST builds. That
        is not authorisation for any wired production path to send one.
        """
        src = _source("core/order_executor.py")
        # F17-6: the executor now NAMES the keyword once, handing the
        # boundary-stamped identity to `revoke()` as correlation evidence.
        # What must remain impossible is the executor DECIDING one, and the
        # request census below is the direct proof that none reaches the wire.
        tw.assert_never_stamps_client_order_id(src, "core/order_executor.py")
        assert "encode_client_order_id" not in src
        tree = ast.parse(src)
        shapes = sorted({tuple(sorted(k.arg for k in n.keywords))
                         for n in ast.walk(tree)
                         if isinstance(n, ast.Call)
                         and isinstance(n.func, ast.Name)
                         and n.func.id in ("LimitOrderRequest",
                                           "MarketOrderRequest")})
        # F17 legacy-submission containment retired the bracket and notional
        # rebalance shapes with their routes.
        assert shapes == [
            ("limit_price", "qty", "side", "symbol", "time_in_force"),
            ("qty", "side", "symbol", "time_in_force"),
        ], shapes


# ===========================================================================
# 78-83  CONCURRENT SUBMISSION (GATE E, closed)
# ===========================================================================

def _prepareds(path):
    """Every PREPARED record in the journal at *path*, in order."""
    import json
    out = []
    for line in pathlib.Path(path).read_text().splitlines():
        payload = json.loads(line).get("payload", {})
        if payload.get("record_type") == "prepared":
            out.append(payload)
    return out


def _all_seqs(path):
    import json
    return [json.loads(line)["payload"]["seq"]
            for line in pathlib.Path(path).read_text().splitlines()]


def _run_together(fns, timeout=20):
    """
    Release every callable at the same instant and collect what happened.

    A barrier rather than sleeps: the threads are genuinely in flight
    together, and the test cannot pass by accidentally serialising.
    """
    import threading
    gate = threading.Barrier(len(fns))
    results, errors = [], []
    guard = threading.Lock()

    def wrap(fn):
        def go():
            gate.wait()
            try:
                value = fn()
                with guard:
                    results.append(value)
            except Exception as exc:                      # noqa: BLE001
                with guard:
                    errors.append(exc)
        return go

    threads = [threading.Thread(target=wrap(f)) for f in fns]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=timeout)
    assert not [t for t in threads if t.is_alive()], "deadlock"
    return results, errors


class TestConcurrentSubmission:
    """
    THE DEFECT THIS SECTION CLOSES. Both order-submitting paths in this
    application reach ONE shared journal writer. While the boundary read
    `writer.next_seq`, built a record, and appended a moment later, two
    threads could read the same number; the second append was then refused
    and a legitimate submission was LOST -- fail-closed, but lost to nothing
    but timing. This was reproduced here 3 times out of 3 before the fix.

    These tests are that reproduction with the expected result INVERTED:
    both submissions must now succeed, because the journal assigns the
    sequence inside the lock that orders the append.
    """

    def test_78_two_concurrent_submissions_both_succeed(self, tmp_path):
        with journal_session(tmp_path) as session:
            boundary = _boundary(session)

            def submit(trade):
                return boundary.submit(
                    _entry(trade_id=trade), _Request(), mutate=_ok,
                    **_params())

            results, errors = _run_together([
                lambda: submit(TRADE_A), lambda: submit(TRADE_B)])

            assert errors == [], [repr(e) for e in errors]
            assert len(results) == 2
            assert {o.state for o in results} == {JournalState.ACKNOWLEDGED}
            assert len({o.client_order_id for o in results}) == 2

    def test_79_the_journal_is_contiguous_and_complete(self, tmp_path):
        with journal_session(tmp_path) as session:
            boundary = _boundary(session)
            _run_together([
                lambda: boundary.submit(_entry(trade_id=TRADE_A), _Request(),
                                        mutate=_ok, **_params()),
                lambda: boundary.submit(_entry(trade_id=TRADE_B), _Request(),
                                        mutate=_ok, **_params())])

            path = session.writer.path
            seqs = _all_seqs(path)
            assert seqs == list(range(1, 6)), seqs      # header + 2 + 2
            assert len(seqs) == len(set(seqs))
            assert len(_prepareds(path)) == 2
            assert len(_transitions(path)) == 2
            assert session.writer.state is WriterState.READY

    def test_80_write_before_action_holds_per_intent(self, tmp_path):
        """
        THE INVARIANT THAT INTERLEAVING COULD HIDE. Counting records before
        the first broker call proves nothing once two threads interleave --
        thread B's PREPARED could be the one on disk. So each mutation
        callable looks for ITS OWN identity, which is only durable if that
        thread wrote before it acted.
        """
        with journal_session(tmp_path) as session:
            boundary = _boundary(session)
            seen = {}

            def mutate(request):
                ids = [p["client_order_id"] for p in
                       _prepareds(session.writer.path)]
                seen[request.client_order_id] = \
                    request.client_order_id in ids
                return _ok(request)

            _, errors = _run_together([
                lambda: boundary.submit(_entry(trade_id=TRADE_A), _Request(),
                                        mutate=mutate, **_params()),
                lambda: boundary.submit(_entry(trade_id=TRADE_B), _Request(),
                                        mutate=mutate, **_params())])

            assert errors == [], [repr(e) for e in errors]
            assert len(seen) == 2
            assert all(seen.values()), seen

    def test_81_concurrent_transitions_after_the_send(self, tmp_path):
        """
        The second append in each submission races too. Holding both threads
        INSIDE the broker call until both arrive guarantees the transition
        appends collide rather than happening to be ordered.
        """
        import threading
        with journal_session(tmp_path) as session:
            boundary = _boundary(session)
            both_sent = threading.Barrier(2, timeout=20)

            def mutate(request):
                order = _ok(request)
                both_sent.wait()
                return order

            results, errors = _run_together([
                lambda: boundary.submit(_entry(trade_id=TRADE_A), _Request(),
                                        mutate=mutate, **_params()),
                lambda: boundary.submit(_entry(trade_id=TRADE_B), _Request(),
                                        mutate=mutate, **_params())])

            assert errors == [], [repr(e) for e in errors]
            assert {o.state for o in results} == {JournalState.ACKNOWLEDGED}
            rows = _transitions(session.writer.path)
            assert len(rows) == 2
            assert {r["state"] for r in rows} == {"acknowledged"}
            assert len({r["client_order_id"] for r in rows}) == 2

    def test_82_each_outcome_carries_its_own_sequence(self, tmp_path):
        """
        A returned outcome that carried another thread's sequence would make
        every downstream correlation wrong. Each PREPARED seq must belong to
        exactly one identity.
        """
        with journal_session(tmp_path) as session:
            boundary = _boundary(session)
            _run_together([
                lambda: boundary.submit(_entry(trade_id=TRADE_A), _Request(),
                                        mutate=_ok, **_params()),
                lambda: boundary.submit(_entry(trade_id=TRADE_B), _Request(),
                                        mutate=_ok, **_params())])
            rows = _prepareds(session.writer.path)
            assert len({r["seq"] for r in rows}) == 2
            assert len({r["client_order_id"] for r in rows}) == 2

    def test_83_the_permit_registry_still_grants_once_each(self, tmp_path):
        """
        Concurrency must not have bought throughput by loosening the
        exactly-one-attempt guarantee.
        """
        with journal_session(tmp_path) as session:
            boundary = _boundary(session)
            counter = _Counter()
            _, errors = _run_together([
                lambda: boundary.submit(_entry(trade_id=TRADE_A), _Request(),
                                        mutate=counter, **_params()),
                lambda: boundary.submit(_entry(trade_id=TRADE_B), _Request(),
                                        mutate=counter, **_params())])
            assert errors == [], [repr(e) for e in errors]
            assert counter.count == 2
            assert len(set(counter.seen)) == 2
