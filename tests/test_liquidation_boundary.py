"""
tests/test_liquidation_boundary.py -- circuit-breaker L2-D2B.

The protected liquidation boundary, exercised ONLY with strict fake adapters
over real temporary PAPER journals, a real `MutationRuntime`, a real
`CircuitBreaker` and a real `RiskTripCoordinator`. Every real broker and SDK
mutator, and the network, is trapped. No production module calls `execute`.

  * construction and adapter provenance: one boundary per runtime, composed
    from the runtime and the bootstrap-bound adapter only;
  * lifecycle admission: close-vs-execution races, busy close destroys
    nothing, the gate lock is never held across the lease wait;
  * ordering: PREPARED durable, then permit consumed, then ONE adapter call,
    then one outcome, then revocation -- before the lease is released;
  * every post-PREPARED exit revokes authority; pre-write refusals do not;
  * conversion: faithful ACKNOWLEDGED when representable, otherwise a
    minimal AMBIGUOUS; never REJECTED; never a second adapter call;
  * restart: the attempt stays debt and no second attempt is possible;
  * the legacy wrapper and the static caller census.
"""
import ast
import pathlib
import threading

import pytest

import core.liquidation_boundary as LB
import core.mutation_journal as J
import core.mutation_journal_record as R
from core.alpaca_client import ClosePositionResult, CloseOutcome
from core.alpaca_client import AlpacaClient
from core.liquidation_boundary import (
    LiquidationAdmissionClosedError,
    LiquidationBoundary,
    LiquidationBoundaryError,
    LiquidationLifecycleGate,
    LiquidationRuntimeBusyError,
    PaperLiquidationAdapter,
    issue_paper_liquidation_adapter,
)
from core.liquidation_permit import (
    LiquidationAuthorizationError,
    LiquidationPermitState,
    LiquidationRefusal,
)
from core.mutation_authority import MutationAuthorityState, MutationHaltError
from core.mutation_journal_record import (
    LiquidationOutcomeState as Out,
    LiquidationPositionResult as Res,
)
from core.mutation_replay_gate import (
    ReplayEligibility,
    classify_replay_eligibility,
)
from core.mutation_runtime import MutationRuntime

import tests.f17_tripwire as tw
from tests.test_liquidation_permit import (
    ACCOUNT,
    OTHER,
    _path,
    accept_trip,
    accepted_rows,
    open_session,
)

REPO = pathlib.Path(__file__).resolve().parent.parent
JOIN = 10.0
OID_A = "61e69015-8549-4bfd-b9c3-01e75843f47d"
OID_B = "3f2504e0-4f89-11d3-9a0c-0305e82c3301"

BROKER_CALLS = []


@pytest.fixture(autouse=True)
def _trap_real_broker(monkeypatch):
    import socket

    import core.alpaca_client as AC
    import core.order_executor as OE

    BROKER_CALLS.clear()

    def bomb(name):
        def _boom(*a, **k):
            BROKER_CALLS.append(name)
            raise AssertionError("real broker mutation attempted: %s" % name)
        return _boom

    monkeypatch.setattr(socket, "create_connection",
                        bomb("socket.create_connection"))
    for name in ("cancel_all_orders", "cancel_order", "liquidate_all",
                 "_mutate_once", "_with_retry"):
        monkeypatch.setattr(AC.AlpacaClient, name, bomb("client." + name))
    # `close_all_positions` is NOT trapped: it refuses by itself now, and
    # test_64 exercises that real refusal.
    for name in ("submit_order", "close_position"):
        monkeypatch.setattr(OE.OrderExecutor, name, bomb("executor." + name))
    from alpaca.trading.client import TradingClient
    for name in ("submit_order", "cancel_order_by_id", "cancel_orders",
                 "replace_order_by_id", "close_all_positions",
                 "close_position"):
        if hasattr(TradingClient, name):
            monkeypatch.setattr(TradingClient, name, bomb("sdk." + name))
    yield
    assert BROKER_CALLS == [], BROKER_CALLS


# ---------------------------------------------------------------------------
# Strict fake adapter client and builders
# ---------------------------------------------------------------------------

class FakeClient:
    """Defines ONLY `liquidate_all`; any other access raises."""

    def __init__(self, *, result=(), exc=None, on_call=None):
        self.calls = 0
        self.result = result
        self.exc = exc
        self.on_call = on_call

    def liquidate_all(self):
        self.calls += 1
        if self.on_call is not None:
            self.on_call()
        if self.exc is not None:
            raise self.exc
        return self.result


def genuine_client(fake, *, account=ACCOUNT, paper=True):
    """
    TEST-ONLY FIXTURE: a GENUINE `AlpacaClient` (exact type) built without
    `__init__` or network, the project's established convention. It
    resolved PAPER and captured `account` as its identity; its instance-
    level `liquidate_all` is the strict fake, so the class-level broker
    trap stays armed for every other path.
    """
    client = AlpacaClient.__new__(AlpacaClient)
    client._paper = paper
    client._account_id = account
    client.liquidate_all = fake.liquidate_all
    return client


def succ(symbol="SPY", order_id=OID_A):
    return ClosePositionResult(CloseOutcome.SUCCEEDED, symbol, 200,
                               order_id=order_id)


def failed(symbol="QQQ"):
    return ClosePositionResult(CloseOutcome.FAILED, symbol, 403,
                               failure_code=40310000)


def malformed():
    return ClosePositionResult(CloseOutcome.MALFORMED, None, 207,
                               reason="order_id_mismatch")


def build(tmp_path, *, client=None, dry_run=False, trip=True,
          account=ACCOUNT):
    session = open_session(tmp_path)
    client = client if client is not None else FakeClient()
    adapter = issue_paper_liquidation_adapter(
        genuine_client(client, account=account))
    rt = MutationRuntime(session=session, liquidation_adapter=adapter)
    if dry_run is not None:
        rt.liquidation_authorizer.declare_execution_policy(dry_run=dry_run)
    if trip:
        accept_trip(rt, tmp_path)
    return rt, client


def cap(rt):
    return rt.liquidation_authorizer.issue_capability()


def rows(tmp_path, kind):
    return pathlib.Path(_path(tmp_path)).read_text().count(
        '"record_type":"%s"' % kind)


@pytest.fixture
def armed(tmp_path):
    """A SAFE, declared, tripped runtime with a strict fake adapter."""
    rt, client = build(tmp_path)
    try:
        yield rt, client
    finally:
        try:
            rt.close()
        except LiquidationRuntimeBusyError:          # pragma: no cover
            pass


# ===========================================================================
# 1. Construction and adapter provenance
# ===========================================================================

class TestConstruction:

    def test_01_one_boundary_bound_to_the_runtime_and_adapter(self, armed):
        rt, client = armed
        b = rt.liquidation_boundary
        assert type(b) is LiquidationBoundary
        assert b._owner is rt and b._authorizer is rt.liquidation_authorizer
        assert type(b._adapter._client) is AlpacaClient
        assert b._adapter._client.liquidate_all == client.liquidate_all
        with pytest.raises(AttributeError):
            rt.liquidation_boundary = object()

    def test_02_no_adapter_or_no_authority_means_no_boundary(self, tmp_path):
        s = open_session(tmp_path / "a")
        rt = MutationRuntime(session=s)
        try:
            assert rt.liquidation_boundary is None
        finally:
            rt.close()

    def test_03_a_wrong_account_adapter_refuses_composition(self, tmp_path):
        """A GENUINE client of another account cannot be substituted."""
        with pytest.raises(LiquidationBoundaryError, match="different account"):
            build(tmp_path, account=OTHER, trip=False)

    def test_04_only_the_exact_adapter_type_is_accepted(self, tmp_path):
        class Duck:
            account_fingerprint = None
            mode = J.JournalMode.PAPER

            def invoke(self):
                raise AssertionError("never")

        s = open_session(tmp_path)
        Duck.account_fingerprint = s.writer.fingerprint
        with pytest.raises(TypeError):
            MutationRuntime(session=s, liquidation_adapter=Duck())
        s.close()

    def test_05_a_second_or_unadopted_boundary_refuses(self, tmp_path):
        rt, client = build(tmp_path)
        try:
            with pytest.raises(LiquidationBoundaryError, match="already"):
                LiquidationBoundary(owner=rt,
                                    lifecycle=LiquidationLifecycleGate(),
                                    adapter=rt.liquidation_boundary._adapter)
        finally:
            rt.close()

        s = open_session(tmp_path / "b")
        rt2 = MutationRuntime(session=s)        # no adapter -> no boundary
        rt2.liquidation_authorizer.declare_execution_policy(dry_run=False)
        accept_trip(rt2, tmp_path / "b")
        rogue_client = FakeClient()
        rogue = LiquidationBoundary(
            owner=rt2, lifecycle=LiquidationLifecycleGate(),
            adapter=issue_paper_liquidation_adapter(
                genuine_client(rogue_client)))
        try:
            with pytest.raises(LiquidationBoundaryError, match="not the one"):
                rogue.execute(capability=cap(rt2))
            assert rogue_client.calls == 0
            assert rows(tmp_path / "b", "liquidation_prepared") == 0
        finally:
            rt2.close()

    def test_06_nothing_can_be_swapped(self, armed):
        rt, _ = armed
        b = rt.liquidation_boundary
        for obj, name in ((b, "_adapter"), (b, "_authorizer"),
                          (b._adapter, "_client")):
            with pytest.raises(AttributeError):
                setattr(obj, name, object())
        import inspect
        params = inspect.signature(LiquidationBoundary.execute).parameters
        assert list(params) == ["self", "capability", "timeout"]
        public = sorted(n for n in dir(LiquidationBoundary)
                        if not n.startswith("_"))
        assert public == ["execute"], public


# ===========================================================================
# 2. Ordering, single invocation and revocation
# ===========================================================================

class TestOrdering:

    def test_10_prepared_and_permit_precede_the_one_call(self, tmp_path):
        seen = {}

        def on_call():
            w = rt.session.writer
            seen["attempt"] = w.liquidation_attempt
            seen["prepared_rows"] = rows(tmp_path, "liquidation_prepared")
            seen["permits"] = [e.state for e in
                               rt.liquidation_authorizer._entries]
            seen["authority"] = rt.mutation_authority.state
            seen["lease_active"] = rt.mutation_lease_manager.active
            seen["outcome"] = w.liquidation_outcome

        rt, client = build(tmp_path, client=FakeClient(on_call=on_call,
                                                       result=(succ(),)))
        result = rt.liquidation_boundary.execute(capability=cap(rt))
        assert client.calls == 1
        assert seen["attempt"] is not None and seen["prepared_rows"] == 1
        assert seen["permits"] == [LiquidationPermitState.CONSUMED]
        assert seen["authority"] is MutationAuthorityState.ALLOWED
        assert seen["lease_active"] is True
        assert seen["outcome"] is None
        assert result.attempt is seen["attempt"]
        assert result.outcome.outcome is Out.ACKNOWLEDGED
        assert rows(tmp_path, "liquidation_outcome") == 1
        assert rt.mutation_authority.state is MutationAuthorityState.REVOKED
        assert rt.mutation_lease_manager.active is False
        assert rt._liquidation_lifecycle.active == 0
        rt.close()

    def test_11_revocation_happens_before_the_lease_is_released(
            self, armed, monkeypatch):
        rt, _ = armed
        authority = rt.mutation_authority
        real = authority.revoke
        observed = []

        def spy(**kw):
            observed.append(rt.mutation_lease_manager.active)
            return real(**kw)
        monkeypatch.setattr(authority, "revoke", spy)
        rt.liquidation_boundary.execute(capability=cap(rt))
        assert observed == [True]

    def test_12_same_trip_concurrency_has_one_adapter_call(self, tmp_path):
        entered, release = threading.Event(), threading.Event()

        def on_call():
            entered.set()
            assert release.wait(JOIN)

        rt, client = build(tmp_path, client=FakeClient(on_call=on_call))
        c = cap(rt)
        out, errors = [], []

        def run():
            try:
                out.append(rt.liquidation_boundary.execute(capability=c))
            except BaseException as exc:
                errors.append(exc)

        t1 = threading.Thread(target=run)
        t1.start()
        assert entered.wait(JOIN)
        t2 = threading.Thread(target=run)
        t2.start()                   # admitted, then waits on the lease
        release.set()
        t1.join(JOIN)
        t2.join(JOIN)
        assert not t1.is_alive() and not t2.is_alive()
        assert client.calls == 1
        assert len(out) == 1 and len(errors) == 1
        assert isinstance(errors[0], MutationHaltError)
        assert rows(tmp_path, "liquidation_prepared") == 1
        rt.close()

    @pytest.mark.parametrize("case", ["undeclared", "dry_run", "no_trip",
                                      "revoked", "writer_closed",
                                      "foreign_capability"])
    def test_13_invalid_inputs_make_zero_calls_and_no_intent(self, tmp_path,
                                                             case):
        rt, client = build(
            tmp_path, dry_run={"undeclared": None,
                               "dry_run": True}.get(case, False),
            trip=case != "no_trip")
        authorizer = rt.liquidation_authorizer
        if case in ("undeclared", "dry_run"):
            capability = object()
        else:
            capability = cap(rt)
        if case == "revoked":
            rt.mutation_authority.revoke(reason="test")
        if case == "writer_closed":
            rt.session.writer.close()
        if case == "foreign_capability":
            other, _ = build(tmp_path / "other")
            capability = cap(other)
            other.close()
        with pytest.raises((LiquidationAuthorizationError, MutationHaltError)):
            rt.liquidation_boundary.execute(capability=capability)
        assert client.calls == 0
        if case != "writer_closed":
            assert rows(tmp_path, "liquidation_prepared") == 0
        if case not in ("revoked",):
            assert rt.mutation_authority.state is MutationAuthorityState.ALLOWED
        assert rt._liquidation_lifecycle.active == 0
        assert authorizer is rt.liquidation_authorizer
        rt.close()

    def test_14_a_pre_write_prepared_refusal_does_not_revoke(
            self, armed, tmp_path, monkeypatch):
        rt, client = armed
        real = J.frame_record

        def refuse_once(payload):
            if payload.get("record_type") == "liquidation_prepared":
                raise J.MutationJournalError("injected pre-write refusal")
            return real(payload)
        monkeypatch.setattr(J, "frame_record", refuse_once)
        with pytest.raises(J.MutationJournalError, match="pre-write"):
            rt.liquidation_boundary.execute(capability=cap(rt))
        assert client.calls == 0
        assert rt.session.writer.state is J.WriterState.READY
        assert rt.mutation_authority.state is MutationAuthorityState.ALLOWED
        assert rows(tmp_path, "liquidation_prepared") == 0


# ===========================================================================
# 3. Post-PREPARED exits: always revoke, never a second call
# ===========================================================================

class _Interrupt(BaseException):
    """Not an Exception: stands in for an asynchronous interrupt."""


class TestPostPreparedExits:

    def _after(self, rt, tmp_path, client, *, outcome_rows):
        assert client.calls <= 1
        assert rt.mutation_authority.state is MutationAuthorityState.REVOKED
        assert rt.mutation_lease_manager.active is False
        assert rt._liquidation_lifecycle.active == 0
        assert rows(tmp_path, "liquidation_prepared") == 1
        assert rows(tmp_path, "liquidation_outcome") == outcome_rows
        rt.close()                     # cleanup let close proceed

    def test_20_prepared_write_failure_revokes_and_never_calls(
            self, tmp_path, monkeypatch):
        rt, client = build(tmp_path)
        real = J._durability_barrier
        state = {"n": 0}

        def fail_on_prepared(fd):
            state["n"] += 1
            raise OSError("injected barrier failure")
        monkeypatch.setattr(J, "_durability_barrier", fail_on_prepared)
        with pytest.raises(OSError):
            rt.liquidation_boundary.execute(capability=cap(rt))
        monkeypatch.setattr(J, "_durability_barrier", real)
        assert client.calls == 0
        assert rt.session.writer.state is J.WriterState.POISONED
        assert rt.mutation_authority.state is MutationAuthorityState.REVOKED
        assert rt.mutation_authority.snapshot().reason \
            == LB.REVOKE_REASON_LIQUIDATION_UNCERTAIN
        assert rt._liquidation_lifecycle.active == 0
        rt.close()

    def test_21_permit_failure_after_prepared_revokes_without_a_call(
            self, armed, tmp_path, monkeypatch):
        rt, client = armed

        def refuse(permit, *, capability):
            raise LiquidationAuthorizationError(
                "injected", refusal=LiquidationRefusal.PERMIT_CONSUMED)
        monkeypatch.setattr(rt.liquidation_authorizer, "consume", refuse)
        with pytest.raises(LiquidationAuthorizationError, match="injected"):
            rt.liquidation_boundary.execute(capability=cap(rt))
        assert client.calls == 0
        assert rt.session.writer.liquidation_attempt is not None
        assert rt.mutation_authority.state is MutationAuthorityState.REVOKED
        assert rows(tmp_path, "liquidation_outcome") == 0

    def test_22_adapter_exception_records_ambiguous_and_revokes(
            self, tmp_path):
        class APIError(Exception):
            status_code = 403

        rt, client = build(tmp_path, client=FakeClient(exc=APIError("x")))
        result = rt.liquidation_boundary.execute(capability=cap(rt))
        assert client.calls == 1
        assert result.adapter_exception_type == "APIError"
        assert result.outcome.outcome is Out.AMBIGUOUS, \
            "a 4xx-looking error is NOT evidence of whole-operation refusal"
        assert result.outcome.evidence.exception_type == "APIError"
        self._after(rt, tmp_path, client, outcome_rows=1)

    def test_23_an_interrupt_from_the_adapter_is_recorded_then_reraised(
            self, tmp_path):
        rt, client = build(tmp_path, client=FakeClient(exc=_Interrupt()))
        with pytest.raises(_Interrupt):
            rt.liquidation_boundary.execute(capability=cap(rt))
        assert rt.session.writer.liquidation_outcome.outcome is Out.AMBIGUOUS
        self._after(rt, tmp_path, client, outcome_rows=1)

    def test_24_outcome_write_failure_revokes_and_does_not_retry(
            self, tmp_path, monkeypatch):
        rt, client = build(tmp_path, client=FakeClient(result=(succ(),)))
        writer = rt.session.writer
        real_write = writer._write_all
        state = {"n": 0}

        def fail_second(fd, data):
            state["n"] += 1
            if b"liquidation_outcome" in data:
                raise OSError("injected outcome write failure")
            return real_write(fd, data)
        monkeypatch.setattr(writer, "_write_all", fail_second)
        with pytest.raises(OSError):
            rt.liquidation_boundary.execute(capability=cap(rt))
        assert writer.state is J.WriterState.POISONED
        assert writer.liquidation_outcome is None
        self._after(rt, tmp_path, client, outcome_rows=0)

    @pytest.mark.parametrize("where", ["after_admission", "after_prepared",
                                       "after_permit", "after_adapter",
                                       "after_outcome"])
    def test_25_interruptions_leave_no_usable_state_and_let_close_proceed(
            self, tmp_path, monkeypatch, where):
        rt, client = build(tmp_path, client=FakeClient(result=(succ(),)))
        authorizer = rt.liquidation_authorizer
        writer = rt.session.writer
        if where == "after_admission":
            def boom(**kw):
                raise _Interrupt("after admission")
            monkeypatch.setattr(authorizer, "authorize", boom)
        elif where == "after_prepared":
            real = writer.append_liquidation_prepared_at_next_seq

            def prepared_then_boom(record):
                real(record)
                raise _Interrupt("after PREPARED")
            monkeypatch.setattr(writer,
                                "append_liquidation_prepared_at_next_seq",
                                prepared_then_boom)
        elif where == "after_permit":
            real_consume = authorizer.consume

            def consume_then_boom(permit, *, capability):
                real_consume(permit, capability=capability)
                raise _Interrupt("after permit")
            monkeypatch.setattr(authorizer, "consume", consume_then_boom)
        elif where == "after_adapter":
            def boom_convert(*a, **k):
                raise _Interrupt("after adapter return")
            monkeypatch.setattr(LB, "_faithful_outcome", boom_convert)
        else:
            real_out = writer.append_liquidation_outcome_at_next_seq

            def outcome_then_boom(record):
                real_out(record)
                raise _Interrupt("after outcome durability")
            monkeypatch.setattr(writer,
                                "append_liquidation_outcome_at_next_seq",
                                outcome_then_boom)
        with pytest.raises(_Interrupt):
            rt.liquidation_boundary.execute(capability=cap(rt))
        assert client.calls == (1 if where in ("after_adapter",
                                               "after_outcome") else 0)
        assert rt._liquidation_lifecycle.active == 0
        assert rt.mutation_lease_manager.active is False
        if where == "after_admission":
            assert rt.mutation_authority.state \
                is MutationAuthorityState.ALLOWED
            assert rows(tmp_path, "liquidation_prepared") == 0
        else:
            assert rt.mutation_authority.state \
                is MutationAuthorityState.REVOKED
            assert rows(tmp_path, "liquidation_prepared") == 1
        rt.close()
        assert rt.liquidation_authorizer.closed is True


# ===========================================================================
# 4. Lifecycle admission versus close
# ===========================================================================

class TestLifecycle:

    def test_30_close_wins_then_execution_refuses_before_the_lease(
            self, tmp_path):
        rt, client = build(tmp_path)
        c = cap(rt)
        rt.close()
        with pytest.raises(LiquidationAdmissionClosedError):
            rt.liquidation_boundary.execute(capability=c)
        assert client.calls == 0
        assert rows(tmp_path, "liquidation_prepared") == 0

    def test_31_close_during_the_adapter_call_refuses_and_destroys_nothing(
            self, tmp_path):
        entered, release = threading.Event(), threading.Event()

        def on_call():
            entered.set()
            assert release.wait(JOIN)

        rt, client = build(tmp_path, client=FakeClient(on_call=on_call))
        c = cap(rt)
        done = []
        t = threading.Thread(
            target=lambda: done.append(
                rt.liquidation_boundary.execute(capability=c)))
        t.start()
        assert entered.wait(JOIN)
        with pytest.raises(LiquidationRuntimeBusyError):
            rt.close()
        # NOTHING was closed, and admission is now closed.
        assert rt.session.writer.state is J.WriterState.READY
        assert rt.liquidation_authorizer.closed is False
        assert rt._liquidation_lifecycle.admitting is False
        assert rt._liquidation_lifecycle.active == 1
        release.set()
        t.join(JOIN)
        assert not t.is_alive() and len(done) == 1
        assert done[0].outcome.outcome is Out.ACKNOWLEDGED
        rt.close()                      # now it proceeds
        assert rt.session.writer.state is J.WriterState.CLOSED

    def test_32_close_during_outcome_handling_refuses(self, tmp_path,
                                                      monkeypatch):
        rt, client = build(tmp_path, client=FakeClient(result=(succ(),)))
        writer = rt.session.writer
        real = writer.append_liquidation_outcome_at_next_seq
        entered, release = threading.Event(), threading.Event()

        def slow_outcome(record):
            entered.set()
            assert release.wait(JOIN)
            return real(record)
        monkeypatch.setattr(writer, "append_liquidation_outcome_at_next_seq",
                            slow_outcome)
        c = cap(rt)
        t = threading.Thread(
            target=lambda: rt.liquidation_boundary.execute(capability=c))
        t.start()
        assert entered.wait(JOIN)
        with pytest.raises(LiquidationRuntimeBusyError):
            rt.close()
        assert writer.state is J.WriterState.READY
        release.set()
        t.join(JOIN)
        assert not t.is_alive()
        assert rows(tmp_path, "liquidation_outcome") == 1
        rt.close()

    def test_33_the_gate_lock_is_not_held_while_waiting_for_the_lease(
            self, tmp_path):
        rt, client = build(tmp_path)
        c = cap(rt)
        held, release = threading.Event(), threading.Event()

        def hold_lease():
            with rt.mutation_lease_manager.acquire():
                held.set()
                assert release.wait(JOIN)

        holder = threading.Thread(target=hold_lease)
        holder.start()
        assert held.wait(JOIN)
        errors = []
        waiter = threading.Thread(target=lambda: _capture(
            errors, lambda: rt.liquidation_boundary.execute(capability=c)))
        waiter.start()
        # Bounded wait for the waiter to be admitted into its scope.
        for _ in range(200):
            if rt._liquidation_lifecycle.active == 1:
                break
            threading.Event().wait(0.01)
        assert rt._liquidation_lifecycle.active == 1
        # close() returns promptly with BUSY: it did not wait behind the
        # lease, and nothing was closed.
        with pytest.raises(LiquidationRuntimeBusyError):
            rt.close()
        release.set()
        holder.join(JOIN)
        waiter.join(JOIN)
        assert not waiter.is_alive()
        assert client.calls == 1
        rt.close()

    def test_34_a_scope_is_retired_only_by_its_own_context(self):
        gate = LiquidationLifecycleGate()
        public = sorted(n for n in dir(gate) if not n.startswith("_"))
        assert public == ["active", "admitting", "close_admission"], public
        with gate._scope():
            assert gate.active == 1
            with pytest.raises(LiquidationRuntimeBusyError):
                gate.close_admission()
        assert gate.active == 0
        gate.close_admission()                   # now quiescent
        with pytest.raises(LiquidationAdmissionClosedError):
            with gate._scope():
                pass


def _capture(errors, fn):
    try:
        fn()
    except BaseException as exc:                 # pragma: no cover
        errors.append(exc)


# ===========================================================================
# 5. Response conversion and framing
# ===========================================================================

class TestConversion:

    @pytest.mark.parametrize("result,expect", [
        ((), ()),
        ((succ(),), (Res.SUCCEEDED,)),
        ((succ(), failed(), malformed()),
         (Res.SUCCEEDED, Res.FAILED, Res.MALFORMED)),
    ])
    def test_40_representable_answers_are_acknowledged_faithfully(
            self, tmp_path, result, expect):
        rt, client = build(tmp_path, client=FakeClient(result=result))
        out = rt.liquidation_boundary.execute(capability=cap(rt)).outcome
        assert out.outcome is Out.ACKNOWLEDGED
        assert tuple(o.result for o in out.observations) == expect
        if result and result[0].outcome is CloseOutcome.SUCCEEDED:
            assert out.observations[0].order_id == OID_A
        # Still debt: ACKNOWLEDGED (empty included) clears nothing.
        assert rt.mutation_authority.state is MutationAuthorityState.REVOKED
        rt.close()

    @pytest.mark.parametrize("case", [
        "too_many", "unicode_overflow", "not_a_tuple", "bad_entry",
        "unknown_reason"])
    def test_41_unrepresentable_answers_become_minimal_ambiguous(
            self, tmp_path, case):
        if case == "too_many":
            result = tuple(succ("S%d" % i) for i in range(
                R.MAX_LIQUIDATION_OBSERVATIONS + 1))
        elif case == "unicode_overflow":
            sym = "é" * R.MAX_LIQUIDATION_SYMBOL_TEXT
            result = tuple(succ(sym) for _ in range(
                R.MAX_LIQUIDATION_OBSERVATIONS))
        elif case == "not_a_tuple":
            result = [succ()]
        elif case == "bad_entry":
            result = (object(),)
        else:
            result = (ClosePositionResult(CloseOutcome.MALFORMED, None, 207,
                                          reason="brand_new_token"),)
        rt, client = build(tmp_path, client=FakeClient(result=result))
        out = rt.liquidation_boundary.execute(capability=cap(rt)).outcome
        assert client.calls == 1
        assert out.outcome is Out.AMBIGUOUS
        assert out.observations == () and out.evidence is None
        assert rows(tmp_path, "liquidation_outcome") == 1
        rt.close()

    def test_42_rejected_is_never_produced(self):
        src = pathlib.Path(LB.__file__).read_text()
        tree = ast.parse(src)
        uses = [n for n in ast.walk(tree) if isinstance(n, ast.Attribute)
                and n.attr == "REJECTED"]
        assert uses == []

    def test_43_a_pre_write_outcome_refusal_falls_back_once(
            self, tmp_path, monkeypatch):
        rt, client = build(tmp_path, client=FakeClient(result=(succ(),)))
        real = J.frame_record
        state = {"refused": 0}

        def refuse_ack(payload):
            if payload.get("record_type") == "liquidation_outcome" \
                    and payload.get("outcome") == "acknowledged" \
                    and payload.get("seq") != LB._PREFLIGHT_SEQ:
                state["refused"] += 1
                raise J.MutationJournalError("injected size refusal")
            return real(payload)
        monkeypatch.setattr(J, "frame_record", refuse_ack)
        writer = rt.session.writer
        real_append = writer.append_liquidation_outcome_at_next_seq
        seen = []

        def observe(record):
            # The fallback append happens only after a PRE-WRITE refusal:
            # the writer is still READY and nothing has been published.
            seen.append((record.outcome, writer.state,
                         writer.liquidation_outcome))
            return real_append(record)
        monkeypatch.setattr(writer, "append_liquidation_outcome_at_next_seq",
                            observe)
        out = rt.liquidation_boundary.execute(capability=cap(rt)).outcome
        assert state["refused"] == 1
        assert out.outcome is Out.AMBIGUOUS
        assert [o for o, _, _ in seen] == [Out.ACKNOWLEDGED, Out.AMBIGUOUS]
        assert seen[1][1] is J.WriterState.READY and seen[1][2] is None
        assert client.calls == 1, "never a second adapter call"
        assert rows(tmp_path, "liquidation_outcome") == 1
        rt.close()


# ===========================================================================
# 6. Restart: the attempt stays debt
# ===========================================================================

class TestRestart:

    def test_50_restart_retains_debt_and_prevents_another_attempt(
            self, tmp_path):
        rt, client = build(tmp_path, client=FakeClient(result=(succ(),)))
        rt.liquidation_boundary.execute(capability=cap(rt))
        rt.close()
        session = open_session(tmp_path, create=False)
        verdict = classify_replay_eligibility(session)
        assert verdict.eligibility is ReplayEligibility.RECONCILIATION_REQUIRED
        fresh_client = FakeClient()
        rt2 = MutationRuntime(
            session=session,
            liquidation_adapter=issue_paper_liquidation_adapter(
                genuine_client(fresh_client)))
        try:
            assert rt2.mutation_authority is None
            assert rt2.liquidation_authorizer is None
            assert rt2.liquidation_boundary is None
            assert fresh_client.calls == 0
            assert accepted_rows(tmp_path) == 1
        finally:
            rt2.close()


# ===========================================================================
# 7. Legacy wrapper and static caller census
# ===========================================================================

class TestCensus:
    """
    STATIC CENSUS, NOT A SANDBOX. These walks catch ordinary direct,
    aliased and qualified references; they do not claim to see arbitrary
    reflection (`getattr` with computed names, `__dict__` access, and so
    on). The behavioural tests above are the authority on what runs.
    """

    def _walk(self):
        for path in tw.production_paths():
            yield path.name, ast.parse(path.read_text())

    def test_60_the_bulk_call_has_exactly_one_application_route(self):
        calls, refs = [], []
        for name, tree in self._walk():
            owner = {}
            for fn in ast.walk(tree):
                if isinstance(fn, ast.FunctionDef):
                    for n in ast.walk(fn):
                        owner.setdefault(id(n), fn.name)
            for n in ast.walk(tree):
                if isinstance(n, ast.Call) \
                        and isinstance(n.func, ast.Attribute) \
                        and n.func.attr in ("liquidate_all",
                                            "close_all_positions"):
                    calls.append((name, owner.get(id(n)), n.func.attr))
                elif isinstance(n, ast.Attribute) \
                        and n.attr == "close_all_positions" \
                        and not isinstance(n.ctx, ast.Store):
                    refs.append((name, owner.get(id(n))))
        # INVOCATIONS: only the bound adapter's one `liquidate_all`.
        assert calls == [("liquidation_boundary.py", "invoke",
                          "liquidate_all")], calls
        # A CALLABLE REFERENCE, not an invocation: the client passes the SDK
        # method to its single-attempt primitive.
        assert refs == [("alpaca_client.py", "liquidate_all")], refs

    def test_61_construction_and_execution_sites(self):
        built, executes, boundary_refs = [], [], []
        for name, tree in self._walk():
            for n in ast.walk(tree):
                if isinstance(n, ast.Call):
                    f = n.func
                    fname = f.attr if isinstance(f, ast.Attribute) else \
                        getattr(f, "id", None)
                    if fname in ("PaperLiquidationAdapter",
                                 "LiquidationBoundary",
                                 "LiquidationLifecycleGate"):
                        built.append((name, fname))
                if isinstance(n, ast.Attribute) \
                        and n.attr == "liquidation_boundary":
                    boundary_refs.append(name)
        # The adapter is minted ONLY inside its issuer; the runtime builds
        # the boundary and gate; the bootstrap is the issuer's ONE caller.
        assert sorted(built) == [
            ("liquidation_boundary.py", "PaperLiquidationAdapter"),
            ("mutation_runtime.py", "LiquidationBoundary"),
            ("mutation_runtime.py", "LiquidationLifecycleGate")], built
        issuers = []
        for name, tree in self._walk():
            for n in ast.walk(tree):
                if isinstance(n, ast.Call):
                    f = n.func
                    fname = f.attr if isinstance(f, ast.Attribute) else \
                        getattr(f, "id", None)
                    if fname == "issue_paper_liquidation_adapter":
                        issuers.append(name)
        assert issuers == ["mutation_bootstrap.py"], issuers
        # NO PRODUCTION EXECUTION CALLER: nothing outside the boundary
        # module reaches the runtime's boundary at all.
        assert sorted(set(boundary_refs)) == ["liquidation_boundary.py"], \
            boundary_refs

    def test_62_the_boundary_imports_no_broker_or_wiring_module(self):
        tree = ast.parse(pathlib.Path(LB.__file__).read_text())
        # `core.alpaca_client` is imported LAZILY, inside the issuer only,
        # for the exact-type provenance check; nothing else from it is used.
        assert tw.imported_core_modules(tree) == {
            "core.alpaca_client",
            "core.liquidation_permit", "core.mutation_journal",
            "core.mutation_journal_record", "core.mutation_journal_session",
            "core.mutation_runtime"}
        tops = tw.imported_top_levels(tree)
        assert tops <= {"__future__", "datetime", "threading", "contextlib",
                        "typing", "core"}, tops

    def test_63_the_boundary_names_no_next_seq_or_raw_append(self):
        tree = ast.parse(pathlib.Path(LB.__file__).read_text())
        attrs = {n.attr for n in ast.walk(tree)
                 if isinstance(n, ast.Attribute)}
        assert "next_seq" not in attrs
        for raw in ("append_prepared", "append_transition",
                    "_append_payload_locked", "_poison", "_lock"):
            assert raw not in attrs or raw == "_lock", raw

    def test_64_the_legacy_wrapper_refuses_without_client_contact(self):
        from unittest.mock import MagicMock

        from core.order_executor import (
            LegacyLiquidationRefused,
            OrderExecutor,
        )
        from tests.conftest import protected_capabilities
        boundary, lease_manager = protected_capabilities()
        client = MagicMock(name="client")
        ex = OrderExecutor(client, MagicMock(), config={"broker": {}},
                           logger=MagicMock(), dry_run=False,
                           submission_boundary=boundary,
                           mutation_lease_manager=lease_manager)
        with pytest.raises(LegacyLiquidationRefused):
            ex.close_all_positions(reason="circuit_breaker")
        assert client.mock_calls == []


# ===========================================================================
# 8. Adapter provenance: only a genuine PAPER client earns a route
# ===========================================================================

class TestProvenance:
    """
    THE SUPPORTED-INTERFACE BYPASS THIS CLOSES: a public adapter
    constructor plus a matching fingerprint string let an arbitrary object
    become the broker-capable route. Now only `issue_paper_liquidation_
    adapter` mints an adapter, only over an exact `AlpacaClient` that
    resolved PAPER, and the fingerprint comes from that client.
    """

    def test_70_the_previous_public_route_is_refused(self, tmp_path):
        session = open_session(tmp_path)
        try:
            fake = FakeClient()
            with pytest.raises(TypeError, match="_key"):
                PaperLiquidationAdapter(
                    client=fake,
                    account_fingerprint=session.writer.fingerprint)
            with pytest.raises(TypeError):
                PaperLiquidationAdapter(
                    _key=object(), client=fake,
                    account_fingerprint=session.writer.fingerprint)
            assert fake.calls == 0
        finally:
            session.close()

    def test_71a_an_unresolved_genuine_client_raises_not_issues(self):
        """
        The genuine client's own `is_paper` refuses a mode it never
        resolved (here a truthy non-bool); no adapter is issued.
        """
        with pytest.raises(RuntimeError, match="trading mode"):
            issue_paper_liquidation_adapter(
                genuine_client(FakeClient(), paper=1))

    @pytest.mark.parametrize("make", ["duck", "subclass", "not_paper",
                                      "none"])
    def test_71_only_a_genuine_paper_client_is_issued_an_adapter(self,
                                                                 make):
        class Duck:
            is_paper = True

            def account_identity(self):
                return ACCOUNT

            def liquidate_all(self):
                raise AssertionError("never")

        class Sub(AlpacaClient):
            pass

        if make == "duck":
            client = Duck()
        elif make == "subclass":
            client = Sub.__new__(Sub)
            client._paper, client._account_id = True, ACCOUNT
        elif make == "not_paper":
            client = genuine_client(FakeClient(), paper=False)
        else:
            client = None
        assert issue_paper_liquidation_adapter(client) is None

    def test_72_an_unissued_adapter_composes_no_boundary(self, tmp_path):
        session = open_session(tmp_path)
        fake = FakeClient()
        rt = MutationRuntime(
            session=session,
            liquidation_adapter=issue_paper_liquidation_adapter(fake))
        try:
            assert rt.liquidation_boundary is None
            assert rt.liquidation_authorizer is not None, \
                "direct runtime fixtures keep only their intended privileges"
            assert fake.calls == 0
        finally:
            rt.close()

    def test_73_a_genuine_foreign_client_cannot_be_substituted(self,
                                                               tmp_path):
        foreign = issue_paper_liquidation_adapter(
            genuine_client(FakeClient(), account=OTHER))
        assert foreign is not None
        assert foreign.account_fingerprint == J.account_fingerprint(
            J.JournalMode.PAPER, OTHER)
        session = open_session(tmp_path)
        try:
            with pytest.raises(LiquidationBoundaryError,
                               match="different account"):
                MutationRuntime(session=session, liquidation_adapter=foreign)
        finally:
            session.close()

    def test_74_the_fingerprint_is_derived_from_the_client(self):
        adapter = issue_paper_liquidation_adapter(
            genuine_client(FakeClient(), account=ACCOUNT))
        assert adapter.account_fingerprint == J.account_fingerprint(
            J.JournalMode.PAPER, ACCOUNT)
        import inspect
        params = inspect.signature(issue_paper_liquidation_adapter).parameters
        assert list(params) == ["client"], "no caller-supplied account"

    def test_75_issued_evidence_cannot_be_copied_or_reshaped(self):
        import copy
        import pickle
        adapter = issue_paper_liquidation_adapter(genuine_client(FakeClient()))
        for clone in (copy.copy, copy.deepcopy, pickle.dumps):
            with pytest.raises(TypeError):
                clone(adapter)
        with pytest.raises(AttributeError):
            adapter._client = object()
        with pytest.raises(AttributeError):
            adapter._account_fingerprint = "x"

    def test_76_a_legitimate_issue_composes_and_executes(self, tmp_path):
        rt, client = build(tmp_path, client=FakeClient(result=(succ(),)))
        try:
            assert type(rt.liquidation_boundary) is LiquidationBoundary
            out = rt.liquidation_boundary.execute(capability=cap(rt))
            assert out.outcome.outcome is Out.ACKNOWLEDGED
            assert client.calls == 1
        finally:
            rt.close()
