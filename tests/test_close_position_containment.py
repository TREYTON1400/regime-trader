"""
tests/test_close_position_containment.py -- F17 close-position containment.

`OrderExecutor.close_position` was a callerless per-position close that
bypassed the reviewed boundaries: a `get_position` read under the canonical
symbol, a `MarketOrderRequest` with no client-order identity, a raw
`_mutate_once` send with no durable intent, no lease and no permit, an
exception path that recorded a possibly-accepted order as FAILED, and a
60-second fill poll. It is retired:

  * it refuses with `LegacySubmissionRefused` in EVERY mode -- PAPER, LIVE,
    dry-run, allowed or revoked authority -- and for any argument the
    preserved signature accepts, before reading `self` or its arguments,
    before the dry-run gate, and before any client/SDK access, position
    read, identity generation, order-log change, trade log, lease, permit,
    authority or journal access, fill wait or cancellation;
  * it echoes nothing the caller passed;
  * it is not rerouted to `submit_order` or to protected liquidation, and
    it never returns a result;
  * the active protected path is unchanged: durable PREPARED before
    contact, one attempt, the boundary's identity, ambiguity revokes
    authority and is retained as debt, and no blind resend.

`IntentKind.CLOSE` is a historical identity kind and is kept: journals that
already hold CLOSE records must keep replaying.

Static checks here are narrow: they pin the retired body and the absence of
production callers. They do not claim to detect arbitrary reflection.
"""
import ast
import inspect
import logging
import pathlib

import pytest

import core.order_executor as OE
from core.mutation_authority import MutationAuthorityState, MutationHaltError
from core.mutation_journal import JournalMode
from core.mutation_journal_replay import resume_journal
from core.order_executor import (FillResult, LegacySubmissionRefused,
                                 OrderExecutor)
from core.order_intent import (IntentKind, OrderIntent,
                               encode_client_order_id, new_intent)
from tests.test_d8a_shutdown_containment import _Tripwire
from tests.test_in_process_outstanding_target import (
    ACCOUNT,
    TRADE_ID,
    _client,
    _executor,
    _reconcile,
    _request_factory,
    runtime,  # noqa: F401 -- pytest fixture
)

REPO = pathlib.Path(__file__).resolve().parent.parent
BROKER_CALLS = []
SECRET = "PKSECRETDONOTECHO0001"


@pytest.fixture(autouse=True)
def _trap_real_broker(monkeypatch):
    import socket

    import core.alpaca_client as AC

    BROKER_CALLS.clear()

    def bomb(name):
        def _boom(*a, **k):
            BROKER_CALLS.append(name)
            raise AssertionError("real broker access attempted: %s" % name)
        return _boom

    monkeypatch.setattr(socket, "create_connection",
                        bomb("socket.create_connection"))
    for name in ("cancel_all_orders", "cancel_order", "liquidate_all",
                 "_mutate_once", "_with_retry", "get_position",
                 "get_positions", "get_latest_quote",
                 "lookup_order_by_broker_order_id"):
        if hasattr(AC.AlpacaClient, name):
            monkeypatch.setattr(AC.AlpacaClient, name, bomb("client." + name))
    from alpaca.trading.client import TradingClient
    for name in ("submit_order", "cancel_order_by_id", "cancel_orders",
                 "replace_order_by_id", "close_all_positions",
                 "close_position", "get_order_by_id"):
        if hasattr(TradingClient, name):
            monkeypatch.setattr(TradingClient, name, bomb("sdk." + name))
    yield
    assert BROKER_CALLS == [], BROKER_CALLS


#: Supported call shapes (positional + keyword), and malformed inputs the
#: preserved signature permits.
SHAPES = [
    (("SPY",), {}),
    (("SPY", "manual"), {}),
    (("SPY",), {"reason": "circuit_breaker"}),
    (("BTC/USD",), {"reason": "halt"}),
    ((), {"symbol": "ETH/USD", "reason": "manual"}),
    ((SECRET,), {"reason": SECRET}),
    ((None,), {}),
    (("x" * 100_000, "y" * 100_000), {}),
    ((b"\x00", 3), {}),
    ((object(),), {"reason": object()}),
]


def _call(target, index):
    args, kwargs = SHAPES[index]
    return target.close_position(*args, **kwargs)


# ===========================================================================
# 1. Unconditional refusal, before any contact
# ===========================================================================

class TestRefusal:

    @pytest.mark.parametrize("index", range(len(SHAPES)))
    def test_01_the_route_touches_nothing_on_self(self, index):
        """
        The unbound method is called with a `self` that fails on ANY
        attribute access -- client, SDK, position read, order log, identity
        generator, logger, lease, journal, dry-run flag. It refuses and
        reads nothing, for supported and malformed arguments alike.
        """
        me = _Tripwire("executor")
        args, kwargs = SHAPES[index]
        with pytest.raises(LegacySubmissionRefused, match="retired") as info:
            OrderExecutor.close_position(me, *args, **kwargs)
        assert me.touched == []
        assert not isinstance(info.value, OE.DryRunMutationError)

    @pytest.mark.parametrize("index", range(len(SHAPES)))
    def test_02_nothing_the_caller_passed_is_echoed(self, index):
        """
        The message is a fixed sentence. It formats no argument, so no
        symbol, reason or secret-looking value can leak into logs through
        it -- and an argument whose `__str__`/`__repr__`/`__format__`
        explodes is never rendered.
        """
        class _Loud:
            def _boom(self, *a):
                raise AssertionError("an argument was rendered")
            __str__ = __repr__ = __format__ = _boom

        args, kwargs = SHAPES[index]
        with pytest.raises(LegacySubmissionRefused) as info:
            OrderExecutor.close_position(_Tripwire("executor"), *args, **kwargs)
        text = str(info.value)
        assert text == ("OrderExecutor.close_position is retired; new orders "
                        "go only through the protected submit_order path. "
                        "Nothing was sent.")
        assert info.value.args == (text,)
        for leaked in (SECRET, "x" * 50, "y" * 50, "BTC/USD", "ETH/USD",
                       "circuit_breaker", "halt", "manual"):
            assert leaked not in text
        with pytest.raises(LegacySubmissionRefused):
            OrderExecutor.close_position(_Tripwire("executor"), _Loud(),
                                         reason=_Loud())

    @pytest.mark.parametrize("paper", [True, False], ids=["paper", "live"])
    @pytest.mark.parametrize("dry_run", [False, True],
                             ids=["armed", "dry_run"])
    @pytest.mark.parametrize("index", [0, 3, 6])
    def test_03_every_mode_refuses_with_no_effect(self, paper, dry_run,
                                                  index, caplog,
                                                  monkeypatch):
        client = _client(answer=None)
        client.is_paper = paper
        ex = OrderExecutor(client, object(),
                           config={"broker": {"paper_trading": paper}},
                           dry_run=dry_run)
        ex._client = _Tripwire("client")
        ex._logger = _Tripwire("trade-logger")
        sentinel = {"t1": "untouched"}
        ex._order_log = sentinel
        minted = []
        monkeypatch.setattr(ex, "_generate_trade_id",
                            lambda: minted.append(1) or "t-new")
        gated = []
        monkeypatch.setattr(ex, "_refuse_if_dry_run",
                            lambda *a, **k: gated.append(a))
        with caplog.at_level(logging.DEBUG):
            with pytest.raises(LegacySubmissionRefused):
                _call(ex, index)
        assert ex._client.touched == []
        assert ex._logger.touched == []
        assert ex._order_log is sentinel and sentinel == {"t1": "untouched"}
        assert minted == [] and gated == []
        assert caplog.records == [], [r.getMessage() for r in caplog.records]
        assert client.mutate_calls == client.cancel_calls == 0
        assert client.lookup_calls == 0
        assert client._trading.submitted == []

    def test_04_dry_run_refusal_precedes_the_gate(self, caplog):
        """
        Under dry-run the retired route raises `LegacySubmissionRefused`,
        never `DryRunMutationError`, and the gate's CRITICAL line is not
        written: an apparent dry-run "would close" never appears.
        """
        client = _client(answer=None)
        ex = OrderExecutor(client, object(),
                           config={"broker": {"paper_trading": True}},
                           dry_run=True)
        with caplog.at_level(logging.DEBUG):
            with pytest.raises(LegacySubmissionRefused) as info:
                ex.close_position("SPY", reason="test")
        assert type(info.value) is LegacySubmissionRefused
        assert "[DRY RUN]" not in caplog.text
        assert caplog.records == []
        assert client.mutate_calls == 0
        assert client._trading.submitted == []

    def test_05_armed_capabilities_are_not_used_or_rerouted(
            self, runtime, tmp_path, monkeypatch):
        """
        With a READY runtime and every capability bound (ALLOWED
        authority), the route still refuses: no lease is taken, nothing is
        journalled, nothing is sent, and neither `submit_order`, the
        protected send nor protected liquidation is called on its behalf.
        """
        client = _client(answer=None)
        ex = _executor(runtime, client)
        rerouted = []
        for name in ("submit_order", "_protected_submit",
                     "_protected_initial_submit", "_protected_cancel",
                     "_submit_market_retry", "_poll_for_fill",
                     "_finalize_fill", "close_all_positions",
                     # F12 S4: nor the inactive reduction route.
                     "submit_reduction"):
            monkeypatch.setattr(ex, name,
                                lambda *a, _n=name, **k: rerouted.append(_n))
        leases = []
        manager = runtime.mutation_lease_manager
        for name in dir(type(manager)):
            if not name.startswith("__") and callable(getattr(manager, name)):
                monkeypatch.setattr(
                    manager, name,
                    lambda *a, _n=name, **k: leases.append(_n))
        journal = tmp_path / "mj" / "paper" / "journal.jsonl"
        before = journal.read_bytes()
        for index in range(len(SHAPES)):
            with pytest.raises(LegacySubmissionRefused):
                _call(ex, index)
        assert rerouted == []
        assert leases == []
        assert journal.read_bytes() == before
        assert client.mutate_calls == client.cancel_calls == 0
        assert client._trading.submitted == []
        assert runtime.mutation_authority.state is (
            MutationAuthorityState.ALLOWED)

    def test_06_revoked_authority_still_refuses(self, runtime, tmp_path):
        client = _client(answer=None)
        ex = _executor(runtime, client)
        _reconcile(ex)
        assert runtime.mutation_authority.state is (
            MutationAuthorityState.REVOKED)
        journal = tmp_path / "mj" / "paper" / "journal.jsonl"
        before = (client.mutate_calls, client.cancel_calls,
                  client.lookup_calls, len(client._trading.submitted),
                  journal.read_bytes())
        with pytest.raises(LegacySubmissionRefused):
            ex.close_position("SPY", reason="manual")
        # Not a halt: the route is gone, not merely blocked by authority.
        assert (client.mutate_calls, client.cancel_calls,
                client.lookup_calls, len(client._trading.submitted),
                journal.read_bytes()) == before
        assert runtime.mutation_authority.state is (
            MutationAuthorityState.REVOKED)

    def test_07_never_returns_apparent_success(self):
        """There is no return path at all -- not a FillResult, not None."""
        # The `-> FillResult` annotation is part of the preserved signature;
        # only the BODY must never build or return one.
        body = [n for stmt in _method("close_position").body
                for n in ast.walk(stmt)]
        assert not [n for n in body if isinstance(n, ast.Return)]
        assert not [n for n in body
                    if isinstance(n, ast.Name) and n.id == "FillResult"]

    def test_08_the_refusal_type_is_reused_not_new(self):
        assert issubclass(LegacySubmissionRefused, RuntimeError)
        for other in (OE.LegacyCancellationRefused,
                      OE.LegacyBulkCancellationRefused,
                      OE.LegacyLiquidationRefused, OE.DryRunMutationError,
                      MutationHaltError):
            assert LegacySubmissionRefused is not other
            assert not issubclass(LegacySubmissionRefused, other)
        assert "per-position close" in LegacySubmissionRefused.__doc__

    def test_09_signature_is_preserved(self):
        sig = inspect.signature(OrderExecutor.close_position)
        assert list(sig.parameters) == ["self", "symbol", "reason"]
        assert sig.parameters["symbol"].annotation is str
        assert sig.parameters["symbol"].default is inspect.Parameter.empty
        assert sig.parameters["reason"].annotation is str
        assert sig.parameters["reason"].default == "manual"
        assert sig.return_annotation is FillResult


# ===========================================================================
# 2. Narrow structure: body, callers, active path and history present
# ===========================================================================

def _klass():
    tree = ast.parse(inspect.getsource(OE))
    return next(n for n in tree.body if isinstance(n, ast.ClassDef)
                and n.name == "OrderExecutor")


def _method(name):
    return next(f for f in _klass().body if isinstance(f, ast.FunctionDef)
                and f.name == name)


class TestStructure:

    def test_10_the_body_is_a_docstring_and_one_raise(self):
        fn = _method("close_position")
        assert len(fn.body) == 2
        assert isinstance(fn.body[0], ast.Expr)
        assert isinstance(fn.body[1], ast.Raise)
        assert ast.unparse(fn.body[1].exc).startswith(
            "LegacySubmissionRefused(")
        nodes = [n for stmt in fn.body for n in ast.walk(stmt)]
        assert {n.id for n in nodes if isinstance(n, ast.Name)} == {
            "LegacySubmissionRefused"}
        assert not [n for n in nodes if isinstance(n, ast.Attribute)], (
            "the retired body reaches something")
        assert not [n for n in nodes if isinstance(n, ast.JoinedStr)], (
            "the refusal message formats something")

    def test_11_no_raw_send_or_read_in_the_retired_body(self):
        """Executable identifiers only -- the refusal MESSAGE may name the
        protected path it points callers to."""
        nodes = list(ast.walk(_method("close_position").body[1]))
        idents = ({n.id for n in nodes if isinstance(n, ast.Name)}
                  | {n.attr for n in nodes if isinstance(n, ast.Attribute)})
        for banned in ("_mutate_once", "_trading", "submit_order",
                       "get_position", "_poll_for_fill", "_finalize_fill",
                       "_generate_trade_id", "_order_log", "_logger",
                       "_refuse_if_dry_run", "MarketOrderRequest",
                       "OrderRecord", "FillResult", "liquidate_all",
                       "symbol", "reason", "self", "getattr"):
            assert banned not in idents, banned

    def test_12_no_production_caller(self):
        found = []
        for f in sorted((REPO / "core").glob("*.py")) + [
                REPO / "main.py", REPO / "streamlit_app.py"]:
            if not f.exists():
                continue
            for n in ast.walk(ast.parse(f.read_text())):
                if isinstance(n, ast.Attribute) and n.attr == "close_position":
                    found.append((f.name, n.lineno, ast.unparse(n)))
                if isinstance(n, ast.Name) and n.id == "close_position":
                    found.append((f.name, n.lineno, n.id))
                if isinstance(n, ast.Constant) and n.value == "close_position":
                    found.append((f.name, n.lineno, repr(n.value)))
        assert found == [], found

    def test_13_the_active_paths_and_shared_helpers_remain(self):
        def calls(name):
            return {n.func.attr for n in ast.walk(_method(name))
                    if isinstance(n, ast.Call)
                    and isinstance(n.func, ast.Attribute)}
        assert "_protected_initial_submit" in calls("submit_order")
        assert "_protected_submit" in calls("_protected_initial_submit")
        assert "_mutate_once" in calls("_protected_submit")
        assert "cancel_order" in calls("_protected_cancel")
        assert "_protected_cancel" in calls("_reconcile_for_retry")
        # The fill helpers the retired close used are shared and stay.
        assert "_poll_for_fill" in calls("submit_order")
        assert "_finalize_fill" in calls("submit_order")
        for name in ("submit_order", "_protected_initial_submit",
                     "_protected_submit", "_submit_bounded_retry",
                     "_submit_market_retry", "_protected_cancel"):
            src = ast.unparse(_method(name))
            assert "LegacySubmissionRefused" not in src, name
            assert "close_position" not in src, name

    def test_14_intent_kind_close_is_historical_and_kept(self):
        """
        Journals may already hold CLOSE identities; the kind and its wire
        code must survive the route's retirement so they keep decoding.
        """
        assert IntentKind.CLOSE.value == "cl"
        coid = encode_client_order_id(new_intent(TRADE_ID, IntentKind.CLOSE,
                                                 1))
        assert coid
        assert coid != encode_client_order_id(
            new_intent(TRADE_ID, IntentKind.ENTRY, 1))


# ===========================================================================
# 3. The active protected submission path is preserved
# ===========================================================================

class _Ambiguous(Exception):
    """A status-less transport failure: the send's fate is unknown."""


class TestActivePathPreserved:

    def test_20_prepared_first_one_attempt_identity_debt_no_resend(
            self, runtime, tmp_path):
        """
        Interleaves the retired close with the protected send: it never
        adds an attempt, a record or a resend at any point in the sequence.
        """
        journal = tmp_path / "mj" / "paper" / "journal.jsonl"
        client = _client(answer=None)
        seen = []

        def ambiguous_send(order_data=None):
            seen.append((getattr(order_data, "client_order_id", None),
                         b'"record_type":"prepared"' in journal.read_bytes()))
            raise _Ambiguous("connection reset")
        client._trading.submit_order = ambiguous_send
        ex = _executor(runtime, client)
        intent = OrderIntent(TRADE_ID, IntentKind.ENTRY, 2)

        with pytest.raises(LegacySubmissionRefused):
            ex.close_position("SPY")
        assert seen == [] and journal.read_bytes().count(b"\n") == 1

        outcome = ex._protected_submit(intent=intent,
                                       request_factory=_request_factory,
                                       where="test", symbol="SPY")
        assert outcome.state.value == "ambiguous"
        # One attempt, carrying the boundary's identity, sent only after
        # the PREPARED was durable.
        assert len(seen) == 1
        stamped, prepared_was_durable = seen[0]
        assert stamped == encode_client_order_id(intent)
        assert prepared_was_durable
        assert client.mutate_calls == 1
        assert runtime.mutation_authority.state is (
            MutationAuthorityState.REVOKED)

        # No blind resend: the next attempt is halted before contact, and
        # the retired close is no back door around the halt.
        with pytest.raises(MutationHaltError):
            ex._protected_submit(intent=intent,
                                 request_factory=_request_factory,
                                 where="test", symbol="SPY")
        with pytest.raises(LegacySubmissionRefused):
            ex.close_position("SPY", reason="halt")
        assert len(seen) == 1 and client.mutate_calls == 1

        # Ambiguity is retained as durable debt under that identity.
        runtime.close()
        resumed = resume_journal(path=str(journal), mode=JournalMode.PAPER,
                                 account_id=ACCOUNT)
        try:
            r = resumed.result
            assert r.reconciliation == (stamped,)
            assert r.intents[stamped].state.value == "ambiguous"
            assert r.mutation_reconciliation_required is True
        finally:
            resumed.writer.close()
