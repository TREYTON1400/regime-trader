"""
tests/test_legacy_submission_containment.py -- F17 legacy submission
containment.

`OrderExecutor.submit_bracket_order`, `submit_market_order`,
`submit_limit_order` and `execute_rebalance` were callerless submission
routes that bypassed the reviewed boundaries: raw `_mutate_once` sends with
no durable intent, no identity of their own and no lease -- and the bracket
route's raw timeout `cancel_order_by_id`. All four are retired:

  * each refuses with `LegacySubmissionRefused` in EVERY mode -- PAPER,
    LIVE, dry-run, allowed or revoked authority -- and for any argument,
    before any client/SDK access, quote or position read, order-log change,
    identity generation, lease or journal access, fill wait or cancel;
  * none is rerouted to `submit_order`;
  * the active protected path is unchanged: durable PREPARED before
    contact, one attempt, the boundary's identity, ambiguity retained as
    debt, and no blind resend.

Static checks here are narrow: they pin the retired bodies and the absence
of production callers. They do not claim to detect arbitrary reflection.
"""
import ast
import inspect
import pathlib

import pytest

import core.order_executor as OE
from core.mutation_authority import MutationAuthorityState, MutationHaltError
from core.mutation_journal import JournalMode
from core.mutation_journal_replay import resume_journal
from core.order_executor import LegacySubmissionRefused, OrderExecutor
from core.order_intent import IntentKind, OrderIntent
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
RETIRED = ("submit_bracket_order", "submit_market_order",
           "submit_limit_order", "execute_rebalance")
BROKER_CALLS = []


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


class _Signal:
    symbol = "SPY"
    side = "buy"
    entry_price = 100.0
    stop_loss = 95.0
    market_data_asof = None
    regime_asof = None


class _Decision:
    approved = True


#: Supported call shapes per route (positional + keyword), and malformed
#: inputs the signatures permit.
SHAPES = {
    "submit_bracket_order": [
        ((_Signal(), _Decision()), {}),
        ((None, None), {}),
        (("SPY" * 10_000, object()), {}),
    ],
    "submit_market_order": [
        (("SPY", 10.0, OE.OrderSide.BUY), {}),
        (("SPY", 10.0, OE.OrderSide.SELL, 95.0), {
            "market_data_asof": None, "regime_asof": None}),
        ((None, -1, "buy"), {}),
        (("x" * 100_000, float("nan"), None), {}),
    ],
    "submit_limit_order": [
        (("SPY", 10.0, OE.OrderSide.BUY, 100.0), {}),
        (("SPY", 1.0, OE.OrderSide.SELL, 99.0), {"regime_asof": None}),
        ((None, None, None, None), {}),
        ((b"\x00", True, 3, "price"), {}),
    ],
    "execute_rebalance": [
        (({"SPY": 0.5}, {"SPY": 0.2}, 100_000.0), {}),
        (({}, {}, 0.0), {"market_data_asof": None}),
        ((None, None, None), {}),
        (({"SPY": "x"}, ["not-a-dict"], -5), {}),
    ],
}
CASES = [(m, i) for m in RETIRED for i in range(len(SHAPES[m]))]


def _call(target, method, index):
    args, kwargs = SHAPES[method][index]
    return getattr(target, method)(*args, **kwargs)


# ===========================================================================
# 1. Unconditional refusal, before any contact
# ===========================================================================

class TestRefusal:

    @pytest.mark.parametrize("method,index", CASES)
    def test_01_the_route_touches_nothing_on_self(self, method, index):
        """
        The unbound method is called with a `self` that fails on ANY
        attribute access -- client, SDK, quote/position reads, order log,
        identity generator, lease, journal, dry-run flag. It refuses and
        reads nothing, for supported and malformed arguments alike.
        """
        me = _Tripwire("executor")
        args, kwargs = SHAPES[method][index]
        with pytest.raises(LegacySubmissionRefused, match="retired") as info:
            getattr(OrderExecutor, method)(me, *args, **kwargs)
        assert me.touched == []
        # Nothing the caller passed is echoed back.
        assert len(str(info.value)) < 300
        assert "x" * 50 not in str(info.value)
        assert "SPYSPY" not in str(info.value)

    @pytest.mark.parametrize("method", RETIRED)
    @pytest.mark.parametrize("paper", [True, False], ids=["paper", "live"])
    @pytest.mark.parametrize("dry_run", [False, True],
                             ids=["armed", "dry_run"])
    def test_02_every_mode_refuses_with_no_effect(self, method, paper,
                                                  dry_run):
        client = _client(answer=None)
        client.is_paper = paper
        ex = OrderExecutor(client, object(),
                           config={"broker": {"paper_trading": paper}},
                           dry_run=dry_run)
        ex._client = _Tripwire("client")
        sentinel = {"t1": "untouched"}
        ex._order_log = sentinel
        with pytest.raises(LegacySubmissionRefused):
            _call(ex, method, 0)
        assert ex._client.touched == []
        assert ex._order_log is sentinel and sentinel == {"t1": "untouched"}
        assert client.mutate_calls == client.cancel_calls == 0
        assert client._trading.submitted == []

    @pytest.mark.parametrize("method", RETIRED)
    def test_03_armed_capabilities_are_not_used_or_rerouted(
            self, runtime, tmp_path, method, monkeypatch):
        """
        With a READY runtime and every capability bound (ALLOWED
        authority), the route still refuses: no lease is taken, nothing
        is journalled, nothing is sent, and `submit_order` is not called
        on its behalf.
        """
        client = _client(answer=None)
        ex = _executor(runtime, client)
        rerouted = []
        monkeypatch.setattr(ex, "submit_order",
                            lambda *a, **k: rerouted.append(1))
        monkeypatch.setattr(ex, "_protected_submit",
                            lambda *a, **k: rerouted.append(2))
        journal = tmp_path / "mj" / "paper" / "journal.jsonl"
        before = journal.read_bytes()
        with pytest.raises(LegacySubmissionRefused):
            _call(ex, method, 0)
        assert rerouted == []
        assert journal.read_bytes() == before
        assert client.mutate_calls == client.cancel_calls == 0
        assert client._trading.submitted == []
        assert runtime.mutation_authority.state is (
            MutationAuthorityState.ALLOWED)

    @pytest.mark.parametrize("method", RETIRED)
    def test_04_revoked_authority_still_refuses(self, runtime, method):
        client = _client(answer=None)
        ex = _executor(runtime, client)
        _reconcile(ex)
        assert runtime.mutation_authority.state is (
            MutationAuthorityState.REVOKED)
        before = (client.mutate_calls, client.cancel_calls,
                  len(client._trading.submitted))
        with pytest.raises(LegacySubmissionRefused):
            _call(ex, method, 0)
        assert (client.mutate_calls, client.cancel_calls,
                len(client._trading.submitted)) == before

    def test_05_the_refusal_is_its_own_type(self):
        assert issubclass(LegacySubmissionRefused, RuntimeError)
        for other in (OE.LegacyCancellationRefused,
                      OE.LegacyBulkCancellationRefused,
                      OE.LegacyLiquidationRefused, OE.DryRunMutationError):
            assert LegacySubmissionRefused is not other
            assert not issubclass(LegacySubmissionRefused, other)

    def test_06_signatures_are_preserved(self):
        sig = {m: list(inspect.signature(getattr(OrderExecutor, m)).parameters)
               for m in RETIRED}
        assert sig == {
            "submit_bracket_order": ["self", "signal", "risk_decision"],
            "submit_market_order": ["self", "symbol", "qty", "side",
                                    "stop_loss", "market_data_asof",
                                    "regime_asof"],
            "submit_limit_order": ["self", "symbol", "qty", "side",
                                   "limit_price", "market_data_asof",
                                   "regime_asof"],
            "execute_rebalance": ["self", "current_weights",
                                  "target_weights", "portfolio_value",
                                  "market_data_asof", "regime_asof"],
        }


# ===========================================================================
# 2. Narrow structure: bodies, callers, active path present
# ===========================================================================

def _klass():
    tree = ast.parse(inspect.getsource(OE))
    return next(n for n in tree.body if isinstance(n, ast.ClassDef)
                and n.name == "OrderExecutor")


def _method(name):
    return next(f for f in _klass().body if isinstance(f, ast.FunctionDef)
                and f.name == name)


class TestStructure:

    @pytest.mark.parametrize("method", RETIRED)
    def test_10_each_body_is_a_docstring_and_one_raise(self, method):
        fn = _method(method)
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

    def test_11_no_raw_mutation_or_timeout_cancel_in_any_retired_body(self):
        """Executable identifiers only -- the refusal MESSAGE may name the
        protected path it points callers to."""
        for method in RETIRED:
            nodes = list(ast.walk(_method(method).body[1]))
            idents = ({n.id for n in nodes if isinstance(n, ast.Name)}
                      | {n.attr for n in nodes
                         if isinstance(n, ast.Attribute)})
            for banned in ("_mutate_once", "_trading", "submit_order",
                           "cancel_order_by_id", "_poll_for_fill",
                           "_generate_trade_id", "MarketOrderRequest",
                           "LimitOrderRequest", "OrderClass", "getattr"):
                assert banned not in idents, (method, banned)

    def test_12_no_production_caller(self):
        found = []
        for f in sorted((REPO / "core").glob("*.py")) + [
                REPO / "main.py", REPO / "streamlit_app.py"]:
            if not f.exists():
                continue
            for n in ast.walk(ast.parse(f.read_text())):
                if isinstance(n, ast.Attribute) and n.attr in RETIRED:
                    found.append((f.name, n.lineno, ast.unparse(n)))
                if isinstance(n, ast.Name) and n.id in RETIRED:
                    found.append((f.name, n.lineno, n.id))
                if isinstance(n, ast.Constant) and n.value in RETIRED:
                    found.append((f.name, n.lineno, repr(n.value)))
        assert found == [], found

    def test_13_the_active_submission_and_cancellation_paths_remain(self):
        def calls(name):
            return {n.func.attr for n in ast.walk(_method(name))
                    if isinstance(n, ast.Call)
                    and isinstance(n.func, ast.Attribute)}
        assert "_protected_initial_submit" in calls("submit_order")
        assert "_protected_submit" in calls("_protected_initial_submit")
        assert "_mutate_once" in calls("_protected_submit")
        assert "cancel_order" in calls("_protected_cancel")
        assert "_protected_cancel" in calls("_reconcile_for_retry")
        for name in ("submit_order", "_protected_initial_submit",
                     "_protected_submit", "_submit_bounded_retry",
                     "_submit_market_retry", "_protected_cancel"):
            src = ast.unparse(_method(name))
            assert "LegacySubmissionRefused" not in src, name


# ===========================================================================
# 3. The active protected submission path is preserved
# ===========================================================================

class _Ambiguous(Exception):
    """A status-less transport failure: the send's fate is unknown."""


class TestActivePathPreserved:

    def test_20_prepared_first_one_attempt_identity_debt_no_resend(
            self, runtime, tmp_path):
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

        outcome = ex._protected_submit(intent=intent,
                                       request_factory=_request_factory,
                                       where="test", symbol="SPY")
        # The documented contract: a returned outcome means the durable
        # transition was written; an unknown send is AMBIGUOUS, not success.
        assert outcome.state.value == "ambiguous"
        # One attempt, carrying the boundary's identity, sent only after
        # the PREPARED was durable.
        assert len(seen) == 1
        stamped, prepared_was_durable = seen[0]
        assert stamped and prepared_was_durable
        assert client.mutate_calls == 1
        assert runtime.mutation_authority.state is (
            MutationAuthorityState.REVOKED)

        # No blind resend: the next attempt is halted before contact.
        with pytest.raises(MutationHaltError):
            ex._protected_submit(intent=intent,
                                 request_factory=_request_factory,
                                 where="test", symbol="SPY")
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
