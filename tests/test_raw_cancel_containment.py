"""
tests/test_raw_cancel_containment.py -- F17 raw individual-cancellation
containment.

`OrderExecutor.cancel_order` and `OrderExecutor.cancel_order_by_id` were
callerless, unjournalled `DELETE /orders/{id}` routes. Both are retired:

  * they refuse with `LegacyCancellationRefused` in EVERY mode -- PAPER,
    LIVE, dry-run, revoked authority -- and for any argument, malformed or
    not, before touching the client, the SDK, any lookup, the order log or
    the journal; nothing is reported as cancelled;
  * they are NOT routed to `_protected_cancel`, which needs an exact target
    and a provenance contract these callers never supplied;
  * the protected path itself is unchanged: exact target, durable PREPARED
    before contact, one attempt, ambiguity retained as debt, and no second
    DELETE after ambiguity.

Static checks here are narrow: they pin the retired bodies and catch direct
or aliased mutator names inside them. They do not claim to detect arbitrary
reflection elsewhere.
"""
import ast
import inspect
import pathlib

import pytest

import core.order_executor as OE
from core.mutation_authority import MutationAuthorityState, MutationHaltError
from core.mutation_journal import JournalMode
from core.mutation_journal_replay import resume_journal
from core.order_executor import LegacyCancellationRefused, OrderExecutor
from tests.test_in_process_outstanding_target import (
    ACCOUNT,
    TARGET,
    _client,
    _executor,
    _reconcile,
    runtime,  # noqa: F401 -- pytest fixture
)

REPO = pathlib.Path(__file__).resolve().parent.parent
RETIRED = ("cancel_order", "cancel_order_by_id")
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
                 "_mutate_once", "_with_retry",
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


class _Tripwire:
    """Any attribute read or write at all fails the test."""

    def __init__(self, label):
        object.__setattr__(self, "_label", label)
        object.__setattr__(self, "touched", [])

    def __getattribute__(self, name):
        if name in ("_label", "touched", "__class__"):
            return object.__getattribute__(self, name)
        object.__getattribute__(self, "touched").append(name)
        raise AssertionError("%s touched: %s"
                             % (object.__getattribute__(self, "_label"), name))

    def __setattr__(self, name, value):
        raise AssertionError("%s written: %s" % (self._label, name))


MALFORMED = [None, "", 0, -1, True, 3.5, b"\x00", object(),
             "not-a-uuid", TARGET.upper(), "x" * 100_000,
             {"id": TARGET}, [TARGET]]


def _arg(method):
    return "t1" if method == "cancel_order" else TARGET


# ===========================================================================
# 1. Unconditional refusal, before any contact
# ===========================================================================

class TestRefusal:

    @pytest.mark.parametrize("method", RETIRED)
    def test_01_the_method_touches_nothing_on_self(self, method):
        """
        The strongest form: the unbound method is called with a `self` that
        fails on ANY attribute access -- client, SDK, order log, journal,
        lease, dry-run flag. It raises the refusal and reads nothing.
        """
        me = _Tripwire("executor")
        with pytest.raises(LegacyCancellationRefused, match="retired"):
            getattr(OrderExecutor, method)(me, _arg(method))
        assert me.touched == []

    @pytest.mark.parametrize("method", RETIRED)
    @pytest.mark.parametrize("arg", MALFORMED, ids=range(len(MALFORMED)))
    def test_02_malformed_arguments_refuse_identically(self, method, arg):
        me = _Tripwire("executor")
        with pytest.raises(LegacyCancellationRefused) as info:
            getattr(OrderExecutor, method)(me, arg)
        assert me.touched == []
        # The argument is never echoed: a refusal message cannot carry
        # caller-supplied text or an unbounded value into a log.
        assert len(str(info.value)) < 300
        if isinstance(arg, str) and arg:
            assert arg not in str(info.value)

    @pytest.mark.parametrize("method", RETIRED)
    @pytest.mark.parametrize("paper", [True, False], ids=["paper", "live"])
    @pytest.mark.parametrize("dry_run", [False, True],
                             ids=["armed", "dry_run"])
    def test_03_every_mode_refuses_with_no_client_contact(
            self, method, paper, dry_run):
        # Constructed normally, then the client is replaced by a tripwire:
        # construction legitimately reads the client; the refusal must not.
        client = _client(answer=None)
        client.is_paper = paper
        ex = OrderExecutor(client, object(),
                           config={"broker": {"paper_trading": paper}},
                           dry_run=dry_run)
        ex._client = _Tripwire("client")
        sentinel = {"t1": "untouched"}
        ex._order_log = sentinel
        with pytest.raises(LegacyCancellationRefused):
            getattr(ex, method)(_arg(method))
        assert ex._client.touched == []
        assert ex._order_log is sentinel and sentinel == {"t1": "untouched"}
        assert client.cancel_calls == client.mutate_calls == 0
        assert client.lookup_calls == 0

    @pytest.mark.parametrize("method", RETIRED)
    def test_04_revoked_authority_still_refuses_and_sends_nothing(
            self, runtime, method):
        client = _client(answer=None)
        ex = _executor(runtime, client)
        _reconcile(ex)                      # one protected attempt; revokes
        assert runtime.mutation_authority.state is (
            MutationAuthorityState.REVOKED)
        before = (client.cancel_calls, client.mutate_calls,
                  client.lookup_calls)
        with pytest.raises(LegacyCancellationRefused):
            getattr(ex, method)(_arg(method))
        assert (client.cancel_calls, client.mutate_calls,
                client.lookup_calls) == before

    @pytest.mark.parametrize("method", RETIRED)
    def test_05_armed_capabilities_do_not_reroute_the_raw_call(
            self, runtime, tmp_path, method):
        """
        No automatic routing to `_protected_cancel`: with a READY runtime
        and every capability bound, the raw call still sends nothing and
        writes nothing to the journal.
        """
        client = _client(answer=None)
        ex = _executor(runtime, client)
        journal = tmp_path / "mj" / "paper" / "journal.jsonl"
        before = journal.read_bytes()
        with pytest.raises(LegacyCancellationRefused):
            getattr(ex, method)(_arg(method))
        assert journal.read_bytes() == before
        assert client.cancel_calls == client.mutate_calls == 0
        assert client.lookup_calls == 0
        assert runtime.mutation_authority.state is (
            MutationAuthorityState.ALLOWED)

    def test_06_the_refusal_is_its_own_type(self):
        assert issubclass(LegacyCancellationRefused, RuntimeError)
        assert LegacyCancellationRefused is not OE.LegacyLiquidationRefused
        assert not issubclass(LegacyCancellationRefused, OE.DryRunMutationError)


# ===========================================================================
# 2. Narrow structural checks on the retired bodies
# ===========================================================================

def _method(name):
    tree = ast.parse(inspect.getsource(OE))
    klass = next(n for n in tree.body if isinstance(n, ast.ClassDef)
                 and n.name == "OrderExecutor")
    return next(f for f in klass.body if isinstance(f, ast.FunctionDef)
                and f.name == name)


class TestStructure:

    @pytest.mark.parametrize("method", RETIRED)
    def test_10_the_body_is_a_docstring_and_one_raise(self, method):
        body = _method(method).body
        assert len(body) == 2, ast.dump(_method(method))
        assert isinstance(body[0], ast.Expr) and isinstance(
            body[0].value, ast.Constant)
        assert isinstance(body[1], ast.Raise)
        assert ast.unparse(body[1].exc).startswith(
            "LegacyCancellationRefused(")

    @pytest.mark.parametrize("method", RETIRED)
    def test_11_no_direct_or_aliased_mutator_inside(self, method):
        """
        Alias-aware within the retired body: no attribute, name, string or
        binding that could reach a cancellation -- including a bound-method
        alias (`f = self._client._trading.cancel_order_by_id`), a `getattr`
        with a literal, or a walrus binding. Not a claim about reflection
        elsewhere in the module.
        """
        fn = _method(method)
        # The BODY only: the signature's annotations (`str`, `bool`) are
        # not executable references and are not what this pins.
        nodes = [n for stmt in fn.body for n in ast.walk(stmt)]
        attrs = {n.attr for n in nodes if isinstance(n, ast.Attribute)}
        names = {n.id for n in nodes if isinstance(n, ast.Name)}
        strings = {n.value for n in nodes if isinstance(n, ast.Constant)
                   and isinstance(n.value, str)}
        for banned in ("_client", "_trading", "cancel_order_by_id",
                       "cancel_order", "cancel_orders", "_mutate_once",
                       "_protected_cancel", "_cancel_boundary",
                       "_order_log", "_refuse_if_dry_run",
                       "_mutation_lease_manager"):
            assert banned not in attrs, banned
        assert names <= {"LegacyCancellationRefused"}, names
        assert not any(isinstance(n, (ast.Assign, ast.AnnAssign,
                                      ast.AugAssign, ast.NamedExpr,
                                      ast.Call)) and not (
            isinstance(n, ast.Call)
            and getattr(n.func, "id", None) == "LegacyCancellationRefused")
            for n in nodes), "the retired body binds or calls something"
        assert "getattr" not in names
        for literal in strings:
            assert "cancel_order_by_id(" not in literal

    def test_12_no_executor_method_names_the_raw_sdk_delete(self):
        """
        RENAMED (F17 legacy-submission containment). This used to pin that
        the raw SDK `cancel_order_by_id` survived ONLY in
        `submit_bracket_order`'s timeout path, carried forward from the
        raw-cancel unit. That route is now retired too, so NO `OrderExecutor`
        method names the raw SDK DELETE at all. One reappearing -- in a
        retired method or anywhere new -- fails here.
        """
        tree = ast.parse(inspect.getsource(OE))
        klass = next(n for n in tree.body if isinstance(n, ast.ClassDef)
                     and n.name == "OrderExecutor")
        owners = set()
        for fn in klass.body:
            if not isinstance(fn, ast.FunctionDef):
                continue
            for n in ast.walk(fn):
                if isinstance(n, ast.Attribute) and n.attr in (
                        "cancel_order_by_id", "cancel_orders"):
                    owners.add(fn.name)
        assert owners == set(), owners

    def test_13_the_protected_path_still_names_the_client_adapter(self):
        """`AlpacaClient.cancel_order` stays the protected path's adapter."""
        tree = ast.parse(inspect.getsource(OE))
        callers = set()
        for fn in ast.walk(tree):
            if isinstance(fn, ast.FunctionDef):
                for n in ast.walk(fn):
                    if (isinstance(n, ast.Call)
                            and isinstance(n.func, ast.Attribute)
                            and n.func.attr == "cancel_order"
                            and ast.unparse(n.func.value) == "self._client"):
                        callers.add(fn.name)
        # `_cancel_exactly_once` is the callback NESTED inside
        # `_protected_cancel`, so a walk of the outer method sees it too.
        # O7 (owner-approved): the D8 attempt's nested `mutate` is the only
        # other site, so a walk of the outer method sees both names.
        assert callers == {"_protected_cancel", "_cancel_exactly_once",
                           "run_d8_attempt", "mutate"}, callers
        d8 = _method("run_d8_attempt")
        nested = [n for n in d8.body if isinstance(n, ast.FunctionDef)]
        assert [n.name for n in nested] == ["mutate"]
        # sentinel IMMEDIATELY before the ONE DELETE, nothing else
        assert [ast.unparse(s) for s in nested[0].body] == [
            "sentinel.entered = True", "self._client.cancel_order(t)"]
        assert sum(isinstance(n, ast.FunctionDef) and n.name == "mutate"
                   for n in ast.walk(tree)) == 1
        outer = _method("_protected_cancel")
        assert any(isinstance(n, ast.FunctionDef)
                   and n.name == "_cancel_exactly_once"
                   for n in ast.walk(outer))
        from core.alpaca_client import AlpacaClient
        assert "cancel_order" in vars(AlpacaClient)

    def test_14_no_production_caller_of_either_retired_route(self):
        found = []
        for f in sorted((REPO / "core").glob("*.py")) + [
                REPO / "main.py", REPO / "streamlit_app.py"]:
            if not f.exists():
                continue
            for n in ast.walk(ast.parse(f.read_text())):
                if isinstance(n, ast.Attribute) and n.attr in RETIRED:
                    receiver = ast.unparse(n.value)
                    if receiver not in ("self._client", "client") and not \
                            receiver.endswith("_trading"):
                        found.append((f.name, n.lineno, receiver, n.attr))
                if isinstance(n, ast.Constant) and n.value in RETIRED \
                        and f.name != "order_executor.py":
                    found.append((f.name, n.lineno, "<str>", n.value))
        assert found == [], found


# ===========================================================================
# 3. The protected path is unchanged
# ===========================================================================

class _Ambiguous(Exception):
    """A transport failure with no status: the DELETE's fate is unknown."""


class TestProtectedPathPreserved:

    def test_20_exact_target_prepared_first_one_attempt_debt_kept(
            self, runtime, tmp_path):
        journal = tmp_path / "mj" / "paper" / "journal.jsonl"
        order = []
        sent = []

        def cancel(oid):
            # Framed lines, read raw: the PREPARED's bytes must already be
            # in the file at the moment of broker contact.
            order.append(("cancel_prepared_durable_at_contact",
                          b'"record_type":"cancel_prepared"'
                          in journal.read_bytes()))
            sent.append(oid)
            raise _Ambiguous("connection reset")

        from tests.test_in_process_outstanding_target import (_Client,
                                                              _Order, found)
        client = _Client(cancel=cancel, lookup=found("new"),
                         post_read=_Order(status="pending_cancel"))
        ex = _executor(runtime, client)
        _reconcile(ex)

        # Exact target, one attempt, PREPARED durable before contact.
        assert sent == [TARGET]
        assert order == [("cancel_prepared_durable_at_contact", True)]
        assert client.cancel_calls == 1
        assert runtime.mutation_authority.state is (
            MutationAuthorityState.REVOKED)

        # No second DELETE after ambiguity -- not through the protected
        # path (revoked authority halts it before any contact), and not
        # through either retired raw route.
        with pytest.raises(MutationHaltError, match="ambiguous"):
            _reconcile(ex)
        for method in RETIRED:
            with pytest.raises(LegacyCancellationRefused):
                getattr(ex, method)(_arg(method))
        assert client.cancel_calls == 1 and sent == [TARGET]

        # Ambiguity is retained as durable cancellation debt.
        raw = journal.read_bytes()
        assert raw.count(b'"record_type":"cancel_prepared"') == 1
        runtime.close()
        resumed = resume_journal(path=str(journal), mode=JournalMode.PAPER,
                                 account_id=ACCOUNT)
        try:
            r = resumed.result
            assert len(r.cancel_reconciliation) == 1
            (state,) = r.cancel_states.values()
            assert state.target_broker_order_id == TARGET
            assert state.state.value == "ambiguous"
            assert r.mutation_reconciliation_required is True
        finally:
            resumed.writer.close()
