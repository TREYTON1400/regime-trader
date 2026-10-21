"""
tests/test_liquidation_response_parser.py -- circuit-breaker L1.

The bulk close-all answer (`DELETE /v2/positions`, 207 multi-status) is
`List[ClosePositionResponse]`. The previous client passed each entry to
`_order_to_dict`, which reads `order.id` -- an attribute that model does not
have -- so EVERY non-empty liquidation raised after the DELETE was sent. Tests
mocked `liquidate_all` with plain dicts, which is exactly why nobody saw it.

These tests build their fixtures through the INSTALLED alpaca-py models
(`ClosePositionResponse`, `Order`, `FailedClosePositionDetails`) with
pydantic's `TypeAdapter` -- the same validation the SDK runs -- so a parser
that only works on hand-written dicts cannot pass. Offline only.
"""
import ast
import inspect
import pathlib
import uuid
from typing import List
from unittest.mock import MagicMock

import pytest
from alpaca.trading.models import (
    ClosePositionResponse,
    FailedClosePositionDetails,
    Order,
)
from pydantic import TypeAdapter

import core.alpaca_client as AC
from core.alpaca_client import (
    AlpacaClient,
    ClosePositionResult,
    CloseOutcome,
    LiquidationResponseError,
    parse_close_all_response,
)

REPO = pathlib.Path(__file__).resolve().parent.parent

OID_A = "61e69015-8549-4bfd-b9c3-01e75843f47d"
OID_B = "0b1c2d3e-4f50-4617-8829-3a4b5c6d7e8f"


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    import socket

    def _boom(*a, **k):
        raise AssertionError("network access attempted")
    monkeypatch.setattr(socket, "create_connection", _boom)


def order_body(order_id=OID_A, symbol="SPY", side="sell", qty="10"):
    return {
        "id": order_id,
        "client_order_id": str(uuid.uuid4()),
        "created_at": "2026-09-24T14:00:00Z",
        "updated_at": "2026-09-24T14:00:00Z",
        "submitted_at": "2026-09-24T14:00:00Z",
        "asset_id": "b0b6dd9d-8b9b-48a9-ba46-b9d54906e415",
        "symbol": symbol, "asset_class": "us_equity", "qty": qty,
        "filled_qty": "0", "order_class": "simple", "order_type": "market",
        "type": "market", "side": side, "time_in_force": "day",
        "status": "accepted", "extended_hours": False,
        "position_intent": "sell_to_close",
    }


def fail_body(symbol="QQQ", code=40310000):
    return {"available": 0, "code": code, "existing_qty": 5,
            "held_for_orders": 5,
            "message": "insufficient qty available for order",
            "symbol": symbol}


def sdk(entries):
    """The SDK's own validation path: List[ClosePositionResponse]."""
    return TypeAdapter(List[ClosePositionResponse]).validate_python(entries)


def ok(order_id=OID_A, symbol="SPY", status=200, body_id=None,
       body_symbol=None):
    return {"order_id": order_id, "status": status, "symbol": symbol,
            "body": order_body(order_id=body_id or order_id,
                               symbol=body_symbol or symbol)}


def failed(symbol="QQQ", status=403, code=40310000):
    return {"symbol": symbol, "status": status, "body": fail_body(symbol,
                                                                  code)}


class TestFixturesAreRealSdkObjects:

    def test_fixture_types(self):
        entries = sdk([ok(), failed()])
        assert all(isinstance(e, ClosePositionResponse) for e in entries)
        assert isinstance(entries[0].body, Order)
        assert isinstance(entries[1].body, FailedClosePositionDetails)

    def test_the_old_converter_really_fails_on_these_objects(self):
        """Positive control for the defect this slice fixes."""
        entry = sdk([ok()])[0]
        with pytest.raises(AttributeError):
            AlpacaClient._order_to_dict(entry)


class TestParser:

    def test_one_valid_success(self):
        (r,) = parse_close_all_response(sdk([ok()]))
        assert r == ClosePositionResult(CloseOutcome.SUCCEEDED, "SPY", 200,
                                        order_id=OID_A)

    def test_multiple_valid_successes(self):
        rs = parse_close_all_response(sdk([
            ok(OID_A, "SPY"), ok(OID_B, "QQQ")]))
        assert [(r.outcome, r.symbol, r.order_id) for r in rs] == [
            (CloseOutcome.SUCCEEDED, "SPY", OID_A),
            (CloseOutcome.SUCCEEDED, "QQQ", OID_B)]

    def test_definitive_failed_close(self):
        (r,) = parse_close_all_response(sdk([failed()]))
        assert r.outcome is CloseOutcome.FAILED
        assert (r.symbol, r.http_status, r.failure_code) == (
            "QQQ", 403, 40310000)
        assert r.order_id is None and r.reason is None

    def test_failure_keeps_no_broker_message_text(self):
        (r,) = parse_close_all_response(sdk([failed()]))
        assert "insufficient" not in repr(r)
        assert set(ClosePositionResult._fields) == {
            "outcome", "symbol", "http_status", "order_id", "failure_code",
            "reason"}

    def test_mixed_success_and_failure_drops_nothing(self):
        rs = parse_close_all_response(sdk([ok(), failed(), ok(OID_B,
                                                              "IWM")]))
        assert [r.outcome for r in rs] == [
            CloseOutcome.SUCCEEDED, CloseOutcome.FAILED,
            CloseOutcome.SUCCEEDED]

    def test_empty_list_is_valid_and_claims_nothing(self):
        assert parse_close_all_response(sdk([])) == ()
        assert parse_close_all_response([]) == ()

    def test_missing_status(self):
        entry = sdk([ok()])[0].model_copy(update={"status": None})
        (r,) = parse_close_all_response([entry])
        assert r.outcome is CloseOutcome.MALFORMED
        assert r.reason == "missing_status"

    def test_missing_order_id_on_success(self):
        e = ok()
        e["order_id"] = None
        (r,) = parse_close_all_response(sdk([e]))
        assert (r.outcome, r.reason) == (CloseOutcome.MALFORMED,
                                         "missing_order_id")

    def test_order_id_mismatch(self):
        (r,) = parse_close_all_response(sdk([ok(OID_A, body_id=OID_B)]))
        assert (r.outcome, r.reason) == (CloseOutcome.MALFORMED,
                                         "order_id_mismatch")

    def test_symbol_mismatch(self):
        (r,) = parse_close_all_response(sdk([ok(symbol="SPY",
                                                body_symbol="QQQ")]))
        assert (r.outcome, r.reason) == (CloseOutcome.MALFORMED,
                                         "symbol_mismatch")

    def test_missing_symbol_on_success(self):
        e = ok()
        e["symbol"] = None
        (r,) = parse_close_all_response(sdk([e]))
        assert r.outcome is CloseOutcome.MALFORMED

    def test_2xx_with_failure_body(self):
        (r,) = parse_close_all_response(sdk([failed(status=200)]))
        assert (r.outcome, r.reason) == (
            CloseOutcome.MALFORMED, "success_status_without_order")

    def test_non_2xx_with_order_body(self):
        (r,) = parse_close_all_response(sdk([ok(status=422)]))
        assert (r.outcome, r.reason) == (
            CloseOutcome.MALFORMED, "failure_status_without_details")

    def test_unexpected_entry_type(self):
        (r,) = parse_close_all_response([object()])
        assert (r.outcome, r.reason) == (CloseOutcome.MALFORMED,
                                         "unexpected_entry_type")

    def test_raw_dict_entries_validated_like_the_sdk(self):
        rs = parse_close_all_response([ok(), {"garbage": True}])
        assert rs[0].outcome is CloseOutcome.SUCCEEDED
        assert (rs[1].outcome, rs[1].reason) == (
            CloseOutcome.MALFORMED, "entry_validation_failed")

    @pytest.mark.parametrize("bad", [None, {}, "x", 7, object()])
    def test_non_list_response_raises(self, bad):
        with pytest.raises(LiquidationResponseError, match="may already"):
            parse_close_all_response(bad)

    def test_malformed_is_never_success(self):
        bad = [ok(OID_A, body_id=OID_B), failed(status=200),
               ok(status=422), object()]
        for r in parse_close_all_response(
                sdk(bad[:3]) + [bad[3]]):
            assert r.outcome is not CloseOutcome.SUCCEEDED
            assert r.order_id is None


class TestHttpStatusBoundary:
    """
    Success is the half-open 2xx range [200, 300). Every other status, with
    an otherwise perfect Order body, is MALFORMED -- never SUCCEEDED, and
    never a guessed redirect or retry. Fixtures go through the SDK models.
    """

    @pytest.mark.parametrize("status", [200, 201, 207, 299])
    def test_2xx_with_every_invariant_succeeds(self, status):
        (r,) = parse_close_all_response(sdk([ok(status=status)]))
        assert r == ClosePositionResult(CloseOutcome.SUCCEEDED, "SPY", status,
                                        order_id=OID_A)

    @pytest.mark.parametrize("status", [300, 301, 399, 400, 500, 199, 100, 0])
    def test_non_2xx_with_an_order_body_is_malformed(self, status):
        (r,) = parse_close_all_response(sdk([ok(status=status)]))
        assert r == ClosePositionResult(
            CloseOutcome.MALFORMED, "SPY", status,
            reason="failure_status_without_details")

    def test_299_and_300_straddle_the_boundary(self):
        rs = parse_close_all_response(sdk([ok(status=299), ok(status=300)]))
        assert [r.outcome for r in rs] == [CloseOutcome.SUCCEEDED,
                                           CloseOutcome.MALFORMED]
        assert rs[1].order_id is None

    @pytest.mark.parametrize("status", [300, 199])
    def test_non_2xx_with_failure_details_is_failed(self, status):
        (r,) = parse_close_all_response(sdk([failed(status=status)]))
        assert r == ClosePositionResult(CloseOutcome.FAILED, "QQQ", status,
                                        failure_code=40310000)

    @pytest.mark.parametrize("status", [None, "200", True, 200.0])
    def test_non_int_status_is_malformed_even_with_a_valid_order(self,
                                                                 status):
        # model_copy skips validation, as an SDK/raw-data drift would.
        entry = sdk([ok()])[0].model_copy(update={"status": status})
        (r,) = parse_close_all_response([entry])
        assert (r.outcome, r.reason, r.order_id) == (
            CloseOutcome.MALFORMED, "missing_status", None)


def _client_with(trading):
    client = AlpacaClient.__new__(AlpacaClient)   # no __init__, no network
    client._trading = trading
    client._rate_limit = lambda: None
    import logging
    client._logger = logging.getLogger("test-liquidate-all")
    return client


class TestLiquidateAll:

    def test_one_bulk_attempt_with_cancel_orders(self):
        trading = MagicMock()
        trading.close_all_positions.return_value = sdk([ok(), failed()])
        results = _client_with(trading).liquidate_all()
        trading.close_all_positions.assert_called_once_with(
            cancel_orders=True)
        assert [r.outcome for r in results] == [CloseOutcome.SUCCEEDED,
                                                CloseOutcome.FAILED]

    def test_sdk_validation_failure_is_a_post_send_error(self):
        trading = MagicMock()

        def _validate(**_):
            return sdk([{"status": "not-an-int", "body": 5}])
        trading.close_all_positions.side_effect = _validate
        with pytest.raises(LiquidationResponseError, match="may already"):
            _client_with(trading).liquidate_all()
        assert trading.close_all_positions.call_count == 1

    def test_transport_failure_is_not_retried(self):
        trading = MagicMock()
        trading.close_all_positions.side_effect = TimeoutError("read")
        with pytest.raises(TimeoutError):
            _client_with(trading).liquidate_all()
        assert trading.close_all_positions.call_count == 1

    def test_goes_through_mutate_once(self):
        src = inspect.getsource(AlpacaClient.liquidate_all)
        tree = ast.parse(src.lstrip())
        calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
                 and isinstance(n.func, ast.Attribute)]
        attrs = [c.func.attr for c in calls]
        assert attrs.count("_mutate_once") == 1
        assert "_with_retry" not in attrs
        mo = next(c for c in calls if c.func.attr == "_mutate_once")
        kw = {k.arg: k.value for k in mo.keywords}
        assert isinstance(kw["cancel_orders"], ast.Constant) and \
            kw["cancel_orders"].value is True
        assert not [n for n in ast.walk(tree)
                    if isinstance(n, (ast.For, ast.While))], "no retry loop"

    def test_close_position_response_never_reaches_order_to_dict(self,
                                                                monkeypatch):
        """Regression: the defect cannot be restored."""
        called = []
        monkeypatch.setattr(AlpacaClient, "_order_to_dict",
                            staticmethod(lambda o: called.append(o)))
        trading = MagicMock()
        trading.close_all_positions.return_value = sdk([ok(), failed()])
        _client_with(trading).liquidate_all()
        assert called == []
        for fn in (AlpacaClient.liquidate_all, AC.parse_close_all_response,
                   AC._parse_close_entry):
            tree = ast.parse(inspect.getsource(fn).lstrip())
            code_names = {n.attr for n in ast.walk(tree)
                          if isinstance(n, ast.Attribute)} | {
                n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
            assert "_order_to_dict" not in code_names, fn.__name__


# ---------------------------------------------------------------------------
# Legacy executor wrapper
# ---------------------------------------------------------------------------

def _executor(client, *, dry_run=False):
    from core.order_executor import OrderExecutor
    from tests.conftest import protected_capabilities
    boundary, lease_manager = protected_capabilities()
    return OrderExecutor(client, MagicMock(name="RiskManager"),
                         config={"broker": {}}, logger=MagicMock(),
                         dry_run=dry_run, submission_boundary=boundary,
                         mutation_lease_manager=lease_manager)


def _client(is_paper=True):
    client = MagicMock(name="AlpacaClient")
    client.is_paper = is_paper
    client.liquidate_all.return_value = (
        ClosePositionResult(CloseOutcome.SUCCEEDED, "SPY", 200,
                            order_id=OID_A),)
    return client


class TestLegacyExecutorWrapper:
    """
    RETIRED IN CIRCUIT-BREAKER L2-D2B. The wrapper used to be a gated route
    to one `liquidate_all`; bulk liquidation now goes ONLY through the
    protected `LiquidationBoundary` (journalled intent, one call, journalled
    outcome, revocation). What is pinned here is that the old route cannot
    reach the broker at all -- not even with apparent dry-run success.
    """

    @pytest.mark.parametrize("dry_run", [False, True])
    @pytest.mark.parametrize("is_paper", [True, False, None, 1, "yes"])
    def test_every_mode_refuses_with_zero_client_contact(self, dry_run,
                                                         is_paper):
        from core.order_executor import LegacyLiquidationRefused
        client = _client(is_paper=is_paper)
        ex = _executor(client, dry_run=dry_run)
        before = dict(ex._order_log)
        with pytest.raises(LegacyLiquidationRefused, match="retired"):
            ex.close_all_positions(reason="test")
        assert client.mock_calls == [], client.mock_calls
        assert not client.liquidate_all.called
        assert ex._order_log == before

    def test_source_is_a_single_refusal_with_no_fallback(self):
        from core.order_executor import OrderExecutor
        fn = ast.parse(inspect.getsource(
            OrderExecutor.close_all_positions).lstrip()).body[0]
        body = [n for n in fn.body if not (isinstance(n, ast.Expr)
                                           and isinstance(n.value,
                                                          ast.Constant))]
        assert len(body) == 1 and isinstance(body[0], ast.Raise), \
            [ast.unparse(n) for n in body]
        assert ast.unparse(body[0].exc).startswith("LegacyLiquidationRefused(")
        attrs = {n.attr for n in ast.walk(fn) if isinstance(n, ast.Attribute)}
        assert not attrs & {"_client", "liquidate_all", "_refuse_if_dry_run",
                            "close_all_positions", "sleep", "_order_log"}

    def test_the_legacy_paper_gate_helper_is_gone(self):
        from core.order_executor import OrderExecutor
        assert not hasattr(OrderExecutor, "_require_paper_for_liquidation")


# ===========================================================================
# L1 independent-review corrections: P08 / B01 / B18 / B20
# ===========================================================================

OID_C = "2a3b4c5d-6e7f-4081-9293-a4b5c6d7e8f9"
OID_D = "3b4c5d6e-7f80-4192-a3a4-b5c6d7e8f901"


class TestP08EveryEntryPreservedInOrder:

    def test_heterogeneous_response_is_preserved_positionally(self):
        entries = sdk([
            ok(OID_A, "SPY"),
            failed("QQQ", status=403, code=40310000),
            ok(OID_C, "IWM", body_id=OID_D),          # id mismatch -> MALFORMED
            ok(OID_B, "DIA"),
        ])
        results = parse_close_all_response(entries)
        assert len(results) == len(entries) == 4
        assert results == (
            ClosePositionResult(CloseOutcome.SUCCEEDED, "SPY", 200,
                                order_id=OID_A),
            ClosePositionResult(CloseOutcome.FAILED, "QQQ", 403,
                                failure_code=40310000),
            ClosePositionResult(CloseOutcome.MALFORMED, "IWM", 200,
                                reason="order_id_mismatch"),
            ClosePositionResult(CloseOutcome.SUCCEEDED, "DIA", 200,
                                order_id=OID_B),
        )

    def test_similar_entries_are_not_collapsed(self):
        """Two near-identical entries stay two, in order -- no set/dedup."""
        results = parse_close_all_response(sdk([
            ok(OID_A, "SPY"), ok(OID_B, "SPY"),
            failed("QQQ"), failed("QQQ")]))
        assert [(r.outcome, r.symbol, r.order_id) for r in results] == [
            (CloseOutcome.SUCCEEDED, "SPY", OID_A),
            (CloseOutcome.SUCCEEDED, "SPY", OID_B),
            (CloseOutcome.FAILED, "QQQ", None),
            (CloseOutcome.FAILED, "QQQ", None)]

    def test_order_is_input_order_not_sorted(self):
        results = parse_close_all_response(sdk([
            failed("ZZZ"), ok(OID_A, "AAA"), ok(OID_B, "MMM", status=422)]))
        assert [r.symbol for r in results] == ["ZZZ", "AAA", "MMM"]
        assert [r.outcome for r in results] == [
            CloseOutcome.FAILED, CloseOutcome.SUCCEEDED,
            CloseOutcome.MALFORMED]


class TestB01CancelOrdersIsLiteralTrue:

    def test_exact_bulk_call(self):
        from unittest.mock import call
        trading = MagicMock()
        trading.close_all_positions.return_value = sdk([ok()])
        _client_with(trading).liquidate_all()
        assert trading.close_all_positions.call_args_list == [
            call(cancel_orders=True)]
        _, kwargs = trading.close_all_positions.call_args
        assert set(kwargs) == {"cancel_orders"}
        assert kwargs["cancel_orders"] is True

    def test_source_passes_the_literal_true(self):
        tree = ast.parse(inspect.getsource(
            AlpacaClient.liquidate_all).lstrip())
        mo = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
              and isinstance(n.func, ast.Attribute)
              and n.func.attr == "_mutate_once"]
        assert len(mo) == 1
        kw = [k for k in mo[0].keywords if k.arg == "cancel_orders"]
        assert len(kw) == 1
        assert isinstance(kw[0].value, ast.Constant) and \
            kw[0].value.value is True


class TestB18StrictPaperIdentity:
    """
    MOVED, NOT DROPPED (circuit-breaker L2-D2B). The strict `is True`
    PAPER identity gate guarded the legacy wrapper's bulk call; that call
    is retired, so every value -- True included -- is refused with zero
    client contact. On the protected route the same strict gate is the
    bootstrap's `client.is_paper is not True` refusal (pinned by
    tests/test_mutation_bootstrap.py test_09/test_13), which runs before
    the adapter is ever bound.
    """

    @pytest.mark.parametrize("value", [
        True, False, None, 1, 0, "yes", "true", "True", [], {}, [True],
        object(), 1.0])
    def test_no_value_reaches_the_bulk_call(self, value):
        from core.order_executor import LegacyLiquidationRefused
        client = _client(is_paper=value)
        with pytest.raises(LegacyLiquidationRefused):
            _executor(client).close_all_positions(reason="test")
        assert client.liquidate_all.call_count == 0

    def test_the_protected_route_keeps_the_strict_identity_gate(self):
        import core.liquidation_boundary as LB
        import core.mutation_bootstrap as B
        src = inspect.getsource(B.bootstrap_mutation_runtime)
        assert "if client.is_paper is not True:" in src
        assert src.index("if client.is_paper is not True:") \
            < src.index("issue_paper_liquidation_adapter(")
        # And the issuer repeats it, by identity, on the genuine client.
        issuer = inspect.getsource(LB.issue_paper_liquidation_adapter)
        assert "if client.is_paper is not True:" in issuer


class _CountingTrading:
    """A TradingClient stand-in that counts bulk DELETE attempts."""

    def __init__(self, behaviour):
        self.calls = []
        self._behaviour = behaviour

    def close_all_positions(self, **kwargs):
        self.calls.append(kwargs)
        return self._behaviour()


class TestB20NeverResendAfterPostSendAmbiguity:
    """
    THE POST-SEND AMBIGUITY CONTRACT. A parse, validation or protocol failure
    AFTER the bulk DELETE is not evidence that the broker did nothing -- it
    may already have cancelled orders and closed positions. So:

        one attempted broker mutation -> ambiguity raised or returned
        -> NO second mutation.

    Journalling and reconciling that state is a later slice; this slice
    must never resend.
    """

    def _client(self, behaviour):
        trading = _CountingTrading(behaviour)
        return _client_with(trading), trading

    def test_a_sdk_validation_failure_is_one_attempt(self):
        def behaviour():
            # The SDK validates INSIDE close_all_positions, after the send.
            return sdk([{"status": "not-an-int", "body": 5}])
        client, trading = self._client(behaviour)
        with pytest.raises(LiquidationResponseError, match="may already"):
            client.liquidate_all()
        assert len(trading.calls) == 1

    @pytest.mark.parametrize("payload", [None, {}, "207", 5])
    def test_b_non_list_response_is_one_attempt(self, payload):
        client, trading = self._client(lambda: payload)
        with pytest.raises(LiquidationResponseError, match="may already"):
            client.liquidate_all()
        assert len(trading.calls) == 1

    def test_c_malformed_entry_is_one_attempt_and_returned(self):
        client, trading = self._client(
            lambda: sdk([ok(OID_A, body_id=OID_B), failed(status=200)]))
        results = client.liquidate_all()
        assert [r.outcome for r in results] == [CloseOutcome.MALFORMED,
                                                CloseOutcome.MALFORMED]
        assert len(trading.calls) == 1

    def test_d_exactly_one_mutate_once_on_every_failure(self):
        real = AlpacaClient._mutate_once
        for behaviour in (lambda: sdk([{"status": "x", "body": 5}]),
                          lambda: None,
                          lambda: sdk([ok(OID_A, body_id=OID_B)])):
            client, trading = self._client(behaviour)
            spy = []

            def counting(fn, *a, _spy=spy, **k):
                _spy.append(fn)
                return real(client, fn, *a, **k)
            client._mutate_once = counting      # instance-level, local only
            try:
                client.liquidate_all()
            except LiquidationResponseError:
                pass
            assert len(spy) == 1 and len(trading.calls) == 1

    def test_positive_control_a_resend_would_be_observed(self):
        """The counter really sees a second attempt."""
        client, trading = self._client(lambda: [])
        client.liquidate_all()
        client.liquidate_all()
        assert len(trading.calls) == 2

    def test_no_retry_construct_in_liquidate_all(self):
        tree = ast.parse(inspect.getsource(
            AlpacaClient.liquidate_all).lstrip())
        assert not [n for n in ast.walk(tree)
                    if isinstance(n, (ast.For, ast.While))]
        calls = [ast.unparse(n.func) for n in ast.walk(tree)
                 if isinstance(n, ast.Call)
                 and isinstance(n.func, ast.Attribute)]
        assert calls.count("self._mutate_once") == 1
        assert "self._with_retry" not in calls
        # the except handler re-raises; it never calls the broker again
        handlers = [n for n in ast.walk(tree)
                    if isinstance(n, ast.ExceptHandler)]
        for h in handlers:
            assert "close_all_positions" not in ast.unparse(h)
            assert "_mutate_once" not in ast.unparse(h)
