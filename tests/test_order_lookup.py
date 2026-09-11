"""
tests/test_order_lookup.py — F17-5 support: exact lookup by `client_order_id`.

WHAT THIS PINS. One property dominates every other: **a lookup that failed to
establish anything must never read as "no such order exists."** F17-3a founds
`LOOKUP_REPORTED_ABSENT` on HTTP 404 carrying Alpaca code 40410000, and a
reconciler that accepted a bare or malformed 404 as absence would authorise
exactly the duplicate submission F17 exists to prevent.

THE 404 BODY IS THE TRAP. `APIError.code` is a property that runs
`json.loads` on the raw response body, so a 404 carrying HTML raises
`JSONDecodeError` rather than returning a code. The tests below therefore
drive real `APIError` objects built over real bodies -- well-formed, wrong-code,
and HTML -- rather than asserting against a pre-classified stub, because a
stub cannot reproduce the parse failure that is the whole hazard.

Fully offline: the client is built with `__new__`, so no credential is read, no
SDK client is constructed and no connection is attempted, and `_trading` is a
recorder that raises on any mutation attribute.
"""
import ast
import collections
import logging
from pathlib import Path

import pytest

from alpaca.common.exceptions import APIError

from core.alpaca_client import (
    AlpacaClient,
    ConnectionStatus,
    ORDER_NOT_FOUND_BROKER_CODE,
    OrderLookupIdentityError,
    OrderLookupOutcome,
    OrderLookupResult,
    PERMANENT_HTTP_STATUSES,
)
from core.order_intent import IntentKind, encode_client_order_id, new_intent


TRADE_ID = "3f2504e0-4f89-11d3-9a0c-0305e82c3301"
CID = encode_client_order_id(new_intent(TRADE_ID, IntentKind.ENTRY, 1))

NOT_FOUND_BODY = '{"code":40410000,"message":"order not found"}'
WRONG_CODE_BODY = '{"code":40010001,"message":"something else"}'
HTML_BODY = "<html><head><title>404 Not Found</title></head></html>"


# ---------------------------------------------------------------------------
# Offline instruments
# ---------------------------------------------------------------------------

def api_error(body: str, status):
    """A real alpaca-py APIError carrying a controllable HTTP status."""
    class _Resp:
        def __init__(self, code):
            self.status_code = code
            self.headers = {}

    class _HTTPErr(Exception):
        def __init__(self, code):
            self.response = _Resp(code)
            self.request = None

    return APIError(body, _HTTPErr(status) if status is not None else None)


class _FakeOrder:
    """Minimal stand-in for alpaca-py's Order, as `_order_to_dict` reads it."""

    def __init__(self, client_order_id=CID, symbol="SPY"):
        self.id = "b-1"
        self.client_order_id = client_order_id
        self.symbol = symbol
        self.side = "buy"
        self.order_type = "limit"
        self.qty = 10.0
        self.filled_qty = 0.0
        self.filled_avg_price = None
        self.limit_price = 655.25
        self.stop_price = None
        self.status = "new"
        self.time_in_force = "day"
        self.submitted_at = None
        self.filled_at = None
        self.created_at = None
        self.updated_at = None


class _RecordingTrading:
    """Records lookup calls; explodes on any mutation attribute."""

    def __init__(self, result=None, raises=None, raises_each=None):
        self.calls = []
        self.mutations = []
        self._result = result
        self._raises = raises
        self._raises_each = list(raises_each or [])

    def get_order_by_client_id(self, client_id):
        self.calls.append(client_id)
        if self._raises_each:
            raise self._raises_each.pop(0)
        if self._raises is not None:
            raise self._raises
        return self._result

    def __getattr__(self, name):
        def _boom(*a, **kw):
            self.mutations.append(name)
            raise AssertionError(f"lookup path called mutation {name!r}")
        return _boom


def _client(monkeypatch, trading, attempts=3):
    c = AlpacaClient.__new__(AlpacaClient)
    c._logger = logging.getLogger("test_order_lookup")
    c._reconnect_attempts = attempts
    c._reconnect_base_delay = 0.0
    c._status = ConnectionStatus.CONNECTED
    c._request_times = collections.deque()
    c._max_rpm = 10_000
    c._trading = trading
    monkeypatch.setattr("core.alpaca_client.time.sleep", lambda s: None)
    return c


# ---------------------------------------------------------------------------
# FOUND
# ---------------------------------------------------------------------------

class TestFound:
    def test_01_exact_id_passed_verbatim_and_order_shaped(self, monkeypatch):
        t = _RecordingTrading(result=_FakeOrder())
        c = _client(monkeypatch, t)
        res = c.lookup_order_by_client_order_id(CID)
        assert t.calls == [CID], t.calls
        assert res.outcome is OrderLookupOutcome.FOUND
        assert isinstance(res, OrderLookupResult)
        assert res.order["client_order_id"] == CID
        assert res.order["symbol"] == "SPY"
        assert res.http_status is None and res.broker_code is None

    def test_02_identifier_is_not_normalised(self, monkeypatch):
        """No trimming, case-folding or truncation of the identity."""
        odd = "rt1-" + "A" * 8 + "-EN-1  "
        t = _RecordingTrading(result=_FakeOrder(client_order_id=odd))
        c = _client(monkeypatch, t)
        c.lookup_order_by_client_order_id(odd)
        assert t.calls == [odd]
        assert t.calls[0] is odd or t.calls[0] == odd

    def test_03_deterministic_identity_round_trip(self, monkeypatch):
        """A real F17-2 encoding reaches the SDK unchanged."""
        cid = encode_client_order_id(
            new_intent(TRADE_ID, IntentKind.BOUNDED_BUY_RETRY, 7))
        t = _RecordingTrading(result=_FakeOrder(client_order_id=cid))
        c = _client(monkeypatch, t)
        res = c.lookup_order_by_client_order_id(cid)
        assert t.calls == [cid]
        assert res.outcome is OrderLookupOutcome.FOUND
        assert cid.startswith("rt1-") and cid.endswith("-bq-7")

    def test_04_one_lookup_call_per_invocation(self, monkeypatch):
        t = _RecordingTrading(result=_FakeOrder())
        c = _client(monkeypatch, t)
        c.lookup_order_by_client_order_id(CID)
        assert len(t.calls) == 1


class TestIdentityVerification:
    def test_05_mismatched_identity_is_never_accepted(self, monkeypatch):
        t = _RecordingTrading(result=_FakeOrder(client_order_id="rt1-other-en-1"))
        c = _client(monkeypatch, t)
        with pytest.raises(OrderLookupIdentityError, match="returned an order"):
            c.lookup_order_by_client_order_id(CID)

    def test_06_missing_identity_on_the_returned_order_is_a_mismatch(
            self, monkeypatch):
        o = _FakeOrder()
        del o.client_order_id
        t = _RecordingTrading(result=o)
        c = _client(monkeypatch, t)
        with pytest.raises(OrderLookupIdentityError):
            c.lookup_order_by_client_order_id(CID)

    def test_07_mismatch_is_not_an_outcome_value(self):
        """
        Deliberately an exception: no `OrderLookupOutcome` member may exist
        that a reconciler could mistake for evidence about the order.
        """
        assert {m.name for m in OrderLookupOutcome} == {
            "FOUND", "ABSENT", "INCONCLUSIVE", "PERMANENT_FAILURE"}


# ---------------------------------------------------------------------------
# ABSENCE -- the narrow rule
# ---------------------------------------------------------------------------

class TestDefinitiveAbsence:
    def test_08_404_plus_code_40410000_is_absence(self, monkeypatch):
        t = _RecordingTrading(raises=api_error(NOT_FOUND_BODY, 404))
        c = _client(monkeypatch, t)
        res = c.lookup_order_by_client_order_id(CID)
        assert res.outcome is OrderLookupOutcome.ABSENT
        assert res.http_status == 404
        assert res.broker_code == ORDER_NOT_FOUND_BROKER_CODE
        assert res.order is None
        assert res.exception_type == "APIError"

    def test_09_absence_requires_the_code_constant(self):
        assert ORDER_NOT_FOUND_BROKER_CODE == 40410000

    def test_10_malformed_404_body_is_not_absence(self, monkeypatch):
        """
        THE CENTRAL SAFETY TEST. `APIError.code` raises `JSONDecodeError` on
        this body, so a naive read would either crash or be swallowed into
        absence.
        """
        exc = api_error(HTML_BODY, 404)
        with pytest.raises(Exception):
            _ = exc.code                     # the hazard, demonstrated
        t = _RecordingTrading(raises=exc)
        c = _client(monkeypatch, t)
        res = c.lookup_order_by_client_order_id(CID)
        assert res.outcome is OrderLookupOutcome.INCONCLUSIVE
        assert res.outcome is not OrderLookupOutcome.ABSENT
        assert res.http_status == 404
        assert res.broker_code is None
        assert res.order is None

    def test_11_404_with_a_different_broker_code_is_not_absence(
            self, monkeypatch):
        t = _RecordingTrading(raises=api_error(WRONG_CODE_BODY, 404))
        c = _client(monkeypatch, t)
        res = c.lookup_order_by_client_order_id(CID)
        assert res.outcome is OrderLookupOutcome.INCONCLUSIVE
        assert res.http_status == 404
        assert res.broker_code == 40010001

    def test_12_404_with_an_empty_body_is_not_absence(self, monkeypatch):
        t = _RecordingTrading(raises=api_error("", 404))
        c = _client(monkeypatch, t)
        res = c.lookup_order_by_client_order_id(CID)
        assert res.outcome is OrderLookupOutcome.INCONCLUSIVE
        assert res.broker_code is None

    @pytest.mark.parametrize("body,label", [
        ('{"code": "40410000"}', 'string "40410000"'),
        ('{"code": 40410000.0}', "float 40410000.0"),
        ('{"code": true}', "bool true"),
        ('{"code": false}', "bool false"),
    ])
    def test_12b_a_non_integer_code_is_never_absence(
            self, monkeypatch, body, label):
        """
        THE TYPE GUARD ITSELF, pinned. Absence requires the code to BE the
        integer 40410000, not merely to look like it.

        The string case is the one that matters: `isinstance(code, int)` is
        the only thing standing between `"40410000"` and a definitive
        absence, and an independent review found that replacing that guard
        with `int(code)` coercion left the whole suite green. A caller acting
        on a coerced absence would be told an order does not exist on the
        strength of a body the venue does not even emit.

        The float case fails the same way under coercion. The two booleans
        pin a separate Python trap -- `isinstance(True, int)` is True, so a
        bool passes the guard -- and are harmless only because `True` and
        `False` cannot equal 40410000. They are asserted rather than assumed.
        """
        t = _RecordingTrading(raises=api_error(body, 404))
        c = _client(monkeypatch, t)
        res = c.lookup_order_by_client_order_id(CID)
        assert res.outcome is not OrderLookupOutcome.ABSENT, label
        assert res.outcome is OrderLookupOutcome.INCONCLUSIVE, label
        assert res.broker_code != ORDER_NOT_FOUND_BROKER_CODE, label
        assert res.order is None
        assert res.http_status == 404


# ---------------------------------------------------------------------------
# Everything else that failed
# ---------------------------------------------------------------------------

class TestInconclusive:
    @pytest.mark.parametrize("exc", [
        TimeoutError("read timed out"),
        ConnectionResetError("reset by peer"),
        OSError("dns failure"),
    ])
    def test_13_transport_failure_is_not_absence(self, monkeypatch, exc):
        t = _RecordingTrading(raises=exc)
        c = _client(monkeypatch, t, attempts=2)
        res = c.lookup_order_by_client_order_id(CID)
        assert res.outcome is OrderLookupOutcome.INCONCLUSIVE
        assert res.http_status is None
        assert res.order is None

    @pytest.mark.parametrize("status", [500, 502, 503])
    def test_14_5xx_after_retries_is_inconclusive(self, monkeypatch, status):
        t = _RecordingTrading(raises=api_error('{"code":1,"message":"x"}', status))
        c = _client(monkeypatch, t, attempts=3)
        res = c.lookup_order_by_client_order_id(CID)
        assert res.outcome is OrderLookupOutcome.INCONCLUSIVE
        assert res.http_status == status
        assert len(t.calls) == 3, "5xx must keep existing retry behaviour"

    def test_15_429_is_not_absence(self, monkeypatch):
        t = _RecordingTrading(raises=api_error('{"code":1,"message":"slow"}', 429))
        c = _client(monkeypatch, t, attempts=2)
        res = c.lookup_order_by_client_order_id(CID)
        assert res.outcome is OrderLookupOutcome.INCONCLUSIVE
        assert res.http_status == 429

    def test_16_a_later_success_still_reports_found(self, monkeypatch):
        """Retry composition: transient failure then success is FOUND."""
        t = _RecordingTrading(
            result=_FakeOrder(),
            raises_each=[api_error('{"code":1,"message":"x"}', 503)])
        c = _client(monkeypatch, t, attempts=3)
        res = c.lookup_order_by_client_order_id(CID)
        assert res.outcome is OrderLookupOutcome.FOUND
        assert len(t.calls) == 2


class TestPermanentFailure:
    @pytest.mark.parametrize("status", [401, 403, 400, 422])
    def test_17_permanent_non_absence_failures(self, monkeypatch, status):
        t = _RecordingTrading(raises=api_error('{"code":1,"message":"no"}', status))
        c = _client(monkeypatch, t)
        res = c.lookup_order_by_client_order_id(CID)
        assert res.outcome is OrderLookupOutcome.PERMANENT_FAILURE
        assert res.outcome is not OrderLookupOutcome.ABSENT
        assert res.http_status == status

    def test_18_auth_failure_consumes_one_call(self, monkeypatch):
        t = _RecordingTrading(raises=api_error('{"code":1,"message":"no"}', 403))
        c = _client(monkeypatch, t, attempts=5)
        c.lookup_order_by_client_order_id(CID)
        assert len(t.calls) == 1


class TestF15FailFast:
    def test_19_structured_404_consumes_exactly_one_call(self, monkeypatch):
        """
        F15's contract, inherited unchanged: 404 is in
        PERMANENT_HTTP_STATUSES, so absence costs one call, not ten.
        """
        assert 404 in PERMANENT_HTTP_STATUSES
        t = _RecordingTrading(raises=api_error(NOT_FOUND_BODY, 404))
        c = _client(monkeypatch, t, attempts=10)
        res = c.lookup_order_by_client_order_id(CID)
        assert res.outcome is OrderLookupOutcome.ABSENT
        assert len(t.calls) == 1, t.calls

    def test_20_malformed_404_also_fails_fast(self, monkeypatch):
        t = _RecordingTrading(raises=api_error(HTML_BODY, 404))
        c = _client(monkeypatch, t, attempts=10)
        c.lookup_order_by_client_order_id(CID)
        assert len(t.calls) == 1


# ---------------------------------------------------------------------------
# Input guard, no-mutation, siblings
# ---------------------------------------------------------------------------

class TestInputGuard:
    @pytest.mark.parametrize("bad", ["", None, 123, b"rt1-x", ["rt1-x"]])
    def test_21_invalid_identifier_refused_before_any_request(
            self, monkeypatch, bad):
        t = _RecordingTrading(result=_FakeOrder())
        c = _client(monkeypatch, t)
        with pytest.raises(ValueError, match="non-empty string"):
            c.lookup_order_by_client_order_id(bad)
        assert t.calls == [], "no request may be issued for invalid input"


class TestNoMutation:
    def test_22_no_mutation_reached_at_runtime(self, monkeypatch):
        t = _RecordingTrading(result=_FakeOrder())
        c = _client(monkeypatch, t)
        c.lookup_order_by_client_order_id(CID)
        assert t.mutations == []

    def test_23_source_names_no_mutation_method(self):
        """
        EVERY ATTRIBUTE NAME, NOT JUST CALLED ONES -- this codebase hands
        bound SDK methods to `_with_retry` as references, so a check limited
        to call nodes would miss a mutation passed the same way.
        """
        src = Path(__file__).resolve().parents[1] / "core" / "alpaca_client.py"
        fn = next(n for n in ast.walk(ast.parse(src.read_text()))
                  if isinstance(n, ast.FunctionDef)
                  and n.name == "lookup_order_by_client_order_id")
        names = {n.attr for n in ast.walk(fn) if isinstance(n, ast.Attribute)}
        for forbidden in ("submit_order", "cancel_order", "cancel_orders",
                          "cancel_order_by_id", "cancel_all_orders",
                          "replace_order", "replace_order_by_id",
                          "close_position", "close_all_positions",
                          "liquidate_all", "append_prepared",
                          "append_transition"):
            assert forbidden not in names, forbidden
        assert "get_order_by_client_id" in names

    def test_24_writes_no_journal_transition(self):
        """
        The wrapper is evidence only; F17-5/F17-7 own transitions.

        CHECKED ON THE AST, NOT THE TEXT. A raw string scan cannot tell a
        docstring that NAMES `LOOKUP_REPORTED_ABSENT` in order to disclaim
        it from code that writes it -- and this module's docstring does
        exactly that. Imports and call targets are the facts that matter.
        """
        tree = ast.parse((Path(__file__).resolve().parents[1]
                          / "core" / "alpaca_client.py").read_text())
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported |= {a.name.split(".")[0] for a in node.names}
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module)
                imported.add(node.module.split(".")[0])
        assert not any("mutation_journal" in m for m in imported), imported

        fn = next(n for n in ast.walk(tree)
                  if isinstance(n, ast.FunctionDef)
                  and n.name == "lookup_order_by_client_order_id")
        names = {n.attr for n in ast.walk(fn) if isinstance(n, ast.Attribute)}
        names |= {n.id for n in ast.walk(fn) if isinstance(n, ast.Name)}
        for forbidden in ("append_prepared", "append_transition",
                          "JournalState", "TransitionRecord",
                          "new_transition_record", "open_journal_session"):
            assert forbidden not in names, forbidden


class TestSiblingsUnchanged:
    def test_25_get_open_orders_still_requests_open(self, monkeypatch):
        from alpaca.trading.enums import QueryOrderStatus

        class _T:
            def __init__(self): self.filters = []
            def get_orders(self, filter=None):
                self.filters.append(filter); return []

        t = _T()
        c = _client(monkeypatch, t)
        c.get_open_orders()
        assert t.filters[0].to_request_fields() == {
            "status": QueryOrderStatus.OPEN}

    def test_26_get_order_history_still_requests_closed(self, monkeypatch):
        from alpaca.trading.enums import QueryOrderStatus

        class _T:
            def __init__(self): self.filters = []
            def get_orders(self, filter=None):
                self.filters.append(filter); return []

        t = _T()
        c = _client(monkeypatch, t)
        c.get_order_history()
        fields = t.filters[0].to_request_fields()
        assert fields["status"] is QueryOrderStatus.CLOSED
        assert fields["limit"] == 100

    def test_27_retry_constants_untouched(self):
        assert PERMANENT_HTTP_STATUSES == frozenset({400, 401, 403, 404, 422})
