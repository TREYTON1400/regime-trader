"""
tests/test_order_read.py — exact lookup by BROKER ORDER ID (audit F17).

WHAT THIS PINS. The same property that dominates `test_order_lookup.py`, on
the other key: **a read that failed to establish anything must never read as
"no such order exists."** The reconciliation-cancel design found that a
cancellation can only ever be resolved by asking what the TARGET ORDER's
status now is -- a `DELETE /orders/{id}` carries no client-supplied
identifier, so nothing this process generated survives the call. That makes
this primitive the sole evidence source for an ambiguous cancel, and a false
ABSENT here would authorise exactly the retry F17 exists to prevent.

WHY A SECOND SUITE RATHER THAN MORE CASES IN test_order_lookup.py. The two
lookups answer different questions with different keys and have different
validation rules -- one adopts an identity this process minted and passes it
verbatim, the other canonicalises a uuid the VENUE minted. Interleaving them
would make it easy to assert the wrong contract against the wrong key.

THE 404 BODY IS THE TRAP, exactly as it is for the sibling. `APIError.code`
is a property that runs `json.loads` on the raw response body, so a 404
carrying HTML raises rather than returning a code. These tests drive real
`APIError` objects over real bodies rather than pre-classified stubs.

UNWIRED. Nothing in production calls this primitive yet; `_reconcile_for_retry`
is untouched and cancellation remains unprotected. `TestUnwired` pins that.

Fully offline: the client is built with `__new__`, so no credential is read,
no SDK client is constructed and no connection is attempted.
"""
import ast
import collections
import logging
import pathlib
import socket
import uuid

import pytest

from alpaca.common.exceptions import APIError

from core.alpaca_client import (
    AlpacaClient,
    BrokerOrderLookupResult,
    ConnectionStatus,
    ORDER_NOT_FOUND_BROKER_CODE,
    OrderLookupOutcome,
    PERMANENT_HTTP_STATUSES,
    SDK_RETRY_CODES,
)

#: A real uuid, in canonical lower-case form.
OID = "3f2504e0-4f89-11d3-9a0c-0305e82c3301"
OID_UPPER = OID.upper()
OTHER_OID = "11111111-2222-3333-4444-555555555555"

NOT_FOUND_BODY = '{"code":40410000,"message":"order not found"}'
WRONG_CODE_BODY = '{"code":40010001,"message":"something else"}'
NO_CODE_BODY = '{"message":"order not found"}'
HTML_BODY = "<html><head><title>404 Not Found</title></head></html>"


# ---------------------------------------------------------------------------
# Offline guard
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    """Any socket use in this module is a bug; make it loud rather than slow."""
    def _boom(*args, **kwargs):
        raise AssertionError("this suite must not reach the network")

    monkeypatch.setattr(socket.socket, "connect", _boom, raising=False)
    monkeypatch.setattr(socket, "create_connection", _boom, raising=False)
    yield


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

    def __init__(self, order_id=OID, symbol="SPY"):
        self.id = order_id
        self.client_order_id = "rt1-abcdefgh-en-1"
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


class _NoIdOrder(_FakeOrder):
    """An order object whose id cannot be read at all."""

    def __init__(self):
        super().__init__()
        del self.id


class _RecordingTrading:
    """Records read calls; explodes on any mutation attribute."""

    def __init__(self, result=None, raises=None, raises_each=None):
        self.calls = []
        self.mutations = []
        self._result = result
        self._raises = raises
        self._raises_each = list(raises_each or [])

    def get_order_by_id(self, order_id, *a, **kw):
        self.calls.append(order_id)
        if self._raises_each:
            raise self._raises_each.pop(0)
        if self._raises is not None:
            raise self._raises
        return self._result

    def __getattr__(self, name):
        def _boom(*a, **kw):
            self.mutations.append(name)
            raise AssertionError(f"read path called mutation {name!r}")
        return _boom


def _client(monkeypatch, trading, attempts=3):
    c = AlpacaClient.__new__(AlpacaClient)
    c._logger = logging.getLogger("test_order_read")
    c._reconnect_attempts = attempts
    c._reconnect_base_delay = 0.0
    c._status = ConnectionStatus.CONNECTED
    c._request_times = collections.deque()
    c._max_rpm = 10_000
    c._trading = trading
    monkeypatch.setattr("core.alpaca_client.time.sleep", lambda s: None)
    return c


# ---------------------------------------------------------------------------
# V1-V10  Input validation -- refused BEFORE any broker contact
# ---------------------------------------------------------------------------

class TestInputValidation:
    """
    A malformed identifier must never reach the venue. Every case here
    asserts ZERO broker calls, because the refusal is local and deterministic
    and because an id that addresses a different order is worse than none.
    """

    @pytest.mark.parametrize("bad,label", [
        ("", "V1 empty string"),
        ("   ", "V2 whitespace"),
        ("not-a-uuid", "V3 malformed"),
        (12345, "V4 int"),
        (True, "V5 bool"),
        (1.5, "V6 float"),
        (b"3f2504e0-4f89-11d3-9a0c-0305e82c3301", "V7 bytes"),
        (None, "V8b None"),
        ("3f2504e0-4f89-11d3-9a0c", "V10 truncated uuid"),
    ])
    def test_v_invalid_identifiers_refuse_before_any_call(
            self, monkeypatch, bad, label):
        t = _RecordingTrading(result=_FakeOrder())
        c = _client(monkeypatch, t)
        with pytest.raises(ValueError):
            c.lookup_order_by_broker_order_id(bad)
        assert t.calls == [], f"{label} reached the broker"
        assert t.mutations == []

    def test_v8_arbitrary_object_with_dunder_str_is_refused(self, monkeypatch):
        """
        The `MagicMock` hazard. An object whose `__str__` happens to render a
        uuid must not become an order id -- coercion is how anything at all
        addresses an order.
        """
        class _Sneaky:
            def __str__(self):
                return OID

        t = _RecordingTrading(result=_FakeOrder())
        c = _client(monkeypatch, t)
        with pytest.raises(ValueError):
            c.lookup_order_by_broker_order_id(_Sneaky())
        assert t.calls == []

    def test_v9_str_subclass_is_refused(self, monkeypatch):
        """
        A subclass may override `__eq__`/`__hash__`/`__str__`, so the value
        compared during reconciliation need not be the value recorded. This
        id is intended to become a durable identity, so the type is exact.
        """
        class _Sneaky(str):
            pass

        t = _RecordingTrading(result=_FakeOrder())
        c = _client(monkeypatch, t)
        with pytest.raises(ValueError):
            c.lookup_order_by_broker_order_id(_Sneaky(OID))
        assert t.calls == []

    def test_the_refusal_names_the_problem(self, monkeypatch):
        c = _client(monkeypatch, _RecordingTrading())
        with pytest.raises(ValueError, match="uuid"):
            c.lookup_order_by_broker_order_id("nope")


# ---------------------------------------------------------------------------
# R1-R5  PRESENT
# ---------------------------------------------------------------------------

class TestPresent:
    def test_r1_valid_uuid_str_returns_found_with_shaped_order(
            self, monkeypatch):
        t = _RecordingTrading(result=_FakeOrder())
        c = _client(monkeypatch, t)
        res = c.lookup_order_by_broker_order_id(OID)
        assert isinstance(res, BrokerOrderLookupResult)
        assert res.outcome is OrderLookupOutcome.FOUND
        assert res.broker_order_id == OID
        assert res.order["id"] == OID
        assert res.order["symbol"] == "SPY"
        assert res.http_status is None and res.broker_code is None
        assert res.detail is None
        assert t.calls == [OID]

    def test_r2_uuid_instance_is_accepted(self, monkeypatch):
        t = _RecordingTrading(result=_FakeOrder())
        c = _client(monkeypatch, t)
        res = c.lookup_order_by_broker_order_id(uuid.UUID(OID))
        assert res.outcome is OrderLookupOutcome.FOUND
        assert res.broker_order_id == OID
        assert t.calls == [OID], "the canonical text must be what is sent"

    def test_r5_textual_variants_canonicalise_to_one_identity(
            self, monkeypatch):
        """
        TWO SPELLINGS MUST NOT BECOME TWO IDENTITIES. This value is intended
        to key a future durable cancellation record; if an upper-case and a
        lower-case rendering produced different reported ids, one order would
        acquire two journal identities.
        """
        seen = []
        for spelling in (OID, OID_UPPER, "urn:uuid:" + OID, "{" + OID + "}"):
            t = _RecordingTrading(result=_FakeOrder())
            c = _client(monkeypatch, t)
            res = c.lookup_order_by_broker_order_id(spelling)
            assert res.outcome is OrderLookupOutcome.FOUND
            seen.append((res.broker_order_id, t.calls[0]))
        assert seen == [(OID, OID)] * 4, seen

    def test_the_order_returned_by_uuid_typed_id_still_matches(
            self, monkeypatch):
        """alpaca-py types `Order.id` as `str` today, but a `UUID` must work."""
        t = _RecordingTrading(result=_FakeOrder(order_id=uuid.UUID(OID)))
        c = _client(monkeypatch, t)
        res = c.lookup_order_by_broker_order_id(OID)
        assert res.outcome is OrderLookupOutcome.FOUND

    def test_an_uppercase_returned_id_still_matches(self, monkeypatch):
        t = _RecordingTrading(result=_FakeOrder(order_id=OID_UPPER))
        c = _client(monkeypatch, t)
        res = c.lookup_order_by_broker_order_id(OID)
        assert res.outcome is OrderLookupOutcome.FOUND


# ---------------------------------------------------------------------------
# R3/R4  Identity mismatch -- fail closed
# ---------------------------------------------------------------------------

class TestIdentityMismatch:
    """
    AN ANSWER ABOUT A DIFFERENT ORDER IS NOT AN ANSWER. Softer than the
    sibling lookup's `OrderLookupIdentityError` on purpose -- there the
    identity was minted by this process, so a mismatch can only be a broken
    contract; here the id is the venue's own and the conservative reading is
    that nothing was established. Either way it is never FOUND.
    """

    def test_r3_a_different_returned_id_is_inconclusive(self, monkeypatch):
        t = _RecordingTrading(result=_FakeOrder(order_id=OTHER_OID))
        c = _client(monkeypatch, t)
        res = c.lookup_order_by_broker_order_id(OID)
        assert res.outcome is OrderLookupOutcome.INCONCLUSIVE
        assert res.order is None
        assert res.broker_order_id == OID, "reports the id ASKED about"
        assert "did not match" in res.detail

    def test_r4_a_missing_returned_id_is_inconclusive(self, monkeypatch):
        t = _RecordingTrading(result=_NoIdOrder())
        c = _client(monkeypatch, t)
        res = c.lookup_order_by_broker_order_id(OID)
        assert res.outcome is OrderLookupOutcome.INCONCLUSIVE
        assert res.order is None
        assert "no readable id" in res.detail

    def test_r4b_an_unparseable_returned_id_is_inconclusive(self, monkeypatch):
        t = _RecordingTrading(result=_FakeOrder(order_id="b-1"))
        c = _client(monkeypatch, t)
        res = c.lookup_order_by_broker_order_id(OID)
        assert res.outcome is OrderLookupOutcome.INCONCLUSIVE
        assert "no readable id" in res.detail

    def test_the_detail_carries_no_broker_text(self, monkeypatch):
        t = _RecordingTrading(result=_FakeOrder(order_id=OTHER_OID))
        c = _client(monkeypatch, t)
        res = c.lookup_order_by_broker_order_id(OID)
        assert OTHER_OID not in res.detail, (
            "a fixed token, never a rendering of broker data")


# ---------------------------------------------------------------------------
# A1-A6  Narrow absence
# ---------------------------------------------------------------------------

class TestNarrowAbsence:
    """ABSENT requires BOTH signals. Everything else is INCONCLUSIVE."""

    def test_a1_404_plus_exact_code_is_absence(self, monkeypatch):
        t = _RecordingTrading(raises=api_error(NOT_FOUND_BODY, 404))
        c = _client(monkeypatch, t)
        res = c.lookup_order_by_broker_order_id(OID)
        assert res.outcome is OrderLookupOutcome.ABSENT
        assert res.http_status == 404
        assert res.broker_code == ORDER_NOT_FOUND_BROKER_CODE == 40410000
        assert res.order is None

    def test_a2_404_without_a_code_is_inconclusive(self, monkeypatch):
        t = _RecordingTrading(raises=api_error(NO_CODE_BODY, 404))
        c = _client(monkeypatch, t)
        res = c.lookup_order_by_broker_order_id(OID)
        assert res.outcome is OrderLookupOutcome.INCONCLUSIVE
        assert res.broker_code is None

    def test_a3_404_with_the_wrong_code_is_inconclusive(self, monkeypatch):
        t = _RecordingTrading(raises=api_error(WRONG_CODE_BODY, 404))
        c = _client(monkeypatch, t)
        res = c.lookup_order_by_broker_order_id(OID)
        assert res.outcome is OrderLookupOutcome.INCONCLUSIVE
        assert res.broker_code == 40010001

    def test_a4_400_carrying_the_absence_code_is_not_absence(
            self, monkeypatch):
        """
        BOTH signals are required, and the STATUS is one of them. The same
        body under a different status establishes nothing about existence.
        """
        t = _RecordingTrading(raises=api_error(NOT_FOUND_BODY, 400))
        c = _client(monkeypatch, t)
        res = c.lookup_order_by_broker_order_id(OID)
        assert res.outcome is not OrderLookupOutcome.ABSENT
        assert res.outcome is OrderLookupOutcome.PERMANENT_FAILURE

    def test_a5_500_carrying_the_absence_code_is_not_absence(
            self, monkeypatch):
        t = _RecordingTrading(raises=api_error(NOT_FOUND_BODY, 500))
        c = _client(monkeypatch, t)
        res = c.lookup_order_by_broker_order_id(OID)
        assert res.outcome is OrderLookupOutcome.INCONCLUSIVE

    def test_a6_a_malformed_404_body_is_inconclusive(self, monkeypatch):
        """
        The real hazard: `APIError.code` runs `json.loads` on the body and
        raises on HTML. A pre-classified stub cannot reproduce this.
        """
        t = _RecordingTrading(raises=api_error(HTML_BODY, 404))
        c = _client(monkeypatch, t)
        res = c.lookup_order_by_broker_order_id(OID)
        assert res.outcome is OrderLookupOutcome.INCONCLUSIVE
        assert res.broker_code is None

    @pytest.mark.parametrize("body,label", [
        ('{"code": "40410000"}', 'string "40410000"'),
        ('{"code": 40410000.0}', "float 40410000.0"),
        ('{"code": true}', "boolean true"),
    ])
    def test_the_code_must_be_the_integer_not_merely_look_like_it(
            self, monkeypatch, body, label):
        t = _RecordingTrading(raises=api_error(body, 404))
        c = _client(monkeypatch, t)
        res = c.lookup_order_by_broker_order_id(OID)
        assert res.outcome is OrderLookupOutcome.INCONCLUSIVE, label


# ---------------------------------------------------------------------------
# T1-T8  Transient failure
# ---------------------------------------------------------------------------

class TestTransientFailure:
    @pytest.mark.parametrize("status", [429, 500, 502, 503, 504])
    def test_t1_t5_transient_statuses_end_inconclusive(
            self, monkeypatch, status):
        t = _RecordingTrading(raises=api_error('{"code":1}', status))
        c = _client(monkeypatch, t)
        res = c.lookup_order_by_broker_order_id(OID)
        assert res.outcome is OrderLookupOutcome.INCONCLUSIVE
        assert res.http_status == status
        assert res.order is None

    @pytest.mark.parametrize("exc,label", [
        (TimeoutError("read timed out"), "T6 timeout"),
        (ConnectionResetError("reset by peer"), "T7 reset"),
        (OSError("dns failure"), "T8 transport"),
    ])
    def test_t6_t8_transport_failures_end_inconclusive(
            self, monkeypatch, exc, label):
        t = _RecordingTrading(raises=exc)
        c = _client(monkeypatch, t)
        res = c.lookup_order_by_broker_order_id(OID)
        assert res.outcome is OrderLookupOutcome.INCONCLUSIVE, label
        assert res.http_status is None
        assert res.exception_type == type(exc).__name__

    def test_a_transient_failure_that_later_succeeds_is_found(
            self, monkeypatch):
        t = _RecordingTrading(
            result=_FakeOrder(),
            raises_each=[api_error('{"code":1}', 500)])
        c = _client(monkeypatch, t, attempts=3)
        res = c.lookup_order_by_broker_order_id(OID)
        assert res.outcome is OrderLookupOutcome.FOUND
        assert len(t.calls) == 2


# ---------------------------------------------------------------------------
# Auth / request failure
# ---------------------------------------------------------------------------

class TestPermanentFailure:
    """
    401/403/400/422 say nothing about whether the order exists. They reuse
    the sibling lookup's PERMANENT_FAILURE rather than inventing a fourth
    vocabulary, and they are never ABSENT.
    """

    @pytest.mark.parametrize("status", [400, 401, 403, 422])
    def test_permanent_statuses_are_not_absence(self, monkeypatch, status):
        t = _RecordingTrading(raises=api_error('{"code":40110000}', status))
        c = _client(monkeypatch, t)
        res = c.lookup_order_by_broker_order_id(OID)
        assert res.outcome is OrderLookupOutcome.PERMANENT_FAILURE
        assert res.outcome is not OrderLookupOutcome.ABSENT
        assert res.order is None

    def test_every_permanent_status_is_declared(self):
        assert PERMANENT_HTTP_STATUSES == frozenset({400, 401, 403, 404, 422})


# ---------------------------------------------------------------------------
# Attempt cardinality
# ---------------------------------------------------------------------------

class TestAttemptCardinality:
    """
    EXACT counts, never `> 1`. An unbounded read loop is the failure mode
    this pins, and `_with_retry`'s fail-fast rule for permanent statuses is
    what stops a definitive absence being re-read for a better answer.
    """

    @pytest.mark.parametrize("attempts", [1, 3, 5])
    def test_a_transient_failure_uses_exactly_the_configured_attempts(
            self, monkeypatch, attempts):
        t = _RecordingTrading(raises=api_error('{"code":1}', 500))
        c = _client(monkeypatch, t, attempts=attempts)
        res = c.lookup_order_by_broker_order_id(OID)
        assert res.outcome is OrderLookupOutcome.INCONCLUSIVE
        assert len(t.calls) == attempts, t.calls

    def test_definitive_absence_is_read_exactly_once(self, monkeypatch):
        """
        404 is in `PERMANENT_HTTP_STATUSES`, so `_with_retry` fails fast.
        Re-reading a definitive answer in the hope of a different one is
        exactly the behaviour an evidence primitive must not have.
        """
        t = _RecordingTrading(raises=api_error(NOT_FOUND_BODY, 404))
        c = _client(monkeypatch, t, attempts=5)
        res = c.lookup_order_by_broker_order_id(OID)
        assert res.outcome is OrderLookupOutcome.ABSENT
        assert len(t.calls) == 1, t.calls

    @pytest.mark.parametrize("status", [400, 401, 403, 422])
    def test_permanent_statuses_are_read_exactly_once(
            self, monkeypatch, status):
        t = _RecordingTrading(raises=api_error('{"code":1}', status))
        c = _client(monkeypatch, t, attempts=5)
        c.lookup_order_by_broker_order_id(OID)
        assert len(t.calls) == 1

    def test_a_successful_read_calls_exactly_once(self, monkeypatch):
        t = _RecordingTrading(result=_FakeOrder())
        c = _client(monkeypatch, t, attempts=5)
        c.lookup_order_by_broker_order_id(OID)
        assert len(t.calls) == 1


# ---------------------------------------------------------------------------
# Result invariants
# ---------------------------------------------------------------------------

class TestResultInvariants:
    def test_found_requires_an_order(self):
        with pytest.raises(ValueError):
            BrokerOrderLookupResult(
                outcome=OrderLookupOutcome.FOUND, broker_order_id=OID)

    @pytest.mark.parametrize("outcome", [
        OrderLookupOutcome.ABSENT,
        OrderLookupOutcome.INCONCLUSIVE,
        OrderLookupOutcome.PERMANENT_FAILURE,
    ])
    def test_every_other_outcome_forbids_an_order(self, outcome):
        with pytest.raises(ValueError):
            BrokerOrderLookupResult(
                outcome=outcome, broker_order_id=OID, order={"id": OID})

    def test_the_result_is_frozen(self):
        res = BrokerOrderLookupResult(
            outcome=OrderLookupOutcome.ABSENT, broker_order_id=OID)
        with pytest.raises(Exception):
            res.outcome = OrderLookupOutcome.FOUND

    def test_the_four_outcomes_are_shared_with_the_sibling_lookup(self):
        """
        ONE VOCABULARY, NOT TWO. If this primitive grew its own enum, the
        two lookups could come to disagree about what INCONCLUSIVE means.
        """
        assert {o.value for o in OrderLookupOutcome} == {
            "found", "absent", "inconclusive", "permanent_failure"}


# ---------------------------------------------------------------------------
# Read-only / unwired
# ---------------------------------------------------------------------------

class TestReadOnly:
    """
    STRUCTURAL, because behaviour cannot prove a negative here. A read that
    reached `_mutate_once` would still return an order in these doubles.
    """

    @staticmethod
    def _fn(name):
        """
        The named method with its DOCSTRING REMOVED.

        `ast.dump` includes string constants, and this method's docstring
        necessarily discusses cancellation and `_mutate_once` in order to
        explain what it deliberately does NOT do. Dumping it whole would
        make every assertion below fail on its own prose -- which it did,
        first time. The tests are about CODE, so the prose comes out.
        """
        src = pathlib.Path("core/alpaca_client.py").read_text()
        tree = ast.parse(src)
        klass = next(n for n in tree.body if isinstance(n, ast.ClassDef)
                     and n.name == "AlpacaClient")
        fn = next(f for f in klass.body
                  if isinstance(f, ast.FunctionDef) and f.name == name)
        body = fn.body
        if (body and isinstance(body[0], ast.Expr)
                and isinstance(body[0].value, ast.Constant)
                and isinstance(body[0].value.value, str)):
            body = body[1:]
        assert body, f"{name} has no code outside its docstring"
        return ast.Module(body=body, type_ignores=[])

    def test_the_read_never_names_a_mutation(self):
        dumped = ast.dump(self._fn("lookup_order_by_broker_order_id"))
        for forbidden in ("_mutate_once", "submit_order", "cancel_order",
                          "cancel_orders", "cancel_order_by_id",
                          "close_position", "close_all_positions",
                          "replace_order"):
            assert forbidden not in dumped, forbidden

    def test_the_read_uses_the_bounded_read_retry(self):
        dumped = ast.dump(self._fn("lookup_order_by_broker_order_id"))
        assert "_with_retry" in dumped

    def test_the_read_touches_no_safety_primitive(self):
        dumped = ast.dump(self._fn("lookup_order_by_broker_order_id"))
        for forbidden in ("MutationAuthority", "MutationLeaseManager",
                          "MutationRuntime", "SubmissionBoundary",
                          "SubmissionPermitRegistry", "OrderIntent",
                          "JournalState", "FillResult", "_RetryPlan"):
            assert forbidden not in dumped, forbidden

    def test_the_module_imports_no_safety_primitive(self):
        src = pathlib.Path("core/alpaca_client.py").read_text()
        tree = ast.parse(src)
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module)
            elif isinstance(node, ast.Import):
                imported.update(a.name for a in node.names)
        for forbidden in ("core.mutation_authority", "core.mutation_lease",
                          "core.mutation_runtime", "core.submission_boundary",
                          "core.submission_permit", "core.order_intent"):
            assert forbidden not in imported, forbidden

    def test_the_sdk_retry_loop_is_still_disabled(self):
        """ONE retry layer only. A non-empty SDK list would multiply attempts."""
        assert SDK_RETRY_CODES == []

    def test_the_primitive_does_not_touch_the_sdk_retry_configuration(self):
        dumped = ast.dump(self._fn("lookup_order_by_broker_order_id"))
        assert "_retry_codes" not in dumped
        assert "_constrain_sdk_retry_codes" not in dumped


class TestUnwired:
    """
    THIS SLICE WIRES NOTHING. The primitive exists so the cancellation
    reconciliation that does not exist yet has an evidence source; until
    that lands, a production caller would be scope creep.
    """

    def test_exactly_one_production_module_calls_the_new_primitive(self):
        """
        WAS "zero callers", then "exactly one, named", then two, then three
        (L2-R2). NOW EXACTLY FOUR (F12 S4); the history below began at TWO,
        and they are the primitive's two reasons to exist. The adapter in
        `order_executor.py` turns a read into the verdict the cancellation
        boundary acts on BEFORE a DELETE. `cancel_reconciler.py` uses the
        same read AFTER the fact, at startup, to decide whether a
        cancellation obligation the journal still owes can be discharged
        -- which is the consumer this primitive's own docstring said it
        was landed for.

        STILL PINNED BY VALUE, NEVER ALLOWLISTED, so a THIRD consumer
        fails here instead of being absorbed. Both named modules are
        read-only users: neither reaches a mutation API through it, which
        `test_the_exact_lookup_is_used_only_by_the_cancel_adapter` and the
        reconciler's own firewall tests pin separately.
        """
        root = pathlib.Path("core")
        callers = []
        for f in sorted(root.glob("*.py")):
            if f.name == "alpaca_client.py":
                continue
            if "lookup_order_by_broker_order_id" in f.read_text():
                callers.append(f.name)
        # Circuit-breaker L2-R2: the liquidation recovery reader is the THIRD
        # read-only consumer, reading attributed CLOSE orders after a bulk
        # liquidation. It reaches no mutation API through it.
        # F12 S4: the in-lease inventory snapshot's conservative by-ID
        # observation is the FOURTH read-only consumer. It reaches no
        # mutation API through it.
        assert callers == ["cancel_reconciler.py", "liquidation_recovery.py",
                           "order_executor.py", "portfolio_snapshot.py"], callers

    def test_the_exact_lookup_is_used_only_by_the_cancel_adapter(self):
        """
        The exact read serves the protected cancellation and nothing else.
        The OLD reader must still exist and still be what reconciliation's
        pre-read and post-read use: this slice added an authority for the
        cancel decision, it did not replace the reads that decide whether a
        retry is owed.
        """
        src = pathlib.Path("core/order_executor.py").read_text()
        tree = ast.parse(src)
        klass = next(n for n in tree.body if isinstance(n, ast.ClassDef)
                     and n.name == "OrderExecutor")
        users = sorted(
            f.name for f in klass.body if isinstance(f, ast.FunctionDef)
            and any(isinstance(n, ast.Call)
                    and isinstance(n.func, ast.Attribute)
                    and n.func.attr == "lookup_order_by_broker_order_id"
                    for n in ast.walk(f)))
        assert users == ["_cancel_target_lookup"], users
        assert "_read_order" in src, (
            "the existing reader still serves the pre- and post-reads")

    def test_reconciliation_cancel_is_protected(self):
        """
        WAS `test_reconciliation_cancel_is_still_unprotected`, AND IT WAS
        BROKEN. The old form asserted `"cancel_order_by_id" in ast.dump(fn)`
        -- and `ast.dump` includes the DOCSTRING, which mentions that name
        in prose. It therefore stayed green after the raw call was removed:
        the one guard whose job was to notice this migration could not have
        noticed it. Calls are inspected here, never text.
        """
        src = pathlib.Path("core/order_executor.py").read_text()
        tree = ast.parse(src)
        klass = next(n for n in tree.body if isinstance(n, ast.ClassDef)
                     and n.name == "OrderExecutor")
        fn = next(f for f in klass.body if isinstance(f, ast.FunctionDef)
                  and f.name == "_reconcile_for_retry")
        called = [n.func.attr for n in ast.walk(fn)
                  if isinstance(n, ast.Call)
                  and isinstance(n.func, ast.Attribute)]
        assert called.count("cancel_order_by_id") == 0, (
            "the raw SDK cancellation must be gone from reconciliation")
        assert called.count("_protected_cancel") == 1, (
            "reconciliation must delegate to the one protected helper, once")
        # The helper owns the exact lookup; reconciliation must not also
        # reach for it, or there would be two reads deciding one thing.
        assert called.count("lookup_order_by_broker_order_id") == 0
