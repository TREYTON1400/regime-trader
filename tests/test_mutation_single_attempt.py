"""
tests/test_mutation_single_attempt.py — F17-5: broker mutations are issued once.

THE INVARIANT. A broker MUTATION reaches the venue exactly once per call. For a
read, repeating a failed request is free; for a mutation a 409, any 5xx, a
timeout or a reset means the venue MAY ALREADY HAVE APPLIED it, so resending
can duplicate a broker-side effect. `_with_retry` did exactly that — up to
`reconnect_max_attempts` times — for every submission, cancellation and
liquidation in this repository.

NO STATUS IS EXEMPT, INCLUDING 429. `client_order_id` is a CORRELATION
identity, not an idempotency key, and Alpaca's duplicate-`client_order_id`
semantics are undocumented and were deliberately untested. Nothing here makes
a resubmission safe, so the helper makes no per-status exceptions.

ONE ATTEMPT ONLY COUNTS IF THE SDK AGREES. alpaca-py runs its own retry loop
beneath this module; these tests therefore pin `SDK_RETRY_CODES == []` and the
startup guard as part of the same invariant, because a promise the SDK can
silently break three times underneath is not a promise.

Fully offline: no credential, no socket, no broker.
"""
import ast
import logging
import pathlib
import socket

import pytest

from alpaca.common.exceptions import APIError

from core.alpaca_client import (
    AlpacaClient,
    ConnectionStatus,
    PERMANENT_HTTP_STATUSES,
    SDK_RETRY_CODES,
    SDK_RETRY_CODES_ATTR,
)

REPO = pathlib.Path(__file__).resolve().parents[1]

#: Broker methods that CHANGE venue state. Named here so the census test below
#: classifies by semantics rather than by line number.
MUTATION_METHODS = frozenset({
    "submit_order", "cancel_order_by_id", "cancel_orders",
    "replace_order_by_id", "close_position", "close_all_positions",
})


def api_error(body: str = '{"message":"x"}', status=None):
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


class _Counter:
    """Records every invocation; optionally raises."""

    def __init__(self, raises=None, result="OK"):
        self.calls = 0
        self._raises = raises
        self._result = result

    def __call__(self, *a, **k):
        self.calls += 1
        self.args, self.kwargs = a, k
        if self._raises is not None:
            raise self._raises
        return self._result


@pytest.fixture
def client(monkeypatch):
    """An AlpacaClient with only what the retry helpers touch. No network."""
    import collections
    c = AlpacaClient.__new__(AlpacaClient)
    c._logger = logging.getLogger("test_mutation_single_attempt")
    c._reconnect_attempts = 10
    c._reconnect_base_delay = 1.0
    c._status = ConnectionStatus.CONNECTED
    c._request_times = collections.deque()
    c._max_rpm = 10_000
    sleeps: list = []
    monkeypatch.setattr("core.alpaca_client.time.sleep", sleeps.append)
    c._test_sleeps = sleeps
    return c


# ---------------------------------------------------------------------------
# One attempt, whatever happens
# ---------------------------------------------------------------------------

class TestSuccess:
    def test_01_success_returns_result_after_one_call(self, client):
        fn = _Counter(result={"id": "b-1"})
        assert client._mutate_once(fn) == {"id": "b-1"}
        assert fn.calls == 1
        assert client._test_sleeps == []

    def test_02_arguments_pass_through_untouched(self, client):
        fn = _Counter()
        sentinel = object()
        client._mutate_once(fn, sentinel, order_data="REQ-1")
        assert fn.args == (sentinel,)
        assert fn.kwargs == {"order_data": "REQ-1"}
        assert fn.args[0] is sentinel, "the request object must not be rebuilt"


class TestExactlyOneCall:
    """Every failure class costs exactly one broker mutation."""

    PERMANENT = [400, 401, 403, 404, 422]
    AMBIGUOUS = [409, 500, 502, 503, 504]
    RATE_LIMIT = [429]

    @pytest.mark.parametrize("status", PERMANENT + AMBIGUOUS + RATE_LIMIT)
    def test_03_http_failure_is_one_call(self, client, status):
        fn = _Counter(raises=api_error(status=status))
        with pytest.raises(APIError):
            client._mutate_once(fn)
        assert fn.calls == 1, f"HTTP {status} was retried"
        assert client._test_sleeps == [], f"HTTP {status} caused a sleep"

    @pytest.mark.parametrize("exc", [
        TimeoutError("read timeout after the venue accepted"),
        ConnectionResetError(54, "Connection reset by peer"),
        ConnectionError("connection aborted"),
        OSError(65, "No route to host"),
        socket.gaierror("nodename nor servname provided"),
        RuntimeError("something entirely unrecognised"),
    ])
    def test_04_transport_and_unknown_failures_are_one_call(self, client, exc):
        fn = _Counter(raises=exc)
        with pytest.raises(type(exc)):
            client._mutate_once(fn)
        assert fn.calls == 1
        assert client._test_sleeps == []

    def test_05_429_gets_no_special_retry_treatment(self, client):
        """
        `_with_retry` sleeps and retries a 429. The mutation path must not:
        neither Alpaca nor RFC 6585 states that a mutation returning 429
        cannot already have been applied.
        """
        fn = _Counter(raises=api_error(status=429))
        with pytest.raises(APIError):
            client._mutate_once(fn)
        assert fn.calls == 1
        assert client._test_sleeps == []

    def test_06_permanent_and_ambiguous_are_treated_identically(self, client):
        """One attempt either way — the difference is for the journal, later."""
        counts = {}
        for status in [422, 503]:
            fn = _Counter(raises=api_error(status=status))
            with pytest.raises(APIError):
                client._mutate_once(fn)
            counts[status] = fn.calls
        assert counts == {422: 1, 503: 1}


class TestExceptionPreservation:
    def test_07_same_exception_object_is_re_raised(self, client):
        original = api_error('{"code":123,"message":"boom"}', status=503)
        fn = _Counter(raises=original)
        with pytest.raises(APIError) as caught:
            client._mutate_once(fn)
        assert caught.value is original, "the exception object was replaced"

    def test_08_status_and_body_survive_for_future_classification(self, client):
        """
        F17-3a's submission boundary must map the failure onto REJECTED (a
        permanent status: never applied) or AMBIGUOUS (may have been applied),
        and it can only do that from the original status.
        """
        original = api_error('{"code":40410000,"message":"nope"}', status=409)
        fn = _Counter(raises=original)
        with pytest.raises(APIError) as caught:
            client._mutate_once(fn)
        assert caught.value.status_code == 409
        assert caught.value.code == 40410000
        assert type(caught.value) is APIError

    def test_09_status_less_failures_keep_their_type(self, client):
        original = TimeoutError("lost response")
        fn = _Counter(raises=original)
        with pytest.raises(TimeoutError) as caught:
            client._mutate_once(fn)
        assert caught.value is original


# ---------------------------------------------------------------------------
# Structure: no loop, no sleep, no dependencies
# ---------------------------------------------------------------------------

class TestHelperStructure:
    @staticmethod
    def _fn():
        src = (REPO / "core" / "alpaca_client.py").read_text()
        return next(n for n in ast.walk(ast.parse(src))
                    if isinstance(n, ast.FunctionDef) and n.name == "_mutate_once")

    def test_10_no_loop_exists(self):
        fn = self._fn()
        assert not any(isinstance(n, (ast.For, ast.While)) for n in ast.walk(fn))

    def test_11_no_sleep_and_no_backoff(self):
        body = ast.unparse(self._fn())
        for forbidden in ("sleep", "_reconnect_attempts", "_reconnect_base_delay",
                          "RATE_LIMIT_FALLBACK_WAIT_SECONDS"):
            assert forbidden not in body, forbidden

    def test_12_calls_the_callable_exactly_once_structurally(self):
        fn = self._fn()
        direct = [n for n in ast.walk(fn)
                  if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                  and n.func.id == "fn"]
        assert len(direct) == 1, ast.unparse(fn)

    def test_13_no_journal_permit_or_reconciliation_dependency(self):
        fn = self._fn()
        names = {n.attr for n in ast.walk(fn) if isinstance(n, ast.Attribute)}
        names |= {n.id for n in ast.walk(fn) if isinstance(n, ast.Name)}
        for forbidden in ("append_prepared", "append_transition", "JournalState",
                          "open_journal_session", "resume_journal",
                          "SubmissionPermitRegistry", "SubmissionPermit",
                          "grant", "consume_before_send", "OrderIntent",
                          "encode_client_order_id",
                          "lookup_order_by_client_order_id"):
            assert forbidden not in names, forbidden

    def test_14_does_not_rebuild_the_request(self):
        """No request type may be constructed inside the mutation path."""
        fn = self._fn()
        built = {n.func.id for n in ast.walk(fn)
                 if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
        for forbidden in ("MarketOrderRequest", "LimitOrderRequest",
                          "StopOrderRequest", "ReplaceOrderRequest"):
            assert forbidden not in built, forbidden

    def test_15_does_not_rate_limit(self):
        """
        `_with_retry` does not rate-limit either; callers own it. Mirroring it
        is what makes the migration behaviour-neutral apart from retry removal.
        """
        assert "_rate_limit" not in ast.unparse(self._fn())


# ---------------------------------------------------------------------------
# Site census -- the regression guard
# ---------------------------------------------------------------------------

def _census():
    """Every `_with_retry` / `_mutate_once` call site in production, by kind."""
    out = {"_with_retry": [], "_mutate_once": []}
    for path in sorted((REPO / "core").rglob("*.py")):
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                    and node.func.attr in out and node.args
                    and isinstance(node.args[0], ast.Attribute)):
                target = node.args[0].attr
                out[node.func.attr].append(
                    (path.name, node.lineno, target, target in MUTATION_METHODS))
    return out


class TestSiteCensus:
    def test_16_no_broker_mutation_is_passed_to_with_retry(self):
        """
        THE REGRESSION GUARD. Catches a submit site, cancel_all_orders,
        cancel_order or liquidate_all being moved back onto the retrying
        helper — by semantics, not line number.
        """
        offenders = [(f, l, t) for f, l, t, is_mut in _census()["_with_retry"]
                     if is_mut]
        assert offenders == [], (
            "broker mutations must use _mutate_once: %r" % (offenders,))

    def test_17_no_read_is_passed_to_the_mutation_path(self):
        offenders = [(f, l, t) for f, l, t, is_mut in _census()["_mutate_once"]
                     if not is_mut]
        assert offenders == [], (
            "reads must keep their bounded retry: %r" % (offenders,))

    def test_18_every_wrapped_mutation_method_is_covered(self):
        """The four mutation methods that were wrapped are all on the new path."""
        targets = {t for _, _, t, is_mut in _census()["_mutate_once"] if is_mut}
        assert {"submit_order", "cancel_orders", "cancel_order_by_id",
                "close_all_positions"} <= targets, targets

    def test_19_census_counts_are_pinned(self):
        """
        Exact counts, so adding an unclassified broker call is visible. Derived
        from source; update deliberately if a call site is legitimately added.
        """
        c = _census()
        # NINE SINCE F17-7, DOWN FROM ELEVEN. The bounded BUY retry and the
        # market SELL retry each dropped their own `_mutate_once` call and
        # now reach the broker through the single relay inside
        # `_protected_submit`. Two direct senders became zero and no new one
        # appeared, so the count falls by exactly two -- a THIRD send path
        # regaining its own call would show up here as 10.
        # FIVE SINCE F17 LEGACY-SUBMISSION CONTAINMENT: the bracket, the
        # backward-compat market and limit, and the rebalance routes were
        # retired and each lost its own `_mutate_once` call. A restored
        # route would show up here as six or more.
        # FOUR SINCE F17 CLOSE-POSITION CONTAINMENT: the per-position close
        # was retired and lost its raw `_mutate_once` send. A restored close
        # would show up here as five.
        assert len(c["_mutate_once"]) == 4, c["_mutate_once"]
        # TWENTY-ONE SINCE THE EXACT ORDER-READ PRIMITIVE. Exactly one site
        # was added -- `lookup_order_by_broker_order_id`, a bounded READ that
        # carries no mutation. `test_16` is what proves it is a read: if it
        # had reached a mutator this count would have risen the same way
        # while that test failed, which is why the two live together.
        # TWENTY-TWO SINCE F17 S1 STAGE 1: exactly one more bounded READ,
        # named below. `test_16` still proves no mutation reaches the
        # retrying helper, and the `_mutate_once` count above is unmoved.
        # TWENTY-THREE SINCE F12 S3: exactly one more bounded READ, named
        # below; `test_16` still proves no mutation reaches the helper.
        assert len(c["_with_retry"]) == 23, c["_with_retry"]
        # F17 S1 STAGE 1 (owner-authorised option (a), 2026-11-01): the 22nd
        # site is exactly ONE bounded READ -- the additive
        # `lookup_order_evidence_by_client_order_id`, wrapping
        # `get_order_by_client_id` -- beside the byte-unchanged
        # `lookup_order_by_client_order_id`. Named here so the count increase
        # cannot hide any other new retry use; the zero-mutation half is unmoved.
        _tree = ast.parse((REPO / "core" / "alpaca_client.py").read_text())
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

    def test_20_submit_order_sites_all_use_the_mutation_path(self):
        submits = [r for r in _census()["_mutate_once"] if r[2] == "submit_order"]
        # Six since F17-7: the two retry sends moved behind the shared
        # protected core, which holds one relay for all three protected sends.
        # TWO SINCE F17 LEGACY-SUBMISSION CONTAINMENT: the four retired
        # routes' submit sends are gone; what remains is the protected relay
        # and the per-position close.
        # ONE SINCE F17 CLOSE-POSITION CONTAINMENT: the per-position close's
        # raw send is gone; only the protected relay remains. Pinned by
        # function so a restored close send fails here by name.
        assert len(submits) == 1, submits
        tree = ast.parse(
            (pathlib.Path(__file__).resolve().parent.parent
             / "core" / "order_executor.py").read_text())
        close = next(n for n in ast.walk(tree)
                     if isinstance(n, ast.FunctionDef)
                     and n.name == "close_position")
        assert not any(isinstance(n, ast.Attribute)
                       and n.attr in ("_mutate_once", "submit_order")
                       for n in ast.walk(close)), (
            "close_position names a broker send again -- the retired raw "
            "close has come back")


# ---------------------------------------------------------------------------
# SDK tripwire -- the guarantee is only true if nothing retries underneath
# ---------------------------------------------------------------------------

class TestSDKTripwire:
    def test_21_sdk_retry_codes_are_empty(self):
        assert SDK_RETRY_CODES == []

    def test_22_429_and_504_are_both_absent(self):
        assert 429 not in SDK_RETRY_CODES
        assert 504 not in SDK_RETRY_CODES

    def test_23_the_guard_writes_the_empty_set_to_a_client(self):
        """Not just the constant: the client must actually receive it."""
        c = AlpacaClient.__new__(AlpacaClient)
        c._logger = logging.getLogger("test_mutation_single_attempt")

        class _SDK:
            def __init__(self):
                self._retry_codes = [429, 504]   # the SDK's own default

        obj = _SDK()
        c._constrain_sdk_retry_codes(obj)
        assert obj._retry_codes == []
        assert getattr(obj, SDK_RETRY_CODES_ATTR) == []

    def test_24_guard_refuses_a_client_that_ignores_the_write(self):
        c = AlpacaClient.__new__(AlpacaClient)
        c._logger = logging.getLogger("test_mutation_single_attempt")

        class _Stubborn:
            def __init__(self):
                self._retry_codes = [429, 504]

            def __setattr__(self, name, value):
                if name == "_retry_codes" and getattr(self, "_locked", False):
                    return
                object.__setattr__(self, name, value)

        obj = _Stubborn()
        object.__setattr__(obj, "_locked", True)
        with pytest.raises(RuntimeError, match="did not read back"):
            c._constrain_sdk_retry_codes(obj)


# ---------------------------------------------------------------------------
# Reads are untouched
# ---------------------------------------------------------------------------

class TestReadRetryPreserved:
    def test_25_read_500_still_retries_the_full_budget(self, client):
        fn = _Counter(raises=api_error(status=500))
        with pytest.raises(APIError):
            client._with_retry(fn)
        assert fn.calls == 10
        assert client._test_sleeps == [1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0,
                                       128.0, 256.0]

    def test_26_read_timeout_still_retries(self, client):
        fn = _Counter(raises=TimeoutError("t"))
        with pytest.raises(TimeoutError):
            client._with_retry(fn)
        assert fn.calls == 10

    def test_27_read_429_keeps_application_level_bounded_retry(self, client):
        fn = _Counter(raises=api_error(status=429))
        with pytest.raises(APIError):
            client._with_retry(fn)
        assert fn.calls == 10
        assert all(s == 60.0 for s in client._test_sleeps), client._test_sleeps
        assert len(client._test_sleeps) == 9

    @pytest.mark.parametrize("status", sorted(PERMANENT_HTTP_STATUSES))
    def test_28_read_permanent_still_fails_fast(self, client, status):
        fn = _Counter(raises=api_error(status=status))
        with pytest.raises(APIError):
            client._with_retry(fn)
        assert fn.calls == 1
        assert client._test_sleeps == []

    def test_29_with_retry_is_unchanged_from_the_committed_version(self):
        """The fix moved callers; it did not touch the read helper."""
        import subprocess
        head = subprocess.run(
            ["git", "show", "HEAD:core/alpaca_client.py"],
            capture_output=True, text=True, cwd=str(REPO)).stdout
        work = (REPO / "core" / "alpaca_client.py").read_text()

        def _fn(src):
            return next(n for n in ast.walk(ast.parse(src))
                        if isinstance(n, ast.FunctionDef) and n.name == "_with_retry")
        assert ast.dump(_fn(head)) == ast.dump(_fn(work))
