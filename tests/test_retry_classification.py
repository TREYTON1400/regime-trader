"""
tests/test_retry_classification.py -- audit F15 retry classification.

Offline and deterministic. Every broker response is an in-process fake, no
test touches a network, `time.sleep` is replaced by a recorder so the suite
never actually waits, and no test mutates a paper or live account.

WHAT F15 CHANGES, AND THE ONE THING IT DOES NOT.

Before F15 `_with_retry` classified failures from `str(exc)` alone. Three
defects followed:

  * PERMANENT FAILURES WERE RETRIED. A venue rejection that could not
    succeed on any attempt -- 400, 401, 403, 404, 422 -- consumed all ten
    attempts. Audit F14's crypto rejection (`cost basis must be >= minimal
    amount of order 10`, a 403-family error) cost the full backoff.
  * RATE LIMITING WAS DETECTED BY SUBSTRING. `"429" in str(exc)` matches any
    response body that merely CONTAINS those digits, because `str(APIError)`
    is the raw body. A permanent validation error mentioning a limit price
    of 1429.00 was treated as rate limiting and slept 60 s per attempt.
    `test_09` pins this exact case.
  * THE FINAL SLEEP WAS DEAD LATENCY. The loop slept after the last failed
    attempt and then exited immediately to re-raise, so ten sleeps of
    1..512 s totalled 1023 s (~17.05 min) where nine totalling 511 s is the
    entire benefit. `test_18` pins the sequence.

F15 DID NOT MAKE MUTATION RETRY SAFE; **F17-5 DID**. For a MUTATION a 5xx or
a read timeout may mean the operation already succeeded remotely while the
response was lost, so repeating it can duplicate a broker-side effect. F15
left every one of those classes behaviourally untouched and this file pinned
the unfixed behaviour. F17-5 then moved every broker mutation off
`_with_retry` onto `_mutate_once`, which makes exactly one attempt.

`_with_retry` ITSELF IS UNCHANGED, and the classes below still retry for it.
That is correct: it is now the READ helper, reached from the 20 read call
sites, and `TestF17ResidualRemainsVisible` pins that read behaviour rather
than a mutation defect. Classification is asserted directly against the real
`APIError` structure rather than a hand-rolled stand-in.
"""

import collections
import logging
import socket
import time
from typing import Optional

import pytest

from core.alpaca_client import (
    PERMANENT_HTTP_STATUSES,
    RATE_LIMIT_FALLBACK_WAIT_SECONDS,
    RATE_LIMIT_HTTP_STATUS,
    RATE_LIMIT_MAX_WAIT_SECONDS,
    AlpacaClient,
    ConnectionStatus,
)


# ---------------------------------------------------------------------------
# Offline guard
# ---------------------------------------------------------------------------

# Bound at import time, before any fixture patches the type, so the positive
# control can prove the attribute was actually replaced.
_RAW_CONNECT = socket.socket.connect
_RAW_CONNECT_EX = socket.socket.connect_ex


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    def _refuse(*_a, **_k):
        raise AssertionError("network access attempted in an offline test")
    monkeypatch.setattr(socket.socket, "connect", _refuse, raising=True)
    monkeypatch.setattr(socket.socket, "connect_ex", _refuse, raising=True)
    yield


# ---------------------------------------------------------------------------
# Positive control for the guard itself
# ---------------------------------------------------------------------------

class TestNetworkGuardIsLive:
    """
    PROVES THE GUARD ABOVE ACTUALLY BLOCKS, rather than assuming it.

    This exists because of a real false pass in this repository's history:
    the R2-B3c network-isolation instrument was named
    `sitecustomize_guard.py`, but CPython auto-imports only `sitecustomize`,
    so the file never loaded. "No network attempted" was reported by an
    instrument that could not have detected an attempt -- a false pass in
    the dangerous direction. Every guard in this suite therefore needs a
    control that fails when the guard is inert.

    An offline claim is only as good as the instrument behind it.
    """

    def test_00_guard_blocks_connect_and_connect_ex(self):
        """
        Exercise the guarded primitives directly and require the guard's own
        AssertionError.

        No external host is contacted: the guard intercepts before any
        syscall. If the guard were REMOVED, `connect` to a closed port on
        the loopback interface raises `ConnectionRefusedError`/`OSError`,
        never `AssertionError`, so `pytest.raises(AssertionError)` fails --
        which is exactly the required sensitivity. Port 9 (discard) on
        127.0.0.1 is used so a hypothetical unguarded attempt stays on the
        loopback and leaves the machine's network alone.
        """
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            with pytest.raises(AssertionError, match="network access attempted"):
                sock.connect(("127.0.0.1", 9))
            with pytest.raises(AssertionError, match="network access attempted"):
                sock.connect_ex(("127.0.0.1", 9))
        finally:
            sock.close()

    def test_00b_guard_is_installed_on_the_type_not_an_instance(self):
        """
        The patch must sit on `socket.socket` itself, so a socket created
        anywhere -- including inside production code under test -- is
        covered, not merely one the test happens to hold.
        """
        assert socket.socket.connect is not _RAW_CONNECT
        assert socket.socket.connect_ex is not _RAW_CONNECT_EX


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------

ATTEMPTS = 10
BASE_DELAY = 1.0


def api_error(body="{}", status=None, headers=None):
    """
    A real alpaca-py `APIError` with a controllable HTTP status.

    `APIError.status_code` reads `self._http_error.response.status_code`, and
    alpaca-py passes that wrapped HTTPError at its single raise site
    (`alpaca/common/rest.py:207`), so the field is reliably present for HTTP
    failures. Using the genuine class keeps these tests honest about the
    structure the production classifier actually reads.
    """
    from alpaca.common.exceptions import APIError

    class _Resp:
        def __init__(self, code, hdrs):
            self.status_code = code
            self.headers = dict(hdrs or {})

    class _HTTPErr(Exception):
        def __init__(self, code, hdrs):
            self.response = _Resp(code, hdrs)
            self.request = None

    wrapped = _HTTPErr(status, headers) if status is not None else None
    return APIError(body, wrapped)


class Call:
    """Records how many times it was invoked; raises or returns on cue."""

    def __init__(self, raises=None, returns="ok", succeed_on=None):
        self.raises = raises
        self.returns = returns
        self.succeed_on = succeed_on   # 1-based attempt that succeeds
        self.calls = 0

    def __call__(self, *a, **k):
        self.calls += 1
        if self.succeed_on is not None and self.calls >= self.succeed_on:
            return self.returns
        if self.raises is not None:
            raise self.raises
        return self.returns


def client(monkeypatch, attempts=ATTEMPTS, base_delay=BASE_DELAY):
    """
    An AlpacaClient with only the attributes `_with_retry` touches.

    Built with `__new__` so no credential is read, no SDK client is
    constructed and no connection is attempted. Returns (client, sleeps)
    where `sleeps` accumulates every requested delay in order.
    """
    c = AlpacaClient.__new__(AlpacaClient)
    c._logger = logging.getLogger("test_retry_classification")
    c._reconnect_attempts = attempts
    c._reconnect_base_delay = base_delay
    c._status = ConnectionStatus.CONNECTED
    c._request_times = collections.deque()
    c._max_rpm = 10_000

    sleeps: list = []
    monkeypatch.setattr(
        "core.alpaca_client.time.sleep", lambda s: sleeps.append(s))
    return c, sleeps


# ---------------------------------------------------------------------------
# 1-5. Permanent 4xx fail fast
# ---------------------------------------------------------------------------

class TestPermanentFailFast:

    @pytest.mark.parametrize("status,body", [
        (400, '{"code":40010001,"message":"invalid request"}'),
        (401, '{"code":40110000,"message":"unauthorized"}'),
        (403, '{"code":40310000,'
              '"message":"cost basis must be >= minimal amount of order 10"}'),
        (404, '{"code":40410000,"message":"not found"}'),
        (422, '{"code":42210000,"message":"unprocessable"}'),
    ])
    def test_01_to_05_permanent_status_fails_fast(
            self, monkeypatch, status, body):
        """One call, zero sleep, original exception re-raised untranslated."""
        c, sleeps = client(monkeypatch)
        exc = api_error(body, status=status)
        fn = Call(raises=exc)

        with pytest.raises(Exception) as caught:
            c._with_retry(fn)

        assert fn.calls == 1, f"HTTP {status} must not be retried"
        assert sleeps == [], f"HTTP {status} must not sleep"
        # Same object, not a translated one.
        assert caught.value is exc

    def test_06_permanent_does_not_mark_the_connection_degraded(
            self, monkeypatch):
        """
        A venue rejection is not a connectivity problem. Only exhaustion of
        the retry loop means the link itself is degraded.
        """
        c, _ = client(monkeypatch)
        with pytest.raises(Exception):
            c._with_retry(Call(raises=api_error(status=400)))
        assert c._status is ConnectionStatus.CONNECTED

    def test_07_the_permanent_set_is_exactly_the_audited_five(self):
        assert PERMANENT_HTTP_STATUSES == frozenset({400, 401, 403, 404, 422})
        assert isinstance(PERMANENT_HTTP_STATUSES, frozenset)


# ---------------------------------------------------------------------------
# 6-9. Rate limiting
# ---------------------------------------------------------------------------

class TestRateLimit:

    def test_08_429_is_identified_from_status_not_body(self, monkeypatch):
        """A 429 whose body never mentions 429 is still rate-limited."""
        c, sleeps = client(monkeypatch)
        fn = Call(raises=api_error(
            '{"message":"too many requests"}', status=RATE_LIMIT_HTTP_STATUS))
        with pytest.raises(Exception):
            c._with_retry(fn)
        assert fn.calls == ATTEMPTS
        assert sleeps == [RATE_LIMIT_FALLBACK_WAIT_SECONDS] * (ATTEMPTS - 1)

    @pytest.mark.parametrize("header,expected", [
        ("30", 30.0),
        ("0", 0.0),
        (" 12 ", 12.0),
        ("2.5", 2.5),
    ])
    def test_09_retry_after_is_honoured_when_parseable(
            self, monkeypatch, header, expected):
        c, sleeps = client(monkeypatch, attempts=2)
        fn = Call(raises=api_error(
            status=429, headers={"Retry-After": header}))
        with pytest.raises(Exception):
            c._with_retry(fn)
        assert sleeps == [expected]

    @pytest.mark.parametrize("headers", [
        None,
        {},
        {"Retry-After": "Wed, 21 Oct 2026 07:28:00 GMT"},   # HTTP-date form
        {"Retry-After": "not-a-number"},
        {"Retry-After": "-5"},
        {"Retry-After": ""},
    ])
    def test_10_fallback_when_retry_after_absent_or_unusable(
            self, monkeypatch, headers):
        c, sleeps = client(monkeypatch, attempts=2)
        fn = Call(raises=api_error(status=429, headers=headers))
        with pytest.raises(Exception):
            c._with_retry(fn)
        assert sleeps == [RATE_LIMIT_FALLBACK_WAIT_SECONDS]

    def test_11_retry_after_is_clamped_never_unbounded(self, monkeypatch):
        c, sleeps = client(monkeypatch, attempts=2)
        fn = Call(raises=api_error(
            status=429, headers={"Retry-After": "999999"}))
        with pytest.raises(Exception):
            c._with_retry(fn)
        assert sleeps == [RATE_LIMIT_MAX_WAIT_SECONDS]

    def test_12_body_containing_429_with_permanent_status_is_not_rate_limited(
            self, monkeypatch):
        """
        THE PRE-F15 FALSE POSITIVE, pinned.

        `str(APIError)` is the raw response body, so `"429" in str(exc)`
        matched a limit price of 1429.00 and slept 60 s per attempt on an
        error that could never succeed. Structural classification must send
        this to the permanent branch instead.
        """
        c, sleeps = client(monkeypatch)
        fn = Call(raises=api_error(
            '{"code":40010001,"message":"limit_price 1429.00 is invalid"}',
            status=400))
        with pytest.raises(Exception):
            c._with_retry(fn)
        assert fn.calls == 1
        assert sleeps == []
        assert RATE_LIMIT_FALLBACK_WAIT_SECONDS not in sleeps

    def test_13_body_saying_rate_limit_with_500_status_is_not_rate_limited(
            self, monkeypatch):
        """
        The old code also matched `"rate limit" in exc_str.lower()`. A 500
        whose body happens to mention a rate limit must follow the ordinary
        exponential path, not the flat 60 s one.
        """
        c, sleeps = client(monkeypatch, attempts=3)
        fn = Call(raises=api_error(
            '{"message":"upstream rate limit exceeded"}', status=500))
        with pytest.raises(Exception):
            c._with_retry(fn)
        assert sleeps == [1.0, 2.0]


# ---------------------------------------------------------------------------
# 10-16 + 22. Unchanged classes -- the F17 residual, pinned as UNFIXED
# ---------------------------------------------------------------------------

class TestF17ResidualRemainsVisible:
    """
    These pin behaviour F15 deliberately did NOT change.

    Every case below is retried exactly as it was before F15. For a READ
    that is correct. For a MUTATION -- order submission, cancellation,
    liquidation -- it is audit F17's unresolved hazard: the operation may
    already have succeeded remotely. Asserting the CURRENT behaviour keeps
    that visible; if a later change makes one of these fail fast, that is a
    change of failure direction and must be reviewed as F17 work, not
    absorbed silently.
    """

    @pytest.mark.parametrize("status", [409, 500, 502, 503, 504])
    def test_14_to_18_ambiguous_http_still_retries_with_backoff(
            self, monkeypatch, status):
        c, sleeps = client(monkeypatch, attempts=4)
        fn = Call(raises=api_error(status=status))
        with pytest.raises(Exception):
            c._with_retry(fn)
        assert fn.calls == 4, f"HTTP {status} must still be retried"
        assert sleeps == [1.0, 2.0, 4.0]
        assert status not in PERMANENT_HTTP_STATUSES

    @pytest.mark.parametrize("exc", [
        ConnectionResetError(54, "Connection reset by peer"),
        ConnectionError("connection aborted"),
        TimeoutError("connect timeout"),
        OSError(65, "No route to host"),
        socket.gaierror("nodename nor servname provided"),
        RuntimeError("something entirely unrecognised"),
    ])
    def test_19_network_and_unknown_exceptions_still_retry(
            self, monkeypatch, exc):
        """
        These carry no `status_code`, so classification returns None and the
        pre-F15 path is preserved. A READ timeout is the textbook F17
        trigger for a mutation and is retained on purpose.
        """
        c, sleeps = client(monkeypatch, attempts=3)
        fn = Call(raises=exc)
        with pytest.raises(Exception):
            c._with_retry(fn)
        assert fn.calls == 3
        assert sleeps == [1.0, 2.0]

    def test_20_a_timed_out_mutation_is_no_longer_resubmitted(self, monkeypatch):
        """
        THE F17 HAZARD, NOW CLOSED — and this test inverted as it predicted.

        It previously asserted three submissions through `_with_retry` and
        said "if this drops to 1, mutation retry policy changed and that is
        F17 work". F17-5 is that work: a submission whose response was lost
        is no longer resent, because the venue may have accepted it.

        Both halves are asserted, so the change is visible rather than
        merely absent: the mutation path makes ONE call, and `_with_retry` —
        unmodified — still retries the identical callable when it is used as
        the READ helper.
        """
        c, _ = client(monkeypatch, attempts=3)

        submitted: list = []

        def submit_order(order_data=None):
            submitted.append(order_data)
            raise TimeoutError("read timeout after the venue accepted")

        with pytest.raises(Exception):
            c._mutate_once(submit_order, order_data="ORDER-1")
        assert len(submitted) == 1, (
            "an ambiguous mutation must not be repeated; %d attempts means "
            "a possibly-accepted order was resent" % len(submitted))

        # Control: `_with_retry` is untouched and still retries reads.
        reads: list = []

        def read_call():
            reads.append(1)
            raise TimeoutError("read timeout")

        with pytest.raises(Exception):
            c._with_retry(read_call)
        assert len(reads) == 3, "reads keep their bounded retry budget"


# ---------------------------------------------------------------------------
# 17-19. Success, exhaustion, final sleep
# ---------------------------------------------------------------------------

class TestSuccessAndExhaustion:

    def test_21_transient_failure_then_success_returns_normally(
            self, monkeypatch):
        c, sleeps = client(monkeypatch)
        fn = Call(raises=api_error(status=503), returns="payload",
                  succeed_on=3)
        assert c._with_retry(fn) == "payload"
        assert fn.calls == 3
        assert sleeps == [1.0, 2.0]
        assert c._status is ConnectionStatus.CONNECTED

    def test_22_first_call_succeeding_never_sleeps(self, monkeypatch):
        c, sleeps = client(monkeypatch)
        fn = Call(succeed_on=1, returns="payload")
        assert c._with_retry(fn) == "payload"
        assert fn.calls == 1
        assert sleeps == []

    def test_23_exhaustion_is_ten_attempts_nine_sleeps_511_seconds(
            self, monkeypatch):
        """
        THE FINAL-SLEEP CORRECTION.

        Pre-F15 the loop slept after the tenth failed attempt and then
        exited immediately to re-raise: ten sleeps, 1023 s, ~17.05 min. The
        tenth sleep was unobservable. Nine sleeps totalling 511 s is the
        whole of the intended backoff.
        """
        c, sleeps = client(monkeypatch)
        exc = api_error(status=503)
        fn = Call(raises=exc)

        with pytest.raises(Exception) as caught:
            c._with_retry(fn)

        assert fn.calls == ATTEMPTS == 10
        assert len(sleeps) == 9, "no sleep may follow the final attempt"
        assert sleeps == [1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0, 256.0]
        assert sum(sleeps) == 511.0
        assert sum(sleeps) != 1023.0
        assert c._status is ConnectionStatus.DEGRADED
        assert caught.value is exc

    def test_24_429_exhaustion_has_no_useless_final_sleep(self, monkeypatch):
        c, sleeps = client(monkeypatch)
        fn = Call(raises=api_error(status=429))
        with pytest.raises(Exception):
            c._with_retry(fn)
        assert fn.calls == ATTEMPTS
        assert len(sleeps) == ATTEMPTS - 1
        assert sum(sleeps) == RATE_LIMIT_FALLBACK_WAIT_SECONDS * 9

    def test_25_single_attempt_config_never_sleeps(self, monkeypatch):
        c, sleeps = client(monkeypatch, attempts=1)
        fn = Call(raises=api_error(status=503))
        with pytest.raises(Exception):
            c._with_retry(fn)
        assert fn.calls == 1
        assert sleeps == []


# ---------------------------------------------------------------------------
# 20. Malformed error bodies
# ---------------------------------------------------------------------------

class TestMalformedBodies:

    @pytest.mark.parametrize("body", [
        "<html><h1>502 Bad Gateway</h1></html>",
        "",
        "plain text failure",
        "{not valid json",
    ])
    def test_26_non_json_body_does_not_break_classification(
            self, monkeypatch, body):
        """
        `APIError.code` and `.message` call `json.loads` on the raw body and
        raise `JSONDecodeError` for anything else, which is exactly why the
        classifier reads only `status_code`. A permanent status must still
        fail fast with an unparseable body.
        """
        c, sleeps = client(monkeypatch)
        fn = Call(raises=api_error(body, status=400))
        with pytest.raises(Exception):
            c._with_retry(fn)
        assert fn.calls == 1
        assert sleeps == []

    def test_27_non_json_body_on_a_retryable_status_still_retries(
            self, monkeypatch):
        c, sleeps = client(monkeypatch, attempts=3)
        fn = Call(raises=api_error("<html>502</html>", status=502))
        with pytest.raises(Exception):
            c._with_retry(fn)
        assert fn.calls == 3

    def test_28_api_error_without_a_wrapped_http_error_is_unknown(
            self, monkeypatch):
        """
        `status_code` returns None when no HTTPError was wrapped. Unknown
        must mean "preserve existing behaviour", i.e. retry -- never
        "assume permanent", which would silently stop retrying transient
        failures.
        """
        c, sleeps = client(monkeypatch, attempts=3)
        fn = Call(raises=api_error('{"code":1,"message":"x"}', status=None))
        with pytest.raises(Exception):
            c._with_retry(fn)
        assert fn.calls == 3
        assert sleeps == [1.0, 2.0]


# ---------------------------------------------------------------------------
# Classifier helpers in isolation
# ---------------------------------------------------------------------------

class TestClassifierHelpers:

    @pytest.mark.parametrize("status", [400, 401, 403, 404, 422, 429, 500, 504])
    def test_29_http_status_reads_the_structured_field(self, status):
        assert AlpacaClient._http_status(api_error(status=status)) == status

    @pytest.mark.parametrize("exc", [
        ConnectionResetError(54, "reset"),
        TimeoutError("timeout"),
        RuntimeError("nope"),
        ValueError("429"),          # body-like text must not become a status
    ])
    def test_30_http_status_is_none_for_non_api_exceptions(self, exc):
        assert AlpacaClient._http_status(exc) is None

    def test_31_http_status_rejects_bool_and_non_int(self):
        class _Weird(Exception):
            status_code = True

        class _Str(Exception):
            status_code = "429"

        class _Raises(Exception):
            @property
            def status_code(self):
                raise RuntimeError("malformed")

        assert AlpacaClient._http_status(_Weird()) is None
        assert AlpacaClient._http_status(_Str()) is None
        assert AlpacaClient._http_status(_Raises()) is None

    def test_32_retry_after_none_when_no_response(self):
        assert AlpacaClient._retry_after_seconds(RuntimeError("x")) is None
        assert AlpacaClient._retry_after_seconds(api_error(status=429)) is None

    def test_33_no_forbidden_substring_classification_remains(self):
        """
        The retired implementation classified with `"429" in exc_str` and
        `"rate limit" in exc_str.lower()`. Neither may return.
        """
        import inspect
        src = inspect.getsource(AlpacaClient._with_retry)
        assert '"429" in' not in src
        assert "'429' in" not in src
        assert "rate limit" not in src.lower().replace(
            "rate limited", "").replace("rate_limit", "")
        # Classification must go through the structured helper.
        assert "_http_status" in src


# ---------------------------------------------------------------------------
# 21. Caller contracts preserved
# ---------------------------------------------------------------------------

class TestCallerContracts:

    def _client_with_trading(self, monkeypatch, trading):
        c, sleeps = client(monkeypatch)
        c._trading = trading
        return c, sleeps

    def test_34_get_position_still_returns_none_when_flat(self, monkeypatch):
        """
        `get_position` catches the exception `_with_retry` raises and maps a
        not-found onto None. F15 makes that arrive after one attempt instead
        of ten; it must not change which exception the caller sees.
        """
        class _Flat:
            def __init__(self):
                self.calls = 0

            def get_open_position(self, symbol):
                self.calls += 1
                raise api_error(
                    '{"code":40410000,"message":"position does not exist"}',
                    status=404)

        trading = _Flat()
        c, sleeps = self._client_with_trading(monkeypatch, trading)
        assert c.get_position("SPY") is None
        assert trading.calls == 1, "404 must no longer cost ten attempts"
        assert sleeps == []

    def test_35_get_position_still_raises_on_a_real_error(self, monkeypatch):
        class _Broken:
            def get_open_position(self, symbol):
                raise api_error(
                    '{"code":40010001,"message":"bad symbol"}', status=400)

        c, _ = self._client_with_trading(monkeypatch, _Broken())
        with pytest.raises(Exception):
            c.get_position("SPY")

    def test_36_transient_get_position_failure_still_retries(self, monkeypatch):
        class _Flaky:
            def __init__(self):
                self.calls = 0

            def get_open_position(self, symbol):
                self.calls += 1
                raise api_error(status=503)

        trading = _Flaky()
        c, sleeps = self._client_with_trading(monkeypatch, trading)
        with pytest.raises(Exception):
            c.get_position("SPY")
        assert trading.calls == ATTEMPTS
        assert len(sleeps) == 9


# ---------------------------------------------------------------------------
# Boundary documentation
# ---------------------------------------------------------------------------

class TestF15DoesNotClaimF17:

    def test_37_docstring_names_the_f17_boundary(self):
        doc = AlpacaClient._with_retry.__doc__ or ""
        assert "F17" in doc, (
            "the retry boundary must state that mutation idempotency is "
            "unresolved, so a reader cannot mistake F15 for a fix")
        assert "MUTATION" in doc.upper()

    def test_38_ambiguous_classes_are_absent_from_the_allowlist(self):
        for status in (409, 500, 502, 503, 504):
            assert status not in PERMANENT_HTTP_STATUSES
