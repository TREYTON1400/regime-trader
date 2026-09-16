"""
tests/test_sdk_retry_boundary.py -- audit F17-1, SDK-internal retry boundary.

Offline and deterministic. Every broker response is an in-process fake, no
test touches a network, `time.sleep` is replaced so nothing waits, and no
test mutates a paper or live account.

WHAT F17-1 CHANGES.

alpaca-py runs its OWN retry loop beneath `AlpacaClient._with_retry`.
`RESTClient._request` retries any response whose status is in
`RESTClient._retry_codes` -- default `[429, 504]` -- before this
application's retry boundary sees the failure at all. For a MUTATION that is
the F17 failure-open path: a 504 is emitted by an intermediary that has
ALREADY forwarded the request upstream, so the SDK can resubmit an order the
venue may have applied.

F17-1 constrains the constructed trading client to `[429]`.

429 IS RETAINED, NOT PROVEN SAFE. Keeping 429 preserves current inherited
SDK behaviour. HTTP 429 conventionally means rate limiting, and Alpaca
documents 429 for rate limiting, but the evidence gathered for F17 does NOT
establish that a MUTATION returning 429 could never have been applied. So
SDK-level 429 mutation retry WAS a known residual on a provisional
assumption. **F17-5 closed it**: `SDK_RETRY_CODES` is now `[]`, so the SDK
resends nothing beneath the application boundary, and `_mutate_once`'s
one-attempt guarantee is true rather than aspirational.

WHAT IS STILL OPEN, AND THIS FILE ASSERTS THE LIMITS DELIBERATELY. Mutations
are now single-submit, but nothing reconciles an ambiguous outcome and no
`client_order_id` is sent, so an ambiguous failure still leaves the outcome
genuinely unknown. **Audit F17 remains OPEN.** `TestF17RemainsOpen` pins what
is fixed and what is not, so neither can quietly be mistaken for the other.

PRIVATE-ATTRIBUTE DEPENDENCY. `_retry_codes` is an alpaca-py private
attribute, pinned against alpaca-py 0.43.4, because `TradingClient.__init__`
accepts no retry parameter and forwards none to `RESTClient`. The production
guard REFUSES STARTUP if the attribute disappears, so an SDK upgrade cannot
silently restore the 504 hazard. `TestSDKContractTripwire` fails loudly if
the SDK's own contract moves.
"""

import collections
import logging
import pathlib
import socket
from unittest.mock import MagicMock, patch

import pytest

from tests import f17_tripwire as tw
import requests

from core.alpaca_client import (
    SDK_RETRY_CODES,
    SDK_RETRY_CODES_ATTR,
    AlpacaClient,
    ConnectionStatus,
)

PAPER_KEY = "PKTESTKEY0000000000"
TEST_SECRET = "test-secret-value"


def _repo_root() -> pathlib.Path:
    """Repository root, independent of the working directory."""
    return pathlib.Path(__file__).resolve().parent.parent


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


class TestOfflineGuardPositiveControl:
    """The guard must be proven live, not assumed."""

    def test_guard_refuses_a_real_connect(self):
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            with pytest.raises(AssertionError, match="network access attempted"):
                sock.connect(("127.0.0.1", 9))
            with pytest.raises(AssertionError, match="network access attempted"):
                sock.connect_ex(("127.0.0.1", 9))
        finally:
            sock.close()

    def test_guard_is_installed_on_the_type(self):
        assert socket.socket.connect is not _RAW_CONNECT
        assert socket.socket.connect_ex is not _RAW_CONNECT_EX


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------

def _fake_response(status, body='{"message":"fake"}'):
    """A minimal `requests`-shaped response that raises for its status."""
    from requests.exceptions import HTTPError

    class _Resp:
        def __init__(self):
            self.status_code = status
            self.text = body
            self.headers = {}

        def raise_for_status(self):
            err = HTTPError("%s error" % status)
            err.response = self
            err.request = None
            raise err

        def json(self):
            return {}

    return _Resp()


def _sdk_trading_client():
    """
    A REAL alpaca-py TradingClient built with fake credentials.

    Construction performs no I/O -- it only stores keys and creates a
    `requests.Session` -- so this stays offline while exercising the SDK's
    genuine `_request` retry loop rather than a hand-rolled stand-in.
    """
    from alpaca.trading.client import TradingClient
    return TradingClient(api_key=PAPER_KEY, secret_key=TEST_SECRET, paper=True)


def _count_sdk_attempts(client, status, monkeypatch):
    """
    Drive the SDK's own `_request` loop against a fixed status.

    Returns the number of HTTP attempts the SDK made. `time.sleep` inside
    alpaca-py is neutralised so no test waits.
    """
    monkeypatch.setattr("alpaca.common.rest.time.sleep", lambda _s: None)

    attempts = {"n": 0}

    def _request(*_a, **_k):
        attempts["n"] += 1
        return _fake_response(status)

    monkeypatch.setattr(client._session, "request", _request)

    from alpaca.common.exceptions import APIError
    with pytest.raises(APIError):
        client.get("/account")
    return attempts["n"]


def _offline_client(monkeypatch, attempts=10, base_delay=1.0):
    """
    An AlpacaClient with only the attributes `_with_retry` touches.

    Built with `__new__` so no credential is read, no SDK client is
    constructed and no connection is attempted. Mirrors the instrument in
    tests/test_retry_classification.py so the F15 regression checks here
    measure the same thing that suite does.
    """
    c = AlpacaClient.__new__(AlpacaClient)
    c._logger = logging.getLogger("test_sdk_retry_boundary")
    c._reconnect_attempts = attempts
    c._reconnect_base_delay = base_delay
    c._status = ConnectionStatus.CONNECTED
    c._request_times = collections.deque()
    c._max_rpm = 10_000

    sleeps: list = []
    monkeypatch.setattr(
        "core.alpaca_client.time.sleep", lambda s: sleeps.append(s))
    return c, sleeps


def api_error(body="{}", status=None):
    """A real alpaca-py APIError carrying a controllable HTTP status."""
    from alpaca.common.exceptions import APIError

    class _Resp:
        def __init__(self, code):
            self.status_code = code
            self.headers = {}

    class _HTTPErr(Exception):
        def __init__(self, code):
            self.response = _Resp(code)
            self.request = None

    return APIError(body, _HTTPErr(status) if status is not None else None)


def _build_alpaca_client(monkeypatch, trading_obj=None):
    """Construct AlpacaClient offline, with SDK clients patched out."""
    monkeypatch.setenv("ALPACA_API_KEY", PAPER_KEY)
    monkeypatch.setenv("ALPACA_SECRET_KEY", TEST_SECRET)
    monkeypatch.delenv("ALPACA_PAPER", raising=False)

    with patch("core.alpaca_client.TradingClient") as MockTC, \
         patch("core.alpaca_client.StockHistoricalDataClient"), \
         patch("core.alpaca_client.CryptoHistoricalDataClient"):
        if trading_obj is not None:
            # A real object: it supplies its own get_account, so nothing here
            # may reassign it (a bound method has no .return_value).
            MockTC.return_value = trading_obj
        else:
            MockTC.return_value._retry_codes = [429, 504]
            MockTC.return_value.get_account.return_value = MagicMock(
                trading_blocked=False, account_blocked=False)
        # F17-5: model the real REST transport seam. A double without it is
        # refused by `_install_request_timeout` BEFORE the retry-code guard
        # this file exists to test, which would shadow every assertion here.
        # Deliberately malformed doubles opt out by pre-setting _session.
        target = MockTC.return_value
        if not hasattr(target, "_session") or isinstance(
                getattr(target, "_session"), MagicMock):
            target._session = requests.Session()
        return AlpacaClient({"broker": {"paper_trading": True}})


# ---------------------------------------------------------------------------
# A / B / C -- the constrained value
# ---------------------------------------------------------------------------

class TestConstrainedRetryCodes:

    def test_01_constructed_client_retries_nothing(self, monkeypatch):
        """
        A: the trading client's SDK retry set is EMPTY.

        Was `== [429]` under F17-1, which kept 429 as a documented residual.
        F17-5 empties the set: `_mutate_once` promises one broker attempt per
        mutation, and a promise the SDK can silently break beneath it is not
        a promise.
        """
        client = _build_alpaca_client(monkeypatch)
        assert getattr(client._trading, SDK_RETRY_CODES_ATTR) == []

    def test_02_504_is_absent(self, monkeypatch):
        """B: 504 must not remain in the SDK's internal retry set."""
        client = _build_alpaca_client(monkeypatch)
        assert 504 not in getattr(client._trading, SDK_RETRY_CODES_ATTR)

    def test_03_429_is_no_longer_retained(self, monkeypatch):
        """
        C: 429 SDK retry is GONE (audit F17-5).

        F17-1 retained it and recorded it as a KNOWN RESIDUAL resting on a
        provisional assumption -- neither Alpaca nor RFC 6585 states that a
        MUTATION returning 429 cannot already have been applied. This closes
        it. A 429 now surfaces to `_with_retry` (reads) or `_mutate_once`
        (mutations) instead of being resent three times below the boundary.
        """
        client = _build_alpaca_client(monkeypatch)
        assert 429 not in getattr(client._trading, SDK_RETRY_CODES_ATTR)

    def test_04_module_constant_is_the_single_source(self):
        """The constant, not a literal, defines the contract."""
        assert SDK_RETRY_CODES == []
        assert SDK_RETRY_CODES_ATTR == "_retry_codes"

    def test_05_constraint_is_a_copy_not_the_shared_constant(self, monkeypatch):
        """Mutating the client's list must not corrupt the module constant."""
        client = _build_alpaca_client(monkeypatch)
        getattr(client._trading, SDK_RETRY_CODES_ATTR).append(504)
        assert SDK_RETRY_CODES == []

    def test_06_applied_before_any_request(self, monkeypatch):
        """
        The guard must run before the FIRST broker request, or the very
        first call could still carry the 504 hazard.

        BEHAVIOURAL ASSERTION AT THE REQUEST BOUNDARY. The fake samples its
        OWN retry codes at the moment the request is made, so the test
        measures the state the request would actually have been sent under.
        An earlier version compared event ordering with `order.index()`, but
        the fake's `__init__` assignment to `_retry_codes` registered as a
        "constrain" event at index 0, so the assertion held whether or not
        the production guard ever ran. It passed with the guard removed --
        i.e. it proved nothing. Sampling the value at the request boundary
        cannot be satisfied that way.
        """
        observed: dict = {}

        class _Trading:
            def __init__(self):
                # The SDK's own starting state, hazard included.
                self._retry_codes = [429, 504]

            def get_account(self):
                # Sampled BEFORE returning: this is the state the first
                # broker request would have been issued under.
                observed["codes_at_first_request"] = list(self._retry_codes)
                return MagicMock(trading_blocked=False, account_blocked=False)

        _build_alpaca_client(monkeypatch, trading_obj=_Trading())

        assert "codes_at_first_request" in observed, (
            "the health check never issued a request, so this test proved "
            "nothing about ordering")
        assert observed["codes_at_first_request"] == [], (
            "the first broker request was issued while the SDK could still "
            "retry a status internally (saw %r)"
            % (observed.get("codes_at_first_request"),))
        assert 504 not in observed["codes_at_first_request"]
        assert 429 not in observed["codes_at_first_request"]


# ---------------------------------------------------------------------------
# D -- the SDK contract this change is pinned to
# ---------------------------------------------------------------------------

class TestSDKContractTripwire:
    """
    If any of these fail, the SDK moved and F17-1 must be re-reviewed. They
    are tripwires, not preferences.
    """

    def test_07_restclient_still_exposes_the_attribute(self):
        """D: the private attribute F17-1 depends on still exists."""
        client = _sdk_trading_client()
        assert hasattr(client, SDK_RETRY_CODES_ATTR), (
            "alpaca-py no longer exposes %s; F17-1's mechanism is invalid "
            "and must be redesigned" % SDK_RETRY_CODES_ATTR)

    def test_08_sdk_default_still_includes_504(self):
        """
        F17-1 exists because the SDK default retries 504. If a future SDK
        drops it, this fails and the change may become unnecessary.
        """
        from alpaca.common.constants import DEFAULT_RETRY_EXCEPTION_CODES
        assert 504 in DEFAULT_RETRY_EXCEPTION_CODES, (
            "SDK default no longer retries 504; re-review whether F17-1 is "
            "still required")
        assert 429 in DEFAULT_RETRY_EXCEPTION_CODES

    def test_09_trading_client_exposes_no_public_retry_parameter(self):
        """
        The justification for touching a private attribute: there is no
        public one on TradingClient.
        """
        import inspect
        from alpaca.trading.client import TradingClient
        params = inspect.signature(TradingClient.__init__).parameters
        assert not [p for p in params if "retry" in p], (
            "TradingClient now exposes a public retry parameter; prefer it "
            "over the private attribute")

    def test_10_restclient_still_accepts_the_public_parameter(self):
        """Documents the public parameter that exists one layer down."""
        import inspect
        from alpaca.common.rest import RESTClient
        params = inspect.signature(RESTClient.__init__).parameters
        assert "retry_exception_codes" in params


# ---------------------------------------------------------------------------
# E -- fail loudly, never silently
# ---------------------------------------------------------------------------

class TestFailsLoudly:

    def test_11_missing_attribute_refuses_startup(self, monkeypatch):
        """E: a renamed/removed SDK attribute must refuse startup."""
        class _NoAttr:
            """No _retry_codes, and not a MagicMock (hasattr is honest)."""
            def get_account(self):
                return MagicMock(trading_blocked=False, account_blocked=False)

        with pytest.raises(RuntimeError, match="no longer exposes"):
            _build_alpaca_client(monkeypatch, trading_obj=_NoAttr())

    def test_12_refusal_names_the_hazard(self, monkeypatch):
        """The message must say why, so an upgrade is not shrugged off."""
        class _NoAttr:
            def get_account(self):
                return MagicMock(trading_blocked=False, account_blocked=False)

        with pytest.raises(RuntimeError) as exc:
            _build_alpaca_client(monkeypatch, trading_obj=_NoAttr())
        text = str(exc.value)
        assert "504" in text
        assert "F17-1" in text
        assert "duplicate" in text.lower()

    def test_13_unwritable_attribute_refuses_startup(self, monkeypatch):
        """
        A client that silently ignores the write must not be accepted --
        that is precisely the silent restoration of the hazard.
        """
        class _IgnoresWrites:
            def __init__(self):
                object.__setattr__(self, SDK_RETRY_CODES_ATTR, [429, 504])

            def __setattr__(self, name, value):
                if name == SDK_RETRY_CODES_ATTR:
                    return          # swallow the constraint
                object.__setattr__(self, name, value)

            def get_account(self):
                return MagicMock(trading_blocked=False, account_blocked=False)

        with pytest.raises(RuntimeError, match="did not read back"):
            _build_alpaca_client(monkeypatch, trading_obj=_IgnoresWrites())

    def test_14_guard_is_callable_directly_and_refuses(self):
        """The guard is a unit, testable without building a whole client."""
        c = AlpacaClient.__new__(AlpacaClient)
        c._logger = logging.getLogger("test_sdk_retry_boundary")

        class _NoAttr:
            pass

        with pytest.raises(RuntimeError, match="no longer exposes"):
            c._constrain_sdk_retry_codes(_NoAttr())

    def test_15_guard_succeeds_on_a_conforming_client(self):
        """And accepts a client that honours the write."""
        c = AlpacaClient.__new__(AlpacaClient)
        c._logger = logging.getLogger("test_sdk_retry_boundary")

        class _Ok:
            def __init__(self):
                self._retry_codes = [429, 504]

        obj = _Ok()
        c._constrain_sdk_retry_codes(obj)
        assert obj._retry_codes == []


# ---------------------------------------------------------------------------
# F / G -- behaviour of the SDK's real retry loop
# ---------------------------------------------------------------------------

class TestSDKLoopBehaviour:

    def test_16_504_is_not_retried_when_constrained(self, monkeypatch):
        """F: exactly one HTTP attempt for a 504 after F17-1."""
        client = _sdk_trading_client()
        client._retry_codes = list(SDK_RETRY_CODES)
        assert _count_sdk_attempts(client, 504, monkeypatch) == 1

    def test_17_positive_control_504_would_retry_unconstrained(
            self, monkeypatch):
        """
        SENSITIVITY CONTROL. Without this, test_16 could pass simply because
        the instrument never retries anything. With the SDK default in
        place, a 504 must retry more than once.
        """
        client = _sdk_trading_client()
        assert client._retry_codes == [429, 504]   # untouched default
        assert _count_sdk_attempts(client, 504, monkeypatch) > 1

    def test_18_429_is_no_longer_retried_when_constrained(self, monkeypatch):
        """
        G: with the set emptied, the SDK issues ONE request for a 429.

        This assertion inverted at F17-5. It previously read `> 1` and pinned
        the residual; it now pins its closure. Measured against the real SDK
        loop, not a stub.
        """
        client = _sdk_trading_client()
        client._retry_codes = list(SDK_RETRY_CODES)
        assert _count_sdk_attempts(client, 429, monkeypatch) == 1

    def test_19_429_no_longer_multiplies_by_sdk_defaults(self, monkeypatch):
        """
        The size of what F17-5 removed, pinned as a number.

        The SDK would otherwise make `DEFAULT_RETRY_ATTEMPTS + 1` requests per
        429 INSIDE each application attempt. For a mutation under the old
        `_with_retry` that multiplied out to tens of POSTs to /orders for one
        intent. The default is asserted so this test fails loudly if the SDK
        changes it, rather than silently comparing 1 against 1.
        """
        from alpaca.common.constants import DEFAULT_RETRY_ATTEMPTS
        assert DEFAULT_RETRY_ATTEMPTS >= 1
        unconstrained = _sdk_trading_client()
        unconstrained._retry_codes = [429]
        assert _count_sdk_attempts(unconstrained, 429, monkeypatch) == \
            DEFAULT_RETRY_ATTEMPTS + 1

        constrained = _sdk_trading_client()
        constrained._retry_codes = list(SDK_RETRY_CODES)
        assert _count_sdk_attempts(constrained, 429, monkeypatch) == 1

    def test_20_permanent_status_unaffected(self, monkeypatch):
        """A 422 was never in the retry set; it stays a single attempt."""
        client = _sdk_trading_client()
        client._retry_codes = list(SDK_RETRY_CODES)
        assert _count_sdk_attempts(client, 422, monkeypatch) == 1


# ---------------------------------------------------------------------------
# H / I -- nothing above the SDK boundary moved
# ---------------------------------------------------------------------------

class TestApplicationBoundaryUnchanged:

    def test_21_read_5xx_still_retried_by_with_retry(self, monkeypatch):
        """
        H: `_with_retry` still retries a 500 for the full attempt budget.
        F17-1 changed the SDK's inner loop only.
        """
        c, sleeps = _offline_client(monkeypatch, attempts=10)
        calls = {"n": 0}

        def _fn():
            calls["n"] += 1
            raise api_error('{"message":"boom"}', status=500)

        with pytest.raises(Exception):
            c._with_retry(_fn)
        assert calls["n"] == 10
        assert len(sleeps) == 9      # no dead sleep after the final attempt

    def test_22_read_504_still_retried_by_with_retry(self, monkeypatch):
        """
        The application boundary still covers 504 for reads ROUTED THROUGH
        `_with_retry`, which is most of them.

        It does NOT cover direct SDK reads. `_health_check` -> `get_account`
        and B3a's `OrderExecutor._read_order` -> `get_order_by_id` call the
        SDK directly, so under F17-1 a transient 504 surfaces on the first
        attempt instead of being absorbed. Both fail closed -- startup is
        refused; B3a reports the order unreadable and declines to retry --
        so it is a resilience trade, not an exposure regression. Those paths
        are out of F17-1's scope and are deliberately unmodified.
        """
        c, sleeps = _offline_client(monkeypatch, attempts=10)
        calls = {"n": 0}

        def _fn():
            calls["n"] += 1
            raise api_error('{"message":"gateway timeout"}', status=504)

        with pytest.raises(Exception):
            c._with_retry(_fn)
        assert calls["n"] == 10

    def test_23_f15_permanent_still_fails_fast(self, monkeypatch):
        """I: F15's permanent classification is untouched -- one call."""
        c, sleeps = _offline_client(monkeypatch, attempts=10)
        calls = {"n": 0}

        def _fn():
            calls["n"] += 1
            raise api_error('{"message":"not found"}', status=404)

        with pytest.raises(Exception):
            c._with_retry(_fn)
        assert calls["n"] == 1
        assert sleeps == []

    def test_24_f15_rate_limit_classification_untouched(self, monkeypatch):
        """I: 429 still consumes attempts with the F15 fallback wait."""
        from core.alpaca_client import RATE_LIMIT_FALLBACK_WAIT_SECONDS
        c, sleeps = _offline_client(monkeypatch, attempts=3)
        calls = {"n": 0}

        def _fn():
            calls["n"] += 1
            raise api_error('{"message":"too many requests"}', status=429)

        with pytest.raises(Exception):
            c._with_retry(_fn)
        assert calls["n"] == 3
        assert sleeps == [RATE_LIMIT_FALLBACK_WAIT_SECONDS] * 2

    def test_25_reconnect_attempt_count_still_from_config(self, monkeypatch):
        """F17-1 must not have touched the application backoff budget."""
        client = _build_alpaca_client(monkeypatch)
        assert client._reconnect_attempts == 10

    def test_26_market_data_clients_left_at_sdk_defaults(self, monkeypatch):
        """
        SCOPE. F17-1 constrains the TRADING client only. The market-data
        clients are separate objects, carry no mutations, and are
        deliberately untouched.
        """
        from alpaca.data.historical import StockHistoricalDataClient
        data = StockHistoricalDataClient(
            api_key=PAPER_KEY, secret_key=TEST_SECRET)
        assert getattr(data, SDK_RETRY_CODES_ATTR) == [429, 504]


# ---------------------------------------------------------------------------
# F17 residual -- pinned so it cannot be mistaken for a fix
# ---------------------------------------------------------------------------

class TestF17RemainsOpen:
    """
    F17-1 removes ONE hazard. These assertions pin the UNFIXED remainder,
    the same way F15's suite pinned what F15 did not do.
    """

    def test_27_mutations_are_now_single_submit(self, monkeypatch):
        """
        THE INVERSION THIS TEST WAS WRITTEN TO ANTICIPATE.

        It previously asserted `calls["n"] == 10` on `_with_retry` and said
        "if this ever becomes 1, F17's mutation boundary landed and this test
        should move rather than be deleted". It landed. The mutation path is
        `_mutate_once`, and an ambiguous 500 now costs exactly one broker
        request.

        The old behaviour is retained below as a control, so what changed is
        visible rather than merely absent: `_with_retry` is unmodified and
        still retries -- it is simply no longer what a mutation calls.
        """
        c, _ = _offline_client(monkeypatch, attempts=10)

        mutation_calls = {"n": 0}

        def _submit_order(**_k):
            mutation_calls["n"] += 1
            raise api_error('{"message":"internal error"}', status=500)

        with pytest.raises(Exception):
            c._mutate_once(_submit_order, order_data=object())
        assert mutation_calls["n"] == 1, (
            "a mutation must reach the venue exactly once; %d attempts means "
            "an ambiguous submission was blindly repeated"
            % mutation_calls["n"])

        # Control: the read helper is untouched and still retries.
        read_calls = {"n": 0}

        def _read(**_k):
            read_calls["n"] += 1
            raise api_error('{"message":"internal error"}', status=500)

        with pytest.raises(Exception):
            c._with_retry(_read)
        assert read_calls["n"] == 10, (
            "reads must keep their bounded retry budget")

    def test_28_no_client_order_id_is_sent_anywhere(self):
        """
        F17-2 has not started: no submission path assigns a
        `client_order_id`, so no ambiguous submission is correlatable yet.
        """
        src = (_repo_root() / "core" / "order_executor.py").read_text()
        # F17-6: the executor names the keyword once, for a revoke
        # diagnostic. It still decides no identity -- SubmissionBoundary
        # stamps the request, and this module may not.
        tw.assert_never_stamps_client_order_id(src, "core/order_executor.py")

    def test_29_journal_exists_but_no_mutation_machinery_does(self):
        """
        F17-3b's writer and F17-3c's replay now exist. F17's RESIDUAL does
        not move.

        This test originally asserted `core/mutation_journal.py` was absent,
        and it fired -- as designed -- the moment F17-3b created it, then
        again when F17-3c added replay. The boundary it guards is not "these
        files must not exist" but "the mutation-safety machinery must not
        have arrived unnoticed", so it asserts the latter directly.

        A durable place to RECORD an intent, and a verified way to READ it
        back, are still not a mutation-safe submission boundary. Nothing
        decides anything about a broker order yet, and that is what keeps
        F17 open.
        """
        core = _repo_root() / "core"

        # These may exist -- both are deliberately unwired.
        assert (core / "mutation_journal.py").exists()
        assert (core / "mutation_journal_replay.py").exists()

        # ...but none of the DECIDING machinery does.
        assert not (core / "order_reconciler.py").exists(), "F17-5"
        assert not (core / "symbol_lock.py").exists(), "F17-7"

        # And replay reads local evidence only: it never asks the broker.
        replay = (core / "mutation_journal_replay.py").read_text()
        for absent in ("alpaca", "submit_order", "get_order_by_client_id",
                       "def reconcile", "requests."):
            assert absent not in replay, absent

        # NARROWED BY F17-5. `order_intent` now reaches the executor by
        # design: the caller supplies the identity and `submit_order` adopts
        # it. That is OWNERSHIP, not machinery -- nothing is encoded,
        # journalled, permitted or sent -- so the assertions below state the
        # boundary that actually still holds, rather than a substring ban
        # the authorised work has outgrown.
        executor = (core / "order_executor.py").read_text()
        # F17-6: the protected INITIAL submit is wired, so the executor now
        # drives an injected boundary and lease manager. F17 is NOT closed by
        # that -- `submit_order`'s own retry send, every cancel, replace,
        # close and rebalance path still reach the broker unprotected -- so
        # what these assertions guard shifts from "no machinery is wired" to
        # "the executor consumes capabilities and owns none of them".
        #
        # CODE-ONLY, because the module deliberately documents the
        # capabilities it does NOT hold, and a raw substring ban would trip
        # over the prose that makes the boundary legible.
        executor_code = tw.code_only(executor)
        tw.assert_never_stamps_client_order_id(executor, "core/order_executor.py")
        assert "encode_client_order_id" not in executor
        assert [l.strip() for l in executor.splitlines()
                if "mutation_journal" in l] == [
            "from core.mutation_journal_record import (",
            "from core.mutation_journal_session import JournalSession"], (
                "unexpected journal reference")
        assert "submission_permit" not in executor_code
        assert "SubmissionPermitRegistry" not in executor_code
        for absent in ("append_prepared", "append_transition",
                       "open_journal_session", "resume_journal",
                       "consume_before_send", "allow_create"):
            assert absent not in executor_code, absent

        # THE RESIDUAL, STATED AS A FACT RATHER THAN AN ABSENCE, and it has
        # MOVED (F17-7). This assertion used to say that both retry SENDS
        # bypassed the boundary. They no longer do: all three submissions --
        # initial entry, bounded BUY retry, market SELL retry -- go through
        # the one shared `_protected_submit`.
        #
        # WHAT IS LEFT IS THE RECONCILIATION CANCEL. `_reconcile_for_retry`
        # cancels the timed-out order before a retry is considered, and that
        # cancel is still a direct, unjournaled, unleased broker mutation
        # with no authority check. So one public `submit_order` can still
        # perform an unprotected broker mutation, and F17 is still OPEN --
        # for a different and smaller reason than before.
        import ast as _ast
        klass = next(n for n in _ast.walk(_ast.parse(executor))
                     if isinstance(n, _ast.ClassDef)
                     and n.name == "OrderExecutor")
        protected_now = sorted(
            f.name for f in klass.body
            if isinstance(f, _ast.FunctionDef)
            and f.name in ("_submit_bounded_retry", "_submit_market_retry")
            and "_protected_submit" in _ast.dump(f)
            and "_mutate_once" not in _ast.dump(f))
        assert protected_now == ["_submit_bounded_retry",
                                 "_submit_market_retry"], protected_now

        # The cancel reaches the venue through `AlpacaClient`, which owns the
        # `_mutate_once` call, so the executor-side evidence is the call to
        # `cancel_order_by_id` -- unjournaled, unleased, no authority check.
        reconcile = next(f for f in klass.body
                         if isinstance(f, _ast.FunctionDef)
                         and f.name == "_reconcile_for_retry")
        reconcile_dump = _ast.dump(reconcile)
        assert "cancel_order_by_id" in reconcile_dump, (
            "the reconciliation cancel is the residual this test exists to "
            "state; if it moved or became protected, say so deliberately")
        for protection in ("_protected_submit", "submission_boundary",
                           "mutation_lease_manager"):
            assert protection not in reconcile_dump, (
                "the reconciliation cancel gained %s; F17's remaining "
                "residual changed and this test must be updated deliberately"
                % protection)

        # The decision layer holds an identity too, and is held to the same
        # line: it may NAME a trade, never send or record that name.
        orchestrator = (core / "orchestrator.py").read_text()
        # NARROWED TO THE SENDING AND RECORDING FORMS, matching the
        # executor assertions above. F17 startup wiring made the
        # orchestrator REPORT which intents a journal says are unresolved
        # (`verdict.blocking_client_order_ids`) when it refuses to start.
        # Naming an unfinished intent in a refusal message is the opposite
        # of sending one: nothing is submitted, nothing is journalled, and
        # the process does not start.
        tw.assert_never_stamps_client_order_id(orchestrator,
                                               "core/orchestrator.py")
        assert "encode_client_order_id" not in orchestrator
        assert "mutation_journal" not in orchestrator
        assert "submission_permit" not in orchestrator

        writer = (core / "mutation_journal.py").read_text()
        for absent in ("submit_order", "get_order_by_client_id",
                       "def reconcile", "def replay", "symbol_lock"):
            assert absent not in writer, absent

    def test_29b_journal_writer_is_not_on_the_order_path(self):
        """
        Proven on the import graph, not by substring: no broker-facing
        module may reach the writer through any chain of imports.
        """
        import ast as _ast
        core = _repo_root() / "core"
        graph = {}
        for path in sorted(core.glob("*.py")):
            deps = set()
            for node in _ast.walk(_ast.parse(path.read_text())):
                if isinstance(node, _ast.ImportFrom) and node.module:
                    parts = node.module.split(".")
                    if parts[0] == "core" and len(parts) > 1:
                        deps.add(parts[1])
                elif isinstance(node, _ast.Import):
                    for alias in node.names:
                        parts = alias.name.split(".")
                        if parts[0] == "core" and len(parts) > 1:
                            deps.add(parts[1])
            graph[path.stem] = deps

        def reachable(start):
            seen, stack = set(), [start]
            while stack:
                for dep in graph.get(stack.pop(), ()):
                    if dep not in seen:
                        seen.add(dep)
                        stack.append(dep)
            return seen

        for module in ("order_executor", "orchestrator", "alpaca_client",
                       "market_data", "risk_manager", "position_tracker"):
            # F17-5 injection: the executor reaches the layer through the
            # session TYPE alone, which `test_29` pins as its only journal
            # reference while keeping every capability forbidden. Every
            # other broker-facing module stays wholly disconnected.
            if module in ("order_executor", "orchestrator"):
                continue
            reach = reachable(module)
            assert "mutation_journal" not in reach, (
                "%s reaches the journal writer via %s"
                % (module, sorted(reach)))
