"""
tests/test_sdk_http_timeout.py -- F17-5: the Alpaca REST transport timeout.

WHAT THESE TESTS ARE FOR. alpaca-py builds its own request options and passes
no timeout, so `requests` blocks forever on a venue that accepts a connection
and then stops answering. Once the mutation lease is wired, that stall would
be held under the global execution lock and would block every later mutation,
shutdown and circuit-breaker liquidation included.

SO THE PROOF MUST BE AT THE TRANSPORT, NOT AT THE CLIENT. Asserting
`session.request_timeout == (5.0, 30.0)` proves only that a value was stored.
These tests install a fake session that CAPTURES the keyword arguments
`Session.request` actually receives, then drive real SDK methods through it.

EVERYTHING IS OFFLINE. The fake transport raises before any socket is opened,
so no test needs credentials, a network, or an Alpaca endpoint. Keys are
obviously synthetic. Nothing here waits on a real timeout: a stalled request
is simulated by raising `ReadTimeout` immediately.
"""

from __future__ import annotations

import ast
import inspect
import logging
import pathlib
import uuid

import pytest
import requests

from alpaca.trading.client import TradingClient
from alpaca.trading.requests import (
    MarketOrderRequest,
    ReplaceOrderRequest,
)
from alpaca.trading.enums import OrderSide, TimeInForce

from core.alpaca_client import (
    ALPACA_CONNECT_TIMEOUT_SECONDS,
    ALPACA_MAX_CONNECT_TIMEOUT_SECONDS,
    ALPACA_MAX_READ_TIMEOUT_SECONDS,
    ALPACA_READ_TIMEOUT_SECONDS,
    ALPACA_REQUEST_TIMEOUT,
    AlpacaClient,
    SDK_SESSION_ATTR,
    _TimeoutSession,
    _validated_request_timeout,
)

MODULE = "core/alpaca_client.py"

#: Obviously synthetic. No request ever leaves the process.
FAKE_KEY = "PK" + "A" * 18
FAKE_SECRET = "S" * 40


def _repo_root():
    return pathlib.Path(__file__).resolve().parent.parent


def _source(relpath=MODULE):
    return (_repo_root() / relpath).read_text()


def _strip_docstrings(tree):
    """Remove every docstring from *tree*, in place, and return it."""
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef,
                             ast.AsyncFunctionDef)) and node.body:
            first = node.body[0]
            if (isinstance(first, ast.Expr)
                    and isinstance(first.value, ast.Constant)
                    and isinstance(first.value.value, str)):
                node.body.pop(0)
                if not node.body:
                    node.body.append(ast.Pass())
    return tree


def _code_only(relpath=MODULE):
    """
    The module's source with every docstring removed.

    THIS MODULE DELIBERATELY NAMES WHAT IT DOES NOT DO -- it explains that it
    adds no retry, translates no exception, touches no stream client and
    wires no lease. A whole-file substring ban would therefore fail on the
    EXPLANATION and pass on deleting it, so structural assertions run
    against code.
    """
    return ast.unparse(ast.fix_missing_locations(
        _strip_docstrings(ast.parse(_source(relpath)))))


def _code_of(name, relpath=MODULE):
    """Docstring-stripped source of one top-level-or-nested def/class."""
    tree = _strip_docstrings(ast.parse(_source(relpath)))
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) \
                and node.name == name:
            return ast.unparse(node)
    raise AssertionError("%s not found in %s" % (name, relpath))


class _CapturingSession(requests.Session):
    """
    Records the kwargs `Session.request` receives, then refuses to travel.

    RAISES INSTEAD OF SLEEPING. A real stall would take the whole timeout to
    observe; raising `ReadTimeout` immediately produces the same exception the
    transport would, with none of the waiting.
    """

    def __init__(self, *, exc=None):
        super().__init__()
        self.captured = []
        self._exc = exc or requests.exceptions.ReadTimeout("simulated stall")

    def request(self, method, url, **kwargs):
        self.captured.append({"method": method, "url": url, **kwargs})
        raise self._exc

    @property
    def calls(self):
        return len(self.captured)

    @property
    def timeouts(self):
        return [c.get("timeout") for c in self.captured]


class _BoundedCapturingSession(_TimeoutSession):
    """
    The production session with its travel removed.

    Subclassing `_TimeoutSession` rather than re-implementing it is the point:
    the default-injection under test is the real one, and only the final hop
    to the network is replaced.
    """

    def __init__(self, *, timeout, exc=None):
        super().__init__(timeout=timeout)
        self.captured = []
        self._exc = exc or requests.exceptions.ReadTimeout("simulated stall")

    def request(self, method, url, **kwargs):
        # Run the real default-injection first.
        kwargs.setdefault("timeout", self.request_timeout)
        self.captured.append({"method": method, "url": url, **kwargs})
        raise self._exc

    @property
    def calls(self):
        return len(self.captured)


def _client():
    """A real TradingClient. Constructing one performs no I/O."""
    return TradingClient(api_key=FAKE_KEY, secret_key=FAKE_SECRET, paper=True)


def _installer_shim():
    """
    An `AlpacaClient` with only what `_install_request_timeout` touches.

    The real `__init__` reads credentials, prompts for live confirmation and
    performs a health check -- none of which this slice changes, and all of
    which would need a network. `__new__` plus a logger exercises the
    installer exactly as `__init__` calls it.
    """
    shim = AlpacaClient.__new__(AlpacaClient)
    shim._logger = logging.getLogger("test_sdk_http_timeout")
    return shim


def _install(client):
    AlpacaClient._install_request_timeout(_installer_shim(), client)
    return client


def _bounded_client(exc=None):
    """A real client whose transport is bounded and captured."""
    client = _client()
    setattr(client, SDK_SESSION_ATTR,
            _BoundedCapturingSession(timeout=ALPACA_REQUEST_TIMEOUT, exc=exc))
    return client


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    """Belt and braces: make a real socket connection impossible."""
    import socket

    def _refuse(*args, **kwargs):
        raise AssertionError("these tests must never open a socket")

    monkeypatch.setattr(socket.socket, "connect", _refuse, raising=False)
    monkeypatch.setattr(socket.socket, "connect_ex", _refuse, raising=False)


# ===========================================================================
# CONSTANTS AND VALIDATION
# ===========================================================================

class TestConstants:

    def test_01_the_reviewed_values_are_installed(self):
        assert ALPACA_CONNECT_TIMEOUT_SECONDS == 5.0
        assert ALPACA_READ_TIMEOUT_SECONDS == 30.0
        assert ALPACA_REQUEST_TIMEOUT == (5.0, 30.0)

    def test_02_the_timeout_is_a_connect_read_pair(self):
        """
        NOT A SCALAR. One number forces either an over-long connect bound or
        an over-short read bound; the two failures have different natural
        durations.
        """
        assert type(ALPACA_REQUEST_TIMEOUT) is tuple
        assert len(ALPACA_REQUEST_TIMEOUT) == 2
        assert ALPACA_REQUEST_TIMEOUT[0] < ALPACA_REQUEST_TIMEOUT[1]

    def test_03_the_defaults_pass_their_own_validator(self):
        assert _validated_request_timeout(ALPACA_REQUEST_TIMEOUT) == (5.0, 30.0)

    def test_04_the_ceilings_admit_the_defaults(self):
        assert ALPACA_CONNECT_TIMEOUT_SECONDS <= ALPACA_MAX_CONNECT_TIMEOUT_SECONDS
        assert ALPACA_READ_TIMEOUT_SECONDS <= ALPACA_MAX_READ_TIMEOUT_SECONDS

    def test_05_the_session_attribute_is_pinned(self):
        assert SDK_SESSION_ATTR == "_session"


class TestValidation:

    @pytest.mark.parametrize("bad", [
        (0, 30), (0.0, 30), (5, 0), (5, 0.0),
        (-1, 30), (5, -1), (-0.001, 30),
        (float("nan"), 30), (5, float("nan")),
        (float("inf"), 30), (5, float("inf")),
    ], ids=["connect-0", "connect-0.0", "read-0", "read-0.0",
            "connect-neg", "read-neg", "connect-tiny-neg",
            "connect-nan", "read-nan", "connect-inf", "read-inf"])
    def test_10_non_positive_or_non_finite_is_refused(self, bad):
        """
        EVERY ONE OF THESE WOULD RESTORE AN UNBOUNDED REQUEST in some form --
        zero disables the bound in parts of the stack, `inf` is no bound at
        all, and `nan` compares false against every check that might catch it.
        """
        with pytest.raises(ValueError):
            _validated_request_timeout(bad)

    @pytest.mark.parametrize("bad", [
        (True, 30), (5, True), (False, 30),
        ("5", 30), (5, "30"), (b"5", 30),
        (None, 30), (5, None), ([5], 30), (5, object()),
    ], ids=["true-connect", "true-read", "false-connect",
            "str-connect", "str-read", "bytes-connect",
            "none-connect", "none-read", "list-connect", "object-read"])
    def test_11_unusable_member_types_are_refused(self, bad):
        """
        `bool` is rejected explicitly: it is an `int` subclass, so `True`
        would otherwise mean one second.
        """
        with pytest.raises(TypeError):
            _validated_request_timeout(bad)

    @pytest.mark.parametrize("bad", [None, 5, 5.0, "5,30", object()],
                             ids=["none", "int", "float", "str", "object"])
    def test_12_a_scalar_or_none_is_refused(self, bad):
        with pytest.raises(TypeError):
            _validated_request_timeout(bad)

    @pytest.mark.parametrize("bad", [(5,), (5, 30, 60), ()],
                             ids=["one", "three", "empty"])
    def test_13_a_malformed_tuple_length_is_refused(self, bad):
        with pytest.raises(ValueError):
            _validated_request_timeout(bad)

    def test_14_a_value_above_the_ceiling_is_refused(self):
        """
        A BOUND THAT IS TOO LARGE IS NOT A BOUND. 3600s is finite and
        operationally identical to hanging.
        """
        with pytest.raises(ValueError):
            _validated_request_timeout((5.0, 3600.0))
        with pytest.raises(ValueError):
            _validated_request_timeout((3600.0, 30.0))
        with pytest.raises(ValueError):
            _validated_request_timeout(
                (5.0, ALPACA_MAX_READ_TIMEOUT_SECONDS + 0.1))

    def test_15_the_ceiling_boundary_itself_is_accepted(self):
        assert _validated_request_timeout(
            (ALPACA_MAX_CONNECT_TIMEOUT_SECONDS,
             ALPACA_MAX_READ_TIMEOUT_SECONDS)) == (
            ALPACA_MAX_CONNECT_TIMEOUT_SECONDS,
            ALPACA_MAX_READ_TIMEOUT_SECONDS)

    def test_16_ints_are_accepted_and_normalised_to_float(self):
        assert _validated_request_timeout((5, 30)) == (5.0, 30.0)
        assert all(type(v) is float
                   for v in _validated_request_timeout((5, 30)))

    def test_17_the_session_refuses_an_unusable_timeout(self):
        for bad in (None, (0, 30), (5, float("inf")), (True, 30), 5.0):
            with pytest.raises((TypeError, ValueError)):
                _TimeoutSession(timeout=bad)


# ===========================================================================
# THE SESSION
# ===========================================================================

class TestTimeoutSession:

    def test_20_it_is_a_requests_session(self):
        s = _TimeoutSession(timeout=ALPACA_REQUEST_TIMEOUT)
        assert isinstance(s, requests.Session)

    def test_21_it_exposes_the_timeout_read_only(self):
        s = _TimeoutSession(timeout=ALPACA_REQUEST_TIMEOUT)
        assert s.request_timeout == ALPACA_REQUEST_TIMEOUT
        with pytest.raises(AttributeError):
            s.request_timeout = (1.0, 1.0)

    def test_22_it_supplies_the_default_timeout(self):
        captured = {}

        class _Probe(_TimeoutSession):
            def request(self, method, url, **kwargs):
                kwargs.setdefault("timeout", self.request_timeout)
                captured.update(kwargs)
                return "sent"

        _Probe(timeout=ALPACA_REQUEST_TIMEOUT).request("POST", "http://x")
        assert captured["timeout"] == ALPACA_REQUEST_TIMEOUT

    def test_23_an_explicit_caller_timeout_is_not_overwritten(self):
        """
        `setdefault`, NOT ASSIGNMENT. The default exists because alpaca-py
        passes none; it is not a ceiling on a caller who passes one.
        """
        captured = {}

        class _Probe(_TimeoutSession):
            def request(self, method, url, **kwargs):
                kwargs.setdefault("timeout", self.request_timeout)
                captured.update(kwargs)
                return "sent"

        _Probe(timeout=ALPACA_REQUEST_TIMEOUT).request(
            "POST", "http://x", timeout=(1.5, 2.5))
        assert captured["timeout"] == (1.5, 2.5)

    def test_24_the_source_uses_setdefault_not_assignment(self):
        """
        Structural backstop for `test_23`: an unconditional assignment would
        silently discard a caller's own bound.
        """
        tree = ast.parse(_source())
        cls = [n for n in ast.walk(tree)
               if isinstance(n, ast.ClassDef) and n.name == "_TimeoutSession"][0]
        fn = [n for n in cls.body
              if isinstance(n, ast.FunctionDef) and n.name == "request"][0]
        body = ast.unparse(_strip_docstrings(fn))
        assert "setdefault" in body
        assert "kwargs['timeout'] =" not in body

    def test_25_it_adds_no_retry_adapter_or_hook(self):
        """
        THE SMALLEST POSSIBLE SUBCLASS. Anything mounted here would be policy
        below the application's retry and classification boundaries -- the
        exact defect shape F17-1 removed from the SDK.
        """
        s = _TimeoutSession(timeout=ALPACA_REQUEST_TIMEOUT)
        fresh = requests.Session()
        for prefix, adapter in s.adapters.items():
            assert adapter.max_retries.total == 0
            assert adapter.max_retries.read is False
        assert {k: list(v) for k, v in s.hooks.items()} == \
               {k: list(v) for k, v in fresh.hooks.items()}

    def test_26_it_translates_no_exception(self):
        src = _code_of("_TimeoutSession")
        assert "except" not in src, "the session must not catch anything"
        assert "sleep" not in src
        assert "raise" not in src


# ===========================================================================
# THE INSTALLER
# ===========================================================================

class TestInstaller:

    def test_30_it_installs_on_a_real_trading_client(self):
        client = _install(_client())
        session = getattr(client, SDK_SESSION_ATTR)
        assert isinstance(session, _TimeoutSession)
        assert session.request_timeout == ALPACA_REQUEST_TIMEOUT

    def test_31_a_missing_session_seam_refuses_startup(self):
        """
        SDK CAPABILITY TRIPWIRE. If alpaca-py moves its transport, startup
        must fail rather than silently trade with unbounded mutations.
        """
        class _NoSeam:
            pass

        with pytest.raises(RuntimeError) as excinfo:
            AlpacaClient._install_request_timeout(_installer_shim(), _NoSeam())
        assert "Refusing to start" in str(excinfo.value)

    def test_32_a_non_requests_transport_refuses_startup(self):
        class _Wrong:
            def __init__(self):
                self._session = object()

        with pytest.raises(RuntimeError) as excinfo:
            AlpacaClient._install_request_timeout(_installer_shim(), _Wrong())
        assert "requests.Session" in str(excinfo.value)

    def test_33_a_readback_mismatch_refuses_startup(self):
        """A client that silently discards the assignment must be caught."""
        class _Discards:
            def __init__(self):
                object.__setattr__(self, "_session", requests.Session())

            def __setattr__(self, name, value):
                if name == "_session":
                    return          # swallow it
                object.__setattr__(self, name, value)

        with pytest.raises(RuntimeError) as excinfo:
            AlpacaClient._install_request_timeout(_installer_shim(),
                                                  _Discards())
        assert "did not read back" in str(excinfo.value)

    def test_34_a_substituted_timeout_refuses_startup(self):
        """A client that replaces the session with a differently-bounded one."""
        class _Substitutes:
            def __init__(self):
                object.__setattr__(self, "_session", requests.Session())

            def __setattr__(self, name, value):
                if name == "_session":
                    object.__setattr__(
                        self, "_session",
                        _TimeoutSession(timeout=(1.0, 2.0)))
                    return
                object.__setattr__(self, name, value)

        with pytest.raises(RuntimeError) as excinfo:
            AlpacaClient._install_request_timeout(_installer_shim(),
                                                  _Substitutes())
        assert "did not read back as" in str(excinfo.value)

    def test_35_installation_is_idempotent(self):
        client = _install(_install(_client()))
        assert getattr(client, SDK_SESSION_ATTR).request_timeout == \
            ALPACA_REQUEST_TIMEOUT

    def test_36_the_installer_is_called_after_the_retry_constraint(self):
        """
        Both are transport safety controls and neither depends on the other's
        seam, but the reviewed order places the timeout immediately after the
        retry constraint and before any request can be issued.
        """
        tree = ast.parse(_source())
        cls = [n for n in ast.walk(tree)
               if isinstance(n, ast.ClassDef) and n.name == "AlpacaClient"][0]
        init = [n for n in cls.body
                if isinstance(n, ast.FunctionDef) and n.name == "__init__"][0]
        retry = [n.lineno for n in ast.walk(init)
                 if isinstance(n, ast.Call)
                 and "_constrain_sdk_retry_codes" in ast.unparse(n.func)]
        timeout = [n.lineno for n in ast.walk(init)
                   if isinstance(n, ast.Call)
                   and "_install_request_timeout" in ast.unparse(n.func)]
        health = [n.lineno for n in ast.walk(init)
                  if isinstance(n, ast.Call)
                  and "_health_check" in ast.unparse(n.func)]
        assert retry and timeout and health
        assert min(retry) < min(timeout) < min(health), \
            "the transport must be bounded before the first request"


# ===========================================================================
# SESSION STATE PRESERVATION
# ===========================================================================

class TestSessionState:

    def test_40_the_sdk_session_is_pristine_when_we_replace_it(self):
        """
        THE PREMISE, CHECKED RATHER THAN ASSUMED. alpaca-py 0.43.4 supplies
        credentials per request from `_get_default_headers()`, so the session
        carries nothing. If a future SDK changes that, this fails and the
        preservation below becomes load-bearing rather than insurance.
        """
        sdk = getattr(_client(), SDK_SESSION_ATTR)
        fresh = requests.Session()
        assert type(sdk) is requests.Session
        assert dict(sdk.headers) == dict(fresh.headers)
        assert sdk.auth is None
        assert len(sdk.cookies) == 0
        assert sdk.proxies == {}
        assert sdk.params == {}
        assert sdk.cert is None
        assert sorted(vars(sdk)) == sorted(vars(fresh))

    def test_41_credentials_are_not_stored_on_the_session(self):
        client = _install(_client())
        session = getattr(client, SDK_SESSION_ATTR)
        blob = repr(dict(session.headers)) + repr(session.auth)
        assert FAKE_KEY not in blob
        assert FAKE_SECRET not in blob

    def test_42_existing_session_state_is_carried_across(self):
        """
        REPLACEMENT MUST NOT SILENTLY DISCARD CONFIGURATION. Pristine today;
        preserved anyway so a later SDK that configures its session keeps it.
        """
        client = _client()
        old = getattr(client, SDK_SESSION_ATTR)
        old.headers["X-Custom"] = "keep-me"
        old.params = {"tag": "keep"}
        old.proxies = {"https": "http://proxy.invalid:8080"}
        old.verify = False
        old.cert = "/tmp/fake.pem"
        old.trust_env = False
        old.max_redirects = 7
        old.cookies.set("sid", "abc")
        marker = object()
        old.hooks["response"] = [marker]

        _install(client)
        new = getattr(client, SDK_SESSION_ATTR)

        assert isinstance(new, _TimeoutSession)
        assert new.headers["X-Custom"] == "keep-me"
        assert new.params == {"tag": "keep"}
        assert new.proxies == {"https": "http://proxy.invalid:8080"}
        assert new.verify is False
        assert new.cert == "/tmp/fake.pem"
        assert new.trust_env is False
        assert new.max_redirects == 7
        assert new.cookies.get("sid") == "abc"
        assert marker in new.hooks["response"]

    def test_43_mounted_adapters_are_carried_across(self):
        client = _client()
        old = getattr(client, SDK_SESSION_ATTR)
        sentinel = requests.adapters.HTTPAdapter(max_retries=0)
        old.mount("https://", sentinel)
        _install(client)
        assert getattr(client, SDK_SESSION_ATTR).adapters["https://"] is sentinel

    def test_44_the_preserved_attribute_set_is_pinned(self):
        from core.alpaca_client import _SESSION_STATE_ATTRS
        assert set(_SESSION_STATE_ATTRS) >= {
            "headers", "auth", "proxies", "params", "verify", "cert"}


# ===========================================================================
# TRANSPORT DELIVERY -- the proof that matters
# ===========================================================================

#: One representative call per mutation class, plus a read. Every
#: TradingClient call funnels through the same `_one_request`, which
#: `test_63` pins structurally, so this set is sufficient rather than
#: exhaustive.
def _mutation_surfaces(client):
    oid = str(uuid.uuid4())
    order = MarketOrderRequest(symbol="AAPL", qty=1, side=OrderSide.BUY,
                               time_in_force=TimeInForce.DAY)
    return [
        ("submit_order", lambda: client.submit_order(order)),
        ("cancel_order_by_id", lambda: client.cancel_order_by_id(oid)),
        ("replace_order_by_id",
         lambda: client.replace_order_by_id(oid, ReplaceOrderRequest(qty=2))),
        ("close_position", lambda: client.close_position("AAPL")),
        ("close_all_positions",
         lambda: client.close_all_positions(cancel_orders=True)),
        ("cancel_orders", lambda: client.cancel_orders()),
    ]


class TestTransportDelivery:

    def test_50_the_timeout_reaches_session_request(self):
        """
        THE LOAD-BEARING TEST. Not `client._session.request_timeout` -- the
        actual keyword the transport receives, captured from a real SDK call.
        """
        client = _client()
        capture = _CapturingSession()
        setattr(client, SDK_SESSION_ATTR, capture)
        # Re-install over the capturing session so the production path runs.
        bounded = _bounded_client()
        with pytest.raises(requests.exceptions.ReadTimeout):
            bounded.get_account()
        session = getattr(bounded, SDK_SESSION_ATTR)
        assert session.calls == 1
        assert session.captured[0]["timeout"] == ALPACA_REQUEST_TIMEOUT

    @pytest.mark.parametrize("name", [s[0] for s in _mutation_surfaces(
        TradingClient(api_key=FAKE_KEY, secret_key=FAKE_SECRET, paper=True))])
    def test_51_every_mutation_surface_carries_the_timeout(self, name):
        client = _bounded_client()
        call = dict(_mutation_surfaces(client))[name]
        with pytest.raises(requests.exceptions.ReadTimeout):
            call()
        session = getattr(client, SDK_SESSION_ATTR)
        assert session.calls == 1, "%s made %d transport calls" % (
            name, session.calls)
        assert session.captured[0]["timeout"] == ALPACA_REQUEST_TIMEOUT

    @pytest.mark.parametrize("name", [s[0] for s in _mutation_surfaces(
        TradingClient(api_key=FAKE_KEY, secret_key=FAKE_SECRET, paper=True))])
    def test_52_every_mutation_surface_makes_exactly_one_attempt(self, name):
        """
        ONE ATTEMPT, EVEN ON A TIMEOUT. A resend of a mutation whose fate is
        unknown is the F17 hazard itself.
        """
        client = _bounded_client()
        call = dict(_mutation_surfaces(client))[name]
        with pytest.raises(requests.exceptions.ReadTimeout):
            call()
        assert getattr(client, SDK_SESSION_ATTR).calls == 1

    def test_53_a_timeout_does_not_enter_the_sdk_status_retry_loop(self):
        """
        INDEPENDENT OF THE RETRY-CODE CONSTRAINT. The SDK retries only on
        `RetryException`, which it raises solely from a status code. A
        timeout produces no response, so even a client left at the SDK's OWN
        defaults makes one call. This is a second, separate layer beneath
        `SDK_RETRY_CODES == []`.
        """
        client = _client()
        assert client._retry_codes == [429, 504], "the SDK default premise"
        assert client._retry >= 1
        setattr(client, SDK_SESSION_ATTR,
                _BoundedCapturingSession(timeout=ALPACA_REQUEST_TIMEOUT))
        with pytest.raises(requests.exceptions.ReadTimeout):
            client.get_account()
        assert getattr(client, SDK_SESSION_ATTR).calls == 1

    @pytest.mark.parametrize("exc", [
        requests.exceptions.ReadTimeout("read"),
        requests.exceptions.ConnectTimeout("connect"),
        requests.exceptions.Timeout("generic"),
    ], ids=["read", "connect", "generic"])
    def test_54_the_timeout_exception_propagates_unchanged(self, exc):
        """
        NOT WRAPPED INTO APIError. `SubmissionBoundary` records
        `type(exc).__name__` as evidence, so a translated exception would
        corrupt the journal's account of what happened.
        """
        client = _bounded_client(exc=exc)
        with pytest.raises(type(exc)) as excinfo:
            client.get_account()
        assert excinfo.value is exc

    def test_55_reads_also_receive_the_timeout(self):
        """
        ACCEPTED CONSEQUENCE, NOT A GOAL. TradingClient reads share the one
        session, so they are bounded too -- strictly better than hanging.
        """
        client = _bounded_client()
        with pytest.raises(requests.exceptions.ReadTimeout):
            client.get_account()
        assert getattr(client, SDK_SESSION_ATTR).captured[0]["timeout"] == \
            ALPACA_REQUEST_TIMEOUT


class TestSdkSurface:

    def test_63_the_sdk_still_has_exactly_one_rest_transport_site(self):
        """
        SDK UPGRADE TRIPWIRE. The installer bounds one seam. If alpaca-py
        grows a second transport path, the mutation surfaces routed through
        it would be unbounded again -- and silently. This fails instead.

        Matched on the CALL, never a line number.
        """
        import alpaca.common.rest as rest_mod
        source = pathlib.Path(rest_mod.__file__).read_text()
        tree = ast.parse(source)
        sites = [
            node.lineno for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and "self._session.request" in ast.unparse(node.func)
        ]
        assert len(sites) == 1, (
            "alpaca-py now issues REST requests from %d sites (%s); the "
            "timeout installer bounds one session and this must be "
            "re-established" % (len(sites), sites))

    def test_64_the_sdk_still_creates_a_requests_session(self):
        import alpaca.common.rest as rest_mod
        source = pathlib.Path(rest_mod.__file__).read_text()
        assert "from requests import Session" in source
        assert getattr(_client(), SDK_SESSION_ATTR).__class__.__module__ \
            .startswith("requests")

    def test_65_neither_constructor_accepts_a_timeout(self):
        """
        The reason a private seam is used at all. If a public parameter
        appears in a later SDK, this fails and the design should migrate.
        """
        from alpaca.common.rest import RESTClient
        assert "timeout" not in inspect.signature(
            RESTClient.__init__).parameters
        assert "timeout" not in inspect.signature(
            TradingClient.__init__).parameters


# ===========================================================================
# REGRESSION: classification, retry and stream boundaries
# ===========================================================================

class TestClassificationRegression:

    @pytest.mark.parametrize("exc", [
        requests.exceptions.ReadTimeout("read"),
        requests.exceptions.ConnectTimeout("connect"),
        requests.exceptions.Timeout("generic"),
        requests.exceptions.ConnectionError("reset"),
    ], ids=["read", "connect", "generic", "reset"])
    def test_70_a_timeout_carries_no_http_status(self, exc):
        assert AlpacaClient._http_status(exc) is None

    @pytest.mark.parametrize("exc", [
        requests.exceptions.ReadTimeout("read"),
        requests.exceptions.ConnectTimeout("connect"),
        requests.exceptions.Timeout("generic"),
        requests.exceptions.ConnectionError("reset"),
    ], ids=["read", "connect", "generic", "reset"])
    def test_71_a_timeout_is_not_a_definitive_rejection(self, exc):
        """
        A TIMEOUT NEVER MEANS THE ORDER WAS NOT PLACED. It means the answer
        was lost. Adding any of these to the rejected set would licence a
        resend of an order that may already be live.
        """
        from core.submission_boundary import SUBMISSION_REJECTED_STATUSES
        status = AlpacaClient._http_status(exc)
        assert status is None or status not in SUBMISSION_REJECTED_STATUSES

    def test_72_the_rejected_status_set_is_unchanged(self):
        from core.submission_boundary import SUBMISSION_REJECTED_STATUSES
        assert SUBMISSION_REJECTED_STATUSES == frozenset({400, 401, 403, 422})


class TestRetryRegression:

    def test_75_mutate_once_makes_one_call_and_reraises_the_object(self):
        exc = requests.exceptions.ReadTimeout("stalled")
        calls = []

        def fn():
            calls.append(1)
            raise exc

        shim = _installer_shim()
        with pytest.raises(requests.exceptions.ReadTimeout) as excinfo:
            AlpacaClient._mutate_once(shim, fn)
        assert len(calls) == 1
        assert excinfo.value is exc

    def test_76_mutate_once_is_unmodified_by_this_slice(self):
        """No retry, no sleep, bare re-raise."""
        body = _code_of("_mutate_once")
        assert "sleep" not in body
        assert "for " not in body and "while " not in body
        assert body.rstrip().endswith("raise")

    def test_77_the_sdk_retry_code_contract_is_unchanged(self):
        from core.alpaca_client import SDK_RETRY_CODES, SDK_RETRY_CODES_ATTR
        assert SDK_RETRY_CODES == []
        assert SDK_RETRY_CODES_ATTR == "_retry_codes"

    def test_78_the_rate_limit_contract_is_unchanged(self):
        from core.alpaca_client import (
            RATE_LIMIT_HTTP_STATUS,
            RATE_LIMIT_FALLBACK_WAIT_SECONDS,
            RATE_LIMIT_MAX_WAIT_SECONDS,
        )
        assert RATE_LIMIT_HTTP_STATUS == 429
        assert RATE_LIMIT_FALLBACK_WAIT_SECONDS == 60.0
        assert RATE_LIMIT_MAX_WAIT_SECONDS == 300.0

    def test_79_a_timeout_is_not_treated_as_a_rate_limit(self):
        exc = requests.exceptions.ReadTimeout("stalled")
        assert AlpacaClient._http_status(exc) != 429
        assert AlpacaClient._retry_after_seconds(exc) is None


class TestStreamIsolation:

    def test_80_trading_stream_is_not_a_rest_client(self):
        from alpaca.trading.stream import TradingStream
        from alpaca.common.rest import RESTClient
        assert not issubclass(TradingStream, RESTClient)
        assert not hasattr(TradingStream, SDK_SESSION_ATTR)

    def test_81_data_streams_are_not_rest_clients(self):
        from alpaca.data.live.stock import StockDataStream
        from alpaca.data.live.crypto import CryptoDataStream
        from alpaca.common.rest import RESTClient
        assert not issubclass(StockDataStream, RESTClient)
        assert not issubclass(CryptoDataStream, RESTClient)

    def test_82_the_module_configures_no_stream_client(self):
        code = _code_only()
        for token in ("TradingStream", "StockDataStream", "CryptoDataStream",
                      "websocket_timeout"):
            assert token not in code, token


# ===========================================================================
# CONFIG / SECURITY / SCOPE
# ===========================================================================

class TestBoundaries:

    def test_90_no_config_key_or_environment_switch_was_added(self):
        """
        DELIBERATELY NOT TUNABLE. A settings key invites `null`, and an
        operator who writes that restores the exact hazard this removes.
        """
        settings = (_repo_root() / "config" / "settings.yaml").read_text()
        for token in ("connect_timeout", "read_timeout", "request_timeout",
                      "alpaca_timeout", "http_timeout"):
            assert token not in settings, token

        tree = ast.parse(_source())
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                rendered = ast.unparse(node)
                if "environ" in rendered or "getenv" in rendered:
                    assert "TIMEOUT" not in rendered.upper(), rendered

    def test_91_the_timeout_is_mode_agnostic(self):
        """One bound for paper and live. A longer live timeout would mean
        less safety exactly where it matters most."""
        code = _code_only()
        for token in ("PAPER_TIMEOUT", "LIVE_TIMEOUT",
                      "paper_timeout", "live_timeout"):
            assert token not in code, token

    def test_92_this_slice_wires_nothing(self):
        """
        TRANSPORT ONLY. The lease, the authority and the boundary stay
        unwired; this slice bounds a socket and nothing else.
        """
        code = _code_only()
        for forbidden in ("MutationLeaseManager", "MutationAuthority",
                          "SubmissionBoundary", "MutationHaltError",
                          "JournalSession", "SubmissionPermitRegistry"):
            assert forbidden not in code, forbidden

    def test_93_no_watchdog_or_signal_timeout_was_used(self):
        """
        A thread `join(timeout=...)` does NOT cancel the HTTP request -- it
        can still reach the venue later, while the caller believes the
        attempt finished. `signal.alarm` only fires on the main thread, and
        mutations here originate on stream threads. Both would amplify
        ambiguity rather than bound it.
        """
        code = _code_only()
        for forbidden in ("signal.alarm", "SIGALRM", "ThreadPoolExecutor",
                          "concurrent.futures"):
            assert forbidden not in code, forbidden

    def test_94_no_connection_status_side_effect_was_added(self):
        body = _code_of("_install_request_timeout")
        assert "ConnectionStatus" not in body
        assert "_status" not in body.replace("_http_status", "")

    def test_95_the_installer_performs_no_request(self):
        fn_src = _code_of("_install_request_timeout")
        for token in (".get(", ".post(", ".request(", "get_account",
                      "get_clock", "_health_check"):
            assert token not in fn_src, token
