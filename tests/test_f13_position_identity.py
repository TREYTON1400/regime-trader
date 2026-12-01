"""
tests/test_f13_position_identity.py -- audit F13 boundary repair.

Offline and deterministic. No credential is read, no SDK client is built,
every broker answer is an in-process fake, `time.sleep` is a recorder, and
the autouse guard makes any socket connect or DNS lookup an AssertionError.

WHAT F13 WAS. `/v2/positions/{id}` names a position by its HELD ASSET
("BTCUSD"), while the domain speaks the canonical TRADABLE pair ("BTC/USD").
The SDK interpolates the identifier raw into the URL path, so a canonical
pair asks for `/v2/positions/BTC/USD`. The one route that did that,
`OrderExecutor.close_position`, was retired (`df2721c`) -- the defect became
unreachable but was not repaired: `AlpacaClient.get_position` still accepted
the slash form and still sent it.

WHAT THIS REPAIR DOES, AND ONLY THIS. `AlpacaClient.get_position` now
refuses a non-string, empty or slash-bearing identifier with
`InvalidPositionIdentifierError` BEFORE `_rate_limit`, before `_with_retry`
and before any SDK access. It never answers None for such input: None means
"no open position", so a malformed question answered with "flat" would be a
false position claim. Valid identifiers, the existing 404 -> None handling,
the SELL-retry clamp's translation and its fail-closed handling are
unchanged, and `close_position` / `close_all_positions` stay retired.

WHAT IT DOES NOT CLAIM. It does not validate that a slash-free string names
a real or held asset, does not translate on the caller's behalf, and does
not close audit F13 -- closure remains a separate owner decision.
"""

import ast
import collections
import inspect
import logging
import pathlib
import socket
import sys
import textwrap

import pytest

import tests.test_bounded_retry as br
from tests.conftest import entry_intent, mutation_capabilities

from core.alpaca_client import (
    AlpacaClient,
    BrokerPosition,
    ConnectionStatus,
    InvalidPositionIdentifierError,
)
from core.order_executor import (
    LegacyLiquidationRefused,
    LegacySubmissionRefused,
    OrderExecutor,
)
from core.risk_manager import RiskManager

REPO = pathlib.Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# Offline guard (with its own positive control below)
# ---------------------------------------------------------------------------

_RAW_CONNECT = socket.socket.connect
_RAW_GETADDRINFO = socket.getaddrinfo


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    def _refuse(*_a, **_k):
        raise AssertionError("network access attempted in an offline test")
    monkeypatch.setattr(socket.socket, "connect", _refuse, raising=True)
    monkeypatch.setattr(socket.socket, "connect_ex", _refuse, raising=True)
    monkeypatch.setattr(socket, "create_connection", _refuse, raising=True)
    monkeypatch.setattr(socket, "getaddrinfo", _refuse, raising=True)
    monkeypatch.setattr(socket, "gethostbyname", _refuse, raising=True)
    yield


class TestOfflineGuardIsLive:

    def test_00_guard_blocks_connect_and_dns(self):
        assert socket.socket.connect is not _RAW_CONNECT
        assert socket.getaddrinfo is not _RAW_GETADDRINFO
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            with pytest.raises(AssertionError, match="network access"):
                sock.connect(("127.0.0.1", 9))
        finally:
            sock.close()
        with pytest.raises(AssertionError, match="network access"):
            socket.getaddrinfo("localhost", 9)


# ---------------------------------------------------------------------------
# A real AlpacaClient, built offline, with every activity recorded
# ---------------------------------------------------------------------------

def api_error(body="{}", status=None):
    """A genuine alpaca-py APIError carrying an HTTP status (as in F15)."""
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


class _SDKPosition:
    def __init__(self, symbol, qty="5"):
        self.symbol = symbol
        self.qty = qty
        self.side = "long"
        self.market_value = "500"
        self.avg_entry_price = "100"
        self.unrealized_pl = "0"
        self.unrealized_plpc = "0"
        self.current_price = "100"


class RecordingTrading:
    """
    Stands in for the SDK TradingClient. Records EVERY attribute access, so
    "zero broker calls" means no SDK attribute was even looked up.
    """

    def __init__(self, held=None, raises=None):
        object.__setattr__(self, "accesses", [])
        object.__setattr__(self, "ids", [])
        object.__setattr__(self, "_held", dict(held or {}))
        object.__setattr__(self, "_raises", raises)

    def __getattribute__(self, name):
        if name in ("accesses", "ids", "_held", "_raises"):
            return object.__getattribute__(self, name)
        object.__getattribute__(self, "accesses").append(name)
        return object.__getattribute__(self, name)

    def get_open_position(self, symbol_or_asset_id):
        self.ids.append(symbol_or_asset_id)
        if self._raises is not None:
            raise self._raises
        if symbol_or_asset_id in self._held:
            return _SDKPosition(symbol_or_asset_id,
                                self._held[symbol_or_asset_id])
        raise api_error(
            '{"code":40410000,"message":"position does not exist"}',
            status=404)


def real_client(monkeypatch, trading, attempts=10):
    """
    The REAL AlpacaClient class, built with `__new__` so no credential is
    read and no SDK client is constructed. `_rate_limit` and `_with_retry`
    are the real methods, wrapped only to record entry.
    """
    c = AlpacaClient.__new__(AlpacaClient)
    c._logger = logging.getLogger("test_f13_position_identity")
    c._reconnect_attempts = attempts
    c._reconnect_base_delay = 1.0
    c._status = ConnectionStatus.CONNECTED
    c._request_times = collections.deque()
    c._max_rpm = 10_000
    c._trading = trading
    events = []
    sleeps = []
    monkeypatch.setattr("core.alpaca_client.time.sleep",
                        lambda s: sleeps.append(s))
    real_rl = AlpacaClient._rate_limit
    real_wr = AlpacaClient._with_retry

    def _rl():
        events.append("rate_limit")
        return real_rl(c)

    def _wr(fn, *a, **k):
        events.append("with_retry")
        return real_wr(c, fn, *a, **k)

    c._rate_limit = _rl
    c._with_retry = _wr
    return c, events, sleeps


INVALID = [
    "BTC/USD", "ETH/USD", "SOL/USD", "DOGE/USD",
    "/", "BTC/", "/USD", "a/b/c", "BTC//USD",
    "",
    None, 0, 123, 1.5, True, b"BTCUSD", ["BTCUSD"], ("SPY",), object(),
]


def _stable_id(value):
    """repr() except for a bare object(), whose repr carries a memory
    address and would make the node id differ on every run."""
    return "object()" if type(value) is object else repr(value)


# ===========================================================================
# 1. Invalid identifiers are refused before any activity
# ===========================================================================

class TestInvalidIdentifierRefused:

    @pytest.mark.parametrize("bad", INVALID, ids=_stable_id)
    def test_01_refused_with_zero_activity(self, monkeypatch, bad):
        trading = RecordingTrading(held={"BTCUSD": "5", "SPY": "5"})
        c, events, sleeps = real_client(monkeypatch, trading)
        with pytest.raises(InvalidPositionIdentifierError) as caught:
            c.get_position(bad)
        assert type(caught.value) is InvalidPositionIdentifierError
        assert events == [], "no rate-limit or retry entry"
        assert trading.accesses == [], "no SDK attribute was touched"
        assert trading.ids == []
        assert sleeps == []
        assert len(c._request_times) == 0

    @pytest.mark.parametrize("bad", ["BTC/USD", "", None, 7],
                             ids=repr)
    def test_02_unwrapped_real_methods_see_no_activity(self, monkeypatch,
                                                       bad):
        """Same refusal with the REAL `_rate_limit`/`_with_retry` in place
        (no recording wrapper): the request window stays empty."""
        trading = RecordingTrading(held={"BTCUSD": "5"})
        c, _, sleeps = real_client(monkeypatch, trading)
        del c._rate_limit
        del c._with_retry
        assert c._rate_limit.__func__ is AlpacaClient._rate_limit
        with pytest.raises(InvalidPositionIdentifierError):
            c.get_position(bad)
        assert len(c._request_times) == 0
        assert trading.accesses == [] and sleeps == []

    @pytest.mark.parametrize("bad", ["BTC/USD", ""], ids=repr)
    def test_03_never_none_even_when_the_broker_would_say_flat(
            self, monkeypatch, bad):
        """A broker that answers 404 for everything must not turn a
        malformed question into a 'flat' answer."""
        trading = RecordingTrading(held={})
        c, _, _ = real_client(monkeypatch, trading)
        with pytest.raises(InvalidPositionIdentifierError):
            c.get_position(bad)
        assert trading.ids == []

    def test_04_error_is_narrow_and_explicit(self, monkeypatch):
        assert issubclass(InvalidPositionIdentifierError, ValueError)
        assert InvalidPositionIdentifierError is not ValueError
        c, _, _ = real_client(monkeypatch, RecordingTrading())
        with pytest.raises(InvalidPositionIdentifierError,
                           match="nothing was sent"):
            c.get_position("BTC/USD")


# ===========================================================================
# 2. Valid identifiers pass through unchanged
# ===========================================================================

class TestValidIdentifierPassThrough:

    @pytest.mark.parametrize("ident", ["BTCUSD", "SPY", "ETHUSD", "SOLUSD",
                                       "AAPL"])
    def test_05_passes_through_unchanged(self, monkeypatch, ident):
        trading = RecordingTrading(held={ident: "3"})
        c, events, sleeps = real_client(monkeypatch, trading)
        pos = c.get_position(ident)
        assert isinstance(pos, BrokerPosition)
        assert pos.symbol == ident and pos.qty == 3.0
        assert trading.ids == [ident]
        assert trading.ids[0] is ident, "not copied or rewritten"
        assert events == ["rate_limit", "with_retry"]
        assert len(c._request_times) == 1
        assert sleeps == []


# ===========================================================================
# 3. Existing 404 / error behaviour is preserved
# ===========================================================================

class TestExisting404Behaviour:

    def test_06_structured_404_is_still_none(self, monkeypatch):
        trading = RecordingTrading(held={})
        c, events, sleeps = real_client(monkeypatch, trading)
        assert c.get_position("SPY") is None
        assert trading.ids == ["SPY"]
        assert events == ["rate_limit", "with_retry"]
        assert sleeps == [], "404 still fails fast (F15)"

    def test_07_position_does_not_exist_text_is_still_none(self,
                                                           monkeypatch):
        trading = RecordingTrading(
            raises=RuntimeError("position does not exist"))
        c, _, _ = real_client(monkeypatch, trading, attempts=1)
        assert c.get_position("BTCUSD") is None
        assert trading.ids == ["BTCUSD"]

    def test_08_non_404_error_still_reraises_the_original(self,
                                                          monkeypatch):
        exc = api_error('{"code":40010001,"message":"bad symbol"}',
                        status=400)
        trading = RecordingTrading(raises=exc)
        c, _, _ = real_client(monkeypatch, trading)
        with pytest.raises(Exception) as caught:
            c.get_position("SPY")
        assert caught.value is exc
        assert not isinstance(caught.value, InvalidPositionIdentifierError)

    def test_09_transient_failure_still_retries(self, monkeypatch):
        trading = RecordingTrading(raises=api_error(status=503))
        c, _, sleeps = real_client(monkeypatch, trading, attempts=3)
        with pytest.raises(Exception):
            c.get_position("SPY")
        assert trading.ids == ["SPY", "SPY", "SPY"]
        assert len(sleeps) == 2


# ===========================================================================
# 4. The real SELL-retry caller, end to end, against the real boundary
# ===========================================================================

class _RealBoundaryClient(br.FakeClient):
    """
    test_bounded_retry's offline client for the submission path, with the
    REAL `AlpacaClient.get_position` bound in. Rate-limit and retry entry
    made from inside `get_position` are recorded by caller frame, so other
    reads on the submission path do not blur the count.
    """

    get_position = AlpacaClient.get_position

    def __init__(self, trading, held):
        super().__init__(trading, position=None)
        self.sdk = RecordingTrading(held=held)
        self.boundary_events = []

    def _rate_limit(self):
        if sys._getframe(1).f_code.co_name == "get_position":
            self.boundary_events.append("rate_limit")

    def _with_retry(self, fn, *a, **k):
        if sys._getframe(1).f_code.co_name == "get_position":
            self.boundary_events.append("with_retry")
        return fn(*a, **k)


class _SubmissionTrading(br.FakeTrading):
    """Routes the position read to the recording SDK stand-in."""

    def __init__(self, client_ref, qty):
        # The original limit order is scripted at the REQUESTED quantity
        # (unfilled, then cancelled) so the retry path is reached; the
        # retry order fills, so nothing is left pending.
        super().__init__(reads=(("new", str(qty), "0"),
                                ("canceled", str(qty), "0")),
                         retry_status="filled")
        self._client_ref = client_ref

    def get_open_position(self, symbol_or_asset_id):
        return self._client_ref[0].sdk.get_open_position(symbol_or_asset_id)


def sell_retry(symbol, qty, held, crypto_configured=True):
    """Drive `submit_order` for a SELL whose limit order does not fill, so
    the real retry path calls `_clamp_sell_retry_qty` -> real get_position."""
    ref = []
    trading = _SubmissionTrading(ref, qty)
    client = _RealBoundaryClient(trading, held)
    ref.append(client)
    broker_cfg = dict(br.EXEC_CONFIG["broker"], retry_as_market=True)
    if crypto_configured:
        broker_cfg["crypto_symbols"] = ["BTC/USD", "ETH/USD", "SOL/USD"]
    boundary, lease_manager, cancel_bnd = mutation_capabilities()
    ex = OrderExecutor(client, RiskManager(br.POLICY_CONFIG),
                       config={"broker": broker_cfg}, dry_run=False,
                       now_fn=lambda: br.NOW, alert_manager=br.FakeAlerts(),
                       quote_fetcher=br.Fetcher(),
                       quantity_rules_resolver=br.RulesResolver(),
                       submission_boundary=boundary,
                       mutation_lease_manager=lease_manager,
                       cancel_boundary=cancel_bnd)
    entry = 60_000.0 if "/" in symbol else 100.0
    result = ex.submit_order(br.signal(side="sell", symbol=symbol,
                                       entry=entry),
                             br.decision(qty), intent=entry_intent())
    return result, trading, client


class TestRealSellRetryCaller:
    """
    The SELL retry clamps TWICE by design: once before the mutation lease
    (`submit_order` retry planning) and once after lease admission
    (`_submit_market_retry`), through the same `_clamp_sell_retry_qty`.
    Both reads must carry the translated held-asset identifier.

    These tests assert only the position reads and the retry ORDER's
    quantity. What happens after the retry is sent (the fake's retry order
    carries no client_order_id echo) is outside F13 and not asserted.
    """

    def test_10_crypto_sell_retry_translates_and_clamps(self):
        result, trading, client = sell_retry("BTC/USD", 0.01,
                                             held={"BTCUSD": "0.004"})
        assert client.sdk.ids == ["BTCUSD", "BTCUSD"], (
            "held-asset form, translated, at both clamp sites")
        assert client.boundary_events == ["rate_limit", "with_retry"] * 2
        retries = br.retries(trading)
        assert len(retries) == 1
        assert float(retries[0].qty) == pytest.approx(0.004), "clamped"

    def test_11_equity_sell_retry_is_unchanged(self):
        result, trading, client = sell_retry("SPY", 10.0,
                                             held={"SPY": "6"})
        assert client.sdk.ids == ["SPY", "SPY"]
        retries = br.retries(trading)
        assert len(retries) == 1
        assert float(retries[0].qty) == pytest.approx(6.0)

    def test_12_untranslated_pair_fails_closed_with_no_broker_read(
            self, caplog):
        """With no crypto mapping configured the clamp's translation
        leaves "BTC/USD" untouched. The boundary now refuses it before any
        activity, and the clamp's existing fail-closed handling refuses the
        retry -- no position read, no retry order."""
        with caplog.at_level("CRITICAL"):
            result, trading, client = sell_retry(
                "BTC/USD", 0.01, held={"BTCUSD": "0.004",
                                       "BTC/USD": "0.004"},
                crypto_configured=False)
        assert client.sdk.ids == [] and client.sdk.accesses == []
        assert client.boundary_events == []
        assert br.retries(trading) == [], "no retry order was sent"
        assert result.success is False
        assert "SELL retry refused" in result.message
        assert "InvalidPositionIdentifierError" in caplog.text
        assert "[EXECUTION INCIDENT]" in caplog.text

    def test_13_flat_404_still_refuses_the_retry(self):
        result, trading, client = sell_retry("BTC/USD", 0.01, held={})
        assert client.sdk.ids == ["BTCUSD"]
        assert br.retries(trading) == []
        assert result.success is False


# ===========================================================================
# 5. Retired close routes stay retired
# ===========================================================================

class _TouchRecorder:
    def __init__(self):
        object.__setattr__(self, "touched", [])

    def __getattr__(self, name):
        self.touched.append(name)
        raise AssertionError("client touched: %s" % name)


class TestCloseRoutesStayRetired:

    def test_14_close_routes_refuse_without_touching_the_client(self):
        ex = OrderExecutor.__new__(OrderExecutor)
        rec = _TouchRecorder()
        ex._client = rec
        with pytest.raises(LegacySubmissionRefused):
            ex.close_position("BTC/USD")
        with pytest.raises(LegacyLiquidationRefused):
            ex.close_all_positions()
        assert rec.touched == []


# ===========================================================================
# 6. Exact production caller census, with negative controls
# ===========================================================================

_CONVERTERS = frozenset({"_broker_symbol", "broker_symbol"})


def _converter_call(node):
    if not isinstance(node, ast.Call):
        return False
    f = node.func
    name = (f.id if isinstance(f, ast.Name)
            else f.attr if isinstance(f, ast.Attribute) else None)
    return name in _CONVERTERS


def _assignments(func, name):
    out = []
    for n in ast.walk(func):
        targets = []
        if isinstance(n, ast.Assign):
            targets = n.targets
        elif isinstance(n, (ast.AugAssign, ast.AnnAssign)):
            targets = [n.target]
        elif isinstance(n, (ast.For, ast.AsyncFor, ast.With,
                            ast.AsyncWith)):
            items = ([n.target] if isinstance(n, (ast.For, ast.AsyncFor))
                     else [i.optional_vars for i in n.items
                           if i.optional_vars is not None])
            targets = items
        elif isinstance(n, ast.NamedExpr):
            targets = [n.target]
        for t in targets:
            for sub in ast.walk(t):
                if isinstance(sub, ast.Name) and sub.id == name:
                    out.append(n)
        if isinstance(n, ast.arguments):
            for a in n.args + n.posonlyargs + n.kwonlyargs:
                if a.arg == name:
                    out.append(n)
    return out


def census(source, filename):
    """
    Every reference to `get_position` in *source*: attribute access in any
    context (call, alias, bound-method value) and the string constant
    "get_position" (getattr). Each finding is
    (filename, qualname, kind, converted).

    `converted` is True only for a direct call `X.get_position(n)` with one
    positional argument and no keywords, where `n` is a local name whose
    ONLY binding in the enclosing function is a single `n = _broker_symbol(
    ...)` (or `broker_symbol(...)`) statement that precedes the call.
    """
    tree = ast.parse(source, filename)
    findings = []

    def visit(node, stack):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef,
                                  ast.ClassDef)):
                visit(child, stack + [child])
                continue
            check(child, stack)
            visit(child, stack)

    def enclosing_func(stack):
        for s in reversed(stack):
            if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef)):
                return s
        return None

    calls = {}
    for n in ast.walk(tree):
        if isinstance(n, ast.Call):
            calls[id(n.func)] = n

    def check(node, stack):
        qual = ".".join(s.name for s in stack) or "<module>"
        if isinstance(node, ast.Constant) and node.value == "get_position":
            findings.append((filename, qual, "string", False))
            return
        if not (isinstance(node, ast.Attribute)
                and node.attr == "get_position"):
            return
        call = calls.get(id(node))
        if call is None:
            findings.append((filename, qual, "reference", False))
            return
        converted = False
        func = enclosing_func(stack)
        if (func is not None and len(call.args) == 1 and not call.keywords
                and isinstance(call.args[0], ast.Name)):
            name = call.args[0].id
            binds = _assignments(func, name)
            if (len(binds) == 1 and isinstance(binds[0], ast.Assign)
                    and len(binds[0].targets) == 1
                    and isinstance(binds[0].targets[0], ast.Name)
                    and _converter_call(binds[0].value)
                    and binds[0].lineno < call.lineno):
                converted = True
        findings.append((filename, qual, "call", converted))

    visit(tree, [])
    return findings


def production_files(root=REPO):
    out = []
    for p in sorted(root.rglob("*.py")):
        rel = p.relative_to(root)
        if rel.parts[0] == "tests" or any(
                part.startswith(".") or part == "__pycache__"
                for part in rel.parts):
            continue
        out.append(rel)
    return out


def production_census(root=REPO):
    found = []
    for rel in production_files(root):
        found.extend(census((root / rel).read_text(), rel.as_posix()))
    return found


EXPECTED_CENSUS = [
    ("core/order_executor.py", "OrderExecutor._clamp_sell_retry_qty",
     "call", True),
]


class TestProductionCallerCensus:

    def test_15_census_covers_the_production_tree(self):
        files = {p.as_posix() for p in production_files()}
        for must in ("core/order_executor.py", "core/alpaca_client.py",
                     "core/position_tracker.py", "main.py",
                     "streamlit_app.py"):
            assert must in files, must
        assert not any(f.startswith("tests/") for f in files)

    def test_16_exact_census_every_call_is_converted(self):
        found = production_census()
        assert found == EXPECTED_CENSUS, (
            "every production get_position reference must be a direct call "
            "on an identifier produced by broker_symbol in the same "
            "function; review any new caller: %r" % (found,))

    # ---- negative controls: the census must flag each of these ----------

    @pytest.mark.parametrize("src,expected", [
        ("def f(self, s):\n"
         "    return self._client.get_position(s)\n",
         ("f", "call", False)),
        ("def f(self, s, m):\n"
         "    p = self._client.get_position(x)\n"
         "    x = _broker_symbol(s, m)\n",
         ("f", "call", False)),
        ("def f(self, s, m):\n"
         "    x = _broker_symbol(s, m)\n"
         "    x = s\n"
         "    return self._client.get_position(x)\n",
         ("f", "call", False)),
        ("def f(self, s, m):\n"
         "    x = _broker_symbol(s, m)\n"
         "    return self._client.get_position(symbol=x)\n",
         ("f", "call", False)),
        ("def f(self, s, m):\n"
         "    x = s.replace('/', '')\n"
         "    return self._client.get_position(x)\n",
         ("f", "call", False)),
        ("def f(self, s, m):\n"
         "    return self._client.get_position(_broker_symbol(s, m))\n",
         ("f", "call", False)),
        ("def g(s, m):\n"
         "    x = _broker_symbol(s, m)\n"
         "def f(self, x):\n"
         "    return self._client.get_position(x)\n",
         ("f", "call", False)),
        ("def f(self, s):\n"
         "    fn = self._client.get_position\n"
         "    return fn(s)\n",
         ("f", "reference", False)),
        ("def f(self, s):\n"
         "    return getattr(self._client, 'get_position')(s)\n",
         ("f", "string", False)),
        ("def f(self, x, m):\n"
         "    x = _broker_symbol(x, m)\n"
         "    return self._client.get_position(x)\n",
         ("f", "call", False)),
    ], ids=["raw", "after", "reassigned", "keyword", "adhoc-strip",
            "inline-not-named", "other-function", "alias", "getattr",
            "param-shadow"])
    def test_17_negative_controls_are_flagged(self, src, expected):
        found = census(src, "x.py")
        assert [(q, k, c) for (_, q, k, c) in found] == [expected]

    def test_18_positive_control_is_accepted(self):
        src = ("class E:\n"
               "    def f(self, s):\n"
               "        x = _broker_symbol(s, self._m)\n"
               "        return self._client.get_position(x)\n")
        assert census(src, "x.py") == [("x.py", "E.f", "call", True)]

    def test_19_real_caller_with_translation_removed_is_flagged(self):
        """Effective negative control on the REAL production source: drop
        the clamp's translation in memory and the census must flag it."""
        path = REPO / "core" / "order_executor.py"
        src = path.read_text()
        anchor = ("lookup_symbol = _broker_symbol(symbol, "
                  "self._symbol_map)")
        assert src.count(anchor) == 1
        mutated = src.replace(anchor, "lookup_symbol = symbol")
        assert mutated != src
        found = census(mutated, "core/order_executor.py")
        assert found == [("core/order_executor.py",
                          "OrderExecutor._clamp_sell_retry_qty",
                          "call", False)]

    def test_20_real_tree_with_an_added_raw_caller_is_flagged(self,
                                                              tmp_path):
        """Census over a copy of the production tree with one extra
        unconverted caller appended must not equal the expected census."""
        for rel in production_files():
            dst = tmp_path / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_text((REPO / rel).read_text())
        extra = tmp_path / "core" / "zz_extra_caller.py"
        extra.write_text("def peek(client, s):\n"
                         "    return client.get_position(s)\n")
        found = production_census(tmp_path)
        assert ("core/zz_extra_caller.py", "peek", "call",
                False) in found
        assert found != EXPECTED_CENSUS


# ===========================================================================
# 7. The validation sits before any activity, structurally as well
# ===========================================================================

class TestValidationPlacement:

    def test_21_validation_precedes_rate_limit_and_retry(self):
        fn = ast.parse(textwrap.dedent(
            inspect.getsource(AlpacaClient.get_position))).body[0]
        stmts = [s for s in fn.body
                 if not (isinstance(s, ast.Expr)
                         and isinstance(s.value, ast.Constant))]
        guards = [isinstance(s, ast.If) and isinstance(s.body[0], ast.Raise)
                  for s in stmts[:2]]
        assert guards == [True, True]
        assert ast.unparse(stmts[2]) == "self._rate_limit()"
