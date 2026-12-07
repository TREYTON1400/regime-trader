"""
F12 S3 -- position-read failure contract and startup ordering.

Offline only. The REAL `PositionTracker` and the REAL `Orchestrator._startup`
/ `_startup_components` run against fake boundaries: a strict fake client
(every read recorded; anything unscripted fails), a stubbed mutation-runtime
bootstrap, and a strict fake `alpaca.trading.stream.TradingStream` (the SDK
boundary; the tracker's own worker thread, handshake and event loop are
real). No credentials, no network, no broker, no real stream.

Interleavings are forced with events only (`GateLogger`, `ProgressCondition`,
gated coroutines, a client that blocks inside the REST sync). Waits are
bounded so a defect fails instead of hanging; no sleep is used to order
anything. Owner P1 (failed-start ownership) and P2 (unsupported stream
mechanism refuses startup) are exercised through the real `_startup`,
`run_live` and `main.run_live_process` with fake resources; the PID marker
is a file under pytest's tmp_path.
"""
import asyncio
import math
import sys
import threading
from types import SimpleNamespace
from contextlib import ExitStack
from unittest.mock import MagicMock, patch

import pytest

from core.alpaca_client import AccountInfo, BrokerPosition, PositionsReadError
from core.position_tracker import (PositionReadError, PositionTracker,
                                   TrackerStartError, TrackerStopError)
from tests.test_orchestrator import _safe_runtime_double, base_config  # noqa: F401

CONFIG = {"broker": {"symbols": ["SPY", "QQQ"], "crypto_symbols": []}}


def acct(equity=100_000.0, cash=40_000.0, buying_power=40_000.0):
    return AccountInfo(equity=equity, cash=cash, buying_power=buying_power,
                       portfolio_value=equity, daytrade_count=0,
                       pattern_day_trader=False, trading_blocked=False,
                       account_blocked=False, status="ACTIVE")


def bp(symbol="SPY", qty=10.0, mv=5_000.0):
    return BrokerPosition(symbol=symbol, qty=qty, side="long", market_value=mv,
                          avg_entry_price=500.0, unrealized_pnl=0.0,
                          unrealized_pnl_pct=0.0, current_price=500.0)


class StrictClient:
    """Each read consumes one scripted outcome (value or exception)."""

    def __init__(self, accounts=(), positions=(), log=None, tracker_ref=None):
        self.accounts = list(accounts)
        self.positions = list(positions)
        self.log = log if log is not None else []
        self.tracker_ref = tracker_ref
        self.lock_held_during_read = []

    def _note_lock(self):
        t = self.tracker_ref() if self.tracker_ref else None
        if t is not None:
            self.lock_held_during_read.append(t._lock.locked())

    def _rate_limit(self):
        pass

    def get_account(self):
        self.log.append("account")
        self._note_lock()
        if not self.accounts:
            raise AssertionError("unscripted get_account")
        v = self.accounts.pop(0)
        if isinstance(v, BaseException):
            raise v
        return v

    def get_positions(self):
        self.log.append("positions")
        self._note_lock()
        if not self.positions:
            raise AssertionError("unscripted get_positions")
        v = self.positions.pop(0)
        if isinstance(v, BaseException):
            raise v
        return v


def tracker_with(client):
    t = PositionTracker(client, config=CONFIG, logger=MagicMock())
    client.tracker_ref = lambda: t
    return t


def state(t):
    with t._lock:
        return (t._equity, t._cash, t._buying_power, t._peak_equity,
                t._daily_start_equity, t._weekly_start_equity,
                {k: (v.qty, v.weight, v.trade_id) for k, v in t._positions.items()})


class FakeSDK:
    """
    Strict stand-in for `alpaca.trading.stream.TradingStream` (alpaca-py
    0.43.4). It mirrors exactly the members a tracker can reach: the
    keyword constructor, `subscribe_trade_updates` (coroutine check), the
    coroutine `_run_forever`, async `close()`, and the public `run()` /
    `stop()` WITH THE SDK'S PRE-LOOP BEHAVIOUR: `stop()` before the loop
    exists raises AttributeError, as the real `self._loop.is_running()` does.
    Any other attribute fails loudly. Every event is appended to `log`.

    modes: "block"  -- the run stays pending (connect/consume) until
                       cancelled; "fail" -- the run raises; "return" -- the
                       run returns; "ignore-cancel" -- the SDK swallows the
                       cancel and blocks its loop thread until `hold` is set.
    """

    def __init__(self, mode="block"):
        self.mode = mode
        self.log = []
        self.streams = []
        self.run_entered = threading.Event()
        self.hold = threading.Event()
        self.lock_held_in_run = []
        self.tracker = None

    def factory(self):
        sdk = self

        class _Stream:
            def __init__(self, *, api_key, secret_key, paper):
                sdk.streams.append(self)
                sdk.log.append("create")
                self._loop = None
                self._handler = None
                self._sdk_stopped = threading.Event()

            def subscribe_trade_updates(self, handler):
                if not asyncio.iscoroutinefunction(handler):
                    raise ValueError("handler must be a coroutine function")
                self._handler = handler
                sdk.log.append("subscribe")

            async def _run_forever(self):
                self._loop = asyncio.get_running_loop()
                sdk.log.append("sdk-run")
                if sdk.tracker is not None:
                    sdk.lock_held_in_run.append(sdk.tracker._lock.locked())
                sdk.run_entered.set()
                if sdk.mode == "fail":
                    raise RuntimeError("sdk run failed")
                if sdk.mode == "return":
                    return
                try:
                    await asyncio.get_running_loop().create_future()
                except asyncio.CancelledError:
                    sdk.log.append("sdk-cancelled")
                    if sdk.mode == "ignore-cancel":
                        assert sdk.hold.wait(30), "hold never released"
                        sdk.log.append("sdk-unstuck")
                        return
                    raise

            async def close(self):
                sdk.log.append("close")

            # Public SDK surface -- never used by the corrected tracker.
            def run(self):
                sdk.log.append("sdk-run")
                sdk.run_entered.set()
                self._loop = "running"
                self._sdk_stopped.wait(5)    # bounded: a leaked run cannot hang the suite
                sdk.log.append("sdk-run-returned")

            def stop(self):
                sdk.log.append("sdk-stop")
                if self._loop is None:
                    raise AttributeError("'NoneType' object has no attribute 'is_running'")
                self._sdk_stopped.set()

            def __getattr__(self, name):
                raise AssertionError(f"unexpected TradingStream attribute {name!r}")

        return _Stream


class GateLogger:
    """Logger that HOLDS the worker on the pre-admission log line ("WebSocket
    stream connected.") until `release` is set. Other calls are no-ops."""

    def __init__(self, seq):
        self.seq = seq
        self.reached = threading.Event()
        self.release = threading.Event()

    def info(self, msg, *a, **k):
        if "stream connected" in str(msg):
            self.seq.append("worker-at-pre-run")
            self.reached.set()
            assert self.release.wait(30), "gate never released"
            self.seq.append("worker-released")

    def __getattr__(self, name):
        return lambda *a, **k: None


class ProgressCondition(threading.Condition):
    """Instrumented `_ws_cond`: calls `on_wait` when `stop()` begins waiting
    for confirmation, so a test knows cleanup is in progress."""

    def __init__(self, lock, on_wait):
        super().__init__(lock)
        self._on_wait = on_wait

    def wait_for(self, predicate, timeout=None):
        self._on_wait()
        return super().wait_for(predicate, timeout)


def creds(c):
    c._api_key, c._secret_key = "k", "s"
    return c


def run_in_thread(fn):
    """Run fn in a thread; returns (thread, outcome dict)."""
    out = {}

    def body():
        try:
            out["value"] = fn()
            out["result"] = "complete"
        except BaseException as exc:          # recorded, asserted by the test
            out["result"] = exc
    th = threading.Thread(target=body, daemon=True)
    th.start()
    return th, out


# ===========================================================================
# 1. Tracker read-failure / publication contract
# ===========================================================================

class TestTrackerContract:
    def _known(self, **kw):
        """A tracker with known holdings from one successful sync."""
        c = StrictClient(accounts=[acct()], positions=[[bp("SPY"), bp("QQQ", 5.0, 2_000.0)]], **kw)
        t = tracker_with(c)
        t.sync()
        return t, c

    @pytest.mark.parametrize("failure", [
        PositionsReadError("positions response is NoneType, not a list"),
        ConnectionError("reset"), None, {"SPY": 1}, (bp(),), "SPY",
    ])
    def test_p01_account_ok_positions_fail_publishes_nothing(self, failure):
        t, c = self._known()
        before = state(t)
        c.accounts.append(acct(equity=250_000.0, cash=1.0, buying_power=1.0))
        c.positions.append(failure)
        with pytest.raises(PositionReadError):
            t.sync()
        assert state(t) == before                     # no account, mark or holding change

    @pytest.mark.parametrize("bad", [
        ConnectionError("down"), None, acct(equity=float("nan")),
        acct(cash=float("inf")), MagicMock(equity="1", cash=1.0, buying_power=1.0),
        MagicMock(equity=True, cash=1.0, buying_power=1.0),
    ])
    def test_p02_account_failure_or_malformed_publishes_nothing(self, bad):
        t, c = self._known()
        before = state(t)
        c.accounts.append(bad)
        with pytest.raises(PositionReadError):
            t.sync()
        assert state(t) == before
        assert c.log[-1] == "account"                 # positions never read after a bad account

    def test_p03_known_holdings_survive_failed_reconcile(self):
        t, c = self._known()
        before = state(t)
        c.positions.append(PositionsReadError("bad"))
        with pytest.raises(PositionReadError):
            t.reconcile()                             # no success-shaped empty report
        assert state(t) == before

    def test_p04_cold_start_failure_is_an_error_not_an_empty_account(self):
        c = StrictClient(accounts=[acct()], positions=[None])
        t = tracker_with(c)
        with pytest.raises(PositionReadError):
            t.sync()
        assert state(t) == (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, {})

    def test_p05_genuine_empty_positions_is_success(self):
        t, c = self._known()
        c.accounts.append(acct(equity=90_000.0))
        c.positions.append([])
        t.sync()                                      # no exception
        assert t._positions == {} and t._equity == 90_000.0
        c.positions.append([])
        assert t.reconcile() == {"matched": [], "missing_internal": [],
                                 "missing_alpaca": [], "qty_mismatches": []}

    def test_p06_success_publishes_account_and_positions_together(self):
        t, c = self._known()
        c.accounts.append(acct(equity=200_000.0))
        c.positions.append([bp("SPY", 12.0, 6_000.0)])
        t.sync()
        eq, *_ , pos = state(t)
        assert eq == 200_000.0 and set(pos) == {"SPY"}
        assert pos["SPY"][0] == 12.0
        assert math.isclose(pos["SPY"][1], 6_000.0 / 200_000.0)   # weight uses NEW equity

    def test_p07_trade_identity_preserved_across_successful_sync(self):
        t, c = self._known()
        tid = t._positions["SPY"].trade_id
        c.accounts.append(acct())
        c.positions.append([bp("SPY", 11.0)])
        t.sync()
        assert t._positions["SPY"].trade_id == tid

    def test_p08_unconvertible_row_publishes_nothing(self):
        t, c = self._known()
        before = state(t)
        c.accounts.append(acct(equity=1.0))
        bad = bp("QQQ")
        bad.market_value = None                       # weight computation fails
        c.positions.append([bp("SPY"), bad])
        with pytest.raises(PositionReadError, match="could not be converted"):
            t.sync()
        assert state(t) == before

    def test_p09_reconcile_bad_row_changes_nothing(self):
        t, c = self._known()
        before = state(t)
        bad = bp("IWM")
        bad.market_value = None
        c.positions.append([bp("SPY"), bp("QQQ", 5.0, 2_000.0), bad])
        with pytest.raises(PositionReadError):
            t.reconcile()
        assert state(t) == before

    def test_p10_lock_not_held_during_broker_reads(self):
        t, c = self._known()
        c.accounts.append(acct())
        c.positions.extend([[bp("SPY")], [bp("SPY")]])
        t.sync()
        t.reconcile()
        assert c.lock_held_during_read and not any(c.lock_held_during_read)

    # ---- B1: unusable position symbols fail the read ----------------------

    BAD_SYMBOL_ROWS = {
        "missing": SimpleNamespace(qty=1.0, side="long", market_value=1.0,
                                   avg_entry_price=1.0, unrealized_pnl=0.0,
                                   unrealized_pnl_pct=0.0, current_price=1.0),
        "none": bp(None),
        "empty": bp(""),
        "whitespace-only": bp("   "),
        "tab-newline": bp("\t\n"),
        "int": bp(123),
        "bytes": bp(b"SPY"),
        "padded": bp(" SPY"),
        "trailing-newline": bp("SPY\n"),
    }

    @pytest.mark.parametrize("kind", sorted(BAD_SYMBOL_ROWS))
    def test_p11_warm_state_malformed_symbol_preserves_everything(self, kind):
        t, c = self._known()
        before = state(t)
        warned = set(t._unmanaged_warned)
        c.accounts.append(acct(equity=250_000.0, cash=1.0, buying_power=1.0))
        c.positions.append([bp("SPY", 1.0), self.BAD_SYMBOL_ROWS[kind]])
        with pytest.raises(PositionReadError, match="position row 1"):
            t.sync()
        assert state(t) == before                     # account, marks, holdings
        assert t._unmanaged_warned == warned

    def test_p12_mixed_rows_publish_no_part_of_the_view(self):
        """A valid NEW holding before the bad row is not published either;
        the account figures are not published; nothing is warned-once."""
        t, c = self._known()
        before = state(t)
        c.accounts.append(acct(equity=250_000.0))
        c.positions.append([bp("DOGEUSD", 3.0), bp("SPY", 1.0), bp("")])
        with pytest.raises(PositionReadError, match="blank"):
            t.sync()
        assert state(t) == before
        assert "DOGEUSD" not in t._unmanaged_warned
        # positive control: without the bad row the same read publishes
        c.accounts.append(acct(equity=250_000.0))
        c.positions.append([bp("DOGEUSD", 3.0), bp("SPY", 1.0)])
        t.sync()
        assert set(t._positions) == {"DOGEUSD", "SPY"} and t._equity == 250_000.0

    @pytest.mark.parametrize("kind", ["empty", "none", "whitespace-only"])
    def test_p13_cold_start_invalid_row_is_failure_not_empty_account(self, kind):
        c = StrictClient(accounts=[acct()], positions=[[self.BAD_SYMBOL_ROWS[kind]]])
        t = tracker_with(c)
        with pytest.raises(PositionReadError):
            t.sync()
        assert state(t) == (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, {})

    @pytest.mark.parametrize("warm", [True, False], ids=["warm", "cold"])
    def test_p14_reconcile_invalid_row_is_explicit_failure(self, warm):
        if warm:
            t, c = self._known()
        else:
            c = StrictClient()
            t = tracker_with(c)
        before = state(t)
        c.positions.append([bp("SPY"), bp("QQQ", 5.0, 2_000.0), bp("")])
        with pytest.raises(PositionReadError, match="blank"):
            t.reconcile()                             # no report, no removal
        assert state(t) == before

    @pytest.mark.parametrize("canon", [
        lambda s: (_ for _ in ()).throw(ValueError("mapper broke")),
        lambda s: None, lambda s: "", lambda s: " BTC/USD",
    ], ids=["raises", "none", "blank", "padded"])
    def test_p15_unusable_canonical_result_fails_the_read(self, canon):
        c = StrictClient(accounts=[acct()], positions=[[bp("SPY")]])
        t = PositionTracker(c, config=CONFIG, logger=MagicMock(), canonicalize=canon)
        with pytest.raises(PositionReadError, match="position row 0"):
            t.sync()
        assert state(t) == (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, {})

    def test_p16_valid_symbols_unchanged(self):
        """Positive control: configured, unmanaged and canonicalized symbols
        behave exactly as before; empty list remains success."""
        canon = {"BTCUSD": "BTC/USD"}.get
        c = StrictClient(accounts=[acct(), acct()],
                         positions=[[bp("BTCUSD", 2.0), bp("SPY"), bp("XYZ")], []])
        t = PositionTracker(c, config=CONFIG, logger=MagicMock(),
                            canonicalize=lambda s: canon(s, s))
        t.sync()
        assert set(t._positions) == {"BTC/USD", "SPY", "XYZ"}
        assert t._positions["BTC/USD"].broker_symbol == "BTCUSD"
        t.sync()
        assert t._positions == {}


# ===========================================================================
# 2. Tracker start(): reads before the stream
# ===========================================================================

class TestTrackerStart:
    def _creds(self, c):
        c._api_key, c._secret_key = "k", "s"
        return c

    def test_s01_failed_initial_read_starts_no_stream(self, monkeypatch):
        ws = []
        monkeypatch.setattr(PositionTracker, "_run_ws_with_reconnect",
                            lambda self: ws.append("ws"))
        c = self._creds(StrictClient(accounts=[acct()], positions=[None]))
        t = tracker_with(c)
        with pytest.raises(PositionReadError):
            t.start()
        assert t._ws_thread is None and ws == []

    def test_s02_successful_reads_precede_stream(self, monkeypatch):
        log = []
        done = threading.Event()
        monkeypatch.setattr(PositionTracker, "_run_ws_with_reconnect",
                            lambda self: (log.append("ws"), done.set()))
        c = self._creds(StrictClient(accounts=[acct()], positions=[[]], log=log))
        t = tracker_with(c)
        t.start()
        assert done.wait(2)
        t._ws_thread.join(2)
        assert log == ["account", "positions", "ws"]

    def test_s03_stop_racing_stream_start_never_runs_the_stream(self, monkeypatch):
        """stop() arriving after the stream is built but before it is
        published: the thread sees the stop under the lock and exits."""
        import alpaca.trading.stream as sdk_stream
        sdk = FakeSDK()
        holder = {}
        Stream = sdk.factory()

        class StopOnSubscribe(Stream):
            def subscribe_trade_updates(self, handler):
                super().subscribe_trade_updates(handler)
                holder["t"].stop()                    # stop lands before publication

        monkeypatch.setattr(sdk_stream, "TradingStream", StopOnSubscribe)
        c = self._creds(StrictClient())
        t = tracker_with(c)
        holder["t"] = t
        t._run_ws_with_reconnect()                    # synchronous, in this thread
        assert sdk.log == ["create", "subscribe"]     # no SDK run, no SDK stop
        assert t._ws_state == "stopped" and t._ws_stream is None


# ===========================================================================
# 2b. Stream start/stop handshake (B2) -- real worker thread, fake SDK
# ===========================================================================

class TestStreamHandshake:
    def _tracker(self, monkeypatch, sdk, *, logger=None, config=None, on_wait=None):
        import alpaca.trading.stream as sdk_stream
        monkeypatch.setattr(sdk_stream, "TradingStream", sdk.factory())
        c = creds(StrictClient(accounts=[acct()], positions=[[]]))
        t = PositionTracker(c, config=config or CONFIG,
                            logger=logger if logger is not None else MagicMock())
        c.tracker_ref = lambda: t
        sdk.tracker = t
        if on_wait is not None:
            t._ws_cond = ProgressCondition(t._lock, on_wait)
        return t

    @staticmethod
    def _quiescent(t):
        return (t._ws_state == "stopped" and not t._ws_thread.is_alive()
                and t._ws_loop is None and t._ws_task is None
                and t._ws_stream is None)

    def test_h01_stop_before_worker_creation(self, monkeypatch):
        sdk = FakeSDK()
        t = self._tracker(monkeypatch, sdk)
        t.sync()
        t.stop(timeout=5)                             # confirmed: nothing to wait for
        assert t._ws_thread is None and t._ws_state == "idle"
        assert sdk.log == [] and t._stop_event.is_set()

    def test_h02_stop_in_pre_run_interval_never_runs_the_sdk(self, monkeypatch):
        """THE REVIEWED INTERLEAVING, forced: 1. the worker is held in the
        pre-run interval (stream built, subscribed, published, stop check
        passed); 2. cleanup is requested and is in progress; 3. the worker
        is released; 4. no SDK run ever begins, and cleanup completes only
        after the worker is gone."""
        seq = []
        sdk = FakeSDK()
        gate = GateLogger(seq)
        progress = threading.Event()
        t = self._tracker(monkeypatch, sdk, logger=gate, on_wait=progress.set)
        t.start()
        assert gate.reached.wait(10)                                  # 1
        assert t._ws_stream is not None and t._ws_state == "starting"

        def cleanup():
            seq.append("cleanup-requested")
            try:
                t.stop(timeout=10)
                return t._ws_thread.is_alive()
            finally:
                seq.append("cleanup-returned")
                progress.set()
        th, out = run_in_thread(cleanup)
        assert t._stop_event.wait(10) and progress.wait(10)           # 2
        assert "cleanup-returned" not in seq                         # still confirming
        gate.release.set()                                            # 3
        th.join(15)
        assert not th.is_alive()
        assert out == {"result": "complete", "value": False}          # 4
        assert "sdk-run" not in sdk.log and "sdk-stop" not in sdk.log
        assert seq.index("worker-released") < seq.index("cleanup-returned")
        assert self._quiescent(t)

    def test_h03_stop_racing_sdk_loop_initialization(self, monkeypatch):
        """The tracker loop EXISTS and is running but admission has not
        happened: a stop requested here is honoured by admission."""
        sdk = FakeSDK()
        progress = threading.Event()
        t = self._tracker(monkeypatch, sdk, on_wait=progress.set)
        loop_up, open_gate = threading.Event(), threading.Event()
        real_drive = PositionTracker._drive_stream

        async def gated_drive(self, stream):
            loop_up.set()
            await asyncio.get_running_loop().run_in_executor(None, open_gate.wait, 10)
            return await real_drive(self, stream)
        monkeypatch.setattr(PositionTracker, "_drive_stream", gated_drive)
        t.start()
        assert loop_up.wait(10) and t._ws_loop is None                 # loop up, not admitted
        th, out = run_in_thread(lambda: t.stop(timeout=10))
        assert progress.wait(10)                                       # stop is confirming
        open_gate.set()
        th.join(15)
        assert out["result"] == "complete"
        assert "sdk-run" not in sdk.log
        assert self._quiescent(t)

    def test_h04_successful_start_then_stop(self, monkeypatch):
        sdk = FakeSDK()
        t = self._tracker(monkeypatch, sdk)
        t.start()
        assert sdk.run_entered.wait(10)
        assert t._ws_state == "running" and t._ws_loop is not None
        assert sdk.lock_held_in_run == [False]        # tracker lock NOT held across the run
        t.stop(timeout=10)
        assert self._quiescent(t)
        assert sdk.log == ["create", "subscribe", "sdk-run", "sdk-cancelled", "close"]

    def test_h05_stop_during_sdk_initialization(self, monkeypatch):
        """Admitted, but the SDK is still initializing (its own loop
        reference set, connection pending): cancellation contains it."""
        sdk = FakeSDK()
        connecting = threading.Event()
        Stream = sdk.factory()

        class Connecting(Stream):
            async def _run_forever(self):
                self._loop = asyncio.get_running_loop()
                sdk.log.append("sdk-run")
                connecting.set()
                try:
                    await asyncio.get_running_loop().create_future()   # _connect() pending
                except asyncio.CancelledError:
                    sdk.log.append("sdk-cancelled-while-connecting")
                    raise
        import alpaca.trading.stream as sdk_stream
        t = self._tracker(monkeypatch, sdk)
        monkeypatch.setattr(sdk_stream, "TradingStream", Connecting)
        t.start()
        assert connecting.wait(10)
        t.stop(timeout=10)
        assert self._quiescent(t)
        assert sdk.log[-2:] == ["sdk-cancelled-while-connecting", "close"]

    def test_h06_repeated_stop(self, monkeypatch):
        sdk = FakeSDK()
        t = self._tracker(monkeypatch, sdk)
        t.start()
        assert sdk.run_entered.wait(10)
        t.stop(timeout=10)
        log = list(sdk.log)
        t.stop(timeout=1)
        t.stop(timeout=1)
        assert self._quiescent(t) and sdk.log == log  # no further SDK effect

    def test_h07_run_failure_gives_up_and_is_confirmed(self, monkeypatch):
        sdk = FakeSDK(mode="fail")
        cfg = {"broker": dict(CONFIG["broker"], reconnect_max_attempts=1)}
        t = self._tracker(monkeypatch, sdk, config=cfg)
        t.start()
        t._ws_thread.join(10)
        assert self._quiescent(t)
        assert sdk.log == ["create", "subscribe", "sdk-run", "close"]
        t.stop(timeout=1)                                     # already stopped: confirmed

    def test_h07b_run_failure_then_stop_during_backoff(self, monkeypatch):
        sdk = FakeSDK(mode="fail")
        cfg = {"broker": dict(CONFIG["broker"], reconnect_max_attempts=5,
                              reconnect_base_delay_seconds=3600.0)}
        t = self._tracker(monkeypatch, sdk, config=cfg)
        t.start()
        assert sdk.run_entered.wait(10)
        t.stop(timeout=10)                                    # wakes the backoff wait
        assert self._quiescent(t)
        assert sdk.log.count("sdk-run") == 1

    def test_h08_stop_timeout_is_reported_not_claimed(self, monkeypatch):
        sdk = FakeSDK(mode="ignore-cancel")
        t = self._tracker(monkeypatch, sdk)
        t.start()
        assert sdk.run_entered.wait(10)
        with pytest.raises(TrackerStopError, match="not confirmed stopped"):
            t.stop(timeout=0.2)
        assert t._ws_thread.is_alive() and t._ws_state == "running"
        sdk.hold.set()                                        # SDK finally lets go
        t.stop(timeout=10)                                    # re-check now confirms
        assert self._quiescent(t)
        assert sdk.log.count("sdk-run") == 1                  # stop still blocks re-admission

    def test_h09_stop_delivery_failure_is_not_swallowed(self, monkeypatch):
        sdk = FakeSDK()
        t = self._tracker(monkeypatch, sdk)
        t.start()
        assert sdk.run_entered.wait(10)
        real_loop = t._ws_loop

        class Refusing:
            def call_soon_threadsafe(self, *a):
                raise RuntimeError("loop refused the stop")
        with t._lock:
            t._ws_loop = Refusing()
        with pytest.raises(TrackerStopError) as ei:
            t.stop(timeout=0.2)
        assert isinstance(ei.value.__cause__, RuntimeError)
        assert t._ws_thread.is_alive() and "sdk-cancelled" not in sdk.log
        with t._lock:
            t._ws_loop = real_loop
        t.stop(timeout=10)
        assert self._quiescent(t)

    def test_h10_stop_from_the_worker_thread_refuses_to_claim(self, monkeypatch):
        sdk = FakeSDK()
        t = self._tracker(monkeypatch, sdk)
        seen = {}
        Stream = sdk.factory()

        class StopFromInside(Stream):
            async def _run_forever(self):
                try:
                    t.stop(timeout=1)
                except TrackerStopError as exc:
                    seen["err"] = exc
                await super()._run_forever()          # cancel already queued
        import alpaca.trading.stream as sdk_stream
        monkeypatch.setattr(sdk_stream, "TradingStream", StopFromInside)
        t.start()
        t._ws_thread.join(10)
        assert "worker thread" in str(seen["err"])
        assert self._quiescent(t)
        t.stop(timeout=1)


# ===========================================================================
# 2c. Start reservation / stop linearization / restart / P2 hook -- real
#     tracker, fake SDK, a client that can hold start() inside its sync
# ===========================================================================

class BlockingSyncClient(StrictClient):
    """StrictClient whose get_positions can HOLD the caller (start()'s
    required sync) until `release` is set; `entered` reports arrival."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.block = False
        self.entered = threading.Event()
        self.release = threading.Event()

    def get_positions(self):
        if self.block:
            self.entered.set()
            assert self.release.wait(30), "sync never released"
        return super().get_positions()


class SpyThreads:
    """Wraps `PositionTracker._new_ws_thread` on one instance: records every
    thread built, and may run `before_return` (outside the tracker lock)."""

    def __init__(self, tracker, before_return=None, thread_cls=None):
        self.built = []
        real = tracker._new_ws_thread

        def build():
            th = (real() if thread_cls is None else
                  thread_cls(target=tracker._run_ws_with_reconnect, daemon=True))
            self.built.append(th)
            if before_return is not None:
                before_return()
            return th
        tracker._new_ws_thread = build


class TestStartAdmission:
    def _tracker(self, monkeypatch, sdk, client=None):
        import alpaca.trading.stream as sdk_stream
        monkeypatch.setattr(sdk_stream, "TradingStream", sdk.factory())
        c = client if client is not None else StrictClient(
            accounts=[acct()], positions=[[]])
        creds(c)
        t = PositionTracker(c, config=CONFIG, logger=MagicMock())
        c.tracker_ref = lambda: t
        sdk.tracker = t
        return t, c

    @staticmethod
    def _no_worker(t, sdk):
        return (t._ws_thread is None and t._ws_state == "idle"
                and not t._ws_start_inflight and sdk.log == [])

    def test_a01_stop_during_start_rest_sync_launches_nothing(self, monkeypatch):
        sdk = FakeSDK()
        c = BlockingSyncClient(accounts=[acct()], positions=[[]])
        t, _ = self._tracker(monkeypatch, sdk, c)
        spy = SpyThreads(t)
        c.block = True
        th, out = run_in_thread(t.start)
        assert c.entered.wait(10)                     # start() is INSIDE its sync
        assert t._ws_start_inflight is True
        t.stop(timeout=5)                             # stop wins: confirmed, no worker
        assert t._stop_event.is_set()
        c.release.set()
        th.join(10)
        assert isinstance(out["result"], TrackerStartError)
        assert "stop() was recorded while start() was in progress" in str(out["result"])
        assert all(b.ident is None for b in spy.built)   # built maybe, never started
        assert self._no_worker(t, sdk) and t._stop_event.is_set()   # stop not erased

    def test_a02_stop_after_reservation_before_thread_start(self, monkeypatch):
        sdk = FakeSDK()
        t, _ = self._tracker(monkeypatch, sdk)
        confirmed = []
        spy = SpyThreads(t, before_return=lambda: (t.stop(timeout=5),
                                                   confirmed.append(True)))
        with pytest.raises(TrackerStartError, match="no WebSocket worker was launched"):
            t.start()
        assert confirmed == [True]                    # the stop returned confirmed
        assert len(spy.built) == 1 and spy.built[0].ident is None   # never started
        assert self._no_worker(t, sdk) and t._stop_event.is_set()
        t.stop(timeout=1)                             # still confirmed; nothing joined

    def test_a03_concurrent_starts_create_one_worker(self, monkeypatch):
        sdk = FakeSDK()
        c = BlockingSyncClient(accounts=[acct()], positions=[[]])
        t, _ = self._tracker(monkeypatch, sdk, c)
        spy = SpyThreads(t)
        c.block = True
        th, out = run_in_thread(t.start)
        assert c.entered.wait(10)                     # first start holds the reservation
        with pytest.raises(TrackerStartError, match="another start"):
            t.start()                                 # second start refused, reads nothing
        assert c.log == ["account"]                   # only the first start's read so far
        c.release.set()
        th.join(10)
        assert out["result"] == "complete"
        assert sdk.run_entered.wait(10)
        worker = t._ws_thread
        with pytest.raises(TrackerStartError, match="already launched"):
            t.start()                                 # a third start is refused too
        assert t._ws_thread is worker and len(spy.built) == 1
        assert sdk.log.count("create") == 1 and sdk.log.count("sdk-run") == 1
        t.stop(timeout=10)
        assert not worker.is_alive() and t._ws_state == "stopped"

    def test_a04_thread_start_failure_is_explicit_and_unpublished(self, monkeypatch):
        sdk = FakeSDK()
        t, _ = self._tracker(monkeypatch, sdk)

        class NoThread(threading.Thread):
            def start(self):
                raise RuntimeError("can't start new thread")
        spy = SpyThreads(t, thread_cls=NoThread)
        with pytest.raises(TrackerStartError, match="could not be started") as ei:
            t.start()
        assert isinstance(ei.value.__cause__, RuntimeError)
        assert len(spy.built) == 1 and spy.built[0].ident is None
        assert self._no_worker(t, sdk)                # unpublished; nothing to join
        t.stop(timeout=1)                             # confirmed without joining it

    def test_a05_restart_after_recorded_stop_is_refused(self, monkeypatch):
        sdk = FakeSDK()
        t, c = self._tracker(monkeypatch, sdk)
        t.start()
        assert sdk.run_entered.wait(10)
        worker = t._ws_thread
        t.stop(timeout=10)
        reads = list(c.log)
        with pytest.raises(TrackerStartError, match="same-instance restart is not supported"):
            t.start()
        assert c.log == reads                         # refused before any read
        assert t._ws_thread is worker and t._ws_state == "stopped"
        assert sdk.log.count("create") == 1 and sdk.log.count("sdk-run") == 1
        assert t._stop_event.is_set()                 # never cleared

    def test_a05b_stop_before_any_start_then_start_is_refused(self, monkeypatch):
        sdk = FakeSDK()
        t, c = self._tracker(monkeypatch, sdk)
        t.stop(timeout=1)
        with pytest.raises(TrackerStartError, match="a stop has been recorded"):
            t.start()
        assert c.log == [] and self._no_worker(t, sdk)

    @pytest.mark.parametrize("variant", ["missing", "not-coroutine", "unimportable"])
    def test_a06_missing_sdk_hook_refuses_start(self, monkeypatch, variant):
        sdk = FakeSDK()
        t, c = self._tracker(monkeypatch, sdk)
        import alpaca.trading.stream as sdk_stream
        if variant == "missing":
            class NoHook:
                def __init__(self, **k):
                    sdk.log.append("create")
            monkeypatch.setattr(sdk_stream, "TradingStream", NoHook)
        elif variant == "not-coroutine":
            class SyncHook:
                def __init__(self, **k):
                    sdk.log.append("create")

                def _run_forever(self):
                    sdk.log.append("sdk-run")
            monkeypatch.setattr(sdk_stream, "TradingStream", SyncHook)
        else:
            monkeypatch.setitem(sys.modules, "alpaca.trading.stream", None)
        spy = SpyThreads(t)
        with pytest.raises(TrackerStartError, match="refusing start") as ei:
            t.start()
        assert "one-time REST sync does not substitute" in str(ei.value)
        assert c.log == ["account", "positions"]      # the required sync ran first
        assert spy.built == [] and self._no_worker(t, sdk)
        t.stop(timeout=1)

    def test_a07_successful_start_stop_control(self, monkeypatch):
        sdk = FakeSDK()
        t, c = self._tracker(monkeypatch, sdk)
        spy = SpyThreads(t)
        t.start()
        assert t._ws_start_inflight is False and len(spy.built) == 1
        assert sdk.run_entered.wait(10) and t._ws_state == "running"
        t.stop(timeout=10)
        assert t._ws_state == "stopped" and not t._ws_thread.is_alive()
        assert sdk.log == ["create", "subscribe", "sdk-run", "sdk-cancelled", "close"]


# ===========================================================================
# 3. Orchestrator startup with the REAL tracker
# ===========================================================================

@pytest.fixture()
def orchestrator(base_config):  # noqa: F811
    from core.orchestrator import Orchestrator
    return Orchestrator(config=base_config, session_id="f12-position-startup")


class _Startup:
    """Real `_startup` / `_startup_components` / `PositionTracker`; patched
    components, bootstrap and SDK stream (a strict `FakeSDK`). `restore`
    may be an exception (raised by `_restore_snapshot`) or a callable."""

    def __init__(self, orch, positions, *, restore_error=None, sdk=None,
                 trade_logger=None, on_wait=None, runtime=None):
        self.orch = orch
        self.log = []
        self.positions = positions
        self.restore_error = restore_error
        # A supplied runtime replaces the default double (the P1
        # process-boundary child supplies a double whose close() closes a
        # REAL journal session in tmp).
        self.runtime = runtime if runtime is not None else _safe_runtime_double()
        self.sdk = sdk if sdk is not None else FakeSDK()
        self.trade_logger = trade_logger
        self.on_wait = on_wait

    @property
    def ws(self):
        """One entry per SDK run actually entered."""
        return ["ws"] * self.sdk.log.count("sdk-run")

    def __enter__(self):
        self.stack = ExitStack()
        p = self.stack.enter_context
        mc = p(patch("core.alpaca_client.AlpacaClient"))
        mpath = p(patch("core.orchestrator.Path"))
        for target in ("core.market_data.MarketData", "core.feature_engineering.FeatureEngineer",
                       "core.risk_manager.RiskManager", "core.risk_manager.CircuitBreaker",
                       "core.order_executor.OrderExecutor", "core.alerts.AlertManager",
                       "core.dashboard.TerminalDashboard"):
            p(patch(target))
        strat = p(patch("core.regime_strategies.RegimeStrategy"))
        p(patch.object(self.orch, "_load_or_train_hmm", return_value=MagicMock()))
        if self.restore_error is not None:
            p(patch.object(self.orch, "_restore_snapshot", side_effect=self.restore_error))
        else:
            p(patch.object(self.orch, "_restore_snapshot"))
        p(patch("core.orchestrator.bootstrap_mutation_runtime", return_value=self.runtime))
        p(patch("alpaca.trading.stream.TradingStream", self.sdk.factory()))
        if self.trade_logger is not None:
            p(patch.object(self.orch, "_trade_logger", self.trade_logger))
        if self.on_wait is not None:
            real_start = PositionTracker.start
            on_wait = self.on_wait

            def start(tr):
                tr._ws_cond = ProgressCondition(tr._lock, on_wait)
                return real_start(tr)
            p(patch.object(PositionTracker, "start", start))
        mpath.return_value.exists.return_value = False
        strat.return_value.initialize = MagicMock()
        client = mc.return_value
        client.is_paper = True
        client._api_key, client._secret_key = "k", "s"
        client._rate_limit = MagicMock()
        positions = list(self.positions)

        def get_account():
            self.log.append("account")
            return acct()

        def get_positions():
            self.log.append("positions")
            v = positions.pop(0) if len(positions) > 1 else positions[0]
            if isinstance(v, BaseException):
                raise v
            return v
        client.get_account.side_effect = get_account
        client.get_positions.side_effect = get_positions
        return self

    def __exit__(self, *exc):
        orch = self.orch
        try:
            if getattr(orch, "tracker", None) is not None:
                orch.tracker.stop(timeout=10)       # raises unless confirmed
            orch._stop_risk_worker()
        finally:
            self.stack.close()
        return False


class TestStartupOrdering:
    def test_o01_successful_reads_then_stream_then_online(self, orchestrator):
        orchestrator._dry_run = True
        with _Startup(orchestrator, [[bp("SPY")]]) as s:
            orchestrator._startup()
            assert s.sdk.run_entered.wait(10)
            first = s.log[:5]
            assert first == ["account", "positions",      # sync
                             "positions",                 # reconcile
                             "account", "positions"]      # start()'s own required sync
            assert s.ws == ["ws"]
            assert orchestrator._components_initialized is True
            assert set(orchestrator.tracker._positions) == {"SPY"}

    def test_o02_genuine_empty_account_starts(self, orchestrator):
        orchestrator._dry_run = True
        with _Startup(orchestrator, [[]]) as s:
            orchestrator._startup()
            assert s.sdk.run_entered.wait(10)
            assert orchestrator._components_initialized is True
            assert orchestrator.tracker._positions == {} and s.ws == ["ws"]

    @pytest.mark.parametrize("positions", [
        [PositionsReadError("positions response is NoneType, not a list")],
        [None],
        [[bp("SPY")], ConnectionError("reconcile read failed")],     # sync ok, reconcile fails
    ], ids=["sync-sdk-malformed", "sync-non-list", "reconcile-fails"])
    def test_o03_cold_start_read_failure_aborts_before_stream(self, orchestrator, positions):
        orchestrator._dry_run = True
        with _Startup(orchestrator, positions) as s:
            with pytest.raises(PositionReadError):
                orchestrator._startup()
            t = orchestrator.tracker
            assert s.ws == [] and t._ws_thread is None          # no stream ever started
            assert orchestrator._components_initialized is False
            assert t._stop_event.is_set()                       # tracker stopped by the guard
            assert orchestrator._mutation_runtime is None       # runtime released
            s.runtime.close.assert_called()             # release proves the worker was quiescent

    def test_o04_failure_after_stream_start_stops_tracker_and_releases(self, orchestrator):
        orchestrator._dry_run = True
        with _Startup(orchestrator, [[bp("SPY")]],
                      restore_error=RuntimeError("restore failed")) as s:
            with pytest.raises(RuntimeError, match="restore failed"):
                orchestrator._startup()
            t = orchestrator.tracker
            assert t._ws_thread is not None                     # the stream had started
            # CONFIRMED quiescent when _startup raised -- no join needed here
            assert not t._ws_thread.is_alive() and t._ws_state == "stopped"
            assert t._stop_event.is_set()                       # ...and was stopped
            assert orchestrator._mutation_runtime is None
            assert orchestrator._components_initialized is False
            if "sdk-run" in s.sdk.log:                          # ran, then was contained
                assert s.sdk.log[-2:] == ["sdk-cancelled", "close"]

    def test_o05_tracker_stop_failure_does_not_mask_cause(self, orchestrator, monkeypatch):
        """Owner P1: a tracker stop that keeps FAILING leaves cleanup
        incomplete -- bounded attempts, then a terminal hold with the
        runtime retained -- and the original cause is still raised."""
        import core.orchestrator as orch_mod
        monkeypatch.setattr(orch_mod, "STARTUP_TRACKER_STOP_ATTEMPTS", 3)
        orchestrator._dry_run = True
        with _Startup(orchestrator, [None]) as s:
            with patch.object(PositionTracker, "stop",
                              side_effect=RuntimeError("stop broke")) as stop:
                with pytest.raises(PositionReadError):
                    orchestrator._startup()
            assert stop.call_count == 3                          # bounded
            assert orchestrator._mutation_runtime is s.runtime   # retained
            s.runtime.close.assert_not_called()
            assert orchestrator.cleanup_confirmed() is False
            hold = orchestrator.operator_hold_report()
            assert hold["reason"] == "startup_tracker_stop_unconfirmed"
            assert [a["outcome"] for a in hold["tracker_stop"]["attempts"]] == \
                ["RuntimeError: stop broke"] * 3

    def test_o06_read_success_grants_no_authority(self):
        """Structural: the tracker reads are bare statements in
        _startup_components; their results are not consumed by any gate."""
        import ast
        import pathlib
        src = pathlib.Path(__file__).resolve().parents[1] / "core" / "orchestrator.py"
        tree = ast.parse(src.read_text())
        fn = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)
                  and n.name == "_startup_components")
        stmts = [ast.unparse(s) for s in fn.body]
        i_sync = stmts.index("self.tracker.sync()")
        assert stmts[i_sync:i_sync + 3] == ["self.tracker.sync()",
                                            "self.tracker.reconcile()",
                                            "self.tracker.start()"]

    # ---- B1 through the real startup path ----------------------------------

    @pytest.mark.parametrize("positions", [
        [[bp("SPY"), bp("")]],                                       # first sync
        [[bp("SPY")], [bp("SPY"), bp("   ")]],                       # reconcile
        [[bp("SPY")], [bp("SPY")], [bp(None), bp("SPY")]],           # start()'s sync
    ], ids=["sync-blank-symbol", "reconcile-whitespace-symbol", "start-sync-none-symbol"])
    def test_o07_invalid_symbol_row_aborts_before_stream(self, orchestrator, positions):
        orchestrator._dry_run = True
        with _Startup(orchestrator, positions) as s:
            with pytest.raises(PositionReadError, match="position row"):
                orchestrator._startup()
            t = orchestrator.tracker
            assert s.ws == [] and t._ws_thread is None and s.sdk.log == []
            assert orchestrator._components_initialized is False
            assert t._stop_event.is_set()                       # tracker stopped by the guard
            assert orchestrator._mutation_runtime is None       # runtime released
            s.runtime.close.assert_called()

    def test_o08_failed_startup_while_worker_in_pre_run_interval(self, orchestrator):
        """The reviewed trace through the REAL startup guard: the stream
        worker is held in its pre-run interval when a later startup step
        fails. Cleanup must not complete while the worker can still enter
        the SDK, and the SDK must never run."""
        orchestrator._dry_run = True
        seq = []
        gate = GateLogger(seq)

        def restore():
            assert gate.reached.wait(10)                  # worker is in the interval
            seq.append("startup-step-fails")
            raise RuntimeError("restore failed")

        def on_wait():                                     # cleanup is confirming
            seq.append("cleanup-confirming")
            gate.release.set()
        with _Startup(orchestrator, [[bp("SPY")]], restore_error=restore,
                      trade_logger=gate, on_wait=on_wait) as s:
            with pytest.raises(RuntimeError, match="restore failed"):
                orchestrator._startup()
            seq.append("startup-cleanup-returned")
            t = orchestrator.tracker
            assert not t._ws_thread.is_alive() and t._ws_state == "stopped"
            assert "sdk-run" not in s.sdk.log and "sdk-stop" not in s.sdk.log
            assert seq == ["worker-at-pre-run", "startup-step-fails",
                           "cleanup-confirming", "worker-released",
                           "startup-cleanup-returned"]
            assert orchestrator._mutation_runtime is None

    # ---- owner P2 / P1 through the real startup path ------------------------

    def test_o09_missing_sdk_hook_refuses_startup(self, orchestrator):
        """P2: no supported stream mechanism -> startup refused explicitly
        (no REST-only success). Nothing was launched, so the tracker stop is
        confirmed and the existing release runs."""
        orchestrator._dry_run = True

        class NoHook:
            def __init__(self, **k):
                raise AssertionError("must not be constructed")
        with _Startup(orchestrator, [[bp("SPY")]]) as s:
            with patch("alpaca.trading.stream.TradingStream", NoHook):
                with pytest.raises(TrackerStartError, match="refusing start"):
                    orchestrator._startup()
            t = orchestrator.tracker
            assert t._ws_thread is None and s.sdk.log == []
            assert orchestrator._components_initialized is False
            assert t._stop_event.is_set()
            assert orchestrator._mutation_runtime is None
            s.runtime.close.assert_called()
            assert orchestrator.operator_hold_report() is None
            assert orchestrator.cleanup_confirmed() is True

    def test_o10_cancellation_resistant_worker_holds_ownership(self, orchestrator, monkeypatch):
        """P1 through the REAL startup guard and the REAL tracker: the stream
        worker swallows cancellation, a later startup step fails, and every
        bounded stop attempt times out. Cleanup stays incomplete: hold
        latched, runtime retained, admission closed, cleanup_confirmed False.
        When the worker later terminates, the hold is NOT released."""
        import core.orchestrator as orch_mod
        from core.orchestrator import ShutdownState
        monkeypatch.setattr(orch_mod, "STARTUP_TRACKER_STOP_ATTEMPTS", 3)
        monkeypatch.setattr(orch_mod, "STARTUP_TRACKER_STOP_ATTEMPT_SECONDS", 0.2)
        monkeypatch.setattr(orch_mod, "STARTUP_TRACKER_STOP_BUDGET_SECONDS", 30.0)
        orchestrator._dry_run = True
        sdk = FakeSDK(mode="ignore-cancel")

        def restore():
            assert sdk.run_entered.wait(10)              # the SDK run is live
            raise RuntimeError("restore failed")
        with _Startup(orchestrator, [[bp("SPY")]], restore_error=restore, sdk=sdk) as s:
            with pytest.raises(RuntimeError, match="restore failed"):
                orchestrator._startup()
            t = orchestrator.tracker
            assert t._ws_thread.is_alive() and t._ws_state == "running"
            hold = orchestrator.operator_hold_report()
            assert hold["reason"] == "startup_tracker_stop_unconfirmed"
            attempts = hold["tracker_stop"]["attempts"]
            assert [a["timeout_seconds"] for a in attempts] == [0.2, 0.2, 0.2]
            assert all("TrackerStopError" in a["outcome"]
                       and "not confirmed stopped within 0.2s" in a["outcome"]
                       for a in attempts)
            assert hold["tracker_stop"]["confirmed"] is False
            assert hold["runtime_owned"] is True and hold["runtime_retained"] is True
            assert hold["risk_worker_quiescent"] is True
            assert orchestrator._mutation_runtime is s.runtime
            s.runtime.close.assert_not_called()
            assert orchestrator._shutdown_requested is True
            assert orchestrator.shutdown_state is ShutdownState.OPERATOR_HOLD
            assert orchestrator.cleanup_confirmed() is False
            # LATE COMPLETION: the SDK lets go; the tracker now confirms...
            sdk.hold.set()
            t.stop(timeout=10)
            assert not t._ws_thread.is_alive() and t._ws_state == "stopped"
            # ...but the terminal hold is NOT released by it.
            assert orchestrator.shutdown() is ShutdownState.OPERATOR_HOLD
            assert orchestrator.cleanup_confirmed() is False
            assert orchestrator._mutation_runtime is s.runtime
            s.runtime.close.assert_not_called()
            assert "sdk-run" in sdk.log and sdk.log.count("sdk-run") == 1

    @pytest.mark.parametrize("resistant", [True, False], ids=["unconfirmed", "confirmed-control"])
    def test_o11_process_boundary_pid_marker(self, orchestrator, monkeypatch, tmp_path, resistant):
        """The real `main.run_live_process` -> `run_live` -> `_startup`. An
        unconfirmed tracker stop sends `run_live` into the terminal hold
        wait (stubbed here to record and park, since the real one never
        returns) with runtime and PID marker retained; `run_live_process`
        neither returns nor raises, so the marker is never released.
        Control: a confirmed stop releases both, as before."""
        import main
        import core.orchestrator as orch_mod
        monkeypatch.setattr(orch_mod, "STARTUP_TRACKER_STOP_ATTEMPTS", 2)
        monkeypatch.setattr(orch_mod, "STARTUP_TRACKER_STOP_ATTEMPT_SECONDS", 0.2)
        sdk = FakeSDK(mode="ignore-cancel" if resistant else "block")
        pid = tmp_path / "regime-trader.pid"
        main.write_pid_file(str(pid))
        seen = {}
        reached = threading.Event()

        def hold_wait():
            seen["pid_present"] = pid.exists()
            seen["runtime_owned"] = orchestrator._mutation_runtime is not None
            seen["cleanup_confirmed"] = orchestrator.cleanup_confirmed()
            reached.set()
            _NEVER_SET.wait()                    # parked, as the real wait
        monkeypatch.setattr(orchestrator, "_operator_hold_wait", hold_wait)

        def restore():
            assert sdk.run_entered.wait(10)
            raise RuntimeError("restore failed")
        with _Startup(orchestrator, [[bp("SPY")]], restore_error=restore, sdk=sdk) as s:
            def run():
                main.run_live_process(orchestrator, dry_run=True,
                                      show_dashboard=False, pid_file=str(pid))
            if resistant:
                t, box, deadline_hit = _run_live_process_parked(run, reached)
                assert not deadline_hit, ("hold wait not reached", box)
                assert box == {} and t.is_alive(), box
            else:
                with pytest.raises(RuntimeError):
                    run()
            if resistant:
                assert seen == {"pid_present": True, "runtime_owned": True,
                                "cleanup_confirmed": False}
                assert pid.exists()                       # main retained it too
                assert orchestrator._mutation_runtime is s.runtime
                s.runtime.close.assert_not_called()
                sdk.hold.set()                            # let the fake worker end
            else:
                assert seen == {}                         # no hold entered
                assert not pid.exists()                   # released as before
                assert orchestrator._mutation_runtime is None
                assert orchestrator.cleanup_confirmed() is True

    def test_o12_bounded_attempts_share_one_budget(self):
        """Attempt timeouts are cut by ONE budget fixed at the first attempt
        (never reset), and the attempts stop when it is spent; a confirmed
        attempt ends them; an interrupt is recorded, not propagated."""
        import core.orchestrator as orch_mod
        from core.orchestrator import Orchestrator
        clock = {"now": 1000.0}
        calls = []

        class Tracker:
            def __init__(self, confirm_on=None, interrupt=False):
                self.confirm_on, self.interrupt = confirm_on, interrupt

            def stop(self, timeout):
                calls.append(timeout)
                clock["now"] += timeout               # a full bounded wait elapsed
                if self.interrupt:
                    raise KeyboardInterrupt()
                if len(calls) == self.confirm_on:
                    return
                raise TrackerStopError("not confirmed stopped within %.1fs" % timeout)
        fake_time = SimpleNamespace(monotonic=lambda: clock["now"])
        orc = object.__new__(Orchestrator)
        with patch.object(orch_mod, "time", fake_time), \
                patch.object(orch_mod, "STARTUP_TRACKER_STOP_ATTEMPTS", 5), \
                patch.object(orch_mod, "STARTUP_TRACKER_STOP_ATTEMPT_SECONDS", 10.0), \
                patch.object(orch_mod, "STARTUP_TRACKER_STOP_BUDGET_SECONDS", 25.0):
            orc.tracker = Tracker()
            r = orc._stop_tracker_on_failed_start()
            assert calls == [10.0, 10.0, 5.0] and r["confirmed"] is False
            assert r["budget_seconds"] == 25.0 and len(r["attempts"]) == 3
            calls.clear()
            orc.tracker = Tracker(confirm_on=2)
            r = orc._stop_tracker_on_failed_start()
            assert calls == [10.0, 10.0] and r["confirmed"] is True
            assert [a["outcome"] for a in r["attempts"]][-1] == "confirmed"
            calls.clear()
            orc.tracker = Tracker(interrupt=True)
            r = orc._stop_tracker_on_failed_start()
            assert calls == [10.0] and r["confirmed"] is False
            assert r["attempts"][0]["outcome"] == "interrupted: KeyboardInterrupt"
            orc.tracker = None
            assert orc._stop_tracker_on_failed_start()["confirmed"] is True


# ===========================================================================
# 4. P1 hold entry under interruption: the PROCESS stays held.
#
#    Origin: the independent offline execution
#    (F12-S3-independent-offline-test-execution-20261202-01,
#    independent-tests/test_s3_lifecycle_additional.py::_interrupted_hold_case,
#    nodes test_request_shutdown_interrupt_still_enters_terminal_hold and
#    test_operator_hold_entry_interrupt_still_enters_terminal_hold). The
#    injection points and timing are preserved (a BaseException raised by
#    `request_shutdown` / `_enter_operator_hold` during the P1 transition,
#    through the real `main.run_live_process` -> `run_live` -> `_startup`
#    with a cancellation-resistant worker, 1 attempt of 0.05 s). The
#    EXPECTATION is corrected: those tests required the injected
#    interruption to ESCAPE `main.run_live_process` (with the startup
#    failure as its context). Under owner P1 that is a violation -- the
#    escape ends the process and the OS drops the journal lock; a PID marker
#    naming a dead process is stale, not owned. The process must instead
#    stay parked in the terminal hold (H-5: on the terminal-hold path the
#    hold takes priority over re-raising).
#
#    Two layers:
#      * in-process (TestP1HoldEntryInterruption): the hold wait is
#        instrumented to snapshot the state at entry and then unwind with a
#        test-only sentinel; the exception that leaves `run_live_process`
#        must be that sentinel -- never the injected interruption;
#      * process boundary (TestP1ProcessOwnership): a child process runs the
#        REAL, never-returning hold wait while owning a REAL journal session
#        (exclusive `flock`, released only through the runtime's close()) and
#        a real PID marker in tmp; an independent subprocess
#        probes the lock and `main.check_running_instance` probes the PID
#        while the child is parked; the test then tears down ONLY the
#        child's own process group and records the cleanup evidence.
# ===========================================================================

class _HoldInterrupt(BaseException):
    pass


#: Never set. The instrumented in-process hold wait parks its (daemon)
#: thread on it after recording the state: under H-5 nothing that leaves
#: the hold wait can unwind `run_live` (it is recorded and the wait is
#: re-entered), so -- like `test_d8a_process_lifecycle::TestHoldKeepsPriority`
#: -- the in-process tests leave the owner thread parked. The
#: process-boundary tests use the real wait.
_NEVER_SET = threading.Event()


def _run_live_process_parked(target, reached, timeout=30):
    """Run `target` (a `main.run_live_process` call) on a daemon thread and
    wait until the instrumented hold wait was reached. Returns the thread,
    a box that records a return or an escape (either is a failure), and
    whether the bounded wait expired (never counted as a pass)."""
    box = {}

    def runner():
        try:
            target()
            box["returned"] = True
        except BaseException as exc:            # an ESCAPE is the failure
            box["escaped"] = type(exc).__name__
    t = threading.Thread(target=runner, name="p1-run-live", daemon=True)
    t.start()
    deadline_hit = not reached.wait(timeout)
    return t, box, deadline_hit


_SEAM_TARGETS = {
    "request_shutdown": "request_shutdown",                 # independent seam
    "operator_hold_entry": "_enter_operator_hold",          # independent seam
    "admission_closure": "_close_ordinary_admission_step1",  # added seam
    "risk_worker_containment": "_stop_risk_worker",          # added seam
}
#: Seam name -> the obligation it interrupts in the hold record.
_SEAM_OBLIGATION = {"request_shutdown": "request_shutdown",
                    "operator_hold_entry": "hold_entry_report",
                    "admission_closure": "admission_closure",
                    "risk_worker_containment": "risk_worker_containment"}
_OBLIGATION_ORDER = ("request_shutdown", "admission_closure",
                     "risk_worker_containment", "hold_entry_report")


def _expected_interrupts(seams):
    names = {_SEAM_OBLIGATION[s] for s in seams}
    return [n for n in _OBLIGATION_ORDER if n in names]


def _assert_hold_record(hold, seams, shutdown_requested, signal_closing):
    """The hold record is accurate: only the interrupted obligations are
    recorded interrupted and listed incomplete; nothing is left pending;
    nothing interrupted is claimed done/closed/quiescent."""
    interrupted = _expected_interrupts(seams)
    assert hold["reason"] == "startup_tracker_stop_unconfirmed"
    assert hold["runtime_retained"] is True and hold["runtime_owned"] is True
    assert hold["transition_interrupts"] == [
        "%s:_HoldInterrupt" % n for n in interrupted]
    for name, outcome in hold["obligations"].items():
        if name in interrupted:
            assert outcome == "interrupted:_HoldInterrupt", (name, outcome)
        else:
            assert outcome in ("done", "closed", "quiescent"), (name, outcome)
    assert hold["incomplete_obligations"] == interrupted
    if "admission_closure" in interrupted:
        assert hold["closure"]["result"] == "unproven"
        assert hold["closure"]["exception"] == "_HoldInterrupt"
    else:
        assert hold["closure"]["result"] == "closed"
    if "risk_worker_containment" in interrupted:
        assert hold["risk_worker_quiescent"] is False
    else:
        assert hold["risk_worker_quiescent"] is True
    # Shutdown-flag census: only request_shutdown()/shutdown() write it
    # (test_d8a_shutdown_retry::test_c2), so it is False exactly when
    # request_shutdown itself was interrupted; the latch closed the
    # ordinary admission signal regardless.
    assert shutdown_requested is ("request_shutdown" not in seams)
    assert signal_closing is True
    assert hold["startup_exception"] == "RuntimeError"


def _interrupted_hold_case(orchestrator, monkeypatch, tmp_path, seams,
                           escape=False):
    """In-process: real `main.run_live_process` -> `run_live` -> `_startup`
    with a cancellation-resistant stream worker (tracker stop unconfirmed)
    and a BaseException injected at every seam in `seams`. `escape=True`
    additionally lets an interruption escape `_hold_failed_start` after it
    latched (a second interruption inside a recording handler)."""
    import main
    import core.orchestrator as orch_mod
    from core.orchestrator import ShutdownState

    monkeypatch.setattr(orch_mod, "STARTUP_TRACKER_STOP_ATTEMPTS", 1)
    monkeypatch.setattr(orch_mod, "STARTUP_TRACKER_STOP_ATTEMPT_SECONDS", 0.05)
    monkeypatch.setattr(orch_mod, "STARTUP_TRACKER_STOP_BUDGET_SECONDS", 0.05)
    sdk = FakeSDK(mode="ignore-cancel")
    pid_file = tmp_path / "held.pid"
    main.write_pid_file(str(pid_file))
    seen = {}

    def restore():
        assert sdk.run_entered.wait(5)
        raise RuntimeError("synthetic restore failure")

    def interrupt(*args, **kwargs):
        raise _HoldInterrupt("injected interruption")

    reached = threading.Event()

    def hold_wait():
        seen["entries"] = seen.get("entries", 0) + 1
        seen["state"] = orchestrator.shutdown_state
        seen["hold"] = orchestrator.operator_hold_report()
        seen["cleanup_confirmed"] = orchestrator.cleanup_confirmed()
        seen["runtime"] = orchestrator._mutation_runtime
        seen["pid"] = pid_file.exists()
        seen["shutdown_requested"] = orchestrator._shutdown_requested
        seen["signal_closing"] = orchestrator._ordinary_admission_signal.closing
        reached.set()
        _NEVER_SET.wait()                        # parked, as the real wait
    monkeypatch.setattr(orchestrator, "_operator_hold_wait", hold_wait)
    if escape:
        real_hold = orchestrator._hold_failed_start

        def escaping_hold(tracker_stop):
            real_hold(tracker_stop)
            raise _HoldInterrupt("escaped the transition after the latch")
        monkeypatch.setattr(orchestrator, "_hold_failed_start", escaping_hold)

    with _Startup(orchestrator, [[bp("SPY")]], restore_error=restore,
                  sdk=sdk) as startup:
        try:
            with ExitStack() as stack:
                mocks = {s: stack.enter_context(patch.object(
                    orchestrator, _SEAM_TARGETS[s], side_effect=interrupt))
                    for s in seams}
                # The interruption does NOT escape the process boundary:
                # `run_live_process` neither returns nor raises; its thread
                # is parked in the (instrumented) hold wait.
                t, box, deadline_hit = _run_live_process_parked(
                    lambda: main.run_live_process(
                        orchestrator, dry_run=True, show_dashboard=False,
                        pid_file=str(pid_file)), reached)
                assert not deadline_hit, ("hold wait not reached", box)
                assert box == {} and t.is_alive(), box
                assert seen["entries"] == 1
                for s, m in mocks.items():
                    assert m.call_count >= 1, "seam %s not reached" % s
            assert seen["state"] is ShutdownState.OPERATOR_HOLD
            assert seen["cleanup_confirmed"] is False
            assert seen["runtime"] is startup.runtime
            assert seen["pid"] is True and pid_file.exists()
            startup.runtime.close.assert_not_called()
            # LATE COMPLETION: the worker lets go and is confirmed stopped,
            # but the terminal hold is not released by it.
            sdk.hold.set()
            orchestrator.tracker.stop(timeout=10)
            assert orchestrator.shutdown() is ShutdownState.OPERATOR_HOLD
            assert orchestrator.cleanup_confirmed() is False
            assert orchestrator._mutation_runtime is startup.runtime
            startup.runtime.close.assert_not_called()
            assert pid_file.exists()
            return seen
        finally:
            sdk.hold.set()


class TestP1HoldEntryInterruption:
    @pytest.mark.parametrize("seam", sorted(_SEAM_TARGETS))
    def test_i01_seam_interrupt_is_recorded_and_run_live_parks(
            self, orchestrator, monkeypatch, tmp_path, seam):
        """Each of the four seams: the interruption is recorded, every other
        obligation still runs, and `run_live` reaches the terminal hold wait
        instead of propagating it."""
        seen = _interrupted_hold_case(orchestrator, monkeypatch, tmp_path, (seam,))
        _assert_hold_record(seen["hold"], (seam,), seen["shutdown_requested"],
                            seen["signal_closing"])
        if seam == "admission_closure":
            # Revoke-independent closure and revocation still attempted.
            assert orchestrator._mutation_runtime.mutation_authority.revoke.called

    def test_i02_repeated_interruptions_across_seams_all_recorded(
            self, orchestrator, monkeypatch, tmp_path):
        seams = ("request_shutdown", "risk_worker_containment",
                 "operator_hold_entry")
        seen = _interrupted_hold_case(orchestrator, monkeypatch, tmp_path, seams)
        _assert_hold_record(seen["hold"], seams, seen["shutdown_requested"],
                            seen["signal_closing"])

    def test_i03_interrupt_escaping_the_transition_still_parks(
            self, orchestrator, monkeypatch, tmp_path):
        """An interruption that leaves `_hold_failed_start` after the latch
        (e.g. a second one inside a recording handler) still parks: once a
        hold is latched, `run_live` holds on ANY exception."""
        seen = _interrupted_hold_case(orchestrator, monkeypatch, tmp_path, (),
                                      escape=True)
        assert seen["hold"]["startup_exception"] == "_HoldInterrupt"
        assert seen["hold"]["incomplete_obligations"] == []

    def test_i05_control_normal_hold_entry(self, orchestrator, monkeypatch, tmp_path):
        """Positive control: no injection. Every obligation done, nothing
        incomplete, `run_live` reaches the hold wait with runtime and PID
        retained, and late tracker completion cannot release the hold."""
        seen = _interrupted_hold_case(orchestrator, monkeypatch, tmp_path, ())
        _assert_hold_record(seen["hold"], (), seen["shutdown_requested"],
                            seen["signal_closing"])
        assert seen["hold"]["obligations"] == {
            "request_shutdown": "done", "admission_closure": "closed",
            "risk_worker_containment": "quiescent",
            "hold_entry_report": "done"}

    def test_i06_control_confirmed_stop_permits_existing_cleanup(
            self, orchestrator, tmp_path):
        """Positive control: the tracker stop is confirmed, so no hold is
        latched, the existing release runs, and the PID marker is released
        at the process boundary while the original failure propagates."""
        import main
        sdk = FakeSDK(mode="block")
        pid_file = tmp_path / "confirmed.pid"
        main.write_pid_file(str(pid_file))

        def restore():
            assert sdk.run_entered.wait(5)
            raise RuntimeError("synthetic restore failure")
        with _Startup(orchestrator, [[bp("SPY")]], restore_error=restore, sdk=sdk) as s:
            with pytest.raises(RuntimeError, match="synthetic restore failure"):
                main.run_live_process(orchestrator, dry_run=True,
                                      show_dashboard=False, pid_file=str(pid_file))
            assert orchestrator.operator_hold_report() is None
            assert orchestrator._mutation_runtime is None
            s.runtime.close.assert_called()
            assert orchestrator.cleanup_confirmed() is True
            assert not pid_file.exists()
            assert not orchestrator.tracker._ws_thread.is_alive()


# ---------------------------------------------------------------------------
# 4b. Process boundary: real hold wait, real journal lock, real PID marker.
# ---------------------------------------------------------------------------

_P1_ACCOUNT = "synthetic-p1-owner-test"
_NET_TRAP = (
    "import socket\n"
    "def _refuse(*a, **k):\n"
    "    raise AssertionError('network/DNS access attempted')\n"
    "for _n in ('connect', 'connect_ex'):\n"
    "    setattr(socket.socket, _n, _refuse)\n"
    "for _n in ('create_connection', 'getaddrinfo', 'gethostbyname',"
    " 'gethostbyname_ex'):\n"
    "    setattr(socket, _n, _refuse)\n")
_CHILD_BOOT = _NET_TRAP + (
    "import os, sys\n"
    "root, spec = sys.argv[1:]\n"
    "assert os.environ.get('PYTHON_DOTENV_DISABLED') == '1'\n"
    "assert not [k for k in os.environ"
    " if k.upper().startswith(('ALPACA', 'APCA'))]\n"
    "sys.path.insert(0, root)\n"
    "import tests.test_f12_position_startup as m\n"
    "m._p1_child_main(spec)\n")
_LOCK_PROBE = _NET_TRAP + (
    "import sys\n"
    "root, path, base, account = sys.argv[1:]\n"
    "sys.path.insert(0, root)\n"
    "from core.mutation_journal import JournalLockError, JournalMode\n"
    "from core.mutation_journal_session import open_journal_session\n"
    "try:\n"
    "    session = open_journal_session(mode=JournalMode.PAPER,"
    " account_id=account, path=path, base=base, allow_create=False)\n"
    "except JournalLockError as exc:\n"
    "    print('LOCK_REFUSED:' + type(exc).__name__)\n"
    "else:\n"
    "    session.close()\n"
    "    print('LOCK_ACQUIRED')\n")


def _child_env():
    import os
    env = {k: v for k, v in os.environ.items()
           if not k.upper().startswith(("ALPACA", "APCA"))}
    env["PYTHON_DOTENV_DISABLED"] = "1"
    return env


def _p1_child_main(spec_path):
    """Entry point of the P1 child process (never run under pytest). The
    REAL `main.run_live_process` -> `run_live` -> `_startup` with a REAL
    journal session (exclusive flock) in tmp owned by the runtime: the
    runtime object is the established double (`_safe_runtime_double`, the
    accepted-replay shape K1 admits -- a freshly created real journal is
    refused by K1 as `k1_replay_malformed`, so a real `MutationRuntime`
    cannot reach this failure point), with its `close()` BOUND to the real
    session's `close()`: only the orchestrator releasing the runtime can
    release the lock,
    the fake SDK/components of `_Startup`, the injected seams, and the REAL
    `_operator_hold_wait` -- only instrumented to signal entry. A watcher
    thread records the state at hold entry, then performs late completion
    (the worker lets go, `tracker.stop` confirms, `shutdown()` is asked
    again) and records the state again. If `run_live_process` ever returns
    or raises, that is recorded and the process exits (status 3).

    Optional one-shot injections (spec): `setup_escapes` raises a
    `_HoldInterrupt` from the REAL hold-wait SETUP -- the `threading.Event()`
    that `_operator_hold_wait` constructs before its own handler -- on that
    many consecutive entries (only when called from `_operator_hold_wait`'s
    own frame; every other Event is real); `log_hold_escapes` raises one from
    `_log_hold` when it is called by `run_live`'s re-entry reporting; and
    `hold_interval` shortens the hold's existing status/pacing constant."""
    import json
    import os
    import threading
    import time
    import main
    import core.orchestrator as orch_mod
    from core.orchestrator import Orchestrator
    from core.mutation_journal import JournalMode
    from core.mutation_journal_session import open_journal_session

    with open(spec_path) as fh:
        spec = json.load(fh)
    work, pid_file = spec["work"], spec["pid_file"]

    def dump(name, obj):
        tmp = os.path.join(work, name + ".tmp")
        with open(tmp, "w") as fh:
            json.dump(obj, fh, default=repr, sort_keys=True, indent=1)
        os.replace(tmp, os.path.join(work, name))

    orch_mod.STARTUP_TRACKER_STOP_ATTEMPTS = 1
    orch_mod.STARTUP_TRACKER_STOP_ATTEMPT_SECONDS = 0.05
    orch_mod.STARTUP_TRACKER_STOP_BUDGET_SECONDS = 0.05
    if spec.get("hold_interval") is not None:
        orch_mod.SHUTDOWN_HOLD_STATUS_LOG_INTERVAL_SECONDS = spec["hold_interval"]
    setup_escapes = int(spec.get("setup_escapes", 0))
    log_hold_escapes = int(spec.get("log_hold_escapes", 0))
    orchestrator = Orchestrator(config=spec["config"], session_id="f12-p1-process")
    session = open_journal_session(
        mode=JournalMode.PAPER, account_id=_P1_ACCOUNT,
        path=spec["journal_path"], base=spec["journal_root"], allow_create=True)
    runtime = _safe_runtime_double()
    runtime.close.side_effect = lambda *a, **k: session.close()
    sdk = FakeSDK(mode=spec["sdk_mode"])
    mocks = {}
    entered = threading.Event()
    wait_info = {}

    def snapshot(tag):
        pid_text = None
        if os.path.exists(pid_file):
            with open(pid_file) as fh:
                pid_text = fh.read().strip()
        tracker = getattr(orchestrator, "tracker", None)
        thread = getattr(tracker, "_ws_thread", None)
        return {
            "tag": tag, "pid": os.getpid(), "pgid": os.getpgid(0),
            "shutdown_state": orchestrator.shutdown_state.value,
            "cleanup_confirmed": orchestrator.cleanup_confirmed(),
            "runtime_is_owned_runtime":
                orchestrator.__dict__.get("_mutation_runtime") is runtime,
            "pid_file_text": pid_text,
            "hold": orchestrator.operator_hold_report(),
            "seam_calls": {s: m.call_count for s, m in mocks.items()},
            "shutdown_requested": orchestrator.__dict__.get("_shutdown_requested"),
            "signal_closing": getattr(orchestrator.__dict__.get(
                "_ordinary_admission_signal"), "closing", None),
            "tracker_thread_alive": bool(thread is not None and thread.is_alive()),
            "hold_wait": dict(wait_info),
            "hold_event_installed":
                "_shutdown_hold_event" in orchestrator.__dict__,
        }

    real_wait = orchestrator._operator_hold_wait

    def instrumented_wait():
        wait_info["thread_is_main"] = (
            threading.current_thread() is threading.main_thread())
        wait_info["entered"] = True
        wait_info["entries"] = wait_info.get("entries", 0) + 1
        entered.set()
        return real_wait()                       # the REAL wait: never returns
    orchestrator._operator_hold_wait = instrumented_wait
    wait_info["setup_injections"] = []
    wait_info["log_hold_injections"] = []

    def watcher():
        if not entered.wait(30):
            dump("watch_timeout.json", snapshot("watch_timeout"))
            return
        # Parked in the REAL wait: entered once more than the number of
        # setup escapes, and its setup completed (the Event is installed).
        deadline = time.monotonic() + 30
        while not (wait_info.get("entries", 0) >= 1 + setup_escapes and
                   "_shutdown_hold_event" in orchestrator.__dict__):
            if time.monotonic() > deadline:
                dump("watch_timeout.json", snapshot("watch_timeout"))
                return
            time.sleep(0.02)
        dump("held.json", snapshot("held"))
        sdk.hold.set()                           # LATE COMPLETION
        late = {}
        try:
            orchestrator.tracker.stop(timeout=10)
            late["tracker_stop"] = "confirmed"
        except Exception as exc:
            late["tracker_stop"] = "%s: %s" % (type(exc).__name__, exc)
        late["shutdown_after_late"] = orchestrator.shutdown().value
        record = snapshot("late")
        record.update(late)
        dump("late.json", record)
    threading.Thread(target=watcher, name="p1-watcher", daemon=True).start()

    def restore():
        assert sdk.run_entered.wait(5)
        raise RuntimeError("synthetic restore failure")

    def interrupt(*args, **kwargs):
        raise _HoldInterrupt("injected interruption")

    # One-shot injections, targeted by the CALLER's code object so that only
    # the hold wait's own setup (resp. run_live's re-entry report) is hit.
    wait_code = Orchestrator._operator_hold_wait.__code__
    run_live_code = Orchestrator.run_live.__code__
    real_event = threading.Event
    left = {"setup": setup_escapes, "log": log_hold_escapes}

    def event_factory(*args, **kwargs):
        caller = sys._getframe(1).f_code
        if caller is wait_code and left["setup"] > 0:
            left["setup"] -= 1
            wait_info["setup_injections"].append(caller.co_name)
            raise _HoldInterrupt("injected in hold-wait setup")
        return real_event(*args, **kwargs)
    real_log_hold = orchestrator._log_hold

    def log_hold(hold):
        caller = sys._getframe(1).f_code
        if caller is run_live_code and left["log"] > 0:
            left["log"] -= 1
            wait_info["log_hold_injections"].append(caller.co_name)
            raise _HoldInterrupt("injected in re-entry reporting")
        return real_log_hold(hold)
    if setup_escapes:
        threading.Event = event_factory
    if log_hold_escapes:
        orchestrator._log_hold = log_hold

    main.write_pid_file(pid_file)
    dump("started.json", {"pid": os.getpid(), "pgid": os.getpgid(0)})
    outcome = {"returned": False, "escaped": None}
    with _Startup(orchestrator, [[bp("SPY")]], restore_error=restore,
                  sdk=sdk, runtime=runtime):
        try:
            with ExitStack() as stack:
                for s in spec["seams"]:
                    mocks[s] = stack.enter_context(patch.object(
                        orchestrator, _SEAM_TARGETS[s], side_effect=interrupt))
                main.run_live_process(orchestrator, dry_run=True,
                                      show_dashboard=False, pid_file=pid_file)
            outcome["returned"] = True
        except BaseException as exc:
            outcome["escaped"] = type(exc).__name__
            ctx = exc.__context__
            outcome["escaped_context"] = type(ctx).__name__ if ctx else None
        finally:
            outcome.update(snapshot("after_run_live_process"))
            sdk.hold.set()                       # let the fake worker end
    dump("exited.json", outcome)
    sys.exit(3)                                  # the process ends


def _lock_probe(root, journal_path, journal_root):
    import subprocess
    r = subprocess.run(
        [sys.executable, "-I", "-B", "-W", "ignore", "-c", _LOCK_PROBE,
         str(root), str(journal_path), str(journal_root), _P1_ACCOUNT],
        capture_output=True, text=True, timeout=30, env=_child_env())
    assert r.returncode == 0, ("lock probe failed", r.returncode, r.stdout, r.stderr)
    return r.stdout.strip()


def _group_members(pgid):
    import subprocess
    out = subprocess.run(["/bin/ps", "-axo", "pid=,pgid=,stat=,command="],
                         capture_output=True, text=True).stdout
    rows = []
    for line in out.splitlines():
        parts = line.split(None, 3)
        if len(parts) >= 3 and parts[1] == str(pgid):
            rows.append(line.strip())
    return rows


def _teardown_child(child):
    """Controlled teardown of ONE child: SIGKILL to its OWN process group
    (it was started in a new session, so its pgid is its pid; nothing else
    is signalled), reap it, then ESTABLISH cleanup by evidence -- no member
    of that group in ps and killpg(pgid, 0) answering ESRCH. A failed kill
    is recorded, never treated as success."""
    import os
    import signal
    import subprocess
    rec = {"pgid": child.pid, "alive_before_teardown": child.poll() is None}
    if child.poll() is None:
        try:
            os.killpg(child.pid, signal.SIGKILL)
            rec["signal"] = "SIGKILL to pgid %d" % child.pid
        except ProcessLookupError:
            rec["signal"] = "no such group"
        except PermissionError as exc:
            rec["signal"] = "EPERM: %s" % exc
    try:
        child.wait(timeout=15)
        rec["reaped"] = True
    except subprocess.TimeoutExpired:
        rec["reaped"] = False
    rec["returncode"] = child.returncode
    rec["members_after"] = _group_members(child.pid)
    try:
        os.killpg(child.pid, 0)
        rec["group_probe"] = "group_exists"
    except ProcessLookupError:
        rec["group_probe"] = "group_absent"
    except PermissionError as exc:
        rec["group_probe"] = "EPERM: %s" % exc
    rec["established"] = (rec["reaped"] and not rec["members_after"]
                          and rec["group_probe"] == "group_absent")
    return rec


def _p1_process_case(tmp_path, base_config, seams, sdk_mode="ignore-cancel",
                     setup_escapes=0, log_hold_escapes=0, hold_interval=None):
    """Run the P1 child for `seams` and return the evidence record (also
    printed, for the run's captured output). Waits are bounded and poll for
    the child's own records; no timeout is ever counted as a pass."""
    import json
    import os
    import subprocess
    import time
    from pathlib import Path
    import core
    import main

    root = Path(core.__file__).resolve().parent.parent
    work = tmp_path / "p1-process"
    work.mkdir()
    journal_root = work / "journal-root"
    journal_root.mkdir()
    journal_path = journal_root / "paper" / "journal.jsonl"
    pid_file = work / "owner.pid"
    spec_path = work / "spec.json"
    spec_path.write_text(json.dumps({
        "work": str(work), "pid_file": str(pid_file),
        "journal_path": str(journal_path), "journal_root": str(journal_root),
        "seams": list(seams), "sdk_mode": sdk_mode,
        "setup_escapes": setup_escapes, "log_hold_escapes": log_hold_escapes,
        "hold_interval": hold_interval,
        "config": base_config}, default=str))
    with open(work / "child.stdout", "w") as so, open(work / "child.stderr", "w") as se:
        child = subprocess.Popen(
            [sys.executable, "-I", "-B", "-W", "ignore", "-c", _CHILD_BOOT,
             str(root), str(spec_path)],
            cwd=str(work), env=_child_env(), stdout=so, stderr=se,
            start_new_session=True)
    rec = {"seams": list(seams), "sdk_mode": sdk_mode, "child_pid": child.pid,
           "setup_escapes": setup_escapes, "log_hold_escapes": log_hold_escapes,
           "hold_interval": hold_interval}

    def load(name):
        p = work / name
        return json.loads(p.read_text()) if p.exists() else None
    try:
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            if any((work / n).exists() for n in
                   ("late.json", "exited.json", "watch_timeout.json")):
                break
            if child.poll() is not None:
                break
            time.sleep(0.05)
        if (work / "exited.json").exists():
            try:
                child.wait(timeout=15)         # let the process really end
            except subprocess.TimeoutExpired:
                pass
        rec["held"], rec["late"] = load("held.json"), load("late.json")
        rec["exited"], rec["watch_timeout"] = load("exited.json"), load("watch_timeout.json")
        rec["alive_at_observation"] = child.poll() is None
        rec["returncode_at_observation"] = child.poll()
        # INDEPENDENT ownership probes, from OTHER processes than the child.
        rec["lock_probe"] = _lock_probe(root, journal_path, journal_root)
        rec["pid_check"] = list(main.check_running_instance(str(pid_file)))
        rec["pid_file_present"] = pid_file.exists()
        rec["alive_after_probes"] = child.poll() is None
    finally:
        rec["cleanup"] = _teardown_child(child)
        rec["child_stderr_tail"] = (work / "child.stderr").read_text()[-1500:]
    # After the owner is gone the same probes must flip: the evidence is
    # discriminating, and a marker naming a dead process is stale.
    rec["lock_probe_after_teardown"] = _lock_probe(root, journal_path, journal_root)
    rec["pid_check_after_teardown"] = list(main.check_running_instance(str(pid_file)))
    print("P1-PROCESS-EVIDENCE " + json.dumps(rec, sort_keys=True, default=repr))
    assert rec["cleanup"]["established"], ("child cleanup NOT established; "
                                           "remaining: %r" % rec["cleanup"])
    return rec


def _assert_process_held(rec, seams, setup_escapes=0, log_hold_escapes=0):
    """Separate the two kinds of evidence: (a) STATE latched in the child
    (its own records), (b) actual PROCESS / LOCK / PID retention observed
    from outside while it is parked. With `setup_escapes`, the injection
    must actually have happened in the hold wait's own setup, each escape
    must be recorded (H-5) and the wait re-entered until it parked."""
    assert rec["exited"] is None, ("P1 VIOLATED: run_live_process ended; "
                                   "the process exited: %r" % rec["exited"])
    assert rec["watch_timeout"] is None, rec["watch_timeout"]
    held, late = rec["held"], rec["late"]
    assert held is not None and late is not None
    # (a) state at hold entry, in the child.
    for s in seams:
        assert held["seam_calls"][s] >= 1, "seam %s not reached" % s
    assert held["hold_wait"] == {
        "entered": True, "thread_is_main": True,
        "entries": 1 + setup_escapes,
        "setup_injections": ["_operator_hold_wait"] * setup_escapes,
        "log_hold_injections": ["run_live"] * log_hold_escapes}
    assert held["hold_event_installed"] is True     # setup completed: parked
    if setup_escapes:
        assert held["hold"]["absorbed_by_cleanup_owner"] == (
            ["_HoldInterrupt"] * setup_escapes)
    else:
        assert "absorbed_by_cleanup_owner" not in held["hold"]
    assert "absorbed_in_hold" not in held["hold"]
    assert held["shutdown_state"] == "operator_hold"
    assert held["cleanup_confirmed"] is False
    assert held["runtime_is_owned_runtime"] is True
    assert held["pid_file_text"] == str(rec["child_pid"])
    assert held["tracker_thread_alive"] is True
    _assert_hold_record(held["hold"], seams, held["shutdown_requested"],
                        held["signal_closing"])
    # Late completion: the worker ended and was confirmed stopped, yet
    # nothing was released.
    assert late["tracker_stop"] == "confirmed"
    assert late["tracker_thread_alive"] is False
    assert late["shutdown_after_late"] == "operator_hold"
    assert late["shutdown_state"] == "operator_hold"
    assert late["cleanup_confirmed"] is False
    assert late["runtime_is_owned_runtime"] is True
    assert late["pid_file_text"] == str(rec["child_pid"])
    assert late["hold_wait"]["entries"] == 1 + setup_escapes   # no further
    # (b) actual retention, observed from other processes.
    assert rec["alive_at_observation"] is True
    assert rec["alive_after_probes"] is True
    assert rec["lock_probe"] == "LOCK_REFUSED:JournalLockError"
    assert rec["pid_check"] == [True, rec["child_pid"]]
    assert rec["pid_file_present"] is True
    # Controlled teardown established, and the probes flip.
    assert rec["cleanup"]["alive_before_teardown"] is True
    assert rec["lock_probe_after_teardown"] == "LOCK_ACQUIRED"
    assert rec["pid_check_after_teardown"] == [False, 0]


class TestP1ProcessOwnership:
    @pytest.mark.parametrize("seam", sorted(_SEAM_TARGETS))
    def test_p01_seam_interrupt_process_stays_held(self, tmp_path, base_config, seam):  # noqa: F811
        rec = _p1_process_case(tmp_path, base_config, (seam,))
        _assert_process_held(rec, (seam,))

    def test_p02_repeated_interruptions_process_stays_held(self, tmp_path, base_config):  # noqa: F811
        seams = ("request_shutdown", "risk_worker_containment",
                 "operator_hold_entry")
        rec = _p1_process_case(tmp_path, base_config, seams)
        _assert_process_held(rec, seams)

    def test_p03_control_uninterrupted_failed_start_retains_ownership(
            self, tmp_path, base_config):  # noqa: F811
        rec = _p1_process_case(tmp_path, base_config, ())
        _assert_process_held(rec, ())

    def test_p05_hold_wait_setup_escape_is_absorbed_and_reentered(
            self, tmp_path, base_config):  # noqa: F811
        """Review B1: a one-shot BaseException raised by the REAL hold
        wait's setup (its `threading.Event()`, before its own handler) after
        an uninterrupted failed-start hold. H-5: it is recorded
        (`absorbed_by_cleanup_owner`), not propagated, and the wait is
        re-entered; the process stays up holding the journal lock and a live
        PID marker, and late completion releases nothing."""
        rec = _p1_process_case(tmp_path, base_config, (), setup_escapes=1,
                               hold_interval=0.2)
        _assert_process_held(rec, (), setup_escapes=1)

    def test_p06_repeated_setup_and_reporting_escapes_stay_held(
            self, tmp_path, base_config):  # noqa: F811
        """H-5 repeated interruption: three consecutive setup escapes, the
        first of whose re-entry reports is itself interrupted (`_log_hold`
        raises), on top of interrupted transition seams. Every setup escape
        is recorded, the re-entry/reporting path opens no further escape,
        and the process stays held."""
        seams = ("request_shutdown", "operator_hold_entry")
        rec = _p1_process_case(tmp_path, base_config, seams, setup_escapes=3,
                               log_hold_escapes=1, hold_interval=0.2)
        _assert_process_held(rec, seams, setup_escapes=3, log_hold_escapes=1)

    def test_p04_control_confirmed_stop_permits_normal_cleanup(
            self, tmp_path, base_config):  # noqa: F811
        """Confirmed tracker stop: no hold, the runtime is released (its
        close() closes the real journal session: lock released), cleanup
        confirmed, the PID marker released,
        and the original failure ends the process."""
        rec = _p1_process_case(tmp_path, base_config, (), sdk_mode="block")
        ex = rec["exited"]
        assert ex is not None and rec["held"] is None
        assert ex["escaped"] == "RuntimeError" and ex["returned"] is False
        assert ex["hold"] is None
        assert ex["cleanup_confirmed"] is True
        assert ex["runtime_is_owned_runtime"] is False
        assert ex["pid_file_text"] is None
        assert rec["alive_at_observation"] is False
        assert rec["returncode_at_observation"] == 3
        assert rec["lock_probe"] == "LOCK_ACQUIRED"
        assert rec["pid_check"] == [False, 0] and rec["pid_file_present"] is False


# ---------------------------------------------------------------------------
# 4c. Early hold latch ordering (promoted from the independent execution
#     package F12-S3-p1-final-independent-execution-20261203-01,
#     additional-tests/test_p1_early_latch.py, sha256 4f417ce3...0cadd).
#     The process tests above only show EVENTUAL retention; this pins that
#     the hold/refusal latch is established BEFORE the first interruptible
#     transition obligation (`request_shutdown`). Body unchanged; adaptations:
#     the module's own fixtures and `_HoldInterrupt` (identical definition)
#     replace `pytest_plugins` and the file-local class.
# ---------------------------------------------------------------------------

class TestP1EarlyLatch:
    def test_failed_start_hold_is_latched_before_request_shutdown(
            self, orchestrator, monkeypatch):
        signal = SimpleNamespace(closing=False)
        orchestrator._ordinary_admission_signal = signal
        observed = {}

        def interrupt_request_shutdown():
            observed["hold"] = orchestrator.__dict__.get("_shutdown_hold")
            observed["signal_closing"] = signal.closing
            raise _HoldInterrupt("transition seam")

        monkeypatch.setattr(orchestrator, "request_shutdown",
                            interrupt_request_shutdown)
        monkeypatch.setattr(orchestrator, "_close_ordinary_admission_step1",
                            lambda: {"result": "closed"})
        monkeypatch.setattr(orchestrator, "_stop_risk_worker", lambda: True)
        monkeypatch.setattr(orchestrator, "_enter_operator_hold", lambda hold: None)

        orchestrator._hold_failed_start({"confirmed": False})

        hold = observed["hold"]
        assert hold is not None
        assert hold["reason"] == "startup_tracker_stop_unconfirmed"
        assert observed["signal_closing"] is True
        assert hold["transition_interrupts"] == ["request_shutdown:_HoldInterrupt"]
