"""
tests/test_submission_observation_command.py -- F17 explicitly invoked PAPER
submission-observation command (invocation contract REVISION 1, P-B/U5-1;
sha256 affd86a3...).

Offline throughout:
  * `.env` loading is disabled BEFORE any `core` import
    (`PYTHON_DOTENV_DISABLED`, honoured by the installed python-dotenv), and
    every `ALPACA_*` variable is removed per test;
  * journals are test-local (the working directory is moved into
    `tmp_path`, so the default relative journal root lands there);
  * the client is an exact `AlpacaClient` built with `__new__` over a fake
    `_trading` exposing only `get_order_by_client_id`; GENUINE construction,
    sockets, SDK broker methods, the mutation runtime and authority are all
    trapped;
  * subprocess cases run with a stripped environment and no bytecode.

B-01..B-11 follow the contract's acceptance list; the census half of B-11
is the C1..C9b assertions in the seven existing census files.
"""
import os

os.environ["PYTHON_DOTENV_DISABLED"] = "1"   # before ANY core import

import ast                                   # noqa: E402
import datetime as dt                        # noqa: E402
import io                                    # noqa: E402
import logging                               # noqa: E402
import pathlib                               # noqa: E402
import signal                                # noqa: E402
import socket                                # noqa: E402
import subprocess                            # noqa: E402
import sys                                   # noqa: E402
import types                                 # noqa: E402
import uuid                                  # noqa: E402

import pytest                                # noqa: E402
from alpaca.trading.client import TradingClient   # noqa: E402

import core.mutation_journal as J            # noqa: E402
import core.submission_observation_command as CMD   # noqa: E402
from core.alpaca_client import AlpacaClient  # noqa: E402
from core.mutation_authority import MutationAuthority   # noqa: E402
from core.mutation_journal import (          # noqa: E402
    JournalLockError,
    MutationJournalError,
    MutationJournalWriter,
    default_journal_path,
)
from core.mutation_journal_record import (   # noqa: E402
    JOURNAL_SCHEMA,
    SEQ_UNASSIGNED,
    JournalMode,
    JournalOrderType,
    JournalSide,
    JournalState,
    JournalTimeInForce,
    TransitionRecord,
    new_prepared_record,
)
from core.mutation_journal_session import open_journal_session   # noqa: E402
from core.mutation_replay_gate import (      # noqa: E402
    ReplayEligibility,
    classify_replay_eligibility,
)
from core.mutation_runtime import MutationRuntime   # noqa: E402
from core.order_intent import IntentKind, new_intent   # noqa: E402
from core.submission_observation_recorder import (   # noqa: E402
    RecordingRefusal,
    RecordingStatus,
    SubmissionObservationRecorderDefect,
    SubmissionObservationRecording,
    SubmissionObservationRecordingRefused,
)
from core.submission_recovery_observer import ObservationKind   # noqa: E402

ACCOUNT = "7b2f1e04-9a1c-4c1f-8a3e-5d9b2c6f1a77"
OTHER_ACCOUNT = "1c9d3a55-2b6e-4f80-9d11-8e7a4c2b0f31"
TRADE = "81753ae0-5dbc-4db3-97f9-1769a59f0b61"
T0 = dt.datetime(2026, 10, 23, 14, 30, tzinfo=dt.timezone.utc)
PAPER = JournalMode.PAPER
S = JournalState
REPO = pathlib.Path(__file__).resolve().parent.parent
COMMAND = REPO / "core" / "submission_observation_command.py"
CONFIG = {"broker": {"paper_trading": True}}
ROW = '"record_type":"submission_recovery_observation"'
BLOCKING = "Every outstanding submission obligation remains blocking"
ALPACA_ENV = ("ALPACA_API_KEY", "ALPACA_SECRET_KEY", "ALPACA_PAPER")

BROKER_CALLS = []


# ---------------------------------------------------------------------------
# Traps and environment
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def offline(tmp_path, monkeypatch):
    """Test-local cwd, no credentials, default SIGINT, everything trapped."""
    BROKER_CALLS.clear()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PYTHON_DOTENV_DISABLED", "1")
    for name in ALPACA_ENV:
        monkeypatch.delenv(name, raising=False)
    previous = signal.getsignal(signal.SIGINT)
    signal.signal(signal.SIGINT, signal.default_int_handler)

    def bomb(label):
        def _boom(*args, **kwargs):
            BROKER_CALLS.append(label)
            raise AssertionError("offline test reached " + label)
        return _boom

    monkeypatch.setattr(socket, "create_connection",
                        bomb("socket.create_connection"))
    monkeypatch.setattr(socket.socket, "connect", bomb("socket.connect"))
    monkeypatch.setattr(socket.socket, "connect_ex", bomb("socket.connect_ex"))
    monkeypatch.setattr(AlpacaClient, "__init__",
                        bomb("genuine AlpacaClient construction"))
    for name in ("submit_order", "cancel_order", "cancel_all_orders",
                 "liquidate_all", "_mutate_once", "get_position",
                 "get_positions", "get_account"):
        if hasattr(AlpacaClient, name):
            monkeypatch.setattr(AlpacaClient, name, bomb("client." + name))
    for name in ("submit_order", "cancel_order_by_id", "cancel_orders",
                 "replace_order_by_id", "close_all_positions",
                 "close_position", "get_order_by_id",
                 "get_order_by_client_id", "get_account"):
        if hasattr(TradingClient, name):
            monkeypatch.setattr(TradingClient, name, bomb("sdk." + name))
    monkeypatch.setattr(MutationRuntime, "__init__",
                        bomb("MutationRuntime construction"))
    monkeypatch.setattr(MutationAuthority, "__init__",
                        bomb("MutationAuthority construction"))
    try:
        yield tmp_path
    finally:
        signal.signal(signal.SIGINT, previous)
    assert BROKER_CALLS == [], BROKER_CALLS


@pytest.fixture
def closes(monkeypatch):
    """
    Counts `MutationJournalWriter.close` calls reached FROM THE COMMAND
    (directly, or through `JournalSession.close`). The test's own seeding,
    fresh replays and lock probes also close writers; those are not counted.
    """
    calls = []
    real = MutationJournalWriter.close

    def spy(self):
        frame = sys._getframe(1)
        for _ in range(3):
            if frame is None:
                break
            if frame.f_code.co_filename == CMD.__file__:
                calls.append(self)
                break
            frame = frame.f_back
        return real(self)

    monkeypatch.setattr(MutationJournalWriter, "close", spy)
    return calls


@pytest.fixture
def opens(monkeypatch):
    """Records every `open_journal_session` call the command makes."""
    calls = []
    real = CMD.open_journal_session

    def spy(**kwargs):
        calls.append(kwargs)
        return real(**kwargs)

    monkeypatch.setattr(CMD, "open_journal_session", spy)
    return calls


# ---------------------------------------------------------------------------
# Journals (test-local, default relative path under tmp_path)
# ---------------------------------------------------------------------------

def _prep(ordinal):
    return new_prepared_record(
        new_intent(TRADE, IntentKind.ENTRY, ordinal), symbol="SPY",
        side=JournalSide.BUY, order_type=JournalOrderType.LIMIT,
        time_in_force=JournalTimeInForce.DAY, created_at=T0,
        seq=SEQ_UNASSIGNED, qty=1.0, notional=None, limit_price=100.0)


def _tr(cid, prev, state, broker=None):
    return TransitionRecord(
        journal_schema=JOURNAL_SCHEMA, client_order_id=cid,
        seq=SEQ_UNASSIGNED, prev_state=prev, state=state, transition_at=T0,
        broker_order_id=broker, last_observation=None)


def seed(states, account=ACCOUNT):
    """Create the test-local PAPER journal; returns sorted cids."""
    session = open_journal_session(mode=PAPER, account_id=account,
                                   allow_create=True)
    cids = []
    try:
        for ordinal, state in enumerate(states, start=1):
            p = session.writer.append_prepared_at_next_seq(_prep(ordinal))
            cids.append(p.client_order_id)
            if state is S.AMBIGUOUS:
                session.writer.append_transition_at_next_seq(
                    _tr(p.client_order_id, S.PREPARED, S.AMBIGUOUS))
            elif state is S.ACKNOWLEDGED:
                session.writer.append_transition_at_next_seq(
                    _tr(p.client_order_id, S.PREPARED, S.ACKNOWLEDGED,
                        str(uuid.uuid4())))
    finally:
        session.close()
    return sorted(cids)


def journal_path():
    return pathlib.Path(default_journal_path(PAPER))


def rows():
    return journal_path().read_text().count(ROW)


def fresh():
    """A fresh verified replay, and the gate's verdict over it."""
    session = open_journal_session(mode=PAPER, account_id=ACCOUNT,
                                   allow_create=False)
    try:
        return (session.replay.reconciliation,
                classify_replay_eligibility(session).eligibility)
    finally:
        session.close()


def lock_is_held():
    try:
        s = open_journal_session(mode=PAPER, account_id=ACCOUNT,
                                 allow_create=False)
    except JournalLockError:
        return True
    s.close()
    return False


# ---------------------------------------------------------------------------
# The exact client, clocks, and the runner
# ---------------------------------------------------------------------------

def sdk_order(cid, **over):
    fields = dict(id=str(uuid.uuid5(uuid.NAMESPACE_URL, cid)),
                  client_order_id=cid, symbol="SPY", side="buy",
                  order_type="limit", qty=1, filled_qty=0,
                  filled_avg_price=None, limit_price=100, stop_price=None,
                  status="new", time_in_force="day", submitted_at=None)
    fields.update(over)
    return types.SimpleNamespace(**fields)


class Trading:
    """`_trading` exposing ONLY `get_order_by_client_id`."""

    def __init__(self, answers=None):
        object.__setattr__(self, "answers", dict(answers or {}))
        object.__setattr__(self, "calls", [])

    def __getattr__(self, name):
        raise AttributeError("_trading.%s is not exposed" % name)

    def get_order_by_client_id(self, client_order_id):
        self.calls.append(client_order_id)
        answer = self.answers.get(client_order_id)
        if answer is None:
            answer = sdk_order(client_order_id)
        if callable(answer) and not isinstance(answer, BaseException):
            answer = answer(client_order_id)
        if isinstance(answer, BaseException):
            raise answer
        return answer


def client_for(trading, *, paper=True, account=ACCOUNT):
    client = AlpacaClient.__new__(AlpacaClient)
    client._paper = paper
    client._account_id = account
    client._trading = trading
    client._with_retry = lambda fn, *a, **k: fn(*a, **k)
    client._rate_limit = lambda: None
    return client


class Wall:
    """Aware-UTC wall clock: one second per reading, or scripted values."""

    def __init__(self, values=None):
        self.now = T0 + dt.timedelta(hours=1)
        self.values = list(values or [])
        self.calls = 0

    def __call__(self):
        self.calls += 1
        if self.values:
            return self.values.pop(0)
        self.now += dt.timedelta(seconds=1)
        return self.now


class Mono:
    """Scripted monotonic clock; repeats its last value."""

    def __init__(self, values=(0.0,)):
        self.values = list(values)
        self.calls = 0

    def __call__(self):
        self.calls += 1
        if len(self.values) > 1:
            return self.values.pop(0)
        return self.values[0]


class Factory:
    """Stands in for `AlpacaClient(config)`: logs, optionally acts."""

    def __init__(self, client=None, action=None):
        self.client, self.action, self.calls = client, action, []

    def __call__(self, config):
        self.calls.append(config)
        if self.action is not None:
            self.action()
        return self.client


def args(account=ACCOUNT, deadline="60", cap="10", *extra):
    return ["--expected-account", account, "--deadline-seconds", deadline,
            "--max-obligations", cap] + list(extra)


def go(argv=None, *, factory=None, loader=None, mono=None, wall=None):
    out = io.StringIO()
    code = CMD.run(args() if argv is None else argv, stream=out,
                   client_factory=factory if factory is not None
                   else Factory(client_for(Trading())),
                   config_loader=loader or (lambda path: CONFIG),
                   monotonic=mono or Mono(), wall_clock=wall or Wall())
    return code, out.getvalue()


def go_raising(exc_type, **kwargs):
    out = io.StringIO()
    argv = kwargs.pop("argv", None)
    with pytest.raises(exc_type):
        CMD.run(args() if argv is None else argv, stream=out,
                client_factory=kwargs.pop("factory"),
                config_loader=kwargs.pop("loader", lambda path: CONFIG),
                monotonic=kwargs.pop("mono", Mono()),
                wall_clock=kwargs.pop("wall", Wall()))
    return out.getvalue()


# ===========================================================================
# B-01 PAPER request refused before any journal open or client
# ===========================================================================

class TestPaperOnly:

    def test_b01_live_config_refused_before_open_or_client(self, opens):
        seed([S.AMBIGUOUS])
        factory = Factory(client_for(Trading()))
        code, out = go(factory=factory,
                       loader=lambda p: {"broker": {"paper_trading": False}})
        assert code == CMD.EXIT_REFUSED
        assert "LIVE trading is requested" in out
        assert opens == [] and factory.calls == []
        assert "Broker contact: none." in out

    def test_b01_mode_disagreement_refused(self, opens, monkeypatch):
        monkeypatch.setenv("ALPACA_PAPER", "false")
        factory = Factory(client_for(Trading()))
        code, out = go(factory=factory)
        assert code == CMD.EXIT_REFUSED
        assert "could not be resolved" in out
        assert opens == [] and factory.calls == []

    def test_b01_malformed_config_refused(self, opens):
        factory = Factory(client_for(Trading()))
        code, out = go(factory=factory, loader=lambda p: ["not", "a", "dict"])
        assert code == CMD.EXIT_REFUSED and opens == []
        assert factory.calls == []

    def test_b01_config_load_failure_names_type_only(self, opens):
        def loader(path):
            raise FileNotFoundError("/secret/place/settings.yaml " + ACCOUNT)
        code, out = go(loader=loader)
        assert code == CMD.EXIT_REFUSED
        assert "FileNotFoundError" in out
        assert "/secret/place" not in out and ACCOUNT not in out
        assert opens == []


# ===========================================================================
# B-02 Existing journal only; nothing is ever created
# ===========================================================================

class TestExistingJournalOnly:

    def test_b02_missing_journal_refused_and_not_created(self, opens):
        factory = Factory(client_for(Trading()))
        code, out = go(factory=factory)
        assert code == CMD.EXIT_REFUSED
        assert "no PAPER journal exists" in out
        assert not journal_path().exists()
        assert factory.calls == []
        assert [o["allow_create"] for o in opens] == [False]
        assert "No journal was opened by this command." in out

    def test_b02_unrecognised_journal_refusal_is_conservative(
            self, monkeypatch):
        """
        Journal-layer refusals are NAMED by class name only to choose a
        fixed sentence. An unrecognised one gets the generic refusal: exit
        2, no client, nothing recorded -- never a recorded or pre-write
        outcome, and never the layer's own message.
        """
        seed([S.AMBIGUOUS])

        class JournalSomethingNewError(MutationJournalError):
            pass

        def refuse(**kw):
            raise JournalSomethingNewError("detail " + ACCOUNT)

        monkeypatch.setattr(CMD, "open_journal_session", refuse)
        factory = Factory(client_for(Trading()))
        code, out = go(factory=factory)
        assert code == CMD.EXIT_REFUSED and factory.calls == []
        assert "the journal layer refused it (JournalSomethingNewError)" in out
        assert "No journal was opened by this command." in out
        assert "Recorded" not in out and "prefix" not in out
        assert ACCOUNT not in out and rows() == 0

    def test_b02_a_non_journal_failure_at_open_is_not_a_refusal(
            self, monkeypatch):
        seed([S.AMBIGUOUS])

        def broken(**kw):
            raise OSError("raw " + ACCOUNT)

        monkeypatch.setattr(CMD, "open_journal_session", broken)
        code, out = go()
        assert code == CMD.EXIT_FAILED
        assert "Unexpected failure (OSError)" in out
        assert "No journal was opened by this command." in out
        assert ACCOUNT not in out

    def test_b02_the_open_is_creation_free_paper_and_operator_keyed(
            self, opens):
        seed([])
        go(argv=args("  " + ACCOUNT + "  "))
        assert opens == [{"mode": PAPER, "account_id": ACCOUNT,
                          "allow_create": False}]


# ===========================================================================
# B-03 Static surface: no authority, no runtime, no startup caller
# ===========================================================================

def _tree():
    return ast.parse(COMMAND.read_text())


class TestStaticSurface:

    MODULE_IMPORTS = {
        ("core.mutation_journal", ("JournalLockError", "JournalMode",
                                   "MutationJournalError")),
        ("core.mutation_journal_session", ("JournalOrigin",
                                           "open_journal_session")),
        ("core.submission_observation_recorder", (
            "RecordingStatus", "SubmissionObservationAppendUncertain",
            "SubmissionObservationRecorderDefect",
            "SubmissionObservationRecordingRefused",
            "record_submission_observations")),
        ("core.submission_recovery_observer",
         ("SubmissionObservationAborted",)),
    }
    STDLIB = {"__future__", "argparse", "logging", "math", "signal", "sys",
              "time", "datetime", "typing"}
    FORBIDDEN = (
        "MutationRuntime", "bootstrap_mutation_runtime",
        "classify_replay_eligibility", "SubmissionPermitRegistry",
        "CancelPermitRegistry", "MutationLeaseManager", "MutationAuthority",
        "OrderExecutor", "Orchestrator", "observe_submission_debt",
        "classify_observation", "submit_order", "cancel_order",
        "cancel_all_orders", "cancel_order_by_id", "liquidate_all",
        "close_position", "close_all_positions", "replace_order",
        "provision_paper_journal", "MutationJournalWriter", "resume_journal",
        "reload", "exec_module", "run_module", "run_path",
        "spec_from_file_location", "module_from_spec")

    def test_b03_module_level_imports_are_exact(self):
        tree = _tree()
        core = {(n.module, tuple(sorted(a.name for a in n.names)))
                for n in tree.body
                if isinstance(n, ast.ImportFrom) and n.module
                and n.module.startswith("core.")}
        assert core == self.MODULE_IMPORTS, core
        tops = set()
        for n in tree.body:
            if isinstance(n, ast.Import):
                tops |= {a.name.split(".")[0] for a in n.names}
            if isinstance(n, ast.ImportFrom) and n.module \
                    and not n.module.startswith("core."):
                tops.add(n.module.split(".")[0])
        assert tops == self.STDLIB, tops

    def test_b03_lazy_imports_are_exactly_config_loader_and_client(self):
        lazy = set()
        for fn in ast.walk(_tree()):
            if isinstance(fn, ast.FunctionDef):
                for n in ast.walk(fn):
                    if isinstance(n, (ast.Import, ast.ImportFrom)):
                        lazy.add((getattr(n, "module", None),
                                  tuple(a.name for a in n.names)))
        assert lazy == {("main", ("load_config",)),
                        ("core.alpaca_client", ("AlpacaClient",))}, lazy

    def test_b03_one_creation_free_open_one_pass_one_close(self):
        calls = [n for n in ast.walk(_tree()) if isinstance(n, ast.Call)]
        opens = [c for c in calls
                 if getattr(c.func, "id", None) == "open_journal_session"]
        assert len(opens) == 1
        kw = {k.arg: ast.unparse(k.value) for k in opens[0].keywords}
        assert kw == {"mode": "JournalMode.PAPER", "account_id": "expected",
                      "allow_create": "False"}, kw
        assert opens[0].args == []
        passes = [c for c in calls if getattr(c.func, "id", None)
                  == "record_submission_observations"]
        assert len(passes) == 1
        assert [k.arg for k in passes[0].keywords] == [
            "session", "client", "clock"]
        closes = [c for c in calls if getattr(c.func, "attr", None)
                  == "close"]
        assert len(closes) == 1 and ast.unparse(closes[0]) == "session.close()"

    def test_b03_names_no_authority_runtime_mutation_or_reflection(self):
        tree = _tree()
        named = {getattr(n, "id", getattr(n, "attr", None))
                 for n in ast.walk(tree)
                 if isinstance(n, (ast.Name, ast.Attribute))}
        assert not named & set(self.FORBIDDEN), named & set(self.FORBIDDEN)
        # No writer append API (every one is `append_*`); `list.append` on
        # the command's own report lines is not a journal write.
        assert not any(isinstance(n, ast.Attribute)
                       and n.attr.startswith("append_")
                       for n in ast.walk(tree))
        # It never installs a signal handler; it only reads the current one.
        sig_calls = [ast.unparse(c.func) for c in ast.walk(tree)
                     if isinstance(c, ast.Call)
                     and ast.unparse(c.func).startswith("signal.")]
        assert sig_calls == ["signal.getsignal"], sig_calls

    def test_b03_no_module_level_mutable_state(self):
        for n in _tree().body:
            if isinstance(n, ast.Assign) and [ast.unparse(t)
                                              for t in n.targets] == [
                                                  "__all__"]:
                continue                       # the export list
            if isinstance(n, (ast.Assign, ast.AnnAssign)):
                value = n.value
                assert not isinstance(value, (ast.List, ast.Dict, ast.Set,
                                              ast.ListComp, ast.DictComp,
                                              ast.SetComp)), ast.unparse(n)

    def test_b03_no_production_or_startup_caller(self):
        users = []
        for f in sorted((REPO / "core").glob("*.py")) + [
                REPO / "main.py", REPO / "streamlit_app.py"]:
            if not f.exists() or f == COMMAND:
                continue
            if "submission_observation_command" in f.read_text():
                users.append(f.name)
        assert users == [], users


# ===========================================================================
# B-04 Lock first; provenance before any order lookup
# ===========================================================================

class TestLockFirstAndProvenance:

    def test_b04a_held_journal_refused_with_zero_broker_contact(self, opens):
        seed([S.AMBIGUOUS])
        holder = open_journal_session(mode=PAPER, account_id=ACCOUNT,
                                      allow_create=False)
        trading = Trading()
        factory = Factory(client_for(trading))
        try:
            code, out = go(factory=factory)
        finally:
            holder.close()
        assert code == CMD.EXIT_REFUSED
        assert "held by another process" in out
        assert factory.calls == [] and trading.calls == []
        assert "Broker contact: none." in out
        assert len(opens) == 1

    def test_b04a_command_holds_the_lock_while_the_client_is_built(self):
        cids = seed([S.AMBIGUOUS])
        seen = []
        trading = Trading({cids[0]: lambda cid: (seen.append(
            ("lookup", lock_is_held())), sdk_order(cid))[1]})
        factory = Factory(client_for(trading),
                          action=lambda: seen.append(("client",
                                                      lock_is_held())))
        code, out = go(factory=factory)
        assert code == CMD.EXIT_COMPLETE, out
        # Both directions: the command was refused nothing, and every other
        # opener was refused while the command owned the journal -- during
        # client construction and during the pass.
        assert seen == [("client", True), ("lookup", True)]
        assert not lock_is_held()

    def test_b04a_open_precedes_client_construction(self, monkeypatch):
        seed([S.AMBIGUOUS])
        order = []
        real = CMD.open_journal_session

        def spy(**kw):
            order.append("open")
            return real(**kw)

        monkeypatch.setattr(CMD, "open_journal_session", spy)
        go(factory=Factory(client_for(Trading()),
                           action=lambda: order.append("client")))
        assert order == ["open", "client"]

    def test_b04b_wrong_stated_account_refused_before_client(self):
        seed([S.AMBIGUOUS])
        factory = Factory(client_for(Trading()))
        code, out = go(argv=args(OTHER_ACCOUNT), factory=factory)
        assert code == CMD.EXIT_REFUSED
        assert "not bound to the stated account" in out
        assert factory.calls == [] and rows() == 0
        assert OTHER_ACCOUNT not in out

    def test_b04b_broker_account_mismatch_refused_before_lookup(
            self, closes):
        seed([S.AMBIGUOUS, S.AMBIGUOUS])
        trading = Trading()
        factory = Factory(client_for(trading, account=OTHER_ACCOUNT))
        code, out = go(factory=factory)
        assert code == CMD.EXIT_REFUSED
        assert "broker's account is not the stated account" in out
        assert len(factory.calls) == 1 and trading.calls == []
        assert rows() == 0 and len(closes) == 1
        assert "Broker contact: account/health check attempted." in out
        assert OTHER_ACCOUNT not in out and ACCOUNT not in out

    def test_b04b_client_not_paper_refused_before_lookup(self, closes):
        seed([S.AMBIGUOUS])
        trading = Trading()
        code, out = go(factory=Factory(client_for(trading, paper=False)))
        assert code == CMD.EXIT_REFUSED
        assert "did not resolve to PAPER" in out
        assert trading.calls == [] and rows() == 0 and len(closes) == 1

    def test_b04b_client_construction_failure_under_ownership(self, closes):
        seed([S.AMBIGUOUS])

        def fail():
            raise RuntimeError("health check said secret-token " + ACCOUNT)

        code, out = go(factory=Factory(action=fail))
        assert code == CMD.EXIT_REFUSED
        assert "account/health check failed (RuntimeError)" in out
        assert "secret-token" not in out and ACCOUNT not in out
        assert len(closes) == 1 and not lock_is_held() and rows() == 0

    def test_b04b_identity_read_failure_under_ownership(self, closes):
        seed([S.AMBIGUOUS])
        client = client_for(Trading())
        client._account_id = None         # account_identity() raises
        code, out = go(factory=Factory(client))
        assert code == CMD.EXIT_REFUSED
        assert "no usable mode or account identity (RuntimeError)" in out
        assert len(closes) == 1 and rows() == 0


# ===========================================================================
# B-05 Recording is evidence only; debt stays blocking
# ===========================================================================

class TestEvidenceOnly:

    def test_b05_recorded_pass_leaves_every_obligation_blocking(
            self, closes):
        cids = seed([S.AMBIGUOUS, S.PREPARED, S.ACKNOWLEDGED])
        before, verdict_before = fresh()
        trading = Trading()
        code, out = go(factory=Factory(client_for(trading)))
        assert code == CMD.EXIT_COMPLETE, out
        assert rows() == 2 and sorted(trading.calls) == sorted(before)
        after, verdict_after = fresh()
        assert after == before and len(after) == 2
        assert verdict_before is verdict_after \
            is ReplayEligibility.RECONCILIATION_REQUIRED
        assert "Recorded 2 observation(s) for 2 obligation(s)" in out
        assert BLOCKING in out and len(closes) == 1
        assert set(cids) - set(before)       # the ACKNOWLEDGED one is not debt

    def test_b05_unreported_fill_is_recorded_inconsistent_and_blocks(
            self, closes):
        """G1: SDK `filled_qty` None on a dead order is not a zero fill."""
        (cid,) = seed([S.AMBIGUOUS])
        before, _ = fresh()
        trading = Trading({cid: lambda c: sdk_order(
            c, status="canceled", filled_qty=None)})
        code, out = go(factory=Factory(client_for(trading)))
        assert code == CMD.EXIT_COMPLETE, out
        assert BLOCKING in out and rows() == 1 and len(closes) == 1
        assert fresh() == (before, ReplayEligibility.RECONCILIATION_REQUIRED)
        session = open_journal_session(mode=PAPER, account_id=ACCOUNT,
                                       allow_create=False)
        try:
            state = session.replay.submission_observations
        finally:
            session.close()
        (record,) = state.latest
        assert record.kind.value == ObservationKind.INCONSISTENT_FIELDS.value
        assert record.mismatched_fields == ("filled_qty",)
        assert record.candidate_broker_order_id == sdk_order(cid).id
        assert dict(state.owners) == {} and dict(state.reservations) == {}

    def test_b05_no_obligations(self, closes):
        seed([S.ACKNOWLEDGED])
        trading = Trading()
        code, out = go(factory=Factory(client_for(trading)),
                       mono=Mono([0.0, 10_000.0]))
        assert code == CMD.EXIT_COMPLETE
        assert "No outstanding submission obligations" in out
        assert trading.calls == [] and rows() == 0 and len(closes) == 1


# ===========================================================================
# B-06 Bounded, redacted output and exactly one summary log line
# ===========================================================================

class TestReporting:

    def test_b06_output_and_log_are_bounded_and_redacted(self, caplog):
        seed([S.AMBIGUOUS, S.AMBIGUOUS])
        fingerprint = J.account_fingerprint(PAPER, ACCOUNT)
        with caplog.at_level(logging.DEBUG, logger=CMD.__name__):
            code, out = go()
        assert code == CMD.EXIT_COMPLETE
        own = [r for r in caplog.records if r.name == CMD.__name__]
        assert len(own) == 1
        text = out + own[0].getMessage()
        for secret in (ACCOUNT, fingerprint, "PK", "secret"):
            assert secret not in text, secret
        assert "outcome=recorded exit=0 obligations=2 lookups=2 recorded=2" \
            in own[0].getMessage()
        assert len(out.splitlines()) <= 8
        assert out.splitlines()[0].startswith("F17 submission observation")
        assert "Exit 0. Elapsed" in out and "(monotonic)" in out
        assert "release is not independently proven" in out

    # -- Revision 2 R2-1: a complete pass reports counts, never per-order --

    def test_b06_recorded_pass_prints_its_exact_counts_line(self, caplog):
        """G-1, genuine pass: the whole counts line, lookups included."""
        seed([S.AMBIGUOUS, S.AMBIGUOUS, S.AMBIGUOUS, S.ACKNOWLEDGED])
        trading = Trading()
        with caplog.at_level(logging.DEBUG, logger=CMD.__name__):
            code, out = go(factory=Factory(client_for(trading)))
        assert code == CMD.EXIT_COMPLETE, out
        assert len(trading.calls) == 3 and rows() == 3
        assert ("Recorded 3 observation(s) for 3 obligation(s) after 3 "
                "order lookup(s).") in out.splitlines()
        own = [r for r in caplog.records if r.name == CMD.__name__]
        assert len(own) == 1
        assert "outcome=recorded exit=0 obligations=3 lookups=3 recorded=3" \
            in own[0].getMessage()

    def test_b06_recorded_counts_each_come_from_their_own_field(
            self, monkeypatch, caplog):
        """
        G-1, swap detection. The genuine recorder makes recorded, obligation
        and lookup counts equal on RECORDED, so this SYNTHETIC return (not
        reachable through the recorder) gives them distinct values: any
        swap or omission in the printed line or the log line fails here.
        """
        seed([S.AMBIGUOUS, S.AMBIGUOUS, S.AMBIGUOUS, S.AMBIGUOUS])
        ids = ("zz-synthetic-a", "zz-synthetic-b", "zz-synthetic-c")

        def recorded(**kw):
            return SubmissionObservationRecording(
                status=RecordingStatus.RECORDED, lookups=5,
                recorded=ids[:2], unrecorded_reason=None,
                unrecorded_client_order_id=None, not_attempted=(),
                obligations_remaining_blocking=ids)

        monkeypatch.setattr(CMD, "record_submission_observations", recorded)
        with caplog.at_level(logging.DEBUG, logger=CMD.__name__):
            code, out = go()
        assert code == CMD.EXIT_COMPLETE, out
        assert ("Recorded 2 observation(s) for 3 obligation(s) after 5 "
                "order lookup(s).") in out.splitlines()
        own = [r for r in caplog.records if r.name == CMD.__name__]
        assert len(own) == 1
        assert "outcome=recorded exit=0 obligations=4 lookups=5 recorded=2" \
            in own[0].getMessage()
        for cid in ids:
            assert cid not in out + own[0].getMessage(), cid

    def test_b06_recorded_pass_prints_no_per_order_detail(self, caplog):
        """
        G-2. Distinctive broker ids, kinds and statuses are journalled by
        the pass (checked, so the fixture is effective) and appear in
        neither stdout nor the summary log line. Scoped to RECORDED only:
        the stop/abort/uncertain rows keep their one approved id.
        """
        cids = seed([S.AMBIGUOUS, S.AMBIGUOUS, S.AMBIGUOUS])
        broker = {cids[0]: "0d6c9f3e-1111-4a5b-9c7d-aaaaaaaaaaa1",
                  cids[1]: "0d6c9f3e-2222-4a5b-9c7d-bbbbbbbbbbb2",
                  cids[2]: "0d6c9f3e-3333-4a5b-9c7d-ccccccccccc3"}
        trading = Trading({
            cids[0]: sdk_order(cids[0], id=broker[cids[0]],
                               status="accepted"),
            cids[1]: sdk_order(cids[1], id=broker[cids[1]], status="filled",
                               filled_qty=1, filled_avg_price=101.25),
            cids[2]: sdk_order(cids[2], id=broker[cids[2]],
                               status="zq_status_7d41"),
        })
        with caplog.at_level(logging.DEBUG, logger=CMD.__name__):
            code, out = go(factory=Factory(client_for(trading)))
        assert code == CMD.EXIT_COMPLETE, out
        assert rows() == 3
        journal = journal_path().read_text()
        kinds = (ObservationKind.WORKING, ObservationKind.TERMINAL_FILLED,
                 ObservationKind.UNKNOWN_STATUS)
        for token in (list(broker.values()) + [k.value for k in kinds]
                      + ['"accepted"', '"filled"']):
            assert token in journal, token          # the detail exists...
        own = [r for r in caplog.records if r.name == CMD.__name__]
        assert len(own) == 1
        for channel in (out, own[0].getMessage()):  # ...and is not reported
            for token in (cids + list(broker.values())
                          + [k.value for k in ObservationKind]
                          + ["accepted", "filled", "zq_status_7d41",
                             "101.25"]):
                assert token not in channel, token
        assert ("Recorded 3 observation(s) for 3 obligation(s) after 3 "
                "order lookup(s).") in out.splitlines()
        assert len(out.splitlines()) == 6, out

    def test_b06_journal_refusal_never_prints_the_layer_message(
            self, opens):
        seed([S.AMBIGUOUS])
        code, out = go(argv=args(OTHER_ACCOUNT))
        assert code == CMD.EXIT_REFUSED
        assert J.account_fingerprint(PAPER, ACCOUNT) not in out
        assert J.account_fingerprint(PAPER, OTHER_ACCOUNT) not in out
        assert str(journal_path()) not in out


# ===========================================================================
# B-07 Interrupts, partial durability and cleanup precedence
# ===========================================================================

def _patch_append(monkeypatch, failure, at=2):
    real = MutationJournalWriter.append_submission_observation_at_next_seq
    count = []

    def patched(self, record):
        count.append(record.client_order_id)
        if len(count) == at:
            raise failure
        return real(self, record)

    monkeypatch.setattr(MutationJournalWriter,
                        "append_submission_observation_at_next_seq", patched)


class TestInterruptsAndDurability:

    def test_b07_interrupt_before_open_reports_and_reraises(self, opens):
        seed([S.AMBIGUOUS])

        def loader(path):
            raise KeyboardInterrupt()

        out = go_raising(KeyboardInterrupt, factory=Factory(),
                         loader=loader)
        assert opens == []
        assert "before the journal was opened" in out
        assert "re-raised after cleanup" in out

    def test_b07_interrupt_during_client_construction(self, closes):
        seed([S.AMBIGUOUS])

        def interrupt():
            raise KeyboardInterrupt()

        out = go_raising(KeyboardInterrupt, factory=Factory(action=interrupt))
        assert len(closes) == 1 and not lock_is_held() and rows() == 0
        assert "In-memory progress is unknown" in out

    def test_b07_interrupt_during_a_lookup(self, closes):
        cids = seed([S.AMBIGUOUS, S.AMBIGUOUS])
        trading = Trading({cids[1]: KeyboardInterrupt()})
        out = go_raising(KeyboardInterrupt,
                         factory=Factory(client_for(trading)))
        assert len(closes) == 1 and rows() == 0 and not lock_is_held()
        assert "between 0 and 2 new record(s)" in out

    def test_b07_interrupt_during_append_k_leaves_a_definite_prefix(
            self, closes, monkeypatch):
        seed([S.AMBIGUOUS, S.AMBIGUOUS, S.AMBIGUOUS])
        _patch_append(monkeypatch, KeyboardInterrupt(), at=2)
        out = go_raising(KeyboardInterrupt, factory=Factory(
            client_for(Trading())))
        assert len(closes) == 1 and not lock_is_held()
        assert rows() == 1                      # fresh bytes decide: 0..k
        after, verdict = fresh()
        assert len(after) == 3
        assert verdict is ReplayEligibility.RECONCILIATION_REQUIRED
        assert "fresh verified replay decides" in out

    def test_b07_stopped_reports_the_definite_prefix(self, monkeypatch):
        cids = seed([S.AMBIGUOUS, S.AMBIGUOUS, S.AMBIGUOUS])
        _patch_append(monkeypatch, MutationJournalError("refused"), at=2)
        code, out = go()
        assert code == CMD.EXIT_INCOMPLETE and rows() == 1
        assert "Recorded 1 of 3 (a definite durable prefix); stopped at " \
            "%s (append_refused); 1 not attempted." % cids[1] in out

    def test_b07_uncertain_append_is_reported_not_recorded(
            self, monkeypatch, closes):
        cids = seed([S.AMBIGUOUS, S.AMBIGUOUS])
        _patch_append(monkeypatch, RuntimeError("disk " + ACCOUNT), at=2)
        code, out = go()
        assert code == CMD.EXIT_UNCERTAIN
        assert "1 recorded; the outcome of %s is UNCERTAIN (RuntimeError)" \
            % cids[1] in out
        assert ACCOUNT not in out and len(closes) == 1

    def test_b07_close_interrupted_before_detach_with_no_primary(
            self, monkeypatch):
        seed([S.AMBIGUOUS])
        real = MutationJournalWriter.close
        held = []

        def interrupted(self):
            held.append(self)
            raise KeyboardInterrupt()

        monkeypatch.setattr(MutationJournalWriter, "close", interrupted)
        out = go_raising(KeyboardInterrupt, factory=Factory(
            client_for(Trading())))
        assert len(held) == 1                  # attempted once, not retried
        assert "Recorded 1 observation(s)" in out   # outcome line intact
        assert "close was interrupted (KeyboardInterrupt)" in out
        assert "NOT proven released" in out
        assert "re-raised after cleanup" in out and "Exit 0." not in out
        assert rows() == 1
        monkeypatch.setattr(MutationJournalWriter, "close", real)
        assert lock_is_held()                  # truly not released
        held[0].close()                        # the fd was still attached
        assert not lock_is_held()

    def test_b07_close_interrupted_after_detach_leaves_the_lock_held(
            self, monkeypatch):
        seed([S.AMBIGUOUS])
        real_fcntl = J.fcntl
        leaked = []

        class Fcntl:
            LOCK_EX, LOCK_NB, LOCK_UN = (real_fcntl.LOCK_EX,
                                         real_fcntl.LOCK_NB,
                                         real_fcntl.LOCK_UN)

            @staticmethod
            def flock(fd, op):
                if op == real_fcntl.LOCK_UN:
                    leaked.append(fd)
                    raise KeyboardInterrupt()
                return real_fcntl.flock(fd, op)

        def install():
            monkeypatch.setattr(J, "fcntl", Fcntl)

        out = go_raising(KeyboardInterrupt, factory=Factory(
            client_for(Trading()), action=install))
        monkeypatch.setattr(J, "fcntl", real_fcntl)
        assert len(leaked) == 1
        assert "NOT proven released" in out
        try:
            assert lock_is_held()              # a later close is a no-op
        finally:
            os.close(leaked[0])                # the test, not the command
        assert not lock_is_held()

    def test_b08_close_failure_after_recording_is_an_attention_exit(
            self, monkeypatch):
        seed([S.AMBIGUOUS])
        real = MutationJournalWriter.close

        def failing(self):
            real(self)
            raise RuntimeError("close said " + ACCOUNT)

        monkeypatch.setattr(MutationJournalWriter, "close", failing)
        code, out = go()
        assert code == CMD.EXIT_ATTENTION_CLEANUP
        assert "Recorded 1 observation(s)" in out
        assert "close raised RuntimeError" in out
        assert ACCOUNT not in out

    def test_b08_primary_interrupt_wins_over_close_failure(
            self, monkeypatch):
        cids = seed([S.AMBIGUOUS])
        real = MutationJournalWriter.close

        def failing(self):
            real(self)
            raise RuntimeError("close failed")

        monkeypatch.setattr(MutationJournalWriter, "close", failing)
        out = go_raising(KeyboardInterrupt, factory=Factory(client_for(
            Trading({cids[0]: KeyboardInterrupt()}))))
        lines = out.splitlines()
        interrupt = [i for i, l in enumerate(lines) if "Interrupted" in l]
        cleanup = [i for i, l in enumerate(lines) if "close raised" in l]
        assert interrupt and cleanup and interrupt[0] < cleanup[0]

    def test_b08_primary_interrupt_wins_over_close_interrupt(
            self, monkeypatch):
        cids = seed([S.AMBIGUOUS])
        real = MutationJournalWriter.close
        first = KeyboardInterrupt("primary")

        def interrupted(self):
            real(self)
            raise SystemExit("from close")

        monkeypatch.setattr(MutationJournalWriter, "close", interrupted)
        out = io.StringIO()
        with pytest.raises(KeyboardInterrupt) as info:
            CMD.run(args(), stream=out, client_factory=Factory(client_for(
                Trading({cids[0]: first}))),
                config_loader=lambda p: CONFIG, monotonic=Mono(),
                wall_clock=Wall())
        assert info.value is first
        assert "close was interrupted (SystemExit)" in out.getvalue()

    def test_b07_process_exit_releases_the_lock(self, tmp_path):
        """The operating-system backstop the cleanup report relies on."""
        seed([S.AMBIGUOUS])
        code = ("import os\n"
                "from core.mutation_journal_record import JournalMode\n"
                "from core.mutation_journal_session import "
                "open_journal_session\n"
                "s = open_journal_session(mode=JournalMode.PAPER, "
                "account_id=%r, allow_create=False)\n"
                "os._exit(0)\n" % ACCOUNT)
        done = subprocess.run([sys.executable, "-I", "-B", "-c",
                               "import sys; sys.path.insert(0, %r)\n%s"
                               % (str(REPO), code)],
                              cwd=str(tmp_path), env=_child_env(),
                              capture_output=True, timeout=120)
        assert done.returncode == 0, done.stderr[-2000:]
        assert not lock_is_held()


# ===========================================================================
# B-09 Whole-pass cap and the cooperative deadline
# ===========================================================================

class TestCapAndDeadline:

    def test_b09_cap_exceeded_refuses_before_any_order_lookup(self, closes):
        seed([S.AMBIGUOUS, S.AMBIGUOUS, S.AMBIGUOUS])
        trading = Trading()
        factory = Factory(client_for(trading))
        code, out = go(argv=args(ACCOUNT, "60", "2"), factory=factory)
        assert code == CMD.EXIT_REFUSED
        assert "3 outstanding obligation(s) exceed --max-obligations 2" in out
        # Accurate ordering: the account check DID happen; lookups did not.
        assert len(factory.calls) == 1 and trading.calls == []
        assert "Broker contact: account/health check only." in out
        assert rows() == 0 and len(closes) == 1

    def test_b09_cap_equal_is_allowed(self):
        seed([S.AMBIGUOUS, S.AMBIGUOUS])
        code, out = go(argv=args(ACCOUNT, "60", "2"))
        assert code == CMD.EXIT_COMPLETE and rows() == 2

    def test_b09_deadline_after_a_completed_lookup_records_nothing(
            self, closes):
        seed([S.AMBIGUOUS, S.AMBIGUOUS])
        trading = Trading()
        # started=0; pass entry=1 (< 60); after lookup 1 = 100 (>= 60).
        code, out = go(factory=Factory(client_for(trading)),
                       mono=Mono([0.0, 1.0, 100.0]))
        assert code == CMD.EXIT_INCOMPLETE
        assert len(trading.calls) == 1 and rows() == 0
        assert "cooperative deadline was reached" in out
        assert len(closes) == 1

    def test_b09_deadline_at_pass_entry_makes_no_lookup(self):
        seed([S.AMBIGUOUS])
        trading = Trading()
        code, out = go(factory=Factory(client_for(trading)),
                       mono=Mono([0.0, 60.0]))
        assert code == CMD.EXIT_INCOMPLETE
        assert trading.calls == [] and rows() == 0

    def test_b09_the_deadline_cannot_stop_an_in_flight_lookup(self):
        cids = seed([S.AMBIGUOUS])
        mono = Mono([0.0, 1.0])
        trading = Trading({cids[0]: lambda cid: (
            mono.values.__setitem__(0, 500.0), sdk_order(cid))[1]})
        code, out = go(factory=Factory(client_for(trading)), mono=mono)
        # The lookup ran to completion past the deadline; only the check
        # after it refused, and nothing was recorded.
        assert len(trading.calls) == 1
        assert code == CMD.EXIT_INCOMPLETE and rows() == 0

    def test_b09_canonical_timestamps_come_from_the_wall_clock(self):
        seed([S.AMBIGUOUS])
        wall = Wall()
        mono = Mono([0.0])
        code, out = go(mono=mono, wall=wall)
        assert code == CMD.EXIT_COMPLETE
        assert wall.calls == 2                  # entry + after the lookup
        stamp = (T0 + dt.timedelta(hours=1, seconds=2)).isoformat()
        assert stamp in journal_path().read_text()

    def test_b09_not_recorded_after_an_invalid_wall_reading(self):
        cids = seed([S.AMBIGUOUS])
        wall = Wall([T0 + dt.timedelta(hours=1),
                     dt.datetime(2026, 10, 23, 16, 0)])   # naive
        code, out = go(wall=wall)
        assert code == CMD.EXIT_INCOMPLETE
        assert "Nothing recorded: clock_invalid at %s." % cids[0] in out


# ===========================================================================
# Recorder refusals, aborts and defects are reported, never resolved
# ===========================================================================

class TestRecorderOutcomes:

    @pytest.mark.parametrize("reason", [RecordingRefusal.RECORDER_BUSY,
                                        RecordingRefusal.RECORDER_GUARD_ORPHANED])
    def test_guard_refusals(self, reason, monkeypatch, closes):
        seed([S.AMBIGUOUS])

        def refuse(**kw):
            raise SubmissionObservationRecordingRefused(reason)

        monkeypatch.setattr(CMD, "record_submission_observations", refuse)
        code, out = go()
        assert code == CMD.EXIT_REFUSED
        assert "(%s)" % reason.value in out and len(closes) == 1
        assert ("new process" in out) is (
            reason is RecordingRefusal.RECORDER_GUARD_ORPHANED)

    def test_ownership_conflict_aborts(self, closes):
        cids = seed([S.AMBIGUOUS, S.AMBIGUOUS])
        same = str(uuid.uuid4())
        trading = Trading({c: (lambda cid: sdk_order(cid, id=same))
                           for c in cids})
        code, out = go(factory=Factory(client_for(trading)))
        assert code == CMD.EXIT_FAILED
        assert "Observation aborted (broker_id_conflict)" in out
        assert rows() == 0 and len(closes) == 1 and same not in out

    def test_defect_is_reported(self, monkeypatch):
        seed([S.AMBIGUOUS])

        def defect(**kw):
            raise SubmissionObservationRecorderDefect(0)

        monkeypatch.setattr(CMD, "record_submission_observations", defect)
        code, out = go()
        assert code == CMD.EXIT_FAILED and "recorder defect" in out


# ===========================================================================
# Arguments, --help and the SIGINT precondition (B-10)
# ===========================================================================

class TestArgumentsAndSigint:

    def test_help_exits_zero_before_anything(self, opens, capsys):
        factory = Factory(client_for(Trading()))
        out = io.StringIO()
        code = CMD.run(["--help"], stream=out, client_factory=factory,
                       config_loader=lambda p: pytest.fail("config read"))
        assert code == 0 and opens == [] and factory.calls == []
        assert "--deadline-seconds" in capsys.readouterr().out
        assert out.getvalue() == ""

    @pytest.mark.parametrize("argv", [
        [],
        ["--deadline-seconds", "60", "--max-obligations", "5"],
        ["--expected-account", ACCOUNT, "--max-obligations", "5"],
        ["--expected-account", ACCOUNT, "--deadline-seconds", "60"],
        args(ACCOUNT, "60", "5", "--bogus", "SECRET-VALUE-XYZ"),
    ])
    def test_missing_or_unknown_arguments_refused_without_echo(
            self, argv, opens, capsys):
        code, out = go(argv=argv)
        captured = capsys.readouterr()
        assert code == CMD.EXIT_REFUSED and opens == []
        assert "invalid or missing arguments" in out
        for text in (out, captured.out, captured.err):
            assert "SECRET-VALUE-XYZ" not in text
            assert ACCOUNT not in text

    @pytest.mark.parametrize("value", ["0", "-1", "nan", "inf", "-inf",
                                       "abc", "", "1e999"])
    def test_deadline_must_be_positive_finite(self, value, opens):
        code, out = go(argv=args(ACCOUNT, value, "5"))
        assert code == CMD.EXIT_REFUSED and opens == []
        # argparse reads "-inf" as an option flag, so it is refused as an
        # invalid argument instead -- still refused, still not echoed.
        assert ("--deadline-seconds must be a number." in out
                or "--deadline-seconds must be positive and finite." in out
                or (value == "-inf"
                    and "invalid or missing arguments" in out))
        if value:                                # never echoed back
            assert "Refused: " + value not in out
            assert ("'%s'" % value) not in out

    @pytest.mark.parametrize("value", ["0", "-3", "1.5", "abc", "", "+5",
                                       " 5", "١٢"])
    def test_cap_must_be_a_positive_integer(self, value, opens):
        code, out = go(argv=args(ACCOUNT, "60", value))
        assert code == CMD.EXIT_REFUSED and opens == []
        assert "--max-obligations must be a positive integer" in out

    def test_blank_account_refused(self, opens):
        code, out = go(argv=args("   "))
        assert code == CMD.EXIT_REFUSED and opens == []

    def test_b10_non_default_sigint_refused_with_zero_reads(self, opens):
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        factory = Factory(client_for(Trading()))
        code, out = go(factory=factory,
                       loader=lambda p: pytest.fail("config read"))
        assert code == CMD.EXIT_REFUSED
        assert "SIGINT is not Python's default handler" in out
        assert opens == [] and factory.calls == []

    def test_b10_a_custom_handler_is_also_refused(self, opens):
        signal.signal(signal.SIGINT, lambda *a: None)
        code, out = go()
        assert code == CMD.EXIT_REFUSED and opens == []


# ===========================================================================
# The real entry point, in a stripped child process (no .env, no broker)
# ===========================================================================

def _child_env():
    env = {k: v for k, v in os.environ.items()
           if not k.startswith("ALPACA_")}
    env.update(PYTHON_DOTENV_DISABLED="1", PYTHONDONTWRITEBYTECODE="1",
               PYTHONPATH=str(REPO))
    return env


def _module(tmp_path, argv, **kw):
    return subprocess.run(
        [sys.executable, "-B", "-m", "core.submission_observation_command"]
        + argv, cwd=str(tmp_path), env=_child_env(), capture_output=True,
        text=True, timeout=180, **kw)


class TestEntryPoint:

    def test_module_help_exits_zero_and_touches_nothing(self, tmp_path):
        done = _module(tmp_path, ["--help"])
        assert done.returncode == 0, done.stderr[-2000:]
        assert "--max-obligations" in done.stdout
        assert not (tmp_path / "state").exists()

    def test_module_invalid_arguments_exit_two_without_echo(self, tmp_path):
        done = _module(tmp_path, ["--bogus", "SECRET-VALUE-XYZ"])
        assert done.returncode == CMD.EXIT_REFUSED
        assert "SECRET-VALUE-XYZ" not in done.stdout + done.stderr
        assert not (tmp_path / "state").exists()

    def test_module_ignored_sigint_is_refused(self, tmp_path):
        done = _module(
            tmp_path, args(),
            preexec_fn=lambda: signal.signal(signal.SIGINT, signal.SIG_IGN))
        assert done.returncode == CMD.EXIT_REFUSED, done.stderr[-2000:]
        assert "SIGINT is not Python's default handler" in done.stdout
        assert not (tmp_path / "state").exists()
