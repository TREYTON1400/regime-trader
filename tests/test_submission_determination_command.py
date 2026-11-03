"""
tests/test_submission_determination_command.py -- F17 S1 Stage 1.

The explicitly invoked PAPER determination command (contract Revision 3
§8): lock-first acquisition, PAPER and account provenance, the cooperative
deadline and the whole-pass cap, exit codes, close-once cleanup and its
precedence, redacted structured output, and no release/force/override
option. Check-only and non-resolving: every obligation stays blocking.

Offline: `.env` loading disabled before any core import, no credentials,
test-local journals (cwd moved into tmp_path), an exact `AlpacaClient`
built with `__new__` over a fake `_trading`, and genuine construction,
sockets, SDK mutators, the runtime and authority all trapped.
"""
import os
os.environ["PYTHON_DOTENV_DISABLED"] = "1"   # before ANY core import
import io                                    # noqa: E402
import signal                                # noqa: E402
import socket                                # noqa: E402
import sys                                   # noqa: E402

import pytest                                # noqa: E402
from alpaca.trading.client import TradingClient   # noqa: E402

import core.submission_determination_command as CMD   # noqa: E402
from core.alpaca_client import AlpacaClient  # noqa: E402
from core.mutation_authority import MutationAuthority   # noqa: E402
from core.mutation_journal import MutationJournalWriter   # noqa: E402
from core.mutation_journal_record import JournalState   # noqa: E402
from core.mutation_journal_session import open_journal_session   # noqa: E402
from core.mutation_replay_gate import ReplayEligibility   # noqa: E402
from core.mutation_runtime import MutationRuntime   # noqa: E402
from tests.test_submission_determination_eligibility import (  # noqa: E402
    Trading,
    sdk,
)
from tests.test_submission_observation_command import (  # noqa: E402
    ACCOUNT,
    CONFIG,
    Factory,
    Mono,
    Wall,
    fresh,
    journal_path,
    lock_is_held,
    seed,
)

S = JournalState
PAPER_ROW = '"record_type":"submission_determination"'
BLOCKING = "Every outstanding submission obligation remains blocking"
X = "a1b2c3d4-5e6f-4a7b-8c9d-0e1f2a3b4c5d"
BROKER_CALLS = []


@pytest.fixture(autouse=True)
def offline(tmp_path, monkeypatch):
    BROKER_CALLS.clear()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PYTHON_DOTENV_DISABLED", "1")
    for name in ("ALPACA_API_KEY", "ALPACA_SECRET_KEY", "ALPACA_PAPER"):
        monkeypatch.delenv(name, raising=False)
    previous = signal.getsignal(signal.SIGINT)
    signal.signal(signal.SIGINT, signal.default_int_handler)

    def bomb(label):
        def _boom(*a, **k):
            BROKER_CALLS.append(label)
            raise AssertionError("offline test reached " + label)
        return _boom
    monkeypatch.setattr(socket, "create_connection",
                        bomb("socket.create_connection"))
    monkeypatch.setattr(socket.socket, "connect", bomb("socket.connect"))
    monkeypatch.setattr(AlpacaClient, "__init__",
                        bomb("genuine AlpacaClient construction"))
    for name in ("submit_order", "cancel_order", "cancel_all_orders",
                 "liquidate_all", "_mutate_once", "get_positions",
                 "get_account"):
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
def opens(monkeypatch):
    calls = []
    real = CMD.open_journal_session

    def spy(**kwargs):
        calls.append(kwargs)
        return real(**kwargs)
    monkeypatch.setattr(CMD, "open_journal_session", spy)
    return calls


@pytest.fixture
def closes(monkeypatch):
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


def client_for(trading, *, paper=True, account=ACCOUNT):
    client = AlpacaClient.__new__(AlpacaClient)
    client._paper = paper
    client._account_id = account
    client._trading = trading
    client._with_retry = lambda fn, *a, **k: fn(*a, **k)
    client._rate_limit = lambda: None
    return client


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


def rows():
    return journal_path().read_text().count(PAPER_ROW)


# ===========================================================================
# Arguments and surface
# ===========================================================================

class TestSurface:

    def test_01_help_returns_zero_before_anything(self, opens):
        assert CMD.run(["--help"], stream=io.StringIO()) == CMD.EXIT_COMPLETE
        assert opens == []

    @pytest.mark.parametrize("argv", [
        [], ["--expected-account", "x"],
        args(deadline="0"), args(deadline="nan"), args(deadline="-1"),
        args(cap="0"), args(cap="1.5"), args(cap="-2"),
        args(account="  "), args() + ["--force"], args() + ["--release"],
        args() + ["--override"], args() + ["--resume"],
        args() + ["--secret-SHH"], args(account="--SHH"),
    ])
    def test_02_bad_arguments_refuse_without_echo(self, opens, argv):
        code, out = go(argv=argv)
        assert code == CMD.EXIT_REFUSED
        assert "SHH" not in out
        assert opens == []

    def test_03_no_release_force_or_override_option_exists(self):
        parser = CMD._build_parser()
        dests = {a.dest for a in parser._actions}
        assert dests == {"help", "expected_account", "deadline_seconds",
                         "max_obligations", "config"}

    def test_04_exit_codes_mirror_the_observation_command(self):
        from core import submission_observation_command as OBS
        for name in ("EXIT_COMPLETE", "EXIT_REFUSED", "EXIT_INCOMPLETE",
                     "EXIT_UNCERTAIN", "EXIT_FAILED",
                     "EXIT_ATTENTION_CLEANUP", "EXIT_INTERRUPTED"):
            assert getattr(CMD, name) == getattr(OBS, name), name

    def test_05_sigint_must_be_default(self, opens):
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        code, out = go()
        assert code == CMD.EXIT_REFUSED and "SIGINT" in out
        assert opens == []


# ===========================================================================
# Acquisition and provenance (lock first)
# ===========================================================================

class TestAcquisition:

    def test_10_live_is_refused_before_open_or_client(self, opens):
        seed([S.AMBIGUOUS])
        factory = Factory(client_for(Trading()))
        code, out = go(factory=factory,
                       loader=lambda p: {"broker": {"paper_trading": False}})
        assert code == CMD.EXIT_REFUSED and "LIVE" in out
        assert opens == [] and factory.calls == []

    def test_11_missing_journal_is_never_created(self, opens):
        factory = Factory(client_for(Trading()))
        code, out = go(factory=factory)
        assert code == CMD.EXIT_REFUSED
        assert not journal_path().exists()
        assert [o["allow_create"] for o in opens] == [False]
        assert factory.calls == []

    def test_12_a_held_journal_refuses_with_no_broker_contact(self):
        seed([S.AMBIGUOUS])
        holder = open_journal_session(mode=CMD.JournalMode.PAPER,
                                      account_id=ACCOUNT, allow_create=False)
        try:
            factory = Factory(client_for(Trading()))
            code, out = go(factory=factory)
            assert code == CMD.EXIT_REFUSED and "held by another" in out
            assert factory.calls == []
        finally:
            holder.close()

    def test_13_client_is_built_only_under_the_lock(self, opens):
        seed([S.AMBIGUOUS])
        seen = []
        factory = Factory(client_for(Trading()),
                          action=lambda: seen.append(lock_is_held()))
        code, _ = go(factory=factory)
        assert code == CMD.EXIT_COMPLETE and seen == [True]

    def test_14_wrong_broker_account_or_mode_refuses(self):
        seed([S.AMBIGUOUS])
        for client in (client_for(Trading(), account="other-account"),
                       client_for(Trading(), paper=False)):
            trading = client._trading
            code, out = go(factory=Factory(client))
            assert code == CMD.EXIT_REFUSED
            assert trading.calls == []
            assert ACCOUNT not in out

    def test_15_cap_refuses_before_any_lookup(self):
        seed([S.AMBIGUOUS, S.PREPARED])
        trading = Trading()
        code, out = go(argv=args(cap="1"),
                       factory=Factory(client_for(trading)))
        assert code == CMD.EXIT_REFUSED and "exceed" in out
        assert trading.calls == []
        assert rows() == 0


# ===========================================================================
# The pass, reporting and redaction
# ===========================================================================

class TestPassAndReport:

    def test_20_records_reports_and_stays_blocking(self, closes):
        cids = seed([S.AMBIGUOUS])
        code, out = go()
        assert code == CMD.EXIT_COMPLETE
        assert rows() == 1
        assert "%s recorded - current" % cids[0] in out
        assert BLOCKING in out and "not authorised for operational use" in out
        assert ACCOUNT not in out and X not in out
        assert len(closes) == 1
        reconciliation, eligibility = fresh()
        assert reconciliation == tuple(cids)
        assert eligibility is ReplayEligibility.RECONCILIATION_REQUIRED

    def test_21_ineligible_reports_reason_and_exit_zero(self):
        cids = seed([S.PREPARED])
        trading = Trading({cids[0]: sdk(cids[0], status="new")})
        code, out = go(factory=Factory(client_for(trading)))
        assert code == CMD.EXIT_COMPLETE
        assert "%s refused status_not_dead none" % cids[0] in out
        assert rows() == 0

    def test_22_no_obligations(self):
        seed([S.ACKNOWLEDGED])
        code, out = go()
        assert code == CMD.EXIT_COMPLETE and "No outstanding" in out

    def test_23_deadline_records_nothing_and_exits_three(self, closes):
        seed([S.AMBIGUOUS, S.PREPARED])
        code, out = go(mono=Mono([0.0, 0.0, 0.0, 120.0]))
        assert code == CMD.EXIT_INCOMPLETE and "deadline" in out
        assert rows() == 0 and len(closes) == 1

    def test_24_legacy_duplicate_aborts_exit_five(self):
        seed([S.ACKNOWLEDGED, S.PREPARED])
        # Force a legacy duplicate: give the second intent the first's id.
        from core.mutation_journal_record import TransitionRecord
        s = open_journal_session(mode=CMD.JournalMode.PAPER,
                                 account_id=ACCOUNT, allow_create=False)
        try:
            ack = [i for i in s.replay.intents.values()
                   if i.state is S.ACKNOWLEDGED][0]
            other = [i for i in s.replay.intents.values()
                     if i.state is S.PREPARED][0]
            s.writer.append_transition_at_next_seq(TransitionRecord(
                journal_schema=1, client_order_id=other.client_order_id,
                seq=0, prev_state=S.PREPARED, state=S.UNRESOLVED,
                transition_at=ack.prepared.created_at,
                broker_order_id=ack.broker_order_id, last_observation=None))
        finally:
            s.close()
        trading = Trading()
        code, out = go(factory=Factory(client_for(trading)))
        assert code == CMD.EXIT_FAILED
        assert "broker_id_conflict" in out and trading.calls == []

    def test_25_uncertain_append_exits_four(self, monkeypatch):
        seed([S.AMBIGUOUS])
        import core.mutation_journal as J

        def _fail(fd):
            raise OSError("barrier")
        monkeypatch.setattr(J, "_durability_barrier", _fail)
        code, out = go()
        assert code == CMD.EXIT_UNCERTAIN and "UNCERTAIN" in out

    def test_26_close_failure_upgrades_to_six(self, monkeypatch):
        seed([S.AMBIGUOUS])
        real = MutationJournalWriter.close

        def bad_close(self):
            real(self)
            raise OSError("close failed")
        monkeypatch.setattr(MutationJournalWriter, "close", bad_close)
        code, out = go()
        assert code == CMD.EXIT_ATTENTION_CLEANUP
        assert "NOT proven released" in out

    def test_27_interrupt_is_reraised_after_close_once(self, closes):
        seed([S.AMBIGUOUS])

        def interrupt(cid):
            raise KeyboardInterrupt()
        out = io.StringIO()
        with pytest.raises(KeyboardInterrupt):
            CMD.run(args(), stream=out,
                    client_factory=Factory(client_for(Trading(
                        default=interrupt))),
                    config_loader=lambda p: CONFIG, monotonic=Mono(),
                    wall_clock=Wall())
        assert len(closes) == 1
        assert "re-raised after cleanup" in out.getvalue()
        assert not lock_is_held()

    def test_28_exception_messages_are_never_printed(self):
        seed([S.AMBIGUOUS])

        def boom(config):
            raise RuntimeError("secret-token-123 " + ACCOUNT)
        code, out = go(factory=boom)
        assert code == CMD.EXIT_REFUSED and "RuntimeError" in out
        assert "secret-token-123" not in out and ACCOUNT not in out
