"""
tests/test_mutation_journal_provisioning.py

The first-run journal creation authority (audit F17).

WHAT THIS SUITE IS ABOUT. `core/mutation_journal_provisioning.py` is the one
production module permitted to pass `allow_create=True`. Everything here
exists to prove that the permission is narrow: that it cannot be reached
without a person, cannot be reached in live mode, cannot be reached against
the wrong account, and cannot be used to replace a journal that already
exists in any state -- valid, corrupt, foreign or locked.

NO NETWORK, EVER. The broker client is injected. `AlpacaClient` itself is
never constructed: it loads credentials and performs a real health check,
and a test that needed either would be testing the venue rather than this
module. An autouse fixture makes any socket use in this file an error.

THE ORDER OF REFUSALS IS ITSELF TESTED, not just the refusals. A live
refusal that fired after the journal was created would still "refuse", and
would still be useless. Several tests below assert on what did NOT happen --
no client built, no session opened, no file on disk -- because that is the
only way to state an ordering claim.
"""
from __future__ import annotations

import ast
import hashlib
import json
import os
import pathlib
import subprocess
import sys

import pytest

from tests import f17_tripwire as tw
import yaml

from core.mutation_journal import (
    DEFAULT_JOURNAL_ROOT,
    JournalMode,
    MutationJournalError,
    account_fingerprint,
    default_journal_path,
)
from core.mutation_journal_replay import (
    JournalEnvironmentError,
    JournalNotFoundError,
)
from core.mutation_journal import JournalExistsError, JournalLockError
from core.mutation_journal_session import (
    JournalOrigin,
    open_journal_session,
)

import core.mutation_journal_provisioning as P
from core.mutation_journal_provisioning import (
    CONFIRMATION_PHRASE,
    EXIT_INCOMPLETE,
    EXIT_JOURNAL_ERROR,
    EXIT_OK,
    EXIT_REFUSED,
    ProvisioningIncomplete,
    ProvisioningRefused,
    provision_paper_journal,
)

MODULE = "core/mutation_journal_provisioning.py"

ACCOUNT_A = "7b2f1e04-9a1c-4c1f-8a3e-5d9b2c6f1a77"
ACCOUNT_B = "1c9d3a55-2b6e-4f80-9d11-8e7a4c2b0f31"

PAPER_CONFIG = {"broker": {"paper_trading": True}}
LIVE_CONFIG = {"broker": {"paper_trading": False}}


# ---------------------------------------------------------------------------
# Fixtures and doubles
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    """Any socket use in this module is a bug; make it loud rather than slow."""
    import socket

    def _boom(*args, **kwargs):
        raise AssertionError("this suite must not reach the network")

    monkeypatch.setattr(socket.socket, "connect", _boom, raising=False)
    monkeypatch.setattr(socket, "create_connection", _boom, raising=False)


@pytest.fixture(autouse=True)
def _neutral_env(monkeypatch):
    """
    ALPACA_PAPER expresses an INDEPENDENT opinion about trading mode, and
    `_refuse_live_request` asks the client's own parser for it. Left set by
    an outer shell it would silently decide these tests, so it is removed
    and each test that cares sets it explicitly.
    """
    monkeypatch.delenv("ALPACA_PAPER", raising=False)


class _FakeStdin:
    """Just enough of a stdin to answer `isatty()`."""

    def __init__(self, tty: bool = True) -> None:
        self._tty = tty
        self.isatty_calls = 0

    def isatty(self) -> bool:
        self.isatty_calls += 1
        return self._tty


class _NotAStdin:
    """A stdin-ish object with no `isatty` at all. Must be refused."""


class _FakeClient:
    """
    A read-only stand-in for `AlpacaClient`.

    It carries `_paper` because that is the attribute provisioning reads for
    the authoritative resolved mode, and it records every call so a test can
    assert that no mutation method was reached -- any attribute this double
    does not define would raise, which is itself the proof for the broker
    mutation tests below.
    """

    def __init__(self, *, account_id=ACCOUNT_A, paper=True, identity_exc=None):
        self._paper = paper
        self._account_id = account_id
        self._identity_exc = identity_exc
        self.calls = []

    def account_identity(self):
        self.calls.append("account_identity")
        if self._identity_exc is not None:
            raise self._identity_exc
        return self._account_id


def _factory(**kwargs):
    """A `client_factory` that records every client it builds."""
    built = []

    def build(config):
        built.append(config)
        client = _FakeClient(**kwargs)
        build.clients.append(client)
        return client

    build.configs = built
    build.clients = []
    return build


def _never_built():
    """A `client_factory` that fails if it is called at all."""

    def build(config):
        raise AssertionError(
            "a broker client was constructed; the refusal came too late")

    build.clients = []
    return build


def _path(tmp_path) -> str:
    return str(tmp_path / "mj" / "paper" / "journal.jsonl")


def _provision(tmp_path, **overrides):
    """
    Call provisioning with safe test defaults; override one thing per test.

    Defaults are the HAPPY path -- paper config, a TTY, the exact phrase, a
    client that agrees with the expected account -- so every test below
    reads as "this one thing was wrong".
    """
    kwargs = dict(
        expected_account_id=ACCOUNT_A,
        client_factory=_factory(),
        path=_path(tmp_path),
        base=str(tmp_path),
        stdin=_FakeStdin(True),
        prompt=lambda _p: CONFIRMATION_PHRASE,
        stream=_Sink(),
    )
    config = overrides.pop("config", PAPER_CONFIG)
    kwargs.update(overrides)
    return provision_paper_journal(config, **kwargs)


class _Sink:
    """Swallows the operator banner so test output stays readable."""

    def write(self, _text):  # noqa: D102
        return None

    def flush(self):  # noqa: D102
        return None


def _seed_journal(tmp_path, *, account_id=ACCOUNT_A, mode=JournalMode.PAPER):
    """One real, closed journal at the test path."""
    session = open_journal_session(
        mode=mode, account_id=account_id, base=str(tmp_path),
        path=_path(tmp_path), allow_create=True)
    session.close()
    return _path(tmp_path)


def _sha(path) -> str:
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def _repo_root() -> pathlib.Path:
    return pathlib.Path(__file__).resolve().parent.parent


def _source(relpath: str = MODULE) -> str:
    return (_repo_root() / relpath).read_text()


def _code_only(relpath: str = MODULE) -> str:
    """
    The module's source with every docstring removed.

    THE MODULE DELIBERATELY NAMES WHAT IT MUST NOT DO -- it explains at
    length that it never constructs a `MutationRuntime`, never deletes a
    journal and never reaches a broker mutation. A whole-file substring ban
    would therefore fail on the EXPLANATION and pass on deleting it, which
    is exactly backwards. Every structural assertion below runs against
    code, matching the idiom the rest of this layer already uses.
    """
    tree = ast.parse(_source(relpath))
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
    return ast.unparse(ast.fix_missing_locations(tree))


# ===========================================================================
# 01-06  PAPER CREATION SUCCESS
# ===========================================================================

class TestCreationSuccess:

    def test_01_absent_paper_journal_is_created(self, tmp_path):
        """The whole point: an absent journal becomes a real one."""
        created = _provision(tmp_path)
        assert created == _path(tmp_path)
        assert os.path.exists(created)

    def test_02_the_header_binds_paper_and_the_broker_account(self, tmp_path):
        """
        The binding comes from the BROKER's identity, and only its hash is
        stored -- the raw account id must never reach the file.
        """
        created = _provision(tmp_path)
        header = json.loads(pathlib.Path(created).read_text()
                            .splitlines()[0])["payload"]
        assert header["mode"] == "paper"
        assert header["account_fingerprint"] == account_fingerprint(
            JournalMode.PAPER, ACCOUNT_A)
        assert ACCOUNT_A not in pathlib.Path(created).read_text()

    def test_03_the_journal_is_resumable_without_creation_authority(self, tmp_path):
        """
        The claim provisioning makes to the operator: ordinary startup, which
        may never create, can now open this.
        """
        _provision(tmp_path)
        session = open_journal_session(
            mode=JournalMode.PAPER, account_id=ACCOUNT_A,
            base=str(tmp_path), path=_path(tmp_path), allow_create=False)
        try:
            assert session.origin is JournalOrigin.RESUMED
            assert session.replay is not None
        finally:
            session.close()

    def test_04_no_session_outlives_a_successful_run(self, tmp_path):
        """
        Both sessions are closed, so the `flock` is gone. If either leaked,
        this reopen would raise `JournalLockError` instead.
        """
        _provision(tmp_path)
        again = open_journal_session(
            mode=JournalMode.PAPER, account_id=ACCOUNT_A,
            base=str(tmp_path), path=_path(tmp_path), allow_create=False)
        again.close()

    def test_05_permissions_come_from_the_writer(self, tmp_path):
        """
        0o600 on the file and 0o700 on the owned directories. Provisioning
        does not restate this policy; it inherits F17-3b's.
        """
        created = _provision(tmp_path)
        assert os.stat(created).st_mode & 0o777 == 0o600
        assert os.stat(os.path.dirname(created)).st_mode & 0o777 == 0o700

    def test_05a_the_brokers_identity_is_what_binds_the_journal(self):
        """
        STRUCTURAL, AND IT HAS TO BE. By the time creation is reached the
        operator's expected id and the broker's actual id are EQUAL -- the
        mismatch check guarantees it -- so swapping one for the other is
        behaviourally invisible and no test over inputs and outputs can see
        it. A sensitivity mutant that bound the journal to the OPERATOR's
        string escaped the entire behavioural suite for exactly that reason.

        IT STILL MATTERS. The equality check is one line, and if it were
        ever weakened, relaxed for a support case, or reordered after the
        open, the binding would silently follow whatever the operator typed
        rather than what the venue reported. Pinning the ARGUMENT keeps the
        provenance true independently of the check that currently makes the
        two agree -- defence in depth, asserted where the depth actually is.
        """
        tree = ast.parse(_code_only())
        creating = [n for n in ast.walk(tree)
                    if isinstance(n, ast.Call)
                    and any(k.arg == "allow_create"
                            and ast.unparse(k.value) == "True"
                            for k in n.keywords)]
        assert len(creating) == 1, [ast.unparse(c) for c in creating]
        account_args = [ast.unparse(k.value) for k in creating[0].keywords
                        if k.arg == "account_id"]
        assert account_args == ["actual"], account_args

    def test_06_the_expected_account_is_only_a_veto(self, tmp_path):
        """
        The BROKER's identity binds the journal. Proven by giving the double
        an account that matches the operator's -- and checking the
        fingerprint is derived from the value the client returned.
        """
        factory = _factory(account_id=ACCOUNT_A)
        created = _provision(tmp_path, client_factory=factory)
        header = json.loads(pathlib.Path(created).read_text()
                            .splitlines()[0])["payload"]
        assert header["account_fingerprint"] == account_fingerprint(
            JournalMode.PAPER, ACCOUNT_A)
        assert factory.clients[0].calls == ["account_identity"]


# ===========================================================================
# 07-12  LIVE IS REFUSED FIRST
# ===========================================================================

class TestLiveRefused:

    def test_07_live_config_is_refused(self, tmp_path):
        with pytest.raises(ProvisioningRefused, match="LIVE trading"):
            _provision(tmp_path, config=LIVE_CONFIG,
                       client_factory=_never_built())

    def test_08_live_refusal_creates_no_file(self, tmp_path):
        with pytest.raises(ProvisioningRefused):
            _provision(tmp_path, config=LIVE_CONFIG,
                       client_factory=_never_built())
        assert not os.path.exists(_path(tmp_path))
        assert not os.path.exists(os.path.dirname(_path(tmp_path)))

    def test_09_live_refusal_precedes_the_broker_client(self, tmp_path):
        """
        LOAD-BEARING ORDERING. `_never_built` raises if a client is
        constructed, so this fails loudly if the refusal ever moves after
        broker construction -- at which point credentials would have been
        read and a health check performed for a mode we refuse anyway.
        """
        factory = _never_built()
        with pytest.raises(ProvisioningRefused, match="LIVE"):
            _provision(tmp_path, config=LIVE_CONFIG, client_factory=factory)
        assert factory.clients == []

    def test_10_live_refusal_precedes_confirmation(self, tmp_path):
        """A live request is not something an operator may confirm past."""
        def _prompt(_p):
            raise AssertionError("the operator was asked about a live journal")

        with pytest.raises(ProvisioningRefused, match="LIVE"):
            _provision(tmp_path, config=LIVE_CONFIG, prompt=_prompt,
                       client_factory=_never_built())

    def test_11_live_env_alone_is_refused(self, tmp_path, monkeypatch):
        """
        ALPACA_PAPER is an INDEPENDENT input: paper config plus a live
        environment is still a live request.
        """
        monkeypatch.setenv("ALPACA_PAPER", "false")
        with pytest.raises(ProvisioningRefused) as excinfo:
            _provision(tmp_path, client_factory=_never_built())
        # Paper config PLUS a live environment is a DISAGREEMENT, and
        # `_resolve_trading_mode` refuses that outright rather than picking
        # a winner -- a stronger refusal than "live was requested", and the
        # reason this asserts the outcome rather than one wording.
        assert "could not be resolved" in str(excinfo.value)
        assert not os.path.exists(_path(tmp_path))

    def test_11a_live_config_with_a_live_environment_is_refused(
            self, tmp_path, monkeypatch):
        """Both inputs agreeing on live is still, emphatically, live."""
        monkeypatch.setenv("ALPACA_PAPER", "false")
        with pytest.raises(ProvisioningRefused, match="LIVE"):
            _provision(tmp_path, config=LIVE_CONFIG,
                       client_factory=_never_built())
        assert not os.path.exists(_path(tmp_path))

    def test_12_unresolvable_mode_is_refused_not_assumed_paper(
            self, tmp_path, monkeypatch):
        """
        A malformed ALPACA_PAPER must not resolve to "probably paper".
        "Not knowable" is a refusal.
        """
        monkeypatch.setenv("ALPACA_PAPER", "maybe")
        with pytest.raises(ProvisioningRefused, match="could not be resolved"):
            _provision(tmp_path, client_factory=_never_built())
        assert not os.path.exists(_path(tmp_path))


# ===========================================================================
# 13-18  OPERATOR CONFIRMATION
# ===========================================================================

class TestConfirmation:

    def test_13_non_tty_is_refused(self, tmp_path):
        with pytest.raises(ProvisioningRefused, match="not a TTY"):
            _provision(tmp_path, stdin=_FakeStdin(False),
                       client_factory=_never_built())

    def test_14_non_tty_creates_nothing(self, tmp_path):
        with pytest.raises(ProvisioningRefused):
            _provision(tmp_path, stdin=_FakeStdin(False),
                       client_factory=_never_built())
        assert not os.path.exists(_path(tmp_path))

    def test_15_a_stdin_without_isatty_is_refused(self, tmp_path):
        """
        Fails closed on a substitute stdin rather than treating a missing
        `isatty` as permission.
        """
        with pytest.raises(ProvisioningRefused, match="not a TTY"):
            _provision(tmp_path, stdin=_NotAStdin(),
                       client_factory=_never_built())

    def test_16_wrong_phrase_is_refused(self, tmp_path):
        with pytest.raises(ProvisioningRefused, match="confirmation phrase"):
            _provision(tmp_path, prompt=lambda _p: "yes",
                       client_factory=_never_built())
        assert not os.path.exists(_path(tmp_path))

    def test_17_eof_is_refused_rather_than_raising(self, tmp_path):
        """
        A closed stdin is a refusal, not a traceback -- and never an accept.
        """
        def _prompt(_p):
            raise EOFError

        with pytest.raises(ProvisioningRefused, match="confirmation phrase"):
            _provision(tmp_path, prompt=_prompt, client_factory=_never_built())

    def test_18_the_phrase_is_not_the_live_phrase(self):
        """
        Provisioning-specific wording: training an operator to type the live
        phrase for a paper action is how the live phrase stops meaning live.
        """
        from core.alpaca_client import AlpacaClient
        assert CONFIRMATION_PHRASE != AlpacaClient.LIVE_CONFIRMATION
        assert "PAPER" in CONFIRMATION_PHRASE


# ===========================================================================
# 19-25  ACCOUNT IDENTITY
# ===========================================================================

class TestAccountIdentity:

    def test_19_identity_failure_creates_nothing(self, tmp_path):
        """A failed identity read is the reason NOT to create, not licence."""
        factory = _factory(identity_exc=RuntimeError("health check has not run"))
        with pytest.raises(ProvisioningRefused, match="could not be established"):
            _provision(tmp_path, client_factory=factory)
        assert not os.path.exists(_path(tmp_path))

    def test_20_mismatch_is_refused(self, tmp_path):
        factory = _factory(account_id=ACCOUNT_B)
        with pytest.raises(ProvisioningRefused, match="not the account named"):
            _provision(tmp_path, expected_account_id=ACCOUNT_A,
                       client_factory=factory)
        assert not os.path.exists(_path(tmp_path))

    def test_21_mismatch_message_masks_both_accounts(self, tmp_path):
        """Neither the broker's nor the operator's id appears in full."""
        factory = _factory(account_id=ACCOUNT_B)
        with pytest.raises(ProvisioningRefused) as excinfo:
            _provision(tmp_path, expected_account_id=ACCOUNT_A,
                       client_factory=factory)
        text = str(excinfo.value)
        assert ACCOUNT_A not in text
        assert ACCOUNT_B not in text

    def test_22_a_missing_expected_account_is_refused(self, tmp_path):
        for bad in ("", "   ", None, 7):
            with pytest.raises(ProvisioningRefused, match="expected account"):
                _provision(tmp_path, expected_account_id=bad,
                           client_factory=_never_built())

    def test_23_a_blank_broker_identity_is_refused(self, tmp_path):
        factory = _factory(account_id="   ")
        with pytest.raises(ProvisioningRefused):
            _provision(tmp_path, client_factory=factory)
        assert not os.path.exists(_path(tmp_path))

    def test_24_a_non_paper_client_is_refused_after_construction(self, tmp_path):
        """
        THE SECOND MODE CHECK, and it is not redundant. Config requested
        paper; the client resolved live. The journal's mode must follow the
        RESOLUTION, so this refuses rather than binding a paper journal for
        a live client.
        """
        factory = _factory(paper=False)
        with pytest.raises(ProvisioningRefused, match="did not resolve to"):
            _provision(tmp_path, client_factory=factory)
        assert not os.path.exists(_path(tmp_path))

    def test_25_a_client_without_a_resolved_mode_is_refused(self, tmp_path):
        """
        Anything other than exactly True is not-paper. A client whose mode
        cannot be read must not be assumed safe.
        """
        class _NoMode:
            def __init__(self, config):
                pass

            def account_identity(self):
                return ACCOUNT_A

        with pytest.raises(ProvisioningRefused, match="did not resolve to"):
            _provision(tmp_path, client_factory=_NoMode)
        assert not os.path.exists(_path(tmp_path))


# ===========================================================================
# 26-31  AN EXISTING JOURNAL IS NEVER REPLACED
# ===========================================================================

class TestExistingJournal:

    def test_26_an_existing_journal_is_refused(self, tmp_path):
        _seed_journal(tmp_path)
        with pytest.raises(ProvisioningRefused, match="already exists"):
            _provision(tmp_path)

    def test_27_an_existing_journal_is_byte_identical_afterwards(self, tmp_path):
        """No truncate, no rotate, no overwrite, no 'ensure exists'."""
        created = _seed_journal(tmp_path)
        before = _sha(created)
        with pytest.raises(ProvisioningRefused):
            _provision(tmp_path)
        assert _sha(created) == before

    def test_28_the_refusal_releases_the_lock(self, tmp_path):
        """
        Refusing on RESUMED must still close the session it adopted, or the
        next start would refuse for the wrong reason.
        """
        _seed_journal(tmp_path)
        with pytest.raises(ProvisioningRefused):
            _provision(tmp_path)
        session = open_journal_session(
            mode=JournalMode.PAPER, account_id=ACCOUNT_A,
            base=str(tmp_path), path=_path(tmp_path), allow_create=False)
        session.close()

    def test_29_a_second_run_refuses_rather_than_succeeding(self, tmp_path):
        """
        DELIBERATELY NOT IDEMPOTENT. A silent no-op is exactly what would
        make this safe to put in a startup script.
        """
        _provision(tmp_path)
        with pytest.raises(ProvisioningRefused, match="already exists"):
            _provision(tmp_path)

    def test_30_a_second_run_does_not_change_the_bytes(self, tmp_path):
        created = _provision(tmp_path)
        before = _sha(created)
        with pytest.raises(ProvisioningRefused):
            _provision(tmp_path)
        assert _sha(created) == before

    def test_31_there_is_no_force_or_overwrite_option(self):
        """
        Every refusal above would be undone by a documented flag. None
        exists, in the parser or in the code.
        """
        parser_src = _code_only()
        for forbidden in ("--force", "--overwrite", "--yes", "--replace",
                          "--rotate", "--reset"):
            assert forbidden not in parser_src, forbidden


# ===========================================================================
# 32-38  INVALID / FOREIGN / LOCKED JOURNALS
# ===========================================================================

class TestInvalidJournal:

    def test_32_a_zero_byte_file_is_not_absence(self, tmp_path):
        """
        A partial create leaves bytes behind. Those bytes are evidence of a
        journal, NOT of absence, and creation must stay unreachable.
        """
        target = pathlib.Path(_path(tmp_path))
        target.parent.mkdir(parents=True)
        target.write_bytes(b"")
        with pytest.raises(MutationJournalError) as excinfo:
            _provision(tmp_path)
        assert not isinstance(excinfo.value, JournalNotFoundError)
        assert target.read_bytes() == b""

    def test_33_a_truncated_header_is_refused_and_preserved(self, tmp_path):
        target = pathlib.Path(_path(tmp_path))
        target.parent.mkdir(parents=True)
        target.write_bytes(b'{"payload": {"record_type": "hea')
        before = _sha(target)
        with pytest.raises(MutationJournalError):
            _provision(tmp_path)
        assert _sha(target) == before

    def test_34_a_corrupt_journal_is_refused_and_preserved(self, tmp_path):
        created = _seed_journal(tmp_path)
        pathlib.Path(created).write_text("not json at all\n")
        before = _sha(created)
        with pytest.raises(MutationJournalError):
            _provision(tmp_path)
        assert _sha(created) == before

    def test_35_another_accounts_journal_is_refused(self, tmp_path):
        created = _seed_journal(tmp_path, account_id=ACCOUNT_B)
        before = _sha(created)
        with pytest.raises(JournalEnvironmentError):
            _provision(tmp_path, expected_account_id=ACCOUNT_A,
                       client_factory=_factory(account_id=ACCOUNT_A))
        assert _sha(created) == before

    def test_36_another_modes_journal_is_refused(self, tmp_path):
        created = _seed_journal(tmp_path, mode=JournalMode.LIVE)
        before = _sha(created)
        with pytest.raises(JournalEnvironmentError):
            _provision(tmp_path)
        assert _sha(created) == before

    def test_37_a_locked_journal_is_refused(self, tmp_path):
        """
        Another process owns it. Refuse; never create a second writer and
        never touch their file.
        """
        holder = open_journal_session(
            mode=JournalMode.PAPER, account_id=ACCOUNT_A,
            base=str(tmp_path), path=_path(tmp_path), allow_create=True)
        try:
            before = _sha(_path(tmp_path))
            with pytest.raises(JournalLockError):
                _provision(tmp_path)
            assert _sha(_path(tmp_path)) == before
        finally:
            holder.close()

    def test_38_no_refusal_falls_through_to_creation(self, tmp_path):
        """
        THE FAMILY PROPERTY, STATED ONCE. Every invalid-journal refusal above
        must leave creation unreachable -- a mutant that caught
        `MutationJournalError` broadly and then created would pass each test
        above in isolation only if it also deleted the file, so this asserts
        the file is still the ORIGINAL in every case.
        """
        for mutate in (
            lambda p: p.write_text("garbage\n"),
            lambda p: p.write_bytes(b""),
            lambda p: p.write_bytes(b'{"payload": {"record'),
        ):
            sub = tmp_path / ("case%d" % id(mutate))
            sub.mkdir()
            created = _seed_journal(sub)
            mutate(pathlib.Path(created))
            before = _sha(created)
            with pytest.raises(MutationJournalError):
                _provision(sub)
            assert _sha(created) == before


# ===========================================================================
# 39-42  CREATION RACE
# ===========================================================================

class TestCreationRace:

    def test_39_a_lost_race_refuses_and_does_not_retry(self, tmp_path,
                                                       monkeypatch):
        """
        A competitor creates the journal between our resume attempt and our
        create. `O_EXCL` refuses, exactly once, and nothing is cleaned up,
        adopted or retried.
        """
        from core.mutation_journal import MutationJournalWriter

        real_create = MutationJournalWriter.create
        competitor = {}
        calls = []

        def racing_create(**kwargs):
            calls.append(kwargs)
            competitor["writer"] = real_create(**kwargs)
            return real_create(**kwargs)

        monkeypatch.setattr(MutationJournalWriter, "create",
                            staticmethod(racing_create))
        try:
            with pytest.raises(JournalExistsError, match="already exists"):
                _provision(tmp_path)
            assert len(calls) == 1, "create must be attempted exactly once"
            assert os.path.exists(_path(tmp_path))
        finally:
            competitor["writer"].close()

    def test_40_the_winners_journal_survives_the_loss(self, tmp_path,
                                                      monkeypatch):
        from core.mutation_journal import MutationJournalWriter

        real_create = MutationJournalWriter.create
        competitor = {}

        def racing_create(**kwargs):
            competitor["writer"] = real_create(**kwargs)
            return real_create(**kwargs)

        monkeypatch.setattr(MutationJournalWriter, "create",
                            staticmethod(racing_create))
        try:
            with pytest.raises(JournalExistsError):
                _provision(tmp_path)
            before = _sha(_path(tmp_path))
        finally:
            competitor["writer"].close()
        assert _sha(_path(tmp_path)) == before
        session = open_journal_session(
            mode=JournalMode.PAPER, account_id=ACCOUNT_A,
            base=str(tmp_path), path=_path(tmp_path), allow_create=False)
        try:
            assert session.origin is JournalOrigin.RESUMED
        finally:
            session.close()

    def test_41_two_real_processes_race(self, tmp_path):
        """
        THE RACE WITH ACTUAL OS PROCESSES, not a simulation. Two forks each
        attempt the creation-capable open against the same path; exactly one
        may win, and the loser must fail closed.
        """
        import multiprocessing

        ctx = multiprocessing.get_context("fork")
        queue = ctx.Queue()
        procs = [ctx.Process(target=_race_worker,
                             args=(str(tmp_path), _path(tmp_path), queue))
                 for _ in range(2)]
        for p in procs:
            p.start()
        for p in procs:
            p.join(timeout=60)
        results = sorted(queue.get() for _ in range(2))
        # EXACTLY ONE CREATION. That is the whole invariant, and it is the
        # only one that holds deterministically.
        assert results.count("created") == 1, results
        # THE LOSER HAS TWO LEGITIMATE OUTCOMES, and an earlier version of
        # this test was flaky for asserting only one of them. If it arrives
        # while the winner still holds the journal it is REFUSED -- by
        # `O_EXCL` or by the `flock`; if the winner has already finished and
        # closed, it RESUMES a complete, valid journal. Neither is a second
        # creation, which is what this test exists to forbid. (Provisioning
        # itself still refuses on RESUMED -- see test_26 -- so a resuming
        # loser never provisions; that is a separate claim from this one.)
        assert set(results) <= {"created", "refused", "resumed"}, results
        assert results.count("created") + len(
            [r for r in results if r in ("refused", "resumed")]) == 2, results

    def test_42_the_raced_journal_is_valid_and_single_headed(self, tmp_path):
        import multiprocessing

        ctx = multiprocessing.get_context("fork")
        queue = ctx.Queue()
        procs = [ctx.Process(target=_race_worker,
                             args=(str(tmp_path), _path(tmp_path), queue))
                 for _ in range(2)]
        for p in procs:
            p.start()
        for p in procs:
            p.join(timeout=60)
        [queue.get() for _ in range(2)]

        lines = pathlib.Path(_path(tmp_path)).read_text().splitlines()
        assert len(lines) == 1, lines
        assert json.loads(lines[0])["payload"]["record_type"] == "header"
        session = open_journal_session(
            mode=JournalMode.PAPER, account_id=ACCOUNT_A,
            base=str(tmp_path), path=_path(tmp_path), allow_create=False)
        session.close()


def _race_worker(base, path, queue):
    """Module-level so the fork context can reach it."""
    try:
        session = open_journal_session(
            mode=JournalMode.PAPER, account_id=ACCOUNT_A,
            base=base, path=path, allow_create=True)
        origin = session.origin
        session.close()
        queue.put("created" if origin is JournalOrigin.CREATED else "resumed")
    except MutationJournalError:
        queue.put("refused")
    except Exception as exc:  # pragma: no cover - diagnostic only
        queue.put("error:%s" % type(exc).__name__)


# ===========================================================================
# 43-48  FAILURE AFTER CREATION PRESERVES DURABLE EVIDENCE
# ===========================================================================

class TestFailurePreservesEvidence:

    def _fail_on_reopen(self, monkeypatch, exc):
        """Let the creating open through; break the verification reopen."""
        real = P.open_journal_session
        calls = []

        def patched(**kwargs):
            calls.append(kwargs)
            if kwargs.get("allow_create"):
                return real(**kwargs)
            raise exc

        monkeypatch.setattr(P, "open_journal_session", patched)
        return calls

    def test_43_a_failed_reopen_is_reported_as_incomplete(self, tmp_path,
                                                          monkeypatch):
        self._fail_on_reopen(monkeypatch, OSError("device on fire"))
        with pytest.raises(ProvisioningIncomplete) as excinfo:
            _provision(tmp_path)
        assert excinfo.value.phase == "verify-reopen"
        assert excinfo.value.journal_path == _path(tmp_path)

    def test_44_the_journal_survives_a_failed_reopen(self, tmp_path,
                                                     monkeypatch):
        """
        THE FILE IS NOT ROLLED BACK. Its header was fsynced before the
        failure, so it is durable evidence -- deleting it would recreate,
        inside this tool, the exact hazard the tool exists to prevent.
        """
        self._fail_on_reopen(monkeypatch, OSError("device on fire"))
        with pytest.raises(ProvisioningIncomplete):
            _provision(tmp_path)
        assert os.path.exists(_path(tmp_path))
        assert os.path.getsize(_path(tmp_path)) > 0

    def test_45_the_surviving_journal_is_still_resumable(self, tmp_path,
                                                         monkeypatch):
        """
        The strongest form of "do not delete": the journal provisioning
        failed to verify is frequently a perfectly good journal.
        """
        self._fail_on_reopen(monkeypatch, OSError("device on fire"))
        with pytest.raises(ProvisioningIncomplete):
            _provision(tmp_path)
        monkeypatch.undo()
        session = open_journal_session(
            mode=JournalMode.PAPER, account_id=ACCOUNT_A,
            base=str(tmp_path), path=_path(tmp_path), allow_create=False)
        try:
            assert session.origin is JournalOrigin.RESUMED
        finally:
            session.close()

    def test_46_the_created_session_is_closed_before_verification(
            self, tmp_path, monkeypatch):
        """
        If the first session were still holding its `flock`, the reopen
        would lose to this process's own lock. Proven by letting the real
        reopen run and asserting it succeeded.
        """
        seen = []
        real = P.open_journal_session

        def patched(**kwargs):
            seen.append(bool(kwargs.get("allow_create")))
            return real(**kwargs)

        monkeypatch.setattr(P, "open_journal_session", patched)
        _provision(tmp_path)
        assert seen == [True, False], seen

    def test_47_the_module_never_unlinks_or_truncates(self):
        """
        Structural, because a deletion added on some rarely-taken error path
        would not be covered by any behavioural test above.
        """
        code = _code_only()
        for forbidden in ("unlink", "remove(", "rmtree", "truncate",
                          "write_text", "write_bytes", "os.rename",
                          "replace("):
            assert forbidden not in code, forbidden

    def test_48_incomplete_is_distinct_from_refused(self):
        """
        "Nothing happened" and "a file now exists" demand different operator
        actions, so they must not share a type or an exit code.
        """
        assert not issubclass(ProvisioningIncomplete, ProvisioningRefused)
        assert not issubclass(ProvisioningRefused, ProvisioningIncomplete)
        assert EXIT_INCOMPLETE != EXIT_REFUSED


# ===========================================================================
# 49-54  PATH AUTHORITY
# ===========================================================================

class TestPathAuthority:

    def test_49_the_default_path_comes_from_the_journal_resolver(self, tmp_path):
        """
        NOT a hard-coded string here or there: provisioning's default path is
        whatever `default_journal_path` says, which is what a later startup
        will also ask.
        """
        root = str(tmp_path / "runtime-root")
        created = _provision(tmp_path, path=None, root=root,
                             base=str(tmp_path))
        assert created == default_journal_path(JournalMode.PAPER, root)

    def test_50_the_created_path_is_reopenable_from_the_same_resolver(
            self, tmp_path):
        """
        The invariant that matters: provisioning_path == startup_path. A
        journal created where startup will not look is worse than none.
        """
        root = str(tmp_path / "runtime-root")
        _provision(tmp_path, path=None, root=root, base=str(tmp_path))
        session = open_journal_session(
            mode=JournalMode.PAPER, account_id=ACCOUNT_A,
            root=root, base=str(tmp_path), allow_create=False)
        try:
            assert session.origin is JournalOrigin.RESUMED
        finally:
            session.close()

    def test_51_no_path_is_built_by_string_joining(self):
        """
        A second path formula is how provisioning writes one file and startup
        opens another.
        """
        code = _code_only()
        for forbidden in ("os.path.join", "mutation-journal", "journal.jsonl",
                          "/paper/", "state/"):
            assert forbidden not in code, forbidden

    def test_52_the_resolver_is_actually_called(self):
        """
        The mirror of test_51: banning string-joining proves nothing if the
        path is obtained some third way.
        """
        tree = ast.parse(_code_only())
        called = {n.func.id for n in ast.walk(tree)
                  if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
        assert "default_journal_path" in called

    def test_53_the_cli_exposes_no_path_or_mode_argument(self):
        """
        An operator must not be able to select an arbitrary path or a mode.
        The first creates an unreachable journal; the second is a live
        switch.
        """
        parser = P._build_parser()
        options = {a.option_strings[0] for a in parser._actions
                   if a.option_strings}
        assert options == {"-h", "--expected-account", "--config"}, options

    def test_54_root_and_base_are_passed_through_unchanged(self):
        """
        Provisioning forwards the journal layer's own parameters rather than
        reinterpreting them, so it cannot widen the ownership boundary.
        """
        import inspect
        sig = inspect.signature(provision_paper_journal)
        assert sig.parameters["root"].default == DEFAULT_JOURNAL_ROOT
        assert sig.parameters["path"].default is None
        assert sig.parameters["base"].default is None


# ===========================================================================
# 55-63  RUNTIME AND MUTATION ISOLATION
# ===========================================================================

class TestIsolation:

    RUNTIME_MODULES = ("main.py", "core/orchestrator.py",
                       "core/order_executor.py", "core/alpaca_client.py")

    def test_55_no_runtime_module_imports_provisioning(self):
        """
        There must be no edge from ordinary startup into provisioning. A
        missing journal must never become a reason to make one.
        """
        for rel in self.RUNTIME_MODULES:
            tree = ast.parse(_source(rel))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.module:
                    assert "provisioning" not in node.module, rel
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        assert "provisioning" not in alias.name, rel

    def test_56_no_production_module_imports_provisioning(self):
        """Wider than the four named modules: nothing in core/ either."""
        importers = []
        for path in sorted((_repo_root() / "core").glob("*.py")):
            if path.name == "mutation_journal_provisioning.py":
                continue
            for node in ast.walk(ast.parse(path.read_text())):
                if isinstance(node, ast.ImportFrom) and node.module \
                        and "mutation_journal_provisioning" in node.module:
                    importers.append(path.name)
                if isinstance(node, ast.Import) and any(
                        "mutation_journal_provisioning" in a.name
                        for a in node.names):
                    importers.append(path.name)
        assert importers == [], importers

    def test_57_provisioning_builds_no_mutation_primitive(self):
        """
        A CREATED journal classifies SAFE_TO_MUTATE, so a `MutationRuntime`
        here would hand an administrative tool a live mutation authority
        moments before it exits.
        """
        tree = ast.parse(_code_only())
        constructed = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                fn = node.func
                name = (fn.id if isinstance(fn, ast.Name)
                        else getattr(fn, "attr", None))
                if name:
                    constructed.add(name)
        for forbidden in ("MutationRuntime", "MutationAuthority",
                          "MutationLeaseManager", "SubmissionBoundary",
                          "SubmissionPermitRegistry", "OrderExecutor",
                          "Orchestrator", "classify_replay_eligibility"):
            assert forbidden not in constructed, forbidden

    def test_58_provisioning_imports_no_mutation_primitive(self):
        tree = ast.parse(_source())
        modules = []
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                modules.append(node.module)
            elif isinstance(node, ast.Import):
                modules.extend(a.name for a in node.names)
        for forbidden in ("core.mutation_runtime", "core.mutation_authority",
                          "core.mutation_lease", "core.submission_boundary",
                          "core.submission_permit",
                          "core.mutation_replay_gate", "core.order_executor",
                          "core.orchestrator"):
            assert forbidden not in modules, forbidden

    def test_59_provisioning_calls_no_broker_mutation(self):
        code = _code_only()
        for forbidden in ("submit_order", "cancel_order", "cancel_all_orders",
                          "replace_order", "replace_order_by_id",
                          "cancel_order_by_id", "close_position",
                          "close_all_positions", "liquidate_all"):
            assert forbidden not in code, forbidden

    def test_60_provisioning_reads_only_the_account_identity(self, tmp_path):
        """
        Behavioural companion to test_59: the double records every call it
        received, and exactly one read happened.
        """
        factory = _factory()
        _provision(tmp_path, client_factory=factory)
        assert factory.clients[0].calls == ["account_identity"]

    def test_61_no_broker_activity_snapshot_is_consulted(self):
        """
        Emptiness is not authority. Querying positions or orders here would
        invite exactly that inference.
        """
        code = _code_only()
        for forbidden in ("get_positions", "get_open_orders",
                          "get_order_history", "get_position",
                          "get_portfolio_value"):
            assert forbidden not in code, forbidden

    def test_62_main_cannot_fall_through_into_trading(self):
        """
        The entry point returns an int. No orchestrator, no run_live, no
        dashboard, and no call into `main.py`'s own `main`.
        """
        code = _code_only()
        for forbidden in ("Orchestrator", "run_live", "run_backtest",
                          "run_dashboard_only", "print_status",
                          "TradeLogger"):
            assert forbidden not in code, forbidden

    def test_63_only_load_config_is_taken_from_main(self):
        """
        The one thing borrowed from `main.py`, pinned so the import cannot
        widen into the trading entry point.
        """
        names = []
        for node in ast.walk(ast.parse(_source())):
            if isinstance(node, ast.ImportFrom) and node.module == "main":
                names.extend(a.name for a in node.names)
        assert names == ["load_config"], names


# ===========================================================================
# 64-69  THE allow_create CENSUS
# ===========================================================================

class TestAllowCreateCensus:

    #: Modules permitted to pass `allow_create` at all. The journal layer
    #: DEFINES it; provisioning is the one production caller that may set it.
    ALLOWED = ("core/mutation_journal_session.py",
               "core/mutation_journal_provisioning.py")

    def _sites(self, rel):
        """Every call in *rel* that supplies `allow_create`, and its value."""
        found = []
        tree = ast.parse(_code_only(rel))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                for kw in node.keywords:
                    if kw.arg == "allow_create":
                        found.append(ast.unparse(kw.value))
        return found

    def test_64_provisioning_is_the_only_production_true(self):
        """
        THE CENSUS THIS WHOLE SLICE EXISTS TO ESTABLISH. Exactly one
        production call supplies `allow_create=True`, and it is the
        provisioning one.
        """
        setters = {}
        for path in sorted((_repo_root() / "core").glob("*.py")):
            rel = "core/" + path.name
            values = self._sites(rel)
            if values:
                setters[rel] = values
        # The bootstrap helper supplies `False` ONCE, once it exists: it
        # opens an existing journal and may never create one. Provisioning
        # remains the only production `True`, which is the claim this
        # census actually makes.
        expected = {"core/mutation_journal_provisioning.py": ["True", "False"]}
        if tw.bootstrap_module_exists():
            expected["core/" + tw.BOOTSTRAP_MODULE] = ["False"]
        # F17 OBSERVATION COMMAND (C10, owner-authorised 2026-10-29): the
        # explicitly invoked PAPER observation command opens the EXISTING
        # journal once, with `False` only. Provisioning stays the only
        # production `True`.
        expected["core/submission_observation_command.py"] = ["False"]
        # F17 S1 Stage 1: the PAPER determination command opens the EXISTING
        # journal once, with `False` only.
        expected["core/submission_determination_command.py"] = ["False"]
        assert setters == expected, setters

    def test_65_no_entry_point_passes_allow_create(self):
        for rel in ("main.py", "streamlit_app.py"):
            assert self._sites(rel) == [], rel

    def test_66_ordinary_runtime_never_passes_it(self):
        for rel in ("core/orchestrator.py", "core/order_executor.py",
                    "core/alpaca_client.py", "core/mutation_runtime.py"):
            assert self._sites(rel) == [], rel

    def test_67_the_verification_reopen_uses_false(self):
        """
        Reopening WITH creation authority would prove nothing -- it would
        succeed even if ordinary startup could never open the file.
        """
        assert self._sites(MODULE) == ["True", "False"]

    def test_68_the_allowlist_is_pinned_by_value(self):
        """
        An emptied allowlist would leave test_64 asserting something else
        entirely.
        """
        assert self.ALLOWED == ("core/mutation_journal_session.py",
                                "core/mutation_journal_provisioning.py")
        for rel in self.ALLOWED:
            assert (_repo_root() / rel).exists(), rel

    def test_69_there_is_no_auto_provision_switch(self):
        """
        No config key, no environment variable, no flag by which ordinary
        startup could enable creation.
        """
        haystacks = [(_repo_root() / "config" / "settings.yaml").read_text(),
                     _source("main.py"), _source("core/orchestrator.py")]
        for text in haystacks:
            for forbidden in ("auto_provision", "autoprovision",
                              "ALLOW_CREATE_JOURNAL", "RT_ALLOW_JOURNAL_CREATE",
                              "first_run", "first-run", "--provision"):
                assert forbidden not in text, forbidden


# ===========================================================================
# 70-76  ENTRY POINT AND RESULT SURFACE
# ===========================================================================

class TestEntryPoint:

    def test_70_the_module_is_runnable_as_a_module(self):
        tree = ast.parse(_source())
        guards = [n for n in tree.body
                  if isinstance(n, ast.If) and "__main__" in ast.unparse(n.test)]
        assert len(guards) == 1
        assert "sys.exit" in ast.unparse(guards[0])
        assert "main()" in ast.unparse(guards[0])

    def test_71_help_runs_without_touching_anything(self, tmp_path):
        """
        `--help` must not construct a client, resolve credentials or write.
        Run as a real subprocess so the exit code is the process's own.
        """
        proc = subprocess.run(
            [sys.executable, "-m", "core.mutation_journal_provisioning",
             "--help"],
            cwd=str(_repo_root()), capture_output=True, text=True, timeout=120)
        assert proc.returncode == 0, proc.stderr
        assert "--expected-account" in proc.stdout
        assert "--force" not in proc.stdout

    def test_72_a_missing_expected_account_is_a_usage_error(self):
        proc = subprocess.run(
            [sys.executable, "-m", "core.mutation_journal_provisioning"],
            cwd=str(_repo_root()), capture_output=True, text=True, timeout=120)
        assert proc.returncode != 0
        assert "expected-account" in proc.stderr

    def test_73_exit_codes_are_distinct(self):
        codes = [EXIT_OK, EXIT_REFUSED, EXIT_JOURNAL_ERROR, EXIT_INCOMPLETE]
        assert len(set(codes)) == len(codes)
        assert EXIT_OK == 0
        assert all(c != 0 for c in codes[1:])

    def test_74_main_maps_a_refusal_to_the_refusal_code(self, monkeypatch,
                                                        tmp_path, capsys):
        monkeypatch.setattr(P, "provision_paper_journal",
                            lambda *a, **k: (_ for _ in ()).throw(
                                ProvisioningRefused("nope")))
        monkeypatch.setattr(P, "_build_parser", _stub_parser(tmp_path))
        assert P.main([]) == EXIT_REFUSED
        assert "REFUSED" in capsys.readouterr().err

    def test_75_main_maps_incomplete_to_its_own_code_and_says_so(
            self, monkeypatch, tmp_path, capsys):
        """
        The operator must be told the file EXISTS, and told not to delete it
        to retry.
        """
        def _boom(*a, **k):
            raise ProvisioningIncomplete(
                "reopen failed", journal_path="/tmp/j.jsonl",
                phase="verify-reopen")

        monkeypatch.setattr(P, "provision_paper_journal", _boom)
        monkeypatch.setattr(P, "_build_parser", _stub_parser(tmp_path))
        assert P.main([]) == EXIT_INCOMPLETE
        err = capsys.readouterr().err
        assert "/tmp/j.jsonl" in err
        assert "has NOT been removed" in err
        assert "Do not delete" in err

    def test_76_main_maps_a_journal_error_to_its_own_code(self, monkeypatch,
                                                          tmp_path, capsys):
        monkeypatch.setattr(P, "provision_paper_journal",
                            lambda *a, **k: (_ for _ in ()).throw(
                                JournalLockError("owned elsewhere")))
        monkeypatch.setattr(P, "_build_parser", _stub_parser(tmp_path))
        assert P.main([]) == EXIT_JOURNAL_ERROR
        err = capsys.readouterr().err
        assert "nothing was modified" in err
        assert "will not replace it" in err


def _stub_parser(tmp_path):
    """
    A parser whose `--config` default points at a throwaway file, so `main`
    can be exercised without reading the repository's real settings.yaml.
    """
    import argparse

    cfg = tmp_path / "settings.yaml"
    # `load_config` validates its required sections and the spread policy, so
    # a one-key stub would fail for a reason unrelated to what these tests
    # assert. Borrowed from the repository's own config rather than invented.
    real = yaml.safe_load(
        (_repo_root() / "config" / "settings.yaml").read_text())
    real["broker"]["paper_trading"] = True
    cfg.write_text(yaml.safe_dump(real))

    def build():
        parser = argparse.ArgumentParser()
        parser.add_argument("--expected-account", default=ACCOUNT_A)
        parser.add_argument("--config", default=str(cfg))
        return parser

    return build


# ===========================================================================
# 77-80  SECRET HYGIENE
# ===========================================================================

class TestSecretHygiene:

    def test_77_no_credential_is_named(self):
        code = _code_only()
        # The names that would mean this module actually HANDLES a
        # credential. The English word "credentials" is deliberately not on
        # the list: it appears in an operator-facing refusal message, and
        # banning prose would fail on the explanation while passing on the
        # leak.
        for forbidden in ("api_key", "API_KEY", "secret_key", "SECRET_KEY",
                          "_api_key", "_secret_key", "ALPACA_API_KEY",
                          "ALPACA_SECRET_KEY", "_load_credentials",
                          "getenv", "environ"):
            assert forbidden not in code, forbidden

    def test_78_the_banner_masks_the_account(self, tmp_path):
        """The operator sees enough to recognise it, never enough to copy it."""
        shown = []

        class _Recorder:
            def write(self, text):
                shown.append(text)

            def flush(self):
                return None

        _provision(tmp_path, stream=_Recorder())
        banner = "".join(shown)
        assert ACCOUNT_A not in banner
        assert ACCOUNT_A[-6:] in banner

    def test_79_the_mask_never_reveals_a_short_id(self):
        assert P._mask_account("abc") == "***"
        assert P._mask_account("") == ""
        assert ACCOUNT_A not in P._mask_account(ACCOUNT_A)

    def test_80_the_raw_account_never_reaches_the_journal(self, tmp_path):
        """
        Restated at the file level: the journal stores a fingerprint, and
        provisioning adds nothing of its own to it.
        """
        created = _provision(tmp_path)
        text = pathlib.Path(created).read_text()
        assert ACCOUNT_A not in text
        assert account_fingerprint(JournalMode.PAPER, ACCOUNT_A) in text
