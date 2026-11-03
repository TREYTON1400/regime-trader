"""
tests/test_mutation_bootstrap.py

The unwired mutation startup bootstrap helper (audit F17).

WHAT THIS SUITE IS ABOUT. `core/mutation_bootstrap.py` is the bridge between
a running PAPER client and a `MutationRuntime`: it opens an EXISTING journal
and hands it over. Everything here exists to prove the bridge is narrow --
that it cannot create a journal, cannot be reached in live mode, cannot form
a second opinion about replay, and cannot leak the journal's exclusive lock
when the handover fails.

NO NETWORK, AND NO REAL CLIENT. `AlpacaClient` is never constructed: it
loads credentials and performs a live health check, and a test that needed
either would be testing the venue. A recording double supplies the two facts
the helper is allowed to ask for, and fails loudly on anything else.

THE PATH AUTHORITY IS EXERCISED FOR REAL. `DEFAULT_JOURNAL_ROOT` is
relative, so these tests `chdir` into `tmp_path` and let the genuine shared
resolver do its work. That is deliberate and stronger than injecting a path:
the helper accepts no path parameter at all, so the only way to prove it
opens the file provisioning would have created is to let both sides resolve
the default under the same working directory.
"""
from __future__ import annotations

import ast
import datetime as _dt
import hashlib
import json
import os
import pathlib
import subprocess
import sys

import pytest

from core.mutation_journal import (
    DEFAULT_JOURNAL_ROOT,
    JournalExistsError,
    JournalLockError,
    JournalMode,
    MutationJournalError,
    default_journal_path,
)
from core.mutation_journal_replay import (
    JournalEnvironmentError,
    JournalIntegrityError,
    JournalNotFoundError,
    JournalTailDamageError,
)
from core.mutation_journal_record import (
    JournalOrderType,
    JournalSide,
    JournalTimeInForce,
    new_prepared_record,
)
from core.mutation_journal_session import (
    JournalOrigin,
    open_journal_session,
)
from core.mutation_replay_gate import ReplayEligibility
from core.mutation_runtime import MutationRuntime
from core.order_intent import IntentKind, new_intent

from tests import f17_tripwire as tw

import core.mutation_bootstrap as B
from core.mutation_bootstrap import (
    MutationBootstrapError,
    bootstrap_mutation_runtime,
)

MODULE = "core/mutation_bootstrap.py"

ACCOUNT_A = "7b2f1e04-9a1c-4c1f-8a3e-5d9b2c6f1a77"
ACCOUNT_B = "1c9d3a55-2b6e-4f80-9d11-8e7a4c2b0f31"
TRADE_A = "81753ae0-5dbc-4db3-97f9-1769a59f0b61"
NOW = _dt.datetime(2026, 9, 9, 6, 34, 40, 261220, tzinfo=_dt.timezone.utc)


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


@pytest.fixture
def journal_cwd(tmp_path, monkeypatch):
    """
    Run inside *tmp_path* so the relative default journal root lands there.

    THE HELPER TAKES NO PATH ARGUMENT, by design -- a caller able to name a
    path could create a journal somewhere ordinary startup will never look.
    So the only honest way to test its path behaviour is to move the working
    directory and let the real resolver answer, which is also what proves
    the helper and provisioning agree without either being told where to go.
    """
    monkeypatch.chdir(tmp_path)
    return tmp_path


class _Client:
    """
    The narrowest stand-in for `AlpacaClient` the helper can use.

    It records every interaction and defines ONLY the two members the helper
    is permitted to touch. Any other attribute access raises `AttributeError`
    from the class itself, which is what makes the interaction census below
    a real assertion rather than a hopeful one.
    """

    def __init__(self, *, paper=True, account_id=ACCOUNT_A,
                 mode_exc=None, identity_exc=None):
        self._paper_value = paper
        self._account_id = account_id
        self._mode_exc = mode_exc
        self._identity_exc = identity_exc
        self.seen = []

    @property
    def is_paper(self):
        self.seen.append("is_paper")
        if self._mode_exc is not None:
            raise self._mode_exc
        return self._paper_value

    def account_identity(self):
        self.seen.append("account_identity")
        if self._identity_exc is not None:
            raise self._identity_exc
        return self._account_id


def _seed(account_id=ACCOUNT_A, mode=JournalMode.PAPER):
    """One real, closed journal at the CURRENT directory's default path."""
    session = open_journal_session(
        mode=mode, account_id=account_id, allow_create=True)
    session.close()
    return default_journal_path(mode)


def _seed_unresolved(account_id=ACCOUNT_A):
    """
    A journal whose replay owes reconciliation: one PREPARED, no outcome.

    Built through the real writer so the bytes are genuine -- a hand-made
    file would test the parser rather than the state machine.
    """
    session = open_journal_session(
        mode=JournalMode.PAPER, account_id=account_id, allow_create=True)
    try:
        writer = session.writer
        writer.append_prepared(new_prepared_record(
            new_intent(TRADE_A, IntentKind.ENTRY, 1),
            symbol="SPY", side=JournalSide.BUY,
            order_type=JournalOrderType.MARKET,
            time_in_force=JournalTimeInForce.DAY, qty=1.0,
            seq=writer.next_seq, created_at=NOW))
    finally:
        session.close()
    return default_journal_path(JournalMode.PAPER)


def _sha(path):
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def _repo_root() -> pathlib.Path:
    return pathlib.Path(__file__).resolve().parent.parent


def _source(relpath: str = MODULE) -> str:
    return (_repo_root() / relpath).read_text()


def _code_only(relpath: str = MODULE) -> str:
    """
    The module's source with every docstring removed.

    THE MODULE DELIBERATELY NAMES WHAT IT MUST NOT DO -- it explains at
    length that it never provisions, never reconciles, never builds an
    executor and never classifies replay. A whole-file substring ban would
    therefore fail on the EXPLANATION and pass on deleting it, which is
    exactly backwards. Every structural assertion below runs against code.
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


def _open_call():
    """The helper's single `open_journal_session` call, as an AST node."""
    tree = ast.parse(_code_only())
    calls = [n for n in ast.walk(tree)
             if isinstance(n, ast.Call)
             and getattr(n.func, "id", None) == "open_journal_session"]
    assert len(calls) == 1, [ast.unparse(c) for c in calls]
    return calls[0]


# ===========================================================================
# 01-08  THE HAPPY PATH
# ===========================================================================

class TestBootstrapSucceeds:

    def test_01_returns_a_runtime(self, journal_cwd):
        _seed()
        runtime = bootstrap_mutation_runtime(client=_Client())
        try:
            assert isinstance(runtime, MutationRuntime)
        finally:
            runtime.close()

    def test_02_the_session_is_resumed_not_created(self, journal_cwd):
        """`allow_create=False` can only ever adopt an existing journal."""
        _seed()
        runtime = bootstrap_mutation_runtime(client=_Client())
        try:
            assert runtime.session.origin is JournalOrigin.RESUMED
            assert runtime.session.replay is not None
        finally:
            runtime.close()

    def test_03_the_journal_opened_is_the_default_path(self, journal_cwd):
        """
        The file provisioning would have created is the file this opens --
        both resolve the shared default, neither is told where to look.
        """
        created = _seed()
        runtime = bootstrap_mutation_runtime(client=_Client())
        try:
            assert runtime.session.writer.path == created
            assert created == default_journal_path(JournalMode.PAPER)
        finally:
            runtime.close()

    def test_04_the_binding_uses_the_brokers_account(self, journal_cwd):
        """
        A journal bound to another account would refuse; succeeding here is
        the positive half of that proof.
        """
        _seed(account_id=ACCOUNT_A)
        runtime = bootstrap_mutation_runtime(
            client=_Client(account_id=ACCOUNT_A))
        try:
            assert runtime.session.writer.mode is JournalMode.PAPER
        finally:
            runtime.close()

    def test_05_the_runtime_keeps_the_journal_open(self, journal_cwd):
        """
        Ownership transferred; the helper must NOT have closed it. A closed
        writer here would mean the caller received a runtime over a dead
        journal.
        """
        _seed()
        runtime = bootstrap_mutation_runtime(client=_Client())
        try:
            assert runtime.session.writer.state.value != "closed"
        finally:
            runtime.close()

    def test_06_runtime_close_releases_the_lock(self, journal_cwd):
        """
        Proven by resuming afterwards. If the flock survived, this would
        raise `JournalLockError` instead.
        """
        _seed()
        runtime = bootstrap_mutation_runtime(client=_Client())
        runtime.close()
        again = open_journal_session(
            mode=JournalMode.PAPER, account_id=ACCOUNT_A, allow_create=False)
        again.close()

    def test_07_the_client_is_asked_for_exactly_two_things(self, journal_cwd):
        """
        INTERACTION CENSUS. The double defines only `is_paper` and
        `account_identity`; anything else would raise. This pins the order
        as well as the set -- mode first, identity second.
        """
        _seed()
        client = _Client()
        runtime = bootstrap_mutation_runtime(client=client)
        try:
            assert client.seen == ["is_paper", "account_identity"]
        finally:
            runtime.close()

    def test_08_no_journal_is_created_on_the_success_path(self, journal_cwd):
        """The bytes are the seeded ones, untouched by the bootstrap."""
        created = _seed()
        before = _sha(created)
        runtime = bootstrap_mutation_runtime(client=_Client())
        try:
            assert _sha(created) == before
        finally:
            runtime.close()


# ===========================================================================
# 09-15  LIVE IS REFUSED FIRST
# ===========================================================================

class TestLiveRefused:

    def test_09_a_live_client_is_refused(self, journal_cwd):
        _seed()
        with pytest.raises(MutationBootstrapError, match="did not resolve to PAPER"):
            bootstrap_mutation_runtime(client=_Client(paper=False))

    def test_10_the_refusal_precedes_the_journal_open(self, journal_cwd,
                                                      monkeypatch):
        """
        LOAD-BEARING ORDERING. The open is replaced by a detonator; a live
        refusal that fired after it would trip the detonator instead.
        """
        _seed()

        def _boom(**kwargs):
            raise AssertionError("the journal was opened for a live client")

        monkeypatch.setattr(B, "open_journal_session", _boom)
        with pytest.raises(MutationBootstrapError, match="PAPER"):
            bootstrap_mutation_runtime(client=_Client(paper=False))

    def test_11_the_refusal_precedes_the_account_read(self, journal_cwd):
        """Mode first, identity second: a live client is never asked who it is."""
        _seed()
        client = _Client(paper=False)
        with pytest.raises(MutationBootstrapError):
            bootstrap_mutation_runtime(client=client)
        assert client.seen == ["is_paper"]

    def test_12_a_valid_live_journal_is_not_authorization(self, journal_cwd,
                                                          monkeypatch):
        """
        THE POINT OF THE PHASE GATE. A perfectly good LIVE journal exists on
        disk; the client resolved live. Presence must not become permission,
        so the refusal still fires and the journal is never opened.
        """
        _seed(mode=JournalMode.LIVE)
        live_path = default_journal_path(JournalMode.LIVE)
        before = _sha(live_path)

        def _boom(**kwargs):
            raise AssertionError("a live journal was opened")

        monkeypatch.setattr(B, "open_journal_session", _boom)
        with pytest.raises(MutationBootstrapError, match="PAPER"):
            bootstrap_mutation_runtime(client=_Client(paper=False))
        assert _sha(live_path) == before

    def test_13_a_truthy_non_true_mode_is_refused(self, journal_cwd):
        """
        `is not True` rather than a truthiness test: a client reporting a
        truthy non-bool has not resolved paper, whatever it looks like.
        """
        _seed()
        for value in ("paper", 1, [1], object()):
            with pytest.raises(MutationBootstrapError, match="PAPER"):
                bootstrap_mutation_runtime(client=_Client(paper=value))

    def test_14_a_mode_read_failure_propagates_unchanged(self, journal_cwd,
                                                         monkeypatch):
        """
        The real accessor raises when a client never resolved a mode. That
        must not be defaulted, coerced or routed around.
        """
        _seed()

        def _boom(**kwargs):
            raise AssertionError("the journal was opened after a mode failure")

        monkeypatch.setattr(B, "open_journal_session", _boom)
        client = _Client(mode_exc=RuntimeError("trading mode is unavailable"))
        with pytest.raises(RuntimeError, match="trading mode is unavailable"):
            bootstrap_mutation_runtime(client=client)
        assert client.seen == ["is_paper"]

    def test_15_the_helper_never_reads_private_mode_state(self):
        """
        The public accessor exists precisely so this module need not reach
        for `_paper`, and no second mode policy may appear here.
        """
        code = _code_only()
        # `._paper` and `"_paper"` are the ATTRIBUTE forms. A bare `_paper`
        # ban would be a false positive on `is_paper` itself, which is the
        # very thing this module is supposed to use.
        for forbidden in ("._paper", '"_paper"', "'_paper'",
                          "_parse_env_paper", "_resolve_trading_mode",
                          "paper_trading", "ALPACA_PAPER", "environ", "getenv",
                          "config"):
            assert forbidden not in code, forbidden
        assert "client.is_paper is not True" in code


# ===========================================================================
# 16-19  ACCOUNT IDENTITY
# ===========================================================================

class TestAccountIdentity:

    def test_16_identity_failure_prevents_the_open(self, journal_cwd,
                                                   monkeypatch):
        _seed()

        def _boom(**kwargs):
            raise AssertionError("the journal was opened without an identity")

        monkeypatch.setattr(B, "open_journal_session", _boom)
        client = _Client(identity_exc=RuntimeError("health check has not run"))
        with pytest.raises(RuntimeError, match="health check has not run"):
            bootstrap_mutation_runtime(client=client)
        assert client.seen == ["is_paper", "account_identity"]

    def test_17_the_brokers_identity_is_what_opens_the_journal(self):
        """
        STRUCTURAL. On the success path the broker's id is the only identity
        in play, so no behavioural test can distinguish it from a
        caller-supplied one -- the helper simply has no other source. Pinning
        the ARGUMENT keeps it that way if a parameter is ever added.
        """
        call = _open_call()
        kwargs = {k.arg: ast.unparse(k.value) for k in call.keywords}
        assert kwargs["account_id"] == "account_id"
        tree = ast.parse(_code_only())
        fn = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)
              and n.name == "bootstrap_mutation_runtime"][0]
        assigns = [ast.unparse(n) for n in ast.walk(fn)
                   if isinstance(n, ast.Assign)
                   and "account_id" in ast.unparse(n.targets[0])]
        assert assigns == ["account_id = client.account_identity()"], assigns

    def test_18_the_caller_cannot_supply_an_identity(self):
        """No `account_id` parameter exists to be supplied."""
        import inspect
        params = inspect.signature(bootstrap_mutation_runtime).parameters
        assert set(params) == {"client"}, sorted(params)
        assert params["client"].kind is inspect.Parameter.KEYWORD_ONLY

    def test_19_a_wrong_account_journal_is_refused(self, journal_cwd):
        """
        The journal's environment binding does the work; the helper neither
        overrides nor rescues it.
        """
        created = _seed(account_id=ACCOUNT_B)
        before = _sha(created)
        with pytest.raises(JournalEnvironmentError):
            bootstrap_mutation_runtime(client=_Client(account_id=ACCOUNT_A))
        assert _sha(created) == before


# ===========================================================================
# 20-25  CREATION IS FORBIDDEN
# ===========================================================================

class TestNeverCreates:

    def test_20_allow_create_is_explicitly_false(self):
        """
        STATED, NOT DEFAULTED. A call that omits the keyword is invisible to
        the AST census that pins provisioning as production's only creator,
        so omission is as much a failure here as `True`.
        """
        call = _open_call()
        kwargs = {k.arg: ast.unparse(k.value) for k in call.keywords}
        assert "allow_create" in kwargs, sorted(kwargs)
        assert kwargs["allow_create"] == "False", kwargs["allow_create"]

    def test_21_a_missing_journal_is_refused(self, journal_cwd):
        with pytest.raises(JournalNotFoundError):
            bootstrap_mutation_runtime(client=_Client())

    def test_22_a_missing_journal_creates_nothing(self, journal_cwd):
        with pytest.raises(JournalNotFoundError):
            bootstrap_mutation_runtime(client=_Client())
        # NO JOURNAL FILE. The directory tree IS created -- `resume_journal`
        # descends to the journal's directory by file descriptor before it
        # can ask whether the file is there, and that descent creates owned
        # components. That is F17-3b's pre-existing behaviour on both the
        # create and the resume path, not something the helper chose; an
        # empty directory carries no trading intent and authorises nothing.
        # What must never appear is the journal itself.
        assert not os.path.exists(default_journal_path(JournalMode.PAPER))
        assert os.listdir(os.path.dirname(
            default_journal_path(JournalMode.PAPER))) == []

    def test_23_a_missing_journal_never_reaches_provisioning(self, journal_cwd,
                                                             monkeypatch):
        """
        BEHAVIOURAL COMPANION TO THE IMPORT BAN. Provisioning's entry points
        are replaced with detonators; absence must not reach either.
        """
        import core.mutation_journal_provisioning as P

        def _boom(*a, **k):
            raise AssertionError("bootstrap invoked provisioning")

        monkeypatch.setattr(P, "provision_paper_journal", _boom)
        monkeypatch.setattr(P, "main", _boom)
        with pytest.raises(JournalNotFoundError):
            bootstrap_mutation_runtime(client=_Client())

    def test_24_the_helper_never_names_provisioning(self):
        code = _code_only()
        for forbidden in ("mutation_journal_provisioning",
                          "provision_paper_journal", "subprocess", "Popen",
                          "os.system"):
            assert forbidden not in code, forbidden

    def test_25_the_helper_imports_no_creation_surface(self):
        tree = ast.parse(_source())
        names = []
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                names.append(node.module)
                names.extend(a.name for a in node.names)
            elif isinstance(node, ast.Import):
                names.extend(a.name for a in node.names)
        for forbidden in ("core.mutation_journal_provisioning",
                          "MutationJournalWriter", "resume_journal"):
            assert forbidden not in names, forbidden


# ===========================================================================
# 26-31  UNTRUSTWORTHY JOURNALS FAIL CLOSED
# ===========================================================================

class TestInvalidJournal:

    def test_26_a_corrupt_journal_is_refused_and_preserved(self, journal_cwd):
        created = _seed()
        pathlib.Path(created).write_text("not a journal at all\n")
        before = _sha(created)
        with pytest.raises(MutationJournalError) as excinfo:
            bootstrap_mutation_runtime(client=_Client())
        assert not isinstance(excinfo.value, JournalNotFoundError)
        assert _sha(created) == before

    def test_27_a_torn_tail_is_refused_and_preserved(self, journal_cwd):
        """
        An interrupted append leaves a final fragment with no newline. That
        is damage, not absence, and creation must stay unreachable.
        """
        created = _seed()
        with open(created, "a") as fh:
            fh.write('{"payload": {"record_type": "prepa')
        before = _sha(created)
        with pytest.raises(JournalTailDamageError):
            bootstrap_mutation_runtime(client=_Client())
        assert _sha(created) == before

    def test_28_a_zero_byte_file_is_not_absence(self, journal_cwd):
        """
        A partial create leaves bytes behind. Those bytes are evidence of a
        journal, NOT of a first run.
        """
        target = pathlib.Path(default_journal_path(JournalMode.PAPER))
        target.parent.mkdir(parents=True)
        target.write_bytes(b"")
        with pytest.raises(MutationJournalError) as excinfo:
            bootstrap_mutation_runtime(client=_Client())
        assert not isinstance(excinfo.value, JournalNotFoundError)
        assert target.read_bytes() == b""

    def test_29_a_wrong_mode_journal_is_refused(self, journal_cwd):
        """
        A LIVE journal at the PAPER path. The header binding refuses; the
        helper does not replace it.
        """
        # Seed both defaults, then put the LIVE-bound bytes at the PAPER
        # path. Copying the real header rather than hand-writing one keeps
        # this a test of the environment binding instead of the parser.
        _seed(mode=JournalMode.PAPER)
        live = _seed(mode=JournalMode.LIVE)
        created = default_journal_path(JournalMode.PAPER)
        pathlib.Path(created).write_bytes(pathlib.Path(live).read_bytes())
        before = _sha(created)
        with pytest.raises(JournalEnvironmentError):
            bootstrap_mutation_runtime(client=_Client())
        assert _sha(created) == before

    def test_30_a_locked_journal_is_refused_without_retry(self, journal_cwd):
        """
        Another owner holds the flock. Refuse deterministically -- no wait,
        no poll, no create fallback.
        """
        _seed()
        holder = open_journal_session(
            mode=JournalMode.PAPER, account_id=ACCOUNT_A, allow_create=False)
        try:
            before = _sha(default_journal_path(JournalMode.PAPER))
            with pytest.raises(JournalLockError):
                bootstrap_mutation_runtime(client=_Client())
            assert _sha(default_journal_path(JournalMode.PAPER)) == before
        finally:
            holder.close()

    def test_31_no_refusal_falls_through_to_creation(self, journal_cwd):
        """
        THE FAMILY PROPERTY. Every untrustworthy-journal refusal must leave
        the original bytes in place -- a mutant that swallowed the error and
        created instead would have to destroy them first.
        """
        for mutate in (lambda p: p.write_text("garbage\n"),
                       lambda p: p.write_bytes(b""),
                       lambda p: p.write_bytes(b'{"payload": {"rec')):
            created = pathlib.Path(default_journal_path(JournalMode.PAPER))
            if created.exists():
                created.unlink()
            _seed()
            mutate(created)
            before = _sha(created)
            with pytest.raises(MutationJournalError):
                bootstrap_mutation_runtime(client=_Client())
            assert _sha(created) == before


# ===========================================================================
# 32-38  SESSION PROVENANCE AND OWNERSHIP
# ===========================================================================

class TestSessionOwnership:

    def test_32_the_runtime_receives_the_exact_session(self, journal_cwd,
                                                       monkeypatch):
        """
        IDENTITY, NOT EQUALITY. A copied or rebuilt `JournalSession` would
        compare equal while carrying a writer the runtime never classified.
        """
        _seed()
        opened = {}
        real_open = B.open_journal_session

        def _spy_open(**kwargs):
            session = real_open(**kwargs)
            opened["session"] = session
            return session

        handed = {}
        real_runtime = B.MutationRuntime

        def _spy_runtime(*, session, liquidation_adapter):
            # L2-D2B: the keyword is REQUIRED here, so a bootstrap that
            # stopped binding the adapter fails this test.
            handed["session"] = session
            handed["adapter"] = liquidation_adapter
            return real_runtime(session=session,
                                liquidation_adapter=liquidation_adapter)

        monkeypatch.setattr(B, "open_journal_session", _spy_open)
        monkeypatch.setattr(B, "MutationRuntime", _spy_runtime)
        runtime = bootstrap_mutation_runtime(client=_Client())
        try:
            assert handed["session"] is opened["session"]
            assert runtime.session is opened["session"]
            # L2-D2B: this double is NOT a genuine AlpacaClient, so it is
            # issued NO adapter and the runtime composes NO boundary.
            assert handed["adapter"] is None
            assert runtime.liquidation_boundary is None
        finally:
            runtime.close()

    def test_32b_a_genuine_paper_client_earns_the_boundary(self,
                                                           journal_cwd):
        """
        L2-D2B provenance: the adapter is ISSUED from the exact client the
        bootstrap verified, with the fingerprint derived from that client,
        and the runtime's boundary holds exactly it.
        """
        from core.alpaca_client import AlpacaClient
        from core.liquidation_boundary import PaperLiquidationAdapter
        _seed()
        client = AlpacaClient.__new__(AlpacaClient)   # no __init__/network
        client._paper = True
        client._account_id = ACCOUNT_A
        runtime = bootstrap_mutation_runtime(client=client)
        try:
            boundary = runtime.liquidation_boundary
            assert boundary is not None
            adapter = boundary._adapter
            assert type(adapter) is PaperLiquidationAdapter
            assert adapter._client is client
            assert adapter.account_fingerprint == \
                runtime.session.writer.fingerprint
        finally:
            runtime.close()

    def test_33_the_session_is_never_reconstructed(self):
        code = _code_only()
        for forbidden in ("_replace", "_make", "JournalSession(",
                          "copy.", "deepcopy", "pickle"):
            assert forbidden not in code, forbidden

    def test_34_exactly_one_journal_is_opened(self, journal_cwd, monkeypatch):
        _seed()
        calls = []
        real_open = B.open_journal_session

        def _counting(**kwargs):
            calls.append(kwargs)
            return real_open(**kwargs)

        monkeypatch.setattr(B, "open_journal_session", _counting)
        runtime = bootstrap_mutation_runtime(client=_Client())
        try:
            assert len(calls) == 1, calls
        finally:
            runtime.close()

    def test_35_exactly_one_runtime_is_constructed(self, journal_cwd,
                                                   monkeypatch):
        """One invocation, one authority epoch. No retry, no second runtime."""
        _seed()
        built = []
        real_runtime = B.MutationRuntime

        def _counting(*, session, liquidation_adapter):
            built.append(session)
            return real_runtime(session=session,
                                liquidation_adapter=liquidation_adapter)

        monkeypatch.setattr(B, "MutationRuntime", _counting)
        runtime = bootstrap_mutation_runtime(client=_Client())
        try:
            assert len(built) == 1, len(built)
        finally:
            runtime.close()

    @pytest.mark.parametrize("exc", [
        RuntimeError("constructor exploded"),
        KeyboardInterrupt(),
        SystemExit(2),
    ])
    def test_36_constructor_failure_closes_the_session(self, journal_cwd,
                                                       monkeypatch, exc):
        """
        BaseException, NOT Exception. A KeyboardInterrupt or SystemExit
        between the open and the handover would otherwise hold the exclusive
        flock for the life of the process, and the next start would refuse
        with a lock conflict describing nothing.
        """
        _seed()
        captured = {}
        real_open = B.open_journal_session

        def _spy_open(**kwargs):
            session = real_open(**kwargs)
            captured["session"] = session
            return session

        def _boom(*, session, liquidation_adapter):
            raise exc

        monkeypatch.setattr(B, "open_journal_session", _spy_open)
        monkeypatch.setattr(B, "MutationRuntime", _boom)
        with pytest.raises(type(exc)):
            bootstrap_mutation_runtime(client=_Client())
        assert captured["session"].writer.state.value == "closed"

    @pytest.mark.parametrize("exc", [
        RuntimeError("constructor exploded"),
        KeyboardInterrupt(),
        SystemExit(2),
    ])
    def test_37_the_lock_is_free_after_a_failed_handover(self, journal_cwd,
                                                         monkeypatch, exc):
        """
        The strongest form of the previous claim: the journal can be opened
        again immediately, in the same process.
        """
        _seed()

        def _boom(*, session, liquidation_adapter):
            raise exc

        monkeypatch.setattr(B, "MutationRuntime", _boom)
        with pytest.raises(type(exc)):
            bootstrap_mutation_runtime(client=_Client())
        # NOT `monkeypatch.undo()` here -- that would also undo the fixture's
        # `chdir` and send this reopen at the real repository. The patch is
        # on `B.MutationRuntime`; `open_journal_session` below is this
        # module's own import and was never touched.
        again = open_journal_session(
            mode=JournalMode.PAPER, account_id=ACCOUNT_A, allow_create=False)
        again.close()

    def test_38_success_does_not_close_the_session(self, journal_cwd,
                                                   monkeypatch):
        """
        Ownership transferred. Closing here would release a lock the runtime
        still believes it holds.
        """
        _seed()
        closes = []
        runtime = bootstrap_mutation_runtime(client=_Client())
        try:
            real_close = runtime.session.writer.close
            monkeypatch.setattr(runtime.session.writer, "close",
                                lambda: closes.append(1) or real_close())
            assert closes == []
            assert runtime.session.writer.state.value != "closed"
        finally:
            runtime.close()


# ===========================================================================
# 39-44  REPLAY-POLICY NEUTRALITY
# ===========================================================================

class TestReplayNeutrality:

    def test_39_a_safe_journal_yields_an_armed_runtime(self, journal_cwd):
        _seed()
        runtime = bootstrap_mutation_runtime(client=_Client())
        try:
            assert (runtime.replay_verdict.eligibility
                    is ReplayEligibility.SAFE_TO_MUTATE)
            assert runtime.mutation_authority is not None
            assert runtime.mutation_lease_manager is not None
        finally:
            runtime.close()

    def test_40_reconciliation_required_still_returns_a_runtime(self,
                                                                journal_cwd):
        """
        NEUTRALITY. The helper does not decide what startup should do about
        an unresolved journal -- it returns the runtime, and that runtime
        structurally cannot mutate.
        """
        _seed_unresolved()
        runtime = bootstrap_mutation_runtime(client=_Client())
        try:
            assert (runtime.replay_verdict.eligibility
                    is ReplayEligibility.RECONCILIATION_REQUIRED)
            assert runtime.mutation_authority is None
            assert runtime.mutation_lease_manager is None
            assert runtime.replay_verdict.blocking_client_order_ids
        finally:
            runtime.close()

    def test_41_reconciliation_required_does_not_touch_the_journal(self,
                                                                   journal_cwd):
        """No reconcile, no rotate, no delete, no fresh journal."""
        created = _seed_unresolved()
        before = _sha(created)
        runtime = bootstrap_mutation_runtime(client=_Client())
        try:
            assert _sha(created) == before
        finally:
            runtime.close()

    def test_42_the_helper_never_classifies_replay(self):
        """
        `MutationRuntime` owns replay policy. A second classification here
        would be a second opinion, free to disagree after a state change.
        """
        code = _code_only()
        assert "classify_replay_eligibility" not in code
        assert "ReplayEligibility" not in code
        assert "mutation_replay_gate" not in code

    def test_43_the_helper_reads_no_verdict_field(self):
        """
        It must not branch on the verdict at all -- not even to log an
        approval, which would be startup policy wearing a diagnostic hat.
        """
        code = _code_only()
        for forbidden in ("replay_verdict", "blocking_client_order_ids",
                          "SAFE_TO_MUTATE", "RECONCILIATION_REQUIRED",
                          "mutation_authority", "mutation_lease_manager"):
            assert forbidden not in code, forbidden

    def test_44_the_origin_guard_closes_before_refusing(self, journal_cwd,
                                                        monkeypatch):
        """
        The CREATED branch is unreachable while `allow_create=False` (the
        primitive re-raises before it), so this drives it directly. If the
        guard ever fires it must not leak the lock it is refusing over.
        """
        _seed()
        captured = {}
        real_open = B.open_journal_session

        def _forged(**kwargs):
            session = real_open(**kwargs)
            captured["session"] = session
            return session._replace(origin=JournalOrigin.CREATED)

        monkeypatch.setattr(B, "open_journal_session", _forged)
        with pytest.raises(MutationBootstrapError, match="RESUMED"):
            bootstrap_mutation_runtime(client=_Client())
        assert captured["session"].writer.state.value == "closed"


# ===========================================================================
# 45-52  ISOLATION
# ===========================================================================

class TestIsolation:

    RUNTIME_MODULES = ("main.py", "core/orchestrator.py",
                       "core/order_executor.py", "core/alpaca_client.py")

    def test_45_the_lifecycle_owner_is_the_only_importer(self):
        """
        EXACTLY ONE CONSUMER, NAMED. The helper exists to be called by the
        startup/lifecycle owner, and by nothing else: a second consumer
        would mean two objects believing they may acquire the process's one
        mutation-authority epoch. Pinned by exact equality through the
        shared authority, so a second importer fires here.
        """
        importers = []
        for path in sorted((_repo_root() / "core").glob("*.py")):
            if path.name == "mutation_bootstrap.py":
                continue
            for node in ast.walk(ast.parse(path.read_text())):
                if isinstance(node, ast.ImportFrom) and node.module \
                        and "mutation_bootstrap" in node.module:
                    importers.append(path.name)
                if isinstance(node, ast.Import) and any(
                        "mutation_bootstrap" in a.name for a in node.names):
                    importers.append(path.name)
        assert importers == [tw.LIFECYCLE_OWNER], importers

    def test_46_no_other_entry_point_or_runtime_module_names_it(self):
        """
        Every wiring module EXCEPT the lifecycle owner stays clean -- the
        entry points in particular, so no global bootstrap can appear in
        `main.py` and drag offline modes into needing a journal.
        """
        for rel in self.RUNTIME_MODULES + ("streamlit_app.py",):
            if rel == tw.LIFECYCLE_OWNER_REL:
                continue
            code = tw.code_only(_source(rel))
            for forbidden in ("mutation_bootstrap",
                              "bootstrap_mutation_runtime"):
                assert forbidden not in code, (rel, forbidden)

    def test_47_the_helper_constructs_no_mutation_primitive(self):
        """
        `MutationRuntime` is the single composition authority. Building a
        registry, boundary, authority or lease here would be a second one.
        """
        tree = ast.parse(_code_only())
        called = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                fn = node.func
                name = (fn.id if isinstance(fn, ast.Name)
                        else getattr(fn, "attr", None))
                if name:
                    called.add(name)
        for forbidden in ("MutationAuthority", "MutationLeaseManager",
                          "SubmissionBoundary", "SubmissionPermitRegistry",
                          "OrderExecutor", "Orchestrator", "AlpacaClient"):
            assert forbidden not in called, forbidden

    def test_48_the_helper_imports_only_what_it_composes(self):
        tree = ast.parse(_source())
        modules = []
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                modules.append(node.module)
            elif isinstance(node, ast.Import):
                modules.extend(a.name for a in node.names)
        # L2-D2B adds `core.liquidation_boundary`, for the ONE adapter type
        # the bootstrap binds (no broker import: the client is passed in).
        assert sorted(set(modules)) == [
            "__future__", "core.liquidation_boundary", "core.mutation_journal",
            "core.mutation_journal_session", "core.mutation_runtime",
            "typing",
        ], sorted(set(modules))

    def test_49_the_helper_calls_no_broker_mutation(self):
        code = _code_only()
        for forbidden in ("submit_order", "cancel_order", "cancel_all_orders",
                          "cancel_order_by_id", "replace_order",
                          "replace_order_by_id", "close_position",
                          "close_all_positions", "liquidate_all"):
            assert forbidden not in code, forbidden

    def test_50_the_helper_reads_no_broker_snapshot(self):
        """
        Only mode and identity. Positions or orders here would invite the
        emptiness inference F17 exists to forbid.
        """
        code = _code_only()
        for forbidden in ("get_positions", "get_open_orders",
                          "get_order_history", "get_account",
                          "get_portfolio_value"):
            assert forbidden not in code, forbidden

    def test_51_a_strict_double_survives_the_whole_call(self, journal_cwd):
        """
        BEHAVIOURAL COMPANION to the two structural bans above: the double
        defines only the permitted members, so any other access raises.
        """
        _seed()
        client = _Client()
        runtime = bootstrap_mutation_runtime(client=client)
        try:
            assert client.seen == ["is_paper", "account_identity"]
            assert not hasattr(client, "submit_order")
            assert not hasattr(client, "get_positions")
        finally:
            runtime.close()

    def test_52_the_helper_builds_no_path_of_its_own(self):
        """
        A second path formula is how bootstrap opens one file while
        provisioning created another.
        """
        code = _code_only()
        for forbidden in ("os.path.join", "pathlib", "mutation-journal",
                          "journal.jsonl", "state/", "DEFAULT_JOURNAL_ROOT",
                          "root=", "path=", "base="):
            assert forbidden not in code, forbidden
        assert "default_journal_path(JournalMode.PAPER)" in code


# ===========================================================================
# 53-56  CENSUS AND SURFACE
# ===========================================================================

class TestSurface:

    def test_53_the_public_surface_is_two_names(self):
        assert B.__all__ == ["MutationBootstrapError",
                             "bootstrap_mutation_runtime"], B.__all__

    def test_54_bootstrap_is_the_only_production_allow_create_false(self):
        """
        THE CENSUS THIS SLICE ADDS TO. Provisioning supplies True (creation)
        and False (its verification reopen); bootstrap supplies False and
        nothing else. Ordinary runtime still supplies neither.

        F17 OBSERVATION COMMAND (invocation contract REVISION 1, C1): the
        explicitly invoked PAPER observation command is the one further,
        owner-authorised creation-free open -- exactly `["False"]`, never
        `True`. It builds no runtime and grants no authority.
        """
        setters = {}
        for path in sorted((_repo_root() / "core").glob("*.py")):
            rel = "core/" + path.name
            values = []
            for node in ast.walk(ast.parse(_code_only(rel))):
                if isinstance(node, ast.Call):
                    for kw in node.keywords:
                        if kw.arg == "allow_create":
                            values.append(ast.unparse(kw.value))
            if values:
                setters[rel] = values
        assert setters == {
            "core/mutation_journal_provisioning.py": ["True", "False"],
            "core/mutation_bootstrap.py": ["False"],
            "core/submission_observation_command.py": ["False"],
            # F17 S1 Stage 1: the explicitly invoked PAPER determination
            # command opens the EXISTING journal creation-free, never True.
            "core/submission_determination_command.py": ["False"],
        }, setters

    def test_55_ordinary_runtime_still_opens_no_journal(self):
        for rel in ("main.py", "streamlit_app.py", "core/orchestrator.py",
                    "core/order_executor.py", "core/alpaca_client.py",
                    "core/mutation_runtime.py"):
            code = _code_only(rel)
            assert "open_journal_session" not in code, rel
            assert "allow_create" not in code, rel

    def test_56_the_error_type_is_narrow(self):
        """
        Journal-layer refusals propagate as themselves; this type is only
        for the two refusals the journal layer cannot make for us.
        """
        assert issubclass(MutationBootstrapError, RuntimeError)
        assert not issubclass(MutationBootstrapError, MutationJournalError)
        assert not issubclass(MutationJournalError, MutationBootstrapError)
        raises = [ast.unparse(n) for n in ast.walk(ast.parse(_code_only()))
                  if isinstance(n, ast.Raise)]
        # Exactly three: the live refusal, the origin guard, and the BARE
        # re-raise that preserves a failed handover's original exception
        # after closing the session. A bare `raise` is what keeps a
        # KeyboardInterrupt a KeyboardInterrupt.
        assert len(raises) == 3, raises
        assert raises.count("raise") == 1, raises
        explicit = [r for r in raises if r != "raise"]
        assert len(explicit) == 2, explicit
        for node in explicit:
            assert "MutationBootstrapError" in node, node
