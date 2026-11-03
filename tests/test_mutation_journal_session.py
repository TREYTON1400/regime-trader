"""
tests/test_mutation_journal_session.py -- audit F17, journal session
bootstrap.

Offline and deterministic. Every journal lives in pytest's `tmp_path`, no
test touches a network or a broker, and none mutates the paper account.

THE CENTRAL PROPERTY, AND HOW IT IS PROVEN. `create()` must be reachable
from exactly one condition: the journal file was absent. Every other
refusal -- corrupt, empty, wrong account, wrong mode, torn tail, locked,
wrong mode bits, wrong owner, hard-linked, symlinked, FIFO, permission
failure, EIO -- must refuse without create ever being attempted.

That is subtle to test honestly, because `create()` uses `O_EXCL`: a wrong
implementation that DOES attempt creation against an existing journal still
ends up raising, just with a different type. So these tests do not infer
from the final exception. `_CreateSpy` replaces
`MutationJournalWriter.create` and records whether it was CALLED, and the
refusal cases assert `spy.calls == 0`. `TestSensitivityControls` then runs
the broad handlers a careless implementation would use and shows create IS
attempted -- the outcome these tests would otherwise have missed.

FIXTURES ARE GENUINE. Journals come from the real F17-3b writer and are
corrupted surgically, one defect at a time.
"""
from __future__ import annotations

import ast
import errno
import fcntl
import json
import os
import pathlib
import socket
import datetime as dt

import pytest

import core.mutation_journal as mj
import core.mutation_journal_replay as mjr
import core.mutation_journal_session as mjs
from core.mutation_journal import (
    JournalExistsError,
    JournalLockError,
    JournalMode,
    MutationJournalError,
    MutationJournalWriter,
    canonical_bytes,
)
from core.mutation_journal_record import (
    JournalOrderType,
    JournalSide,
    JournalState,
    JournalTimeInForce,
    new_prepared_record,
    new_transition_record,
)
from core.mutation_journal_replay import (
    JournalEnvironmentError,
    JournalIntegrityError,
    JournalNotFoundError,
    JournalReplayError,
    JournalTailDamageError,
    ReplayResult,
    resume_journal,
)
from core.mutation_journal_session import (
    JournalOrigin,
    JournalSession,
    open_journal_session,
)
from core.order_intent import IntentKind, new_intent

from tests import f17_tripwire as tw

ACCOUNT_A = "7b2f1e04-9a1c-4c1f-8a3e-5d9b2c6f1a77"
ACCOUNT_B = "1c9d3a55-2b6e-4f80-9d11-8e7a4c2b0f31"
TRADE_A = "81753ae0-5dbc-4db3-97f9-1769a59f0b61"
T0 = dt.datetime(2026, 9, 10, 6, 34, 40, 261220, tzinfo=dt.timezone.utc)


def _repo_root() -> pathlib.Path:
    return pathlib.Path(__file__).resolve().parent.parent


def _path(tmp_path, mode=JournalMode.PAPER) -> str:
    return str(tmp_path / "mj" / mode.value / "journal.jsonl")


def _prepared(seq, kind=IntentKind.ENTRY, ordinal=1, **over):
    kwargs = dict(symbol="SPY", side=JournalSide.BUY,
                  order_type=JournalOrderType.LIMIT,
                  time_in_force=JournalTimeInForce.DAY,
                  created_at=T0, seq=seq, qty=10.0, limit_price=655.25)
    kwargs.update(over)
    return new_prepared_record(new_intent(TRADE_A, kind, ordinal), **kwargs)


def _open(tmp_path, *, mode=JournalMode.PAPER, account=ACCOUNT_A,
          allow_create=False, path=None):
    """The call under test, with this module's fixture conventions."""
    return open_journal_session(
        mode=mode, account_id=account, base=str(tmp_path),
        path=_path(tmp_path, mode) if path is None else path,
        allow_create=allow_create)


def _make_dirs(tmp_path, mode=JournalMode.PAPER):
    """The owned components, without a journal file."""
    d = tmp_path / "mj" / mode.value
    d.mkdir(parents=True)
    os.chmod(tmp_path / "mj", 0o700)
    os.chmod(d, 0o700)
    return d


def _header_only(tmp_path, account=ACCOUNT_A, mode=JournalMode.PAPER) -> str:
    w = MutationJournalWriter.create(
        mode=mode, account_id=account, base=str(tmp_path),
        path=_path(tmp_path, mode))
    w.close()
    return _path(tmp_path, mode)


def _with_records(tmp_path):
    """Header, two PREPAREDs, one ACKNOWLEDGED transition. Real writer."""
    w = MutationJournalWriter.create(
        mode=JournalMode.PAPER, account_id=ACCOUNT_A, base=str(tmp_path),
        path=_path(tmp_path))
    w.append_prepared(_prepared(2))
    second = _prepared(3, IntentKind.CLOSE)
    w.append_prepared(second)
    w.append_transition(new_transition_record(
        client_order_id=second.client_order_id, seq=4,
        prev_state=JournalState.PREPARED, state=JournalState.ACKNOWLEDGED,
        transition_at=T0, broker_order_id="broker-1"))
    w.close()
    return _path(tmp_path), second.client_order_id


def _rewrite(path, lines):
    with open(path, "wb") as fh:
        fh.write(b"".join(lines))


class _CreateSpy:
    """
    Records whether `MutationJournalWriter.create` was CALLED.

    The whole point: `O_EXCL` makes a wrong implementation's create ATTEMPT
    look like a successful refusal from the outside. Only invocation
    separates them.
    """

    def __init__(self, monkeypatch, *, real=True):
        self.calls = 0
        self.kwargs = []
        self._real = MutationJournalWriter.create

        def spy(**kwargs):
            self.calls += 1
            self.kwargs.append(kwargs)
            if real:
                return self._real(**kwargs)
            raise AssertionError("create() must not have been reached")

        monkeypatch.setattr(MutationJournalWriter, "create", staticmethod(spy))


# ---------------------------------------------------------------------------
# Offline guard (AB)
# ---------------------------------------------------------------------------

_RAW_CONNECT = socket.socket.connect


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    def _refuse(*_a, **_k):
        raise AssertionError("network access attempted in an offline test")
    monkeypatch.setattr(socket.socket, "connect", _refuse, raising=True)
    monkeypatch.setattr(socket.socket, "connect_ex", _refuse, raising=True)
    yield


class TestOfflineGuardPositiveControl:
    def test_guard_refuses_a_real_connect(self):
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            with pytest.raises(AssertionError, match="network access attempted"):
                sock.connect(("127.0.0.1", 9))
        finally:
            sock.close()

    def test_guard_is_installed(self):
        assert socket.socket.connect is not _RAW_CONNECT

    def test_session_module_cannot_reach_a_broker(self):
        """AB: structural, on the AST rather than by substring."""
        src = (_repo_root() / "core" / "mutation_journal_session.py").read_text()
        tree = ast.parse(src)
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(a.name.split(".")[0] for a in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
        assert "alpaca" not in imported
        assert "requests" not in imported
        assert "httpx" not in imported
        called = {n.func.attr for n in ast.walk(tree)
                  if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)}
        for forbidden in ("submit_order", "cancel_order_by_id",
                          "replace_order_by_id", "close_all_positions",
                          "get_order_by_client_id", "liquidate_all"):
            assert forbidden not in called, forbidden


# ---------------------------------------------------------------------------
# A, B: the missing-journal branch
# ---------------------------------------------------------------------------

class TestMissingJournal:

    def test_01_missing_with_allow_create_creates_once(self, tmp_path,
                                                       monkeypatch):
        """A"""
        spy = _CreateSpy(monkeypatch)
        session = _open(tmp_path, allow_create=True)
        try:
            assert spy.calls == 1, "create must be called exactly once"
            assert session.origin is JournalOrigin.CREATED
            assert session.replay is None
            assert session.writer.next_seq == 2
            assert os.path.exists(_path(tmp_path))
        finally:
            session.close()

    def test_02_missing_without_allow_create_refuses(self, tmp_path,
                                                     monkeypatch):
        """B: absence alone is not authority, and no file appears."""
        spy = _CreateSpy(monkeypatch, real=False)
        with pytest.raises(JournalNotFoundError, match="no journal exists"):
            _open(tmp_path)
        assert spy.calls == 0
        assert not os.path.exists(_path(tmp_path))

    def test_03_allow_create_defaults_to_false(self):
        """B: the default is the safe one, asserted on the signature."""
        import inspect
        sig = inspect.signature(open_journal_session)
        assert sig.parameters["allow_create"].default is False
        # ...and every parameter is keyword-only, so no positional call can
        # supply allow_create by accident.
        for name, p in sig.parameters.items():
            assert p.kind is inspect.Parameter.KEYWORD_ONLY, name

    def test_04_refusal_is_the_narrow_type_not_the_base(self, tmp_path):
        """
        A caller holding first-run authority must be able to catch absence
        WITHOUT catching nine other refusals. Pinned as a type relationship,
        not a message.
        """
        with pytest.raises(JournalNotFoundError) as exc:
            _open(tmp_path)
        assert type(exc.value) is JournalNotFoundError
        assert isinstance(exc.value, JournalReplayError)
        assert isinstance(exc.value, MutationJournalError)
        # The three classes that must NOT be confused with absence.
        for other in (JournalIntegrityError, JournalEnvironmentError,
                      JournalTailDamageError):
            assert not isinstance(exc.value, other)

    def test_05_no_filesystem_pre_check(self):
        """
        The decision comes from `os.open`, not from a stat: a pre-check
        would be a check-then-use race.
        """
        src = (_repo_root() / "core" / "mutation_journal_session.py").read_text()
        called = {n.func.attr for n in ast.walk(ast.parse(src))
                  if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)}
        for forbidden in ("exists", "isfile", "stat", "lstat", "listdir",
                          "open", "unlink", "remove", "rename", "replace",
                          "truncate", "ftruncate", "mkdir", "makedirs",
                          "chmod", "write"):
            assert forbidden not in called, forbidden


# ---------------------------------------------------------------------------
# C, R, T, 19: the valid-resume branch
# ---------------------------------------------------------------------------

class TestValidResume:

    def test_06_valid_journal_resumes_and_never_creates(self, tmp_path,
                                                        monkeypatch):
        """C / R / T"""
        _with_records(tmp_path)
        spy = _CreateSpy(monkeypatch, real=False)
        session = _open(tmp_path)
        try:
            assert spy.calls == 0
            assert session.origin is JournalOrigin.RESUMED
            assert isinstance(session.replay, ReplayResult)
            assert session.replay.last_seq == 4
        finally:
            session.close()

    def test_07_allow_create_true_still_resumes(self, tmp_path, monkeypatch):
        """Authority to create is not a preference for creating."""
        _with_records(tmp_path)
        spy = _CreateSpy(monkeypatch, real=False)
        session = _open(tmp_path, allow_create=True)
        try:
            assert spy.calls == 0
            assert session.origin is JournalOrigin.RESUMED
        finally:
            session.close()

    def test_08_next_seq_is_not_reconstructed(self, tmp_path):
        """
        §19: the writer's position comes from verified replay, and the
        session neither recomputes nor adjusts it.
        """
        _with_records(tmp_path)
        direct = resume_journal(mode=JournalMode.PAPER, account_id=ACCOUNT_A,
                                base=str(tmp_path), path=_path(tmp_path))
        expected = direct.writer.next_seq
        direct.writer.close()
        session = _open(tmp_path)
        try:
            assert session.writer.next_seq == expected == 5
            assert session.replay.next_seq == 5
        finally:
            session.close()

    def test_09_writer_is_the_adopted_writer_verbatim(self, tmp_path,
                                                      monkeypatch):
        """
        §19: no clone, no reopen, no re-lock. The exact object F17-3c
        adopted is the object the session carries.
        """
        _with_records(tmp_path)
        seen = {}
        real = mjs.resume_journal

        def spy(**kwargs):
            resumed = real(**kwargs)
            seen["writer"] = resumed.writer
            seen["result"] = resumed.result
            return resumed

        monkeypatch.setattr(mjs, "resume_journal", spy)
        session = _open(tmp_path)
        try:
            assert session.writer is seen["writer"]
            assert session.replay is seen["result"]
        finally:
            session.close()

    def test_10_flock_continuity_survives_the_session(self, tmp_path):
        """
        §19: the lock F17-3c never released is still held through the
        session, so nothing in between reopened the journal.
        """
        _header_only(tmp_path)
        session = _open(tmp_path)
        try:
            probe = os.open(session.writer.path, os.O_RDWR)
            try:
                with pytest.raises(OSError) as exc:
                    fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
                assert exc.value.errno in (errno.EAGAIN, errno.EACCES)
            finally:
                os.close(probe)
        finally:
            session.close()

    def test_11_resumed_session_can_append_at_next_seq(self, tmp_path):
        """The authority is usable, and only the writer appends."""
        _with_records(tmp_path)
        session = _open(tmp_path)
        try:
            session.writer.append_prepared(_prepared(5, IntentKind.MARKET))
            assert session.writer.next_seq == 6
        finally:
            session.close()
        again = _open(tmp_path)
        try:
            assert again.replay.last_seq == 5
        finally:
            again.close()


# ---------------------------------------------------------------------------
# D-L: every other refusal. create must NEVER be reached.
# ---------------------------------------------------------------------------

class TestRefusalsNeverCreate:
    """
    The central safety property. Each case asserts three things: the
    expected type, `spy.calls == 0`, and that the journal's bytes are
    unchanged.
    """

    def _refuses(self, tmp_path, monkeypatch, build, exc_type, match,
                 **open_kw):
        target = build(tmp_path)
        before = open(target, "rb").read() if os.path.isfile(target) else None
        spy = _CreateSpy(monkeypatch, real=False)
        with pytest.raises(exc_type, match=match) as exc:
            _open(tmp_path, allow_create=True, **open_kw)
        assert spy.calls == 0, "create was reached on a non-absence refusal"
        if before is not None:
            assert open(target, "rb").read() == before, "bytes were modified"
        return exc.value

    def test_12_corrupt_journal(self, tmp_path, monkeypatch):
        """D"""
        def build(tp):
            path, _ = _with_records(tp)
            raw = open(path, "rb").read().splitlines(keepends=True)
            env = json.loads(raw[1])
            env["checksum"] = "a" * 32
            raw[1] = canonical_bytes(env) + b"\n"
            _rewrite(path, raw)
            return path
        self._refuses(tmp_path, monkeypatch, build,
                      JournalIntegrityError, "CHECKSUM MISMATCH")

    def test_13_empty_journal(self, tmp_path, monkeypatch):
        """E"""
        def build(tp):
            d = _make_dirs(tp)
            p = d / "journal.jsonl"
            p.write_bytes(b"")
            os.chmod(p, 0o600)
            return str(p)
        self._refuses(tmp_path, monkeypatch, build,
                      JournalIntegrityError, "is empty")

    def test_14_wrong_account(self, tmp_path, monkeypatch):
        """F"""
        self._refuses(tmp_path, monkeypatch, _header_only,
                      JournalEnvironmentError, "different account",
                      account=ACCOUNT_B)

    def test_15_wrong_mode_same_file(self, tmp_path, monkeypatch):
        """
        G: the SAME file reached under the other mode. Header binding is
        authoritative even though the default paths differ.
        """
        path = _header_only(tmp_path)
        spy = _CreateSpy(monkeypatch, real=False)
        before = open(path, "rb").read()
        with pytest.raises(JournalEnvironmentError, match="bound to mode"):
            open_journal_session(mode=JournalMode.LIVE, account_id=ACCOUNT_A,
                                 base=str(tmp_path), path=path,
                                 allow_create=True)
        assert spy.calls == 0
        assert open(path, "rb").read() == before

    def test_16_torn_tail_refuses_and_preserves_evidence(self, tmp_path,
                                                         monkeypatch):
        """H: and the damage/verified attributes reach the caller intact."""
        def build(tp):
            path, _ = _with_records(tp)
            with open(path, "ab") as fh:
                fh.write(b'{"checksum":"abc","paylo')
            return path
        exc = self._refuses(tmp_path, monkeypatch, build,
                            JournalTailDamageError, "incomplete record")
        assert exc.damage.byte_count == 24
        assert exc.verified is not None
        assert exc.verified.last_seq == 4
        assert not hasattr(exc, "writer")

    def test_17_lock_held_elsewhere(self, tmp_path, monkeypatch):
        """I: even with allow_create=True, a lock conflict never creates."""
        path = _header_only(tmp_path)
        holder = os.open(path, os.O_RDWR)
        try:
            fcntl.flock(holder, fcntl.LOCK_EX | fcntl.LOCK_NB)
            spy = _CreateSpy(monkeypatch, real=False)
            with pytest.raises(JournalLockError, match="already owns"):
                _open(tmp_path, allow_create=True)
            assert spy.calls == 0
        finally:
            os.close(holder)

    def test_18_directory_permission_failure(self, tmp_path, monkeypatch):
        """J: "could not inspect" is never "does not exist"."""
        _header_only(tmp_path)
        d = tmp_path / "mj" / "paper"
        os.chmod(d, 0o000)
        try:
            spy = _CreateSpy(monkeypatch, real=False)
            with pytest.raises(MutationJournalError) as exc:
                _open(tmp_path, allow_create=True)
            assert spy.calls == 0
            assert not isinstance(exc.value, JournalNotFoundError)
        finally:
            os.chmod(d, 0o700)

    def test_19_read_failure_propagates(self, tmp_path, monkeypatch):
        """K: EIO is a device failure, never end-of-file and never absence."""
        _header_only(tmp_path)
        spy = _CreateSpy(monkeypatch, real=False)
        monkeypatch.setattr(os, "pread",
                            lambda fd, n, off: (_ for _ in ()).throw(
                                OSError(errno.EIO, "device failure")))
        with pytest.raises(OSError, match="device failure"):
            _open(tmp_path, allow_create=True)
        assert spy.calls == 0

    def test_20_final_symlink(self, tmp_path, monkeypatch):
        """L"""
        def build(tp):
            path = _header_only(tp)
            target = tp / "elsewhere.jsonl"
            os.rename(path, target)
            os.symlink(target, path)
            return str(target)
        self._refuses(tmp_path, monkeypatch, build,
                      JournalReplayError, "symlink")

    def test_21_parent_symlink(self, tmp_path, monkeypatch):
        """L"""
        def build(tp):
            _header_only(tp)
            real = tp / "mj"
            moved = tp / "moved"
            real.rename(moved)
            os.symlink(moved, real)
            return str(moved / "paper" / "journal.jsonl")
        self._refuses(tmp_path, monkeypatch, build,
                      MutationJournalError, "SYMLINK")

    def test_22_hard_link(self, tmp_path, monkeypatch):
        """L"""
        def build(tp):
            path = _header_only(tp)
            os.link(path, str(tp / "second-name.jsonl"))
            return path
        self._refuses(tmp_path, monkeypatch, build,
                      JournalReplayError, "hard link")

    def test_23_fifo(self, tmp_path, monkeypatch):
        """L"""
        d = _make_dirs(tmp_path)
        os.mkfifo(d / "journal.jsonl", 0o600)
        spy = _CreateSpy(monkeypatch, real=False)
        with pytest.raises(JournalReplayError, match="not a regular file"):
            _open(tmp_path, allow_create=True)
        assert spy.calls == 0

    def test_24_wrong_file_mode(self, tmp_path, monkeypatch):
        """L"""
        def build(tp):
            path = _header_only(tp)
            os.chmod(path, 0o644)
            return path
        self._refuses(tmp_path, monkeypatch, build, JournalReplayError, "mode")

    def test_25_bad_mode_argument_is_not_absence(self, tmp_path, monkeypatch):
        """
        A programming error shares `JournalReplayError` with absence, and
        must not reach create either.
        """
        spy = _CreateSpy(monkeypatch, real=False)
        with pytest.raises(JournalReplayError, match="JournalMode member"):
            open_journal_session(mode="paper", account_id=ACCOUNT_A,
                                 base=str(tmp_path), path=_path(tmp_path),
                                 allow_create=True)
        assert spy.calls == 0

    def test_26_every_refusal_shares_one_catchable_root(self):
        """
        The documented contract: `MutationJournalError` catches them all, and
        `JournalReplayError` does NOT -- which is why the handler in the
        session module is narrower than either.
        """
        for cls in (JournalNotFoundError, JournalIntegrityError,
                    JournalEnvironmentError, JournalTailDamageError,
                    JournalLockError, JournalExistsError, JournalReplayError):
            assert issubclass(cls, MutationJournalError), cls.__name__
        assert not issubclass(JournalLockError, JournalReplayError)
        assert not issubclass(JournalExistsError, JournalReplayError)
        # ...and these three DO subclass it, which is the trap.
        for cls in (JournalIntegrityError, JournalEnvironmentError,
                    JournalTailDamageError, JournalNotFoundError):
            assert issubclass(cls, JournalReplayError), cls.__name__


# ---------------------------------------------------------------------------
# M, N, O: the create branch's own failures
# ---------------------------------------------------------------------------

class TestCreateBranchFailures:

    def test_27_lost_race_fails_closed(self, tmp_path, monkeypatch):
        """
        M: a competitor creates the journal between the resume attempt and
        our create. `O_EXCL` refuses, and nothing is cleaned up, resumed or
        retried.
        """
        competitor = {}
        real_create = MutationJournalWriter.create
        calls = []

        def racing_create(**kwargs):
            calls.append(kwargs)
            if len(calls) == 1:
                # Simulate the competitor winning, right before our call.
                competitor["writer"] = real_create(**kwargs)
                # Now our own attempt, which must lose.
                return real_create(**kwargs)
            return real_create(**kwargs)

        monkeypatch.setattr(MutationJournalWriter, "create",
                            staticmethod(racing_create))
        try:
            with pytest.raises(JournalExistsError, match="already exists"):
                _open(tmp_path, allow_create=True)
            assert len(calls) == 1, "create must be attempted exactly once"
            # The competitor's journal is untouched and still theirs.
            assert os.path.exists(_path(tmp_path))
            assert competitor["writer"].state.value == "ready"
        finally:
            competitor["writer"].close()

    def test_28_lost_race_does_not_auto_resume(self, tmp_path, monkeypatch):
        """
        M: losing the race must NOT silently adopt the competitor's journal
        -- that would make this process a second writer for a journal the
        first believes it owns.
        """
        resume_calls = []
        real_resume = mjs.resume_journal
        real_create = MutationJournalWriter.create
        holder = {}

        def counting_resume(**kwargs):
            resume_calls.append(kwargs)
            return real_resume(**kwargs)

        def racing_create(**kwargs):
            holder["writer"] = real_create(**kwargs)
            return real_create(**kwargs)

        monkeypatch.setattr(mjs, "resume_journal", counting_resume)
        monkeypatch.setattr(MutationJournalWriter, "create",
                            staticmethod(racing_create))
        try:
            with pytest.raises(JournalExistsError):
                _open(tmp_path, allow_create=True)
            assert len(resume_calls) == 1, "no second resume attempt"
        finally:
            holder["writer"].close()

    def test_29_create_failure_propagates_unchanged(self, tmp_path,
                                                    monkeypatch):
        """N: no retry, no cleanup, no fallback resume."""
        calls = []

        def failing_create(**kwargs):
            calls.append(kwargs)
            raise mj.JournalDurabilityError("barrier failed on the journal")

        monkeypatch.setattr(MutationJournalWriter, "create",
                            staticmethod(failing_create))
        with pytest.raises(mj.JournalDurabilityError, match="barrier failed"):
            _open(tmp_path, allow_create=True)
        assert len(calls) == 1

    def test_30_partial_create_self_fences_the_next_bootstrap(self, tmp_path):
        """
        O: F17-3b leaves a partial file in place on failure, so the NEXT
        bootstrap sees an integrity failure -- never absence, so never a
        second create.
        """
        d = _make_dirs(tmp_path)
        partial = d / "journal.jsonl"
        partial.write_bytes(b"")            # what a failed create leaves
        os.chmod(partial, 0o600)
        with pytest.raises(JournalIntegrityError, match="is empty") as exc:
            _open(tmp_path, allow_create=True)
        assert not isinstance(exc.value, JournalNotFoundError)

        # A torn header is the other shape, and it fences the same way.
        (tmp_path / "b").mkdir()
        w = MutationJournalWriter.create(
            mode=JournalMode.PAPER, account_id=ACCOUNT_A,
            base=str(tmp_path / "b"), path=_path(tmp_path / "b"))
        w.close()
        raw = open(_path(tmp_path / "b"), "rb").read()
        with open(_path(tmp_path / "b"), "wb") as fh:
            fh.write(raw[:len(raw) // 2])
        with pytest.raises(JournalIntegrityError, match="incomplete first"):
            open_journal_session(mode=JournalMode.PAPER, account_id=ACCOUNT_A,
                                 base=str(tmp_path / "b"),
                                 path=_path(tmp_path / "b"),
                                 allow_create=True)

    def test_31_second_session_in_the_same_process_refuses(self, tmp_path):
        """
        P: the OS lock is the authority. No in-process cache or singleton
        hides this, and allow_create does not route around it.
        """
        first = _open(tmp_path, allow_create=True)
        try:
            with pytest.raises(JournalLockError, match="already owns"):
                _open(tmp_path)
            with pytest.raises(JournalLockError, match="already owns"):
                _open(tmp_path, allow_create=True)
        finally:
            first.close()
        # ...and once released, a second session is fine.
        second = _open(tmp_path)
        try:
            assert second.origin is JournalOrigin.RESUMED
        finally:
            second.close()

    def test_32_no_singleton_cache_exists(self):
        """
        P: asserted structurally -- the module holds no mutable state, so
        there is nowhere for a session to be cached and handed out twice.
        """
        mutable = {n for n, v in vars(mjs).items()
                   if not n.startswith("__")
                   and isinstance(v, (dict, list, set))}
        assert mutable == set(), mutable
        # And no global is assigned anywhere in the module body.
        src = (_repo_root() / "core" / "mutation_journal_session.py").read_text()
        globals_declared = [n.names for n in ast.walk(ast.parse(src))
                            if isinstance(n, ast.Global)]
        assert globals_declared == [], globals_declared


# ---------------------------------------------------------------------------
# Q, S, T, 21: the session model
# ---------------------------------------------------------------------------

class TestSessionModel:

    def test_33_created_origin_and_replay_are_truthful(self, tmp_path):
        """Q / S"""
        session = _open(tmp_path, allow_create=True)
        try:
            assert session.origin is JournalOrigin.CREATED
            assert session.origin.value == "created"
            assert session.replay is None, "a new journal has no history"
        finally:
            session.close()

    def test_34_resumed_origin_and_replay_are_truthful(self, tmp_path):
        """R / T"""
        _with_records(tmp_path)
        session = _open(tmp_path)
        try:
            assert session.origin is JournalOrigin.RESUMED
            assert session.origin.value == "resumed"
            assert isinstance(session.replay, ReplayResult)
            assert len(session.replay.intents) == 2
        finally:
            session.close()

    def test_35_no_fabricated_replay_for_a_new_journal(self, tmp_path):
        """
        S, stated as the thing that would have been wrong: an "empty"
        ReplayResult would be structurally valid and semantically false.
        """
        session = _open(tmp_path, allow_create=True)
        try:
            assert session.replay is None
            # The fabrication would have looked entirely plausible: every
            # field is structurally accurate for a header-only journal, so
            # no field check could have caught it.
            plausible = ReplayResult(
                journal_schema=1, id_schema="rt1", mode=JournalMode.PAPER,
                account_fingerprint="0" * 32, last_seq=1, next_seq=2,
                intents={}, reconciliation=(), terminal=(), acknowledged=())
            assert plausible.next_seq == session.writer.next_seq
            assert plausible.last_seq == 1 and dict(plausible.intents) == {}
            # It is rejected because ORIGIN, not shape, is what forbids it:
            # a CREATED session claiming a replay claims bytes were read.
            with pytest.raises(MutationJournalError,
                               match="must carry replay=None"):
                JournalSession(writer=session.writer,
                               origin=JournalOrigin.CREATED,
                               replay=plausible).validate()
        finally:
            session.close()

    def test_36_origin_is_exactly_two_members(self):
        assert [m.name for m in JournalOrigin] == ["CREATED", "RESUMED"]
        assert [m.value for m in JournalOrigin] == ["created", "resumed"]

    def test_37_session_metadata_is_immutable(self, tmp_path):
        session = _open(tmp_path, allow_create=True)
        try:
            with pytest.raises(AttributeError):
                session.origin = JournalOrigin.RESUMED   # type: ignore[misc]
            with pytest.raises(AttributeError):
                session.writer = None                    # type: ignore[misc]
            assert session._fields == ("writer", "origin", "replay")
        finally:
            session.close()

    def test_38_inconsistent_metadata_is_rejected(self, tmp_path):
        """21: both directions, because they lie opposite ways."""
        _with_records(tmp_path)
        session = _open(tmp_path)
        try:
            with pytest.raises(MutationJournalError, match="must carry replay=None"):
                JournalSession(writer=session.writer,
                               origin=JournalOrigin.CREATED,
                               replay=session.replay).validate()
            with pytest.raises(MutationJournalError, match="must carry the ReplayResult"):
                JournalSession(writer=session.writer,
                               origin=JournalOrigin.RESUMED,
                               replay=None).validate()
            with pytest.raises(MutationJournalError, match="JournalOrigin member"):
                JournalSession(writer=session.writer, origin="created",
                               replay=None).validate()
            with pytest.raises(MutationJournalError, match="MutationJournalWriter"):
                JournalSession(writer=object(),
                               origin=JournalOrigin.CREATED,
                               replay=None).validate()
        finally:
            session.close()

    def test_39_resumed_constructor_refuses_a_missing_replay(self, tmp_path):
        session = _open(tmp_path, allow_create=True)
        try:
            with pytest.raises(MutationJournalError, match="requires the ReplayResult"):
                JournalSession.resumed(session.writer, None)  # type: ignore[arg-type]
        finally:
            session.close()

    def test_40_no_append_wrapper_on_the_session(self):
        """
        9: the writer stays the append authority. A second route to append
        would be a second place for sequence rules to drift.
        """
        public = {n for n in dir(JournalSession) if not n.startswith("_")}
        for forbidden in ("append_prepared", "append_transition", "append",
                          "write", "flush"):
            assert forbidden not in public, forbidden
        assert {"writer", "origin", "replay", "close", "created", "resumed",
                "validate"} <= public

    def test_41_no_field_reads_as_trading_permission(self):
        """A session is authority, not permission."""
        names = {f.lower() for f in JournalSession._fields}
        names |= {n.lower() for n in dir(JournalSession)
                  if not n.startswith("_")}
        for bad in ("safe_to_submit", "may_submit", "can_submit", "resubmit",
                    "authorized", "permission", "ready_to_send", "submit"):
            assert not any(bad in n for n in names), bad
        src = (_repo_root() / "core" / "mutation_journal_session.py").read_text()
        for node in ast.walk(ast.parse(src)):
            if isinstance(node, ast.FunctionDef):
                low = node.name.lower()
                for bad in ("submit", "authorize", "reconcile", "permit"):
                    assert bad not in low, node.name


# ---------------------------------------------------------------------------
# U-X: lifetime
# ---------------------------------------------------------------------------

class TestLifetime:

    def test_42_close_closes_the_writer(self, tmp_path):
        """U"""
        session = _open(tmp_path, allow_create=True)
        path = session.writer.path
        session.close()
        assert session.writer.state.value == "closed"
        fd = os.open(path, os.O_RDWR)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)   # must succeed
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)

    def test_43_context_manager_closes_on_normal_exit(self, tmp_path):
        """V"""
        with _open(tmp_path, allow_create=True) as session:
            assert session.writer.state.value == "ready"
            captured = session
        assert captured.writer.state.value == "closed"

    def test_44_context_manager_closes_on_exception(self, tmp_path):
        """
        W: and the exception is NOT swallowed -- a journal left locked by a
        process that raised is what makes the next start refuse for the
        wrong reason.
        """
        captured = {}
        with pytest.raises(ValueError, match="boom"):
            with _open(tmp_path, allow_create=True) as session:
                captured["s"] = session
                raise ValueError("boom")
        assert captured["s"].writer.state.value == "closed"

    def test_45_repeated_close_is_safe(self, tmp_path):
        """X"""
        session = _open(tmp_path, allow_create=True)
        session.close()
        session.close()
        session.writer.close()          # the other route, also idempotent
        assert session.writer.state.value == "closed"

    def test_46_replay_is_readable_after_close(self, tmp_path):
        """The session stays a truthful record of what was found."""
        _with_records(tmp_path)
        session = _open(tmp_path)
        session.close()
        assert session.replay.last_seq == 4
        assert session.origin is JournalOrigin.RESUMED

    def test_47_append_after_close_is_refused(self, tmp_path):
        session = _open(tmp_path, allow_create=True)
        session.close()
        with pytest.raises(MutationJournalError, match="closed"):
            session.writer.append_prepared(_prepared(2))

    def test_48_no_fd_leak_over_repeated_sessions(self, tmp_path):
        def live(i):
            try:
                os.fstat(i)
                return True
            except OSError:
                return False

        _open(tmp_path, allow_create=True).close()
        before = {i for i in range(3, 512) if live(i)}
        for _ in range(25):
            _open(tmp_path).close()
        assert {i for i in range(3, 512) if live(i)} == before


# ---------------------------------------------------------------------------
# Y, Z, 17, 18: side effects and paper/live paths
# ---------------------------------------------------------------------------

class TestSideEffectsAndPaths:

    def test_49_owned_directories_may_appear_journal_file_must_not(
            self, tmp_path):
        """
        Y / 18: pinned in BOTH directions. `resume_journal`'s shared descent
        creates missing owned components before reporting the file absent,
        so the contract cannot claim "a failed resume changes nothing".
        """
        assert list(tmp_path.iterdir()) == []
        with pytest.raises(JournalNotFoundError):
            _open(tmp_path)
        created = sorted(p.relative_to(tmp_path).as_posix()
                         for p in tmp_path.rglob("*"))
        assert created == ["mj", "mj/paper"]
        for rel in created:
            assert (tmp_path / rel).is_dir()
            assert (tmp_path / rel).stat().st_mode & 0o777 == 0o700
        # The journal FILE is the thing that must not appear.
        assert not os.path.exists(_path(tmp_path))

    def test_50_those_directories_are_then_used_by_create(self, tmp_path):
        """Y: the chain, end to end."""
        with pytest.raises(JournalNotFoundError):
            _open(tmp_path)
        session = _open(tmp_path, allow_create=True)
        try:
            assert os.path.exists(_path(tmp_path))
            assert (tmp_path / "mj" / "paper").stat().st_mode & 0o777 == 0o700
        finally:
            session.close()

    def test_51_failed_resume_changes_no_journal_bytes(self, tmp_path):
        """Z"""
        path, _ = _with_records(tmp_path)
        with open(path, "ab") as fh:
            fh.write(b'{"bad":1}\n')
        before = open(path, "rb").read()
        size = os.path.getsize(path)
        with pytest.raises(JournalIntegrityError):
            _open(tmp_path, allow_create=True)
        assert open(path, "rb").read() == before
        assert os.path.getsize(path) == size

    def test_52_paper_and_live_use_separate_default_paths(self):
        """17"""
        paper = mj.default_journal_path(JournalMode.PAPER, "state/mutation-journal")
        live = mj.default_journal_path(JournalMode.LIVE, "state/mutation-journal")
        assert paper != live
        assert paper.endswith("paper/journal.jsonl")
        assert live.endswith("live/journal.jsonl")

    def test_53_a_paper_journal_does_not_authorize_a_live_one(self, tmp_path,
                                                              monkeypatch):
        """
        17, and the sharpest reason `allow_create` defaults to False: a
        healthy paper journal makes the LIVE path report ABSENCE, not a
        mismatch. Absence must not be read as first-run authority.
        """
        _header_only(tmp_path, mode=JournalMode.PAPER)
        spy = _CreateSpy(monkeypatch, real=False)
        with pytest.raises(JournalNotFoundError):
            _open(tmp_path, mode=JournalMode.LIVE)
        assert spy.calls == 0
        assert not os.path.exists(_path(tmp_path, JournalMode.LIVE))
        # The paper journal is untouched and still resumable.
        session = _open(tmp_path, mode=JournalMode.PAPER)
        try:
            assert session.origin is JournalOrigin.RESUMED
        finally:
            session.close()

    def test_54_live_creation_requires_explicit_authority(self, tmp_path):
        """
        17: with the caller's explicit authority it IS permitted, and the
        two journals then coexist as separate authorities.
        """
        _header_only(tmp_path, mode=JournalMode.PAPER)
        live = _open(tmp_path, mode=JournalMode.LIVE, allow_create=True)
        try:
            assert live.origin is JournalOrigin.CREATED
            assert live.writer.mode is JournalMode.LIVE
            assert os.path.exists(_path(tmp_path, JournalMode.LIVE))
            assert os.path.exists(_path(tmp_path, JournalMode.PAPER))
        finally:
            live.close()


# ---------------------------------------------------------------------------
# AA: no wiring
# ---------------------------------------------------------------------------

class TestNoWiring:

    #: The production importers of the session TYPE, pinned by value.
    #: `order_executor` takes the TYPE only -- `test_59` pins that no
    #: session CAPABILITY is used from it. `submission_boundary` is the
    #: first module authorised to USE one. `mutation_replay_gate` only
    #: CLASSIFIES one: it reads `replay` and appends nothing. All three have
    #: zero production callers of their own.
    #: `cancel_boundary` is the fourth, and the newest: it appends durable
    #: cancellation records through the writer this session carries, the
    #: same relationship `submission_boundary` has for submissions. It too
    #: has zero production callers, and it imports `core.mutation_journal`
    #: not at all -- `JournalMode` comes from the record module, so this
    #: entry cannot become a route into the writer module.
    #: `liquidation_permit` is the fifth (circuit-breaker L2-C). It retains
    #: the writer to READ the journal's mode, fingerprint and durably
    #: accepted risk trip -- the provenance a liquidation permit is bound
    #: to by identity -- and exact-type-checks the session itself. It never
    #: appends or closes through the writer, which
    #: `tests/test_liquidation_permit.py` pins structurally, and it is
    #: constructed only by the composition root with no production caller.
    #: `liquidation_boundary` is the sixth (circuit-breaker L2-D2B): it
    #: exact-type-checks the session it reads from its owning runtime and
    #: appends ONLY the two liquidation records, through their atomic APIs.
    #: `submission_observation_recorder` is the seventh (F17): it
    #: exact-type-checks the `JournalSession` it BORROWS and reads its
    #: `JournalOrigin`. It never opens, creates or closes a session, and it
    #: has no production caller.
    #:
    #: `submission_observation_command` is the eighth (F17 invocation
    #: contract REVISION 1, C2): the explicitly invoked PAPER observation
    #: command opens the EXISTING journal with `allow_create=False`, reads
    #: `JournalOrigin`, borrows the session for one recorder pass and closes
    #: it. It builds no runtime and grants no authority.
    #:
    #: F17 S1 Stage 1 adds `submission_determination` (exact-type-checks the
    #: session it BORROWS) and `submission_determination_command` (opens the
    #: EXISTING journal with `allow_create=False`, borrows it for one pass,
    #: closes it). Neither builds a runtime or grants authority.
    SESSION_IMPORTERS = ("cancel_boundary.py",
                         "liquidation_boundary.py",
                         "liquidation_permit.py",
                         "mutation_replay_gate.py",
                         "order_executor.py",
                         "submission_boundary.py",
                         "submission_determination.py",
                         "submission_determination_command.py",
                         "submission_observation_command.py",
                         "submission_observation_recorder.py")

    def test_55_only_sanctioned_modules_import_the_session(self):
        """
        AA. Exact-list, not allowlist: this census catches an importer being
        REMOVED as readily as one being added, and that is worth keeping.

        THE COMPOSITION ROOT JOINS THE LIST ONLY ONCE IT EXISTS, so the
        expected value is computed rather than hard-coded -- otherwise this
        test would have to fail today, before the reviewed module has been
        authored. The base list is still pinned by value in `test_55a`, so
        the interval cannot be used to empty it.

        HOLDING THE TYPE IS NOT AUTHORITY TO OBTAIN ONE. The composition
        root may receive and hold a `JournalSession`; it may not open,
        create or resume one. That is a separate, stricter tripwire, and it
        lives with the rest of the composition-root contract in
        `tests/test_mutation_authority.py::TestCompositionRoot`.
        """
        core = _repo_root() / "core"
        importers = []
        for path in sorted(core.glob("*.py")):
            if path.name == "mutation_journal_session.py":
                continue
            if tw.imports_module(ast.parse(path.read_text()),
                                 "mutation_journal_session"):
                importers.append(path.name)

        expected = set(self.SESSION_IMPORTERS)
        if tw.composition_root_exists():
            expected.add(tw.COMPOSITION_ROOT)
        # THE PROVISIONING MODULE IS A FIFTH, DELIBERATE CONSUMER once it
        # exists: it imports the session module for `open_journal_session`
        # and `JournalOrigin`, because creating the first journal is its
        # entire purpose. Admitted through the same conditional authority
        # the composition root uses, so the base list stays pinned by
        # value in `test_55a` and this census still catches a SIXTH.
        if tw.provisioning_module_exists():
            expected.add(tw.PROVISIONING_MODULE)
        # The bootstrap helper imports the session module for
        # `open_journal_session` and `JournalOrigin`: opening the existing
        # journal is its purpose. Same conditional authority, so a seventh
        # importer still fires this census.
        if tw.bootstrap_module_exists():
            expected.add(tw.BOOTSTRAP_MODULE)
        assert importers == sorted(expected), importers

    def test_55a_the_session_importer_list_is_pinned_by_value(self):
        """
        EMPTYING THE LIST WOULD LEAVE A TEST THAT STILL RUNS AND PROVES
        NOTHING -- `importers == sorted(set())` would then demand that no
        production module imports the session at all, which is a different
        policy that happens to be checkable. Pinning the base by value is
        what makes `test_55` a statement about a reviewed set.
        """
        assert self.SESSION_IMPORTERS == ("cancel_boundary.py",
                                          "liquidation_boundary.py",
                                          "liquidation_permit.py",
                                          "mutation_replay_gate.py",
                                          "order_executor.py",
                                          "submission_boundary.py",
                                          "submission_determination.py",
                                          "submission_determination_command.py",
                                          "submission_observation_command.py",
                                          "submission_observation_recorder.py"
                                          ), \
            self.SESSION_IMPORTERS
        assert tw.COMPOSITION_ROOT not in self.SESSION_IMPORTERS
        for entry in self.SESSION_IMPORTERS:
            assert entry.endswith(".py")
            assert "*" not in entry and "?" not in entry, "no globbing"

    def test_56_entry_points_do_not_import_the_session(self):
        """AA: main.py and streamlit_app.py too, not just core/."""
        for name in ("main.py", "streamlit_app.py"):
            src = (_repo_root() / name).read_text()
            assert "mutation_journal_session" not in src, name
            assert "mutation_journal" not in src, name

    def test_57_session_reaches_no_execution_module(self):
        """AA: the reverse direction."""
        src = (_repo_root() / "core" / "mutation_journal_session.py").read_text()
        imported = set()
        for node in ast.walk(ast.parse(src)):
            if isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module)
            elif isinstance(node, ast.Import):
                imported.update(a.name for a in node.names)
        core_deps = {m.split(".", 1)[1] for m in imported if m.startswith("core.")}
        assert core_deps == {"mutation_journal", "mutation_journal_replay"}, core_deps
        # The record model is deliberately NOT a direct dependency: this
        # module selects an authority, it does not interpret journal states.
        assert "mutation_journal_record" not in core_deps

    def test_58_no_reconciler_or_symbol_lock(self):
        core = _repo_root() / "core"
        assert not (core / "order_reconciler.py").exists()
        assert not (core / "symbol_lock.py").exists()

    def test_59_order_executor_untouched(self):
        """
        NARROWED BY F17-5. `order_intent` now reaches the executor and the
        orchestrator by design: the decision layer names a trade and the
        executor adopts that name. Carrying an identity is not the same as
        RECORDING or SENDING one, so what this guards is unchanged -- the
        JOURNAL layer must still reach neither, and no client_order_id may
        reach a broker request.
        """
        src = (_repo_root() / "core" / "order_executor.py").read_text()
        assert [l.strip() for l in src.splitlines()
                if "mutation_journal" in l] == [
            "from core.mutation_journal_record import (",
            "from core.mutation_journal_session import JournalSession"], (
                "unexpected journal reference")
        # F17-6 REPLACES THE BLANKET `client_order_id=` BAN WITH THE THING
        # IT WAS STANDING IN FOR. The executor now names that keyword once,
        # passing the identity the BOUNDARY stamped to `revoke()` as
        # correlation evidence. What must stay impossible is the executor
        # STAMPING one, so the check is on assignment rather than on the
        # substring: `SubmissionBoundary` remains the only writer of this
        # field, and the executor reads it back or does without it.
        import ast as _ast
        for node in _ast.walk(_ast.parse(src)):
            if isinstance(node, _ast.Assign):
                for target in node.targets:
                    assert not (isinstance(target, _ast.Attribute)
                                and target.attr == "client_order_id"), (
                        "order_executor must never stamp a client_order_id; "
                        "line %d" % node.lineno)
        assert "encode_client_order_id" not in src
        # The TYPE and the four shared ENUMS are authorized; obtaining an
        # authority is not. These are the capabilities that would turn
        # injection into wiring.
        for forbidden in ("open_journal_session", "allow_create",
                          "JournalOrigin", "append_prepared",
                          "append_transition", ".writer"):
            assert forbidden not in src, forbidden


# ---------------------------------------------------------------------------
# Sensitivity controls
# ---------------------------------------------------------------------------

class TestSensitivityControls:
    """
    Each control proves a gate is LOAD-BEARING by demonstrating the
    dangerous outcome when it is bypassed.

    THE OBSERVATION IS "WAS create CALLED", NOT THE FINAL EXCEPTION. Because
    `create()` uses `O_EXCL`, a wrong implementation that attempts creation
    against an existing journal still raises -- so a test keyed on the
    exception type cannot tell right from wrong here. That is the exact trap
    these controls exist to close.
    """

    @staticmethod
    def _broad_selection(handler, tmp_path, *, account=ACCOUNT_A,
                         mode=JournalMode.PAPER, path=None):
        """
        The careless implementation, run for real: the selection logic with
        ONE thing changed -- the handler class. Everything else, including
        the real `resume_journal` and the real `create`, is untouched.
        """
        calls = []
        target = _path(tmp_path, mode) if path is None else path
        try:
            resumed = resume_journal(mode=mode, account_id=account,
                                     base=str(tmp_path), path=target)
        except handler:
            calls.append("create")
            try:
                MutationJournalWriter.create(
                    mode=mode, account_id=account, base=str(tmp_path),
                    path=target)
            except MutationJournalError:
                pass                      # O_EXCL hides the mistake
            return calls
        else:
            resumed.writer.close()
            return calls

    def _corrupt(self, tmp_path):
        path, _ = _with_records(tmp_path)
        raw = open(path, "rb").read().splitlines(keepends=True)
        env = json.loads(raw[1])
        env["checksum"] = "a" * 32
        raw[1] = canonical_bytes(env) + b"\n"
        _rewrite(path, raw)
        return path

    def test_60_PRIMARY_broad_handler_reaches_create_on_corruption(
            self, tmp_path, monkeypatch):
        """
        THE control for this unit. `except MutationJournalError` against a
        CORRUPT existing journal reaches create; the shipped narrow handler
        does not.
        """
        self._corrupt(tmp_path)

        # (a) the mutant: create IS attempted against a corrupt journal.
        assert self._broad_selection(MutationJournalError, tmp_path) == ["create"]

        # (b) the shipped implementation: create is never reached.
        spy = _CreateSpy(monkeypatch, real=False)
        with pytest.raises(JournalIntegrityError):
            _open(tmp_path, allow_create=True)
        assert spy.calls == 0

    def test_61_journal_replay_error_handler_also_reaches_create(
            self, tmp_path):
        """
        The subclass trap, isolated: `JournalIntegrityError` SUBCLASSES
        `JournalReplayError`, so even the narrower-looking base catches
        corruption.
        """
        self._corrupt(tmp_path)
        assert self._broad_selection(JournalReplayError, tmp_path) == ["create"]

    def test_62_broad_handler_reaches_create_on_wrong_account(self, tmp_path,
                                                              monkeypatch):
        _header_only(tmp_path)
        assert self._broad_selection(MutationJournalError, tmp_path,
                                     account=ACCOUNT_B) == ["create"]
        assert self._broad_selection(JournalReplayError, tmp_path,
                                     account=ACCOUNT_B) == ["create"]
        spy = _CreateSpy(monkeypatch, real=False)
        with pytest.raises(JournalEnvironmentError):
            _open(tmp_path, account=ACCOUNT_B, allow_create=True)
        assert spy.calls == 0

    def test_63_broad_handler_reaches_create_on_torn_tail(self, tmp_path,
                                                          monkeypatch):
        path, _ = _with_records(tmp_path)
        with open(path, "ab") as fh:
            fh.write(b"{torn")
        assert self._broad_selection(MutationJournalError, tmp_path) == ["create"]
        assert self._broad_selection(JournalReplayError, tmp_path) == ["create"]
        spy = _CreateSpy(monkeypatch, real=False)
        with pytest.raises(JournalTailDamageError):
            _open(tmp_path, allow_create=True)
        assert spy.calls == 0

    def test_64_broad_handler_reaches_create_on_lock_conflict(self, tmp_path,
                                                              monkeypatch):
        """
        `JournalLockError` is a SIBLING, not a subclass, so only the
        `MutationJournalError` mutant reaches create here -- and that
        difference is exactly why the shipped handler is narrower than both.
        """
        path = _header_only(tmp_path)
        holder = os.open(path, os.O_RDWR)
        try:
            fcntl.flock(holder, fcntl.LOCK_EX | fcntl.LOCK_NB)
            assert self._broad_selection(MutationJournalError,
                                         tmp_path) == ["create"]
            # The base-class mutant does NOT catch a lock conflict, so it
            # propagates instead of reaching create -- which is why only
            # the wider mutant is dangerous here.
            with pytest.raises(JournalLockError):
                self._broad_selection(JournalReplayError, tmp_path)
            spy = _CreateSpy(monkeypatch, real=False)
            with pytest.raises(JournalLockError):
                _open(tmp_path, allow_create=True)
            assert spy.calls == 0
        finally:
            os.close(holder)

    def test_65_broad_handler_reaches_create_on_ownership_refusals(
            self, tmp_path):
        """
        The sibling conditions under the BASE class: a hard-linked journal
        and a FIFO both raise plain `JournalReplayError`, so the
        base-class mutant creates over them.
        """
        a = tmp_path / "hardlink"
        a.mkdir()
        path = _header_only(a)
        os.link(path, str(a / "second.jsonl"))
        assert self._broad_selection(JournalReplayError, a) == ["create"]

        b = tmp_path / "fifo"
        b.mkdir()
        d = _make_dirs(b)
        os.mkfifo(d / "journal.jsonl", 0o600)
        assert self._broad_selection(JournalReplayError, b) == ["create"]

    def test_66_not_found_type_is_uniquely_necessary(self, tmp_path):
        """
        29: with the ENOENT site reverted to a plain `JournalReplayError`,
        the narrow handler no longer matches, so the missing->create
        contract breaks LOUDLY rather than degrading into message matching.
        """
        import core.mutation_journal_replay as replay_mod
        real_open = replay_mod._open_existing

        def legacy_open(dir_fd, filename, journal_path):
            try:
                return real_open(dir_fd, filename, journal_path)
            except JournalNotFoundError as exc:
                raise JournalReplayError(str(exc)) from exc

        # The shipped narrow handler cannot see absence any more...
        import unittest.mock as m
        with m.patch.object(replay_mod, "_open_existing", legacy_open):
            with pytest.raises(JournalReplayError) as exc:
                _open(tmp_path, allow_create=True)
            assert type(exc.value) is JournalReplayError
            assert not isinstance(exc.value, JournalNotFoundError)
            assert not os.path.exists(_path(tmp_path))
        # ...and with it restored, the contract holds again.
        session = _open(tmp_path, allow_create=True)
        try:
            assert session.origin is JournalOrigin.CREATED
        finally:
            session.close()

    def test_67_not_found_is_raised_at_exactly_one_site(self):
        """29: structural, so a second translation cannot be added quietly."""
        src = (_repo_root() / "core" / "mutation_journal_replay.py").read_text()
        sites = [n.lineno for n in ast.walk(ast.parse(src))
                 if isinstance(n, ast.Raise) and isinstance(n.exc, ast.Call)
                 and getattr(n.exc.func, "id", None) == "JournalNotFoundError"]
        assert len(sites) == 1, sites

    def test_68_allow_create_gate_is_load_bearing(self, tmp_path):
        """
        28: ignoring `allow_create` creates a journal from absence alone.
        Demonstrated by running the selection without the gate.
        """
        # The mutant: no allow_create check.
        try:
            resume_journal(mode=JournalMode.PAPER, account_id=ACCOUNT_A,
                           base=str(tmp_path), path=_path(tmp_path))
            raise AssertionError("expected absence")
        except JournalNotFoundError:
            w = MutationJournalWriter.create(
                mode=JournalMode.PAPER, account_id=ACCOUNT_A,
                base=str(tmp_path), path=_path(tmp_path))
            w.close()
        assert os.path.exists(_path(tmp_path)), "mutant created a journal"

        # The shipped behaviour, on a fresh tree: absence alone creates
        # nothing.
        clean = tmp_path / "clean"
        clean.mkdir()
        with pytest.raises(JournalNotFoundError):
            _open(clean)
        assert not os.path.exists(_path(clean))

    def test_69_race_cleanup_would_be_detectable(self, tmp_path):
        """
        28: a mutant that unlinks the competitor's journal to win the race
        destroys evidence. The shipped module contains no unlink at all --
        asserted on the AST, and contrasted with what the mutant does.
        """
        session = _open(tmp_path, allow_create=True)
        session.close()
        before = open(_path(tmp_path), "rb").read()

        # The mutant behaviour, run explicitly so the harm is measurable:
        # a header-only journal replaces one that carried a record, so the
        # PREPARED evidence is gone.
        session2 = _open(tmp_path)
        session2.writer.append_prepared(_prepared(2))
        session2.close()
        with_record = open(_path(tmp_path), "rb").read()
        assert len(with_record) > len(before)

        os.unlink(_path(tmp_path))                  # the mutant's step
        w = MutationJournalWriter.create(
            mode=JournalMode.PAPER, account_id=ACCOUNT_A,
            base=str(tmp_path), path=_path(tmp_path))
        w.close()
        after = open(_path(tmp_path), "rb").read()
        assert after != with_record, "the mutant replaced the journal"
        assert len(after) < len(with_record), "a record's worth of evidence lost"
        assert b"prepared" not in after

        # The shipped module has no such call.
        src = (_repo_root() / "core" / "mutation_journal_session.py").read_text()
        for node in ast.walk(ast.parse(src)):
            if isinstance(node, ast.Call):
                name = (getattr(node.func, "attr", None)
                        or getattr(node.func, "id", None))
                assert name not in ("unlink", "remove", "rmtree", "rename",
                                    "replace", "truncate", "ftruncate"), name

    def test_70_handler_is_narrow_in_the_shipped_source(self):
        """
        Structural backstop for the behavioural controls above: the module's
        only exception handler catches `JournalNotFoundError` and nothing
        broader.
        """
        src = (_repo_root() / "core" / "mutation_journal_session.py").read_text()
        caught = []
        for node in ast.walk(ast.parse(src)):
            if isinstance(node, ast.Try):
                for h in node.handlers:
                    names = (h.type.elts if isinstance(h.type, ast.Tuple)
                             else [h.type] if h.type else [])
                    caught += [getattr(n, "id", None) or getattr(n, "attr", None)
                               for n in names]
        assert caught == ["JournalNotFoundError"], caught
