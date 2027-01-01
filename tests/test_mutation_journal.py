"""
tests/test_mutation_journal.py -- audit F17-3b, durable journal writer.

Offline and deterministic. Every journal is written into pytest's `tmp_path`,
never into the repository or the default runtime location; no test touches a
network or a broker, and none mutates the paper account.

WHAT F17-3b IS. The durable writer for a NEW journal: physical framing,
canonical bytes, checksums, file and directory durability, thread and process
locking, sequence allocation, and a fail-closed lifecycle.

WHAT IT IS NOT. It cannot READ a journal. Verifying a header, checking
checksums, proving the sequence has no gap and recovering the next sequence
are F17-3c's, so a pre-existing journal -- empty or not -- is refused.
`TestExistingJournalRefused` pins that.

THE DURABILITY TESTS ARE ONLY AS GOOD AS THEIR CONTROLS. Every barrier,
lock and gate below has a sensitivity control proving the test fails when the
guard is removed -- an inert spy would otherwise make the whole file vacuous,
which is the failure mode the F17-1 and F17-2 reviews both found.
"""
from __future__ import annotations

import errno
import fcntl
import json
import os
import pathlib
import platform
import socket
import subprocess
import threading

import pytest
import requests

from core.mutation_journal_record import (
    JOURNAL_SCHEMA,
    JournalOrderType,
    JournalSide,
    JournalState,
    JournalTimeInForce,
    Observation,
    new_prepared_record,
    new_transition_record,
    serialize_prepared,
)
from core.order_intent import CLIENT_ORDER_ID_SCHEMA, IntentKind, new_intent
import core.mutation_journal as mj
from core.mutation_journal import (
    CHECKSUM_HEX_LENGTH,
    DEFAULT_JOURNAL_ROOT,
    FINGERPRINT_DOMAIN,
    FINGERPRINT_HEX_LENGTH,
    FIRST_RECORD_SEQ,
    HEADER_SEQ,
    JOURNAL_DIR_MODE,
    JOURNAL_FILE_MODE,
    MAX_RECORD_BYTES,
    JournalDurabilityError,
    JournalExistsError,
    JournalLockError,
    JournalMode,
    JournalPoisonedError,
    MutationJournalError,
    MutationJournalWriter,
    WriterState,
    account_fingerprint,
    canonical_bytes,
    default_journal_path,
    frame_record,
    payload_checksum,
)
from tests import f17_tripwire as tw

import datetime as dt

ACCOUNT_A = "7b2f1e04-9a1c-4c1f-8a3e-5d9b2c6f1a77"
ACCOUNT_B = "1c9d3a55-2b6e-4f80-9d11-8e7a4c2b0f31"
TRADE_A = "81753ae0-5dbc-4db3-97f9-1769a59f0b61"
T0 = dt.datetime(2026, 9, 9, 6, 34, 40, 261220, tzinfo=dt.timezone.utc)


def _repo_root() -> pathlib.Path:
    return pathlib.Path(__file__).resolve().parent.parent


def _core_import_graph() -> dict:
    """Direct `core.*` import edges for every module in `core/`, from the AST."""
    import ast
    graph = {}
    for path in sorted((_repo_root() / "core").glob("*.py")):
        deps = set()
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.ImportFrom) and node.module:
                parts = node.module.split(".")
                if parts[0] == "core" and len(parts) > 1:
                    deps.add(parts[1])
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    parts = alias.name.split(".")
                    if parts[0] == "core" and len(parts) > 1:
                        deps.add(parts[1])
        graph[path.stem] = deps
    return graph


def _reachable(graph: dict, start: str) -> set:
    """Every core module reachable from *start*, transitively."""
    seen, stack = set(), [start]
    while stack:
        for dep in graph.get(stack.pop(), ()):
            if dep not in seen:
                seen.add(dep)
                stack.append(dep)
    return seen


def _prepared(seq=FIRST_RECORD_SEQ, kind=IntentKind.ENTRY, ordinal=1, **over):
    kwargs = dict(symbol="SPY", side=JournalSide.BUY,
                  order_type=JournalOrderType.LIMIT,
                  time_in_force=JournalTimeInForce.DAY,
                  created_at=T0, seq=seq, qty=10.0, limit_price=655.25)
    kwargs.update(over)
    return new_prepared_record(new_intent(TRADE_A, kind, ordinal), **kwargs)


def _writer(tmp_path, mode=JournalMode.PAPER, account=ACCOUNT_A):
    """
    A writer under `tmp_path`, with tmp_path declared as the ownership base.

    Declaring `base` explicitly means BOTH `mj/` and the mode directory are
    writer-owned, so the symlink matrix can plant a link at either level.
    """
    return MutationJournalWriter.create(
        mode=mode, account_id=account, base=str(tmp_path),
        path=str(tmp_path / "mj" / mode.value / "journal.jsonl"))


def _lines(path):
    with open(path, "rb") as fh:
        return [ln for ln in fh.read().split(b"\n") if ln]


# ---------------------------------------------------------------------------
# Offline guard
# ---------------------------------------------------------------------------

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
    def test_guard_refuses_a_real_connect(self):
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            with pytest.raises(AssertionError, match="network access attempted"):
                sock.connect(("127.0.0.1", 9))
        finally:
            sock.close()

    def test_guard_is_installed_on_the_type(self):
        assert socket.socket.connect is not _RAW_CONNECT
        assert socket.socket.connect_ex is not _RAW_CONNECT_EX


# ---------------------------------------------------------------------------
# A-D: account fingerprint
# ---------------------------------------------------------------------------

class TestFingerprint:

    def test_01_deterministic(self):
        """A: same account + mode -> byte-identical, across calls."""
        a = account_fingerprint(JournalMode.PAPER, ACCOUNT_A)
        assert {account_fingerprint(JournalMode.PAPER, ACCOUNT_A)
                for _ in range(50)} == {a}

    def test_02_known_value_is_pinned(self):
        """
        A: the exact digest, so an accidental change to the domain
        separator or input order is caught rather than merely 'different'.
        """
        # F12 S3: a LITERAL golden vector, independent of the imported
        # constants, so moving the derivation into `core.journal_identity`
        # cannot silently change persisted bytes. sha256 of UTF-8
        # "regime-trader/mutation-journal/v1|paper|<ACCOUNT_A>", 32 hex.
        assert FINGERPRINT_DOMAIN == "regime-trader/mutation-journal/v1"
        assert FINGERPRINT_HEX_LENGTH == 32
        assert account_fingerprint(JournalMode.PAPER, ACCOUNT_A) == \
            "6b1427950c338cb217c17b21454bb4df"
        assert account_fingerprint(JournalMode.LIVE, ACCOUNT_A) == \
            "18081c6a1d7bd68f8f77a5bd0e99dd72"

    def test_03_different_accounts_differ(self):
        """B"""
        assert account_fingerprint(JournalMode.PAPER, ACCOUNT_A) != \
            account_fingerprint(JournalMode.PAPER, ACCOUNT_B)

    def test_04_paper_and_live_cannot_collide(self):
        """C: same account, different mode -> different fingerprint."""
        assert account_fingerprint(JournalMode.PAPER, ACCOUNT_A) != \
            account_fingerprint(JournalMode.LIVE, ACCOUNT_A)

    def test_05_shape(self):
        fp = account_fingerprint(JournalMode.LIVE, ACCOUNT_B)
        assert len(fp) == FINGERPRINT_HEX_LENGTH == 32
        assert fp == fp.lower()
        assert all(c in "0123456789abcdef" for c in fp)

    @pytest.mark.parametrize("bad", [None, "", "   ", 123, True, ACCOUNT_A.encode()])
    def test_06_missing_account_identity_is_fatal(self, bad):
        """
        D: fatal in PAPER as well as LIVE. Paper must exercise the same
        binding live depends on, or the control that matters most in live
        would be the one never tested.
        """
        for mode in JournalMode:
            with pytest.raises(MutationJournalError, match="account identity"):
                account_fingerprint(mode, bad)

    def test_07_raw_account_id_never_appears_in_fingerprint(self):
        fp = account_fingerprint(JournalMode.PAPER, ACCOUNT_A)
        assert ACCOUNT_A not in fp
        assert ACCOUNT_A.replace("-", "") not in fp

    # F12 S3: the digest now lives in `core.journal_identity`; both checks
    # cover that leaf as well as this module so neither becomes vacuous.
    @pytest.mark.parametrize("module", ["journal_identity", "mutation_journal"])
    def test_08_python_hash_is_not_used(self, module):
        """Builtin hash() is randomised per process by PYTHONHASHSEED."""
        src = (_repo_root() / "core" / f"{module}.py").read_text()
        import ast
        calls = [n for n in ast.walk(ast.parse(src)) if isinstance(n, ast.Call)]
        assert calls, "positive control: the module makes calls"
        for node in calls:
            if isinstance(node.func, ast.Name):
                assert node.func.id != "hash"

    @pytest.mark.parametrize("module", ["journal_identity", "mutation_journal"])
    def test_09_no_random_salt(self, module):
        src = (_repo_root() / "core" / f"{module}.py").read_text()
        import ast
        imported = set()
        for n in ast.walk(ast.parse(src)):
            if isinstance(n, ast.Import):
                imported.update(a.name.split(".")[0] for a in n.names)
            elif isinstance(n, ast.ImportFrom) and n.module:
                imported.add(n.module.split(".")[0])
        assert "hashlib" in imported or module == "mutation_journal"
        assert "random" not in imported
        assert "secrets" not in imported
        assert "os" not in imported or module == "mutation_journal"

    def test_09b_digest_has_one_home(self):
        """The fingerprint material is built only in the leaf."""
        import ast
        for module in ("mutation_journal", "mutation_journal_record",
                       "alpaca_client", "portfolio_snapshot"):
            src = (_repo_root() / "core" / f"{module}.py").read_text()
            assert "FINGERPRINT_DOMAIN}|" not in src, module
        leaf = (_repo_root() / "core" / "journal_identity.py").read_text()
        assert leaf.count("FINGERPRINT_DOMAIN}|") == 1
        fn = next(n for n in ast.walk(ast.parse(
            (_repo_root() / "core" / "mutation_journal.py").read_text()))
            if isinstance(n, ast.FunctionDef) and n.name == "account_fingerprint")
        called = {n.func.id for n in ast.walk(fn)
                  if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
        assert "fingerprint_digest" in called

    def test_09c_enum_identity_through_every_import_path(self):
        import core.journal_identity as leaf
        import core.mutation_journal_record as rec
        assert JournalMode is mj.JournalMode is rec.JournalMode is leaf.JournalMode
        assert mj.FINGERPRINT_DOMAIN is leaf.FINGERPRINT_DOMAIN
        assert mj.FINGERPRINT_HEX_LENGTH == leaf.FINGERPRINT_HEX_LENGTH
        assert rec._FINGERPRINT_HEX_LENGTH == leaf.FINGERPRINT_HEX_LENGTH
        assert [m.value for m in JournalMode] == ["paper", "live"]
        assert "JournalMode" in mj.__all__ and "JournalMode" in rec.__all__
        assert {"FINGERPRINT_DOMAIN", "FINGERPRINT_HEX_LENGTH",
                "account_fingerprint"} <= set(mj.__all__)

    @pytest.mark.parametrize("bad", [None, "paper", "PAPER", 0, True])
    def test_09d_invalid_mode_is_refused_with_the_existing_error(self, bad):
        with pytest.raises(MutationJournalError,
                           match="mode must be a JournalMode member, got"):
            account_fingerprint(bad, ACCOUNT_A)

    def test_09e_mode_is_validated_before_account(self):
        with pytest.raises(MutationJournalError, match="mode must be a JournalMode"):
            account_fingerprint("paper", None)

    def test_09f_account_whitespace_is_hashed_not_trimmed(self):
        padded = account_fingerprint(JournalMode.PAPER, f" {ACCOUNT_A} ")
        assert padded == "76237fd6fb03b34893c04f071ee45fd2"
        assert padded != account_fingerprint(JournalMode.PAPER, ACCOUNT_A)


# ---------------------------------------------------------------------------
# E-F: header
# ---------------------------------------------------------------------------

class TestHeader:

    def test_10_header_is_first_and_only_line_on_creation(self, tmp_path):
        """E"""
        w = _writer(tmp_path)
        try:
            lines = _lines(w.path)
            assert len(lines) == 1
            env = json.loads(lines[0])
            assert env["payload"]["record_type"] == "header"
        finally:
            w.close()

    def test_11_header_fields(self, tmp_path):
        w = _writer(tmp_path)
        try:
            h = json.loads(_lines(w.path)[0])["payload"]
            assert h["journal_schema"] == JOURNAL_SCHEMA
            assert h["id_schema"] == CLIENT_ORDER_ID_SCHEMA
            assert h["mode"] == "paper"
            assert h["account_fingerprint"] == account_fingerprint(
                JournalMode.PAPER, ACCOUNT_A)
            # F12 S3: persisted bytes bound to the literal golden vector.
            assert h["account_fingerprint"] == "6b1427950c338cb217c17b21454bb4df"
            assert w.fingerprint == "6b1427950c338cb217c17b21454bb4df"
            assert h["seq"] == HEADER_SEQ == 1
        finally:
            w.close()

    def test_12_fingerprint_is_never_none_in_the_header(self, tmp_path):
        w = _writer(tmp_path)
        try:
            h = json.loads(_lines(w.path)[0])["payload"]
            assert h["account_fingerprint"] is not None
            assert len(h["account_fingerprint"]) == FINGERPRINT_HEX_LENGTH
        finally:
            w.close()

    def test_13_raw_account_id_is_not_in_the_file_or_path(self, tmp_path):
        w = _writer(tmp_path)
        try:
            blob = open(w.path, "rb").read().decode()
            assert ACCOUNT_A not in blob
            assert ACCOUNT_A not in w.path
        finally:
            w.close()

    def test_14_header_durable_before_ready(self, tmp_path, monkeypatch):
        """
        F: if the header's barrier fails, creation raises and no writer is
        returned -- so no PREPARED can ever follow an undurable header.
        """
        def _boom(_fd):
            raise JournalDurabilityError("barrier failed")
        monkeypatch.setattr(mj, "_durability_barrier", _boom)
        with pytest.raises(JournalDurabilityError):
            _writer(tmp_path)

    def test_15_mode_and_fingerprint_cannot_disagree(self, tmp_path):
        """
        The API takes an account id and derives the fingerprint from the
        same mode it writes, so an inconsistent header is unconstructible.
        """
        import inspect
        params = inspect.signature(MutationJournalWriter.create).parameters
        assert "fingerprint" not in params
        assert "header" not in params
        w = _writer(tmp_path, mode=JournalMode.LIVE)
        try:
            h = json.loads(_lines(w.path)[0])["payload"]
            assert h["mode"] == "live"
            assert h["account_fingerprint"] == account_fingerprint(
                JournalMode.LIVE, ACCOUNT_A)
        finally:
            w.close()


# ---------------------------------------------------------------------------
# G: gitignore
# ---------------------------------------------------------------------------

class TestGitignoreProtection:

    def _check_ignore(self, rel):
        return subprocess.run(
            ["git", "check-ignore", "-q", rel],
            cwd=str(_repo_root()), capture_output=True).returncode

    @pytest.mark.parametrize("mode", list(JournalMode))
    def test_16_default_journal_path_is_gitignored(self, mode):
        """
        G: fails if `/state/` ever leaves .gitignore. The journal describes
        intended trades and must never become committable.
        """
        assert self._check_ignore(default_journal_path(mode)) == 0

    def test_17_control_a_tracked_path_is_not_ignored(self):
        """The instrument must be able to answer 'no'."""
        assert self._check_ignore("core/mutation_journal.py") == 1

    def test_18_rule_present_and_anchored(self):
        text = (_repo_root() / ".gitignore").read_text()
        assert "/state/" in text.split("\n")

    def test_19_no_tracked_file_is_caught_by_the_rule(self):
        tracked = subprocess.run(["git", "ls-files"], cwd=str(_repo_root()),
                                 capture_output=True, text=True).stdout.split()
        assert [p for p in tracked if p.startswith("state/")] == []

    def test_20_journal_root_is_under_the_ignored_prefix(self):
        assert DEFAULT_JOURNAL_ROOT.startswith("state/")


# ---------------------------------------------------------------------------
# H-J: file and directory safety
# ---------------------------------------------------------------------------

class TestFileSafety:

    def test_21_directory_mode_is_0700(self, tmp_path):
        """H"""
        w = _writer(tmp_path)
        try:
            assert os.stat(os.path.dirname(w.path)).st_mode & 0o777 == \
                JOURNAL_DIR_MODE == 0o700
        finally:
            w.close()

    def test_22_file_mode_is_0600(self, tmp_path):
        """I"""
        w = _writer(tmp_path)
        try:
            assert os.stat(w.path).st_mode & 0o777 == JOURNAL_FILE_MODE == 0o600
        finally:
            w.close()

    def test_23_symlinked_journal_path_refused(self, tmp_path):
        """J: a link must not silently redirect trading intent."""
        d = tmp_path / "mj" / "paper"
        d.mkdir(parents=True, mode=0o700)
        target = tmp_path / "elsewhere.jsonl"
        target.write_bytes(b"")
        link = d / "journal.jsonl"
        os.symlink(target, link)
        with pytest.raises((MutationJournalError, JournalExistsError)):
            MutationJournalWriter.create(
                mode=JournalMode.PAPER, account_id=ACCOUNT_A, path=str(link))

    def test_24_symlinked_directory_refused(self, tmp_path):
        real = tmp_path / "real"
        real.mkdir(mode=0o700)
        link = tmp_path / "linkdir"
        os.symlink(real, link)
        with pytest.raises(MutationJournalError, match="symlink"):
            MutationJournalWriter.create(
                mode=JournalMode.PAPER, account_id=ACCOUNT_A,
                path=str(link / "journal.jsonl"))

    def test_25_existing_directory_with_wrong_mode_refused(self, tmp_path):
        d = tmp_path / "mj" / "paper"
        d.mkdir(parents=True, mode=0o755)
        os.chmod(d, 0o755)
        with pytest.raises(MutationJournalError, match="mode"):
            MutationJournalWriter.create(
                mode=JournalMode.PAPER, account_id=ACCOUNT_A,
                path=str(d / "journal.jsonl"))

    def test_26_directory_at_journal_path_refused(self, tmp_path):
        d = tmp_path / "mj" / "paper" / "journal.jsonl"
        d.mkdir(parents=True)
        with pytest.raises(MutationJournalError):
            MutationJournalWriter.create(
                mode=JournalMode.PAPER, account_id=ACCOUNT_A, path=str(d))

    def test_27_permissions_are_not_silently_repaired(self, tmp_path):
        d = tmp_path / "mj" / "paper"
        d.mkdir(parents=True, mode=0o755)
        os.chmod(d, 0o755)
        with pytest.raises(MutationJournalError):
            MutationJournalWriter.create(
                mode=JournalMode.PAPER, account_id=ACCOUNT_A,
                path=str(d / "journal.jsonl"))
        assert os.stat(d).st_mode & 0o777 == 0o755   # untouched

    def test_28_eacces_raises(self, tmp_path):
        """Y"""
        d = tmp_path / "mj" / "paper"
        d.mkdir(parents=True, mode=0o700)
        os.chmod(d, 0o500)                      # r-x: cannot create
        try:
            with pytest.raises(MutationJournalError):
                MutationJournalWriter.create(
                    mode=JournalMode.PAPER, account_id=ACCOUNT_A,
                    path=str(d / "journal.jsonl"))
        finally:
            os.chmod(d, 0o700)


# ---------------------------------------------------------------------------
# K-M: locking
# ---------------------------------------------------------------------------

class TestSymlinkMatrix:
    """
    The parent-symlink defect the review demonstrated, and its correction.

    `O_NOFOLLOW` protects only the FINAL component, and `os.makedirs`
    follows links, so an `islink` check on the journal directory left every
    parent open: with `state` a symlink, the journal was created inside the
    link target with no refusal. The writer now descends component by
    component using directory fds with `O_DIRECTORY | O_NOFOLLOW`, which
    refuses a link at every owned level and removes the substitution window
    rather than narrowing it.

    Layout under `base=tmp_path`: owned components are `mj/` then the mode
    directory, with `journal.jsonl` inside.
    """

    def _create(self, tmp_path, mode=JournalMode.PAPER):
        return MutationJournalWriter.create(
            mode=mode, account_id=ACCOUNT_A, base=str(tmp_path),
            path=str(tmp_path / "mj" / mode.value / "journal.jsonl"))

    def test_23a_first_owned_component_symlinked_is_refused(self, tmp_path):
        """A: the exact shape of the demonstrated defect (`state/`)."""
        target = tmp_path / "elsewhere"
        target.mkdir(mode=0o700)
        os.symlink(target, tmp_path / "mj")
        with pytest.raises(MutationJournalError, match="SYMLINK"):
            self._create(tmp_path)
        # F/G: nothing was written into the target, which is untouched.
        assert list(target.iterdir()) == []

    def test_23b_second_owned_component_symlinked_is_refused(self, tmp_path):
        """B: a link one level deeper (`state/mutation-journal/`)."""
        (tmp_path / "mj").mkdir(mode=0o700)
        target = tmp_path / "elsewhere"
        target.mkdir(mode=0o700)
        os.symlink(target, tmp_path / "mj" / "paper")
        with pytest.raises(MutationJournalError, match="SYMLINK"):
            self._create(tmp_path)
        assert list(target.iterdir()) == []

    def test_23c_mode_directory_symlinked_is_refused(self, tmp_path):
        """C: the live directory, same protection."""
        (tmp_path / "mj").mkdir(mode=0o700)
        target = tmp_path / "elsewhere"
        target.mkdir(mode=0o700)
        os.symlink(target, tmp_path / "mj" / "live")
        with pytest.raises(MutationJournalError, match="SYMLINK"):
            self._create(tmp_path, mode=JournalMode.LIVE)
        assert list(target.iterdir()) == []

    def test_23d_journal_file_symlinked_is_refused(self, tmp_path):
        """D: the final component, still protected by O_NOFOLLOW."""
        d = tmp_path / "mj" / "paper"
        d.mkdir(parents=True, mode=0o700)
        os.chmod(tmp_path / "mj", 0o700)
        target = tmp_path / "elsewhere.jsonl"
        target.write_bytes(b"")
        os.symlink(target, d / "journal.jsonl")
        with pytest.raises((MutationJournalError, JournalExistsError)):
            self._create(tmp_path)
        assert target.read_bytes() == b""            # G: untouched

    def test_23e_real_directories_succeed(self, tmp_path):
        """E: the control -- the same layout without links works."""
        w = self._create(tmp_path)
        try:
            assert os.path.exists(w.path)
            assert len(_lines(w.path)) == 1
        finally:
            w.close()

    def test_23f_nothing_lands_outside_the_base(self, tmp_path):
        """F: a refusal creates no journal anywhere under the link target."""
        target = tmp_path / "elsewhere"
        target.mkdir(mode=0o700)
        os.symlink(target, tmp_path / "mj")
        with pytest.raises(MutationJournalError):
            self._create(tmp_path)
        assert not any(target.rglob("*.jsonl"))

    def test_23g_path_escaping_the_base_is_refused(self, tmp_path):
        """The ownership boundary is enforced, not merely advisory."""
        outside = tmp_path.parent / "outside-journal"
        with pytest.raises(MutationJournalError, match="beneath its"):
            MutationJournalWriter.create(
                mode=JournalMode.PAPER, account_id=ACCOUNT_A,
                base=str(tmp_path / "mj"),
                path=str(outside / "journal.jsonl"))

    def test_23h_descent_uses_directory_fds_not_path_reopen(self):
        """
        Structural: the file and the directory fsync must both go through
        the validated directory fd, or the descent's guarantee would be
        given away by a path-based reopen afterwards.
        """
        import ast
        src = (_repo_root() / "core" / "mutation_journal.py").read_text()
        assert "dir_fd=dir_fd" in src
        assert "O_DIRECTORY" in src and "O_NOFOLLOW" in src
        assert "_fsync_directory_fd(dir_fd" in src
        # No path-based tree creation anywhere -- asserted on CALLS, not on
        # prose, since the docstring explains why makedirs is not used.
        for node in ast.walk(ast.parse(src)):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                assert node.func.attr != "makedirs", "os.makedirs is called"


class TestLocking:

    def test_29_second_writer_is_refused_immediately(self, tmp_path):
        """K/L: and it must fail, not hang."""
        w = _writer(tmp_path)
        try:
            with pytest.raises((JournalLockError, JournalExistsError)):
                _writer(tmp_path)
        finally:
            w.close()

    def test_30_second_open_of_the_same_file_cannot_lock(self, tmp_path):
        """
        K: proven at the primitive level -- flock is per open-file-
        description, so even a second fd in THIS process is refused.
        """
        w = _writer(tmp_path)
        try:
            fd = os.open(w.path, os.O_WRONLY | os.O_APPEND)
            try:
                with pytest.raises(OSError) as exc:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                assert exc.value.errno in (errno.EAGAIN, errno.EACCES)
            finally:
                os.close(fd)
        finally:
            w.close()

    def test_31_lock_released_on_close(self, tmp_path):
        """M"""
        w = _writer(tmp_path)
        w.close()
        fd = os.open(w.path, os.O_WRONLY | os.O_APPEND)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)   # must succeed
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)

    def test_32_close_is_idempotent(self, tmp_path):
        w = _writer(tmp_path)
        w.close()
        w.close()
        assert w.state is WriterState.CLOSED

    def test_33_context_manager_closes(self, tmp_path):
        with _writer(tmp_path) as w:
            assert w.state is WriterState.READY
        assert w.state is WriterState.CLOSED


class TestCloseAppendRace:
    """
    The race review demonstrated, reproduced deterministically.

    Before the correction `close()` took no lock: it could set `_fd = None`
    and close the descriptor while an append held the writer lock and was
    about to write. Observed symptom was `[Errno 9] Bad file descriptor`;
    the unobserved and worse outcome is that the fd NUMBER may be reused by
    any other `open()` in the window, sending journal bytes into an
    unrelated file.

    Synchronised with events, never with sleeps.
    """

    def test_34a_close_waits_for_an_in_flight_append(self, tmp_path,
                                                     monkeypatch):
        """A/C: close must not return while append owns the lock."""
        w = _writer(tmp_path)
        in_section = threading.Event()
        may_finish = threading.Event()
        close_returned = threading.Event()
        outcome = {}

        real_barrier = mj._durability_barrier

        def gated(fd):
            in_section.set()
            # Hold the critical section open until the test releases it.
            assert may_finish.wait(5.0), "test did not release the appender"
            assert not close_returned.is_set(), (
                "close() returned while the append still held the lock")
            return real_barrier(fd)

        monkeypatch.setattr(mj, "_durability_barrier", gated)

        def appender():
            try:
                w.append_prepared(_prepared())
                outcome["append"] = "ok"
            except BaseException as exc:            # pragma: no cover
                outcome["append"] = "%s: %s" % (type(exc).__name__, exc)

        def closer():
            w.close()
            close_returned.set()

        t_append = threading.Thread(target=appender)
        t_append.start()
        assert in_section.wait(5.0), "appender never entered the section"

        t_close = threading.Thread(target=closer)
        t_close.start()
        # close() must now be blocked on the writer lock.
        assert not close_returned.wait(0.3), (
            "close() returned while an append held the writer lock")

        may_finish.set()
        t_append.join(5.0)
        t_close.join(5.0)
        monkeypatch.undo()

        assert outcome["append"] == "ok", outcome
        assert close_returned.is_set()
        assert w.state is WriterState.CLOSED
        # The record landed, exactly once, with no EBADF.
        assert len(_lines(w.path)) == 2

    def test_34b_append_after_close_refuses_before_writing(self, tmp_path):
        """B/C: the inverse ordering -- close first, then append."""
        w = _writer(tmp_path)
        w.close()
        size = os.path.getsize(w.path)
        with pytest.raises(MutationJournalError):
            w.append_prepared(_prepared())
        assert os.path.getsize(w.path) == size

    def test_34c_next_seq_cannot_race_close(self, tmp_path, monkeypatch):
        """D: a failed post-close append must not advance the sequence."""
        w = _writer(tmp_path)
        before = w.next_seq
        w.close()
        with pytest.raises(MutationJournalError):
            w.append_prepared(_prepared(seq=before))
        assert w.next_seq == before

    def test_34d_poisoned_writer_keeps_fd_and_lock_until_close(self, tmp_path,
                                                               monkeypatch):
        """E: poisoning does not release ownership; only close does."""
        w = _writer(tmp_path)
        monkeypatch.setattr(mj, "_durability_barrier",
                            lambda fd: (_ for _ in ()).throw(
                                JournalDurabilityError("x")))
        with pytest.raises(JournalDurabilityError):
            w.append_prepared(_prepared())
        monkeypatch.undo()
        assert w.state is WriterState.POISONED
        assert w._fd is not None                     # still owned
        probe = os.open(w.path, os.O_WRONLY | os.O_APPEND)
        try:
            with pytest.raises(OSError):             # lock still held
                fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
        finally:
            os.close(probe)
        w.close()
        assert w._fd is None
        assert w.state is WriterState.POISONED       # F: still poisoned

    def test_34e_repeated_and_context_manager_close_remain_correct(self,
                                                                   tmp_path):
        """F/G"""
        with _writer(tmp_path) as w:
            w.append_prepared(_prepared())
        assert w.state is WriterState.CLOSED
        w.close()
        w.close()
        assert w.state is WriterState.CLOSED

    def test_34f_close_takes_the_writer_lock(self):
        """
        Structural companion to the behavioural proof: one lock, and close
        enters it. A second lifecycle lock would need an ordering, and the
        wrong order is a deadlock.
        """
        import inspect
        src = inspect.getsource(MutationJournalWriter.close)
        assert "with self._lock:" in src
        module_src = (_repo_root() / "core" / "mutation_journal.py").read_text()
        assert module_src.count("threading.Lock()") == 1


class TestThreadSafety:

    def test_34_two_threads_produce_unique_monotonic_seq(self, tmp_path):
        """
        N: the reason the lock exists -- `_on_bar` and `_on_crypto_bar` run
        on two different WebSocket threads and both reach order submission.
        """
        w = _writer(tmp_path)
        errors = []
        try:
            def worker(base):
                for i in range(15):
                    for attempt in range(200):
                        try:
                            seq = w.next_seq
                            w.append_prepared(_prepared(
                                seq=seq, kind=IntentKind.REBALANCE_LEG,
                                ordinal=base * 1000 + i))
                            break
                        except MutationJournalError as exc:
                            if "next sequence" not in str(exc):
                                errors.append(exc)
                                return
                    else:
                        errors.append(RuntimeError("gave up"))
                        return

            threads = [threading.Thread(target=worker, args=(n,))
                       for n in (1, 2)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
        finally:
            w.close()

        assert errors == []
        lines = _lines(w.path)
        seqs = [json.loads(ln)["payload"]["seq"] for ln in lines]
        assert seqs == sorted(seqs)                      # monotonic
        assert len(seqs) == len(set(seqs))               # unique
        assert seqs == list(range(HEADER_SEQ, HEADER_SEQ + len(seqs)))

    def test_35_writer_owns_exactly_one_lock(self):
        w = MutationJournalWriter.__new__(MutationJournalWriter)
        import ast
        src = (_repo_root() / "core" / "mutation_journal.py").read_text()
        assert src.count("threading.Lock()") == 1
        assert "with self._lock:" in src


# ---------------------------------------------------------------------------
# O-R: framing, checksum, size
# ---------------------------------------------------------------------------

class TestFraming:

    def test_36_canonical_json_is_stable_and_sorted(self):
        """O"""
        payload = {"b": 1, "a": {"z": 2, "y": [3, 4]}}
        out = canonical_bytes(payload)
        assert out == b'{"a":{"y":[3,4],"z":2},"b":1}'
        assert {canonical_bytes(payload) for _ in range(20)} == {out}

    def test_37_canonical_json_is_ascii_and_newline_free(self):
        out = canonical_bytes({"s": "BTC/USDé\nx"})
        assert b"\n" not in out
        out.decode("ascii")                    # must not raise
        assert b"\\u00e9" in out and b"\\n" in out

    def test_38_nan_and_infinity_rejected(self):
        for bad in (float("nan"), float("inf")):
            with pytest.raises(ValueError):
                canonical_bytes({"x": bad})

    def test_39_checksum_reproducible_and_shaped(self):
        """P"""
        payload = serialize_prepared(_prepared())
        c = payload_checksum(payload)
        assert {payload_checksum(payload) for _ in range(20)} == {c}
        assert len(c) == CHECKSUM_HEX_LENGTH == 32
        assert all(ch in "0123456789abcdef" for ch in c)

    def test_40_checksum_covers_the_payload_only(self):
        """
        P: reproducible from the envelope's own payload, which is what
        F17-3c will do. If the digest covered the envelope it would cover
        itself and be unreproducible.
        """
        payload = serialize_prepared(_prepared())
        env = json.loads(frame_record(payload).decode().rstrip("\n"))
        assert env["checksum"] == payload_checksum(env["payload"])

    def test_41_payload_tamper_changes_the_checksum(self):
        """Q"""
        payload = serialize_prepared(_prepared())
        tampered = dict(payload, qty=11.0)
        assert payload_checksum(payload) != payload_checksum(tampered)

    def test_42_line_is_newline_terminated_single_object(self):
        line = frame_record(serialize_prepared(_prepared()))
        assert line.endswith(b"\n")
        assert line.count(b"\n") == 1
        json.loads(line.decode())

    def test_43_record_size_bound_enforced(self):
        """R"""
        huge = {"x": "y" * (MAX_RECORD_BYTES + 100)}
        with pytest.raises(MutationJournalError, match="over the"):
            frame_record(huge)

    def test_44_real_records_are_far_inside_the_bound(self):
        assert len(frame_record(serialize_prepared(_prepared()))) < 1024
        assert MAX_RECORD_BYTES == 4096

    def test_45_size_bound_is_labelled_provisional(self):
        """
        The ceiling carries the authority wording this repository requires
        of an unevidenced constant, in the style of
        `RATE_LIMIT_MAX_WAIT_SECONDS`.

        An earlier revision of this test contained a dead `for ...: pass`
        loop above the assertions -- inert code in a safety test, removed.
        """
        src = (_repo_root() / "core" / "mutation_journal.py").read_text()
        # Strip the `#:` comment markers before flattening, or a phrase that
        # wraps across comment lines never appears contiguous.
        stripped = "\n".join(
            line.lstrip().lstrip("#:").strip() for line in src.split("\n"))
        flat = " ".join(stripped.split()).upper()
        for phrase in ("DEFENSIVE IMPLEMENTATION CEILING",
                       "PROVISIONAL",
                       "NOT BROKER-DERIVED",
                       "NOT A TRADING OR RISK THRESHOLD",
                       "NOT RATIFIED PROJECT POLICY",
                       "REFUSED, NEVER TRUNCATED"):
            assert phrase in flat, phrase


# ---------------------------------------------------------------------------
# S-Z: write, durability, poisoning
# ---------------------------------------------------------------------------

class TestWriteAndDurability:

    def test_46_short_write_is_completed(self, tmp_path, monkeypatch):
        """S: os.write may legally write fewer bytes than requested."""
        w = _writer(tmp_path)
        try:
            real = os.write
            state = {"n": 0}

            def chunked(fd, data):
                state["n"] += 1
                return real(fd, bytes(data)[:1])      # one byte at a time
            monkeypatch.setattr(os, "write", chunked)
            w.append_prepared(_prepared())
            monkeypatch.undo()
            lines = _lines(w.path)
            assert len(lines) == 2
            assert state["n"] > 5                     # really was chunked
            json.loads(lines[1])
        finally:
            w.close()

    def test_47_zero_write_is_an_ambiguous_failure(self, tmp_path, monkeypatch):
        """Progress of 0 would loop forever; it must raise and poison."""
        w = _writer(tmp_path)
        try:
            monkeypatch.setattr(os, "write", lambda fd, data: 0)
            with pytest.raises(JournalDurabilityError, match="no progress"):
                w.append_prepared(_prepared())
            monkeypatch.undo()
            assert w.state is WriterState.POISONED
        finally:
            w.close()

    def test_48_partial_write_failure_poisons(self, tmp_path, monkeypatch):
        w = _writer(tmp_path)
        try:
            real = os.write
            calls = {"n": 0}

            def flaky(fd, data):
                calls["n"] += 1
                if calls["n"] == 1:
                    return real(fd, bytes(data)[:5])
                raise OSError(errno.EIO, "device failure")
            monkeypatch.setattr(os, "write", flaky)
            with pytest.raises(JournalDurabilityError):
                w.append_prepared(_prepared())
            monkeypatch.undo()
            assert w.state is WriterState.POISONED
        finally:
            w.close()

    def test_49_enospc_raises_and_poisons(self, tmp_path, monkeypatch):
        """X"""
        w = _writer(tmp_path)
        try:
            def full(fd, data):
                raise OSError(errno.ENOSPC, "No space left on device")
            monkeypatch.setattr(os, "write", full)
            with pytest.raises(JournalDurabilityError):
                w.append_prepared(_prepared())
            monkeypatch.undo()
            assert w.state is WriterState.POISONED
        finally:
            w.close()

    def test_50_barrier_is_invoked_on_the_journal_fd(self, tmp_path,
                                                     monkeypatch):
        """T"""
        seen = []
        real = mj._durability_barrier
        monkeypatch.setattr(mj, "_durability_barrier",
                            lambda fd: (seen.append(fd), real(fd))[1])
        w = _writer(tmp_path)
        try:
            assert len(seen) == 1                    # header
            w.append_prepared(_prepared())
            assert len(seen) == 2                    # record
            assert len(set(seen)) == 1               # same fd
        finally:
            w.close()

    def test_51_barrier_failure_raises_and_poisons(self, tmp_path, monkeypatch):
        """V/Z"""
        w = _writer(tmp_path)
        try:
            monkeypatch.setattr(mj, "_durability_barrier",
                                lambda fd: (_ for _ in ()).throw(
                                    JournalDurabilityError("barrier failed")))
            with pytest.raises(JournalDurabilityError):
                w.append_prepared(_prepared())
            assert w.state is WriterState.POISONED
        finally:
            w.close()

    @pytest.mark.skipif(platform.system() != "Darwin", reason="Darwin only")
    def test_52_darwin_uses_f_fullfsync_for_the_file_barrier(self, tmp_path,
                                                             monkeypatch):
        """
        Darwin's fsync() does not flush the drive's own write cache;
        F_FULLFSYNC does. The FILE barrier must use F_FULLFSYNC.

        `os.fsync` is still expected -- and required -- for the DIRECTORY
        entry, which is a different guarantee (that the name exists, not
        that the bytes are on media). So this asserts on the journal fd
        specifically rather than banning os.fsync outright.
        """
        fcntl_ops = []
        fsync_fds = []
        real_fcntl, real_fsync = fcntl.fcntl, os.fsync
        monkeypatch.setattr(fcntl, "fcntl",
                            lambda fd, op, *a: (fcntl_ops.append((fd, op)),
                                                real_fcntl(fd, op, *a))[1])
        monkeypatch.setattr(os, "fsync",
                            lambda fd: (fsync_fds.append(fd), real_fsync(fd))[1])
        w = _writer(tmp_path)
        try:
            journal_fd = w._fd
            assert any(op == fcntl.F_FULLFSYNC and fd == journal_fd
                       for fd, op in fcntl_ops), \
                "F_FULLFSYNC was not issued on the journal fd"
            assert journal_fd not in fsync_fds, \
                "plain os.fsync was used on the journal fd on Darwin"
            assert fsync_fds, "the directory entry was never fsynced"
        finally:
            monkeypatch.undo()
            w.close()

    @pytest.mark.skipif(platform.system() == "Darwin", reason="non-Darwin only")
    def test_53_non_darwin_uses_fsync(self, tmp_path, monkeypatch):
        calls = []
        real = os.fsync
        monkeypatch.setattr(os, "fsync",
                            lambda fd: (calls.append(fd), real(fd))[1])
        w = _writer(tmp_path)
        try:
            assert calls
        finally:
            w.close()

    def test_54_no_silent_downgrade_on_darwin(self, tmp_path, monkeypatch):
        """If F_FULLFSYNC vanished, refuse rather than claim it."""
        monkeypatch.setattr(platform, "system", lambda: "Darwin")
        monkeypatch.delattr(fcntl, "F_FULLFSYNC", raising=False)
        with pytest.raises(JournalDurabilityError, match="F_FULLFSYNC"):
            mj._durability_barrier(0)


class TestDirectoryDurability:

    def test_55_directory_fsync_on_creation(self, tmp_path, monkeypatch):
        """
        U: the DIRECTORY entry is made durable at creation, and it is
        fsynced through the already-validated directory FD rather than by
        reopening the path -- so the entry made durable is provably the one
        the journal was created in.
        """
        seen = []
        real = mj._fsync_directory_fd
        monkeypatch.setattr(
            mj, "_fsync_directory_fd",
            lambda dir_fd, path: (seen.append((dir_fd, path)), real(dir_fd, path))[1])
        w = _writer(tmp_path)
        try:
            assert len(seen) == 1
            dir_fd, path = seen[0]
            assert isinstance(dir_fd, int)
            assert path == os.path.dirname(w.path)
        finally:
            w.close()

    def test_56_directory_fsync_failure_fails_creation(self, tmp_path,
                                                       monkeypatch):
        """W: creation durability is ambiguous, so no writer is returned."""
        monkeypatch.setattr(mj, "_fsync_directory_fd",
                            lambda dir_fd, path: (_ for _ in ()).throw(
                                JournalDurabilityError("dir fsync failed")))
        with pytest.raises(JournalDurabilityError):
            _writer(tmp_path)


class TestPoisoning:

    def _poisoned(self, tmp_path, monkeypatch):
        w = _writer(tmp_path)
        monkeypatch.setattr(mj, "_durability_barrier",
                            lambda fd: (_ for _ in ()).throw(
                                JournalDurabilityError("barrier failed")))
        with pytest.raises(JournalDurabilityError):
            w.append_prepared(_prepared())
        monkeypatch.undo()
        return w

    def test_57_poisoned_writer_refuses_further_appends(self, tmp_path,
                                                        monkeypatch):
        """Z"""
        w = self._poisoned(tmp_path, monkeypatch)
        try:
            with pytest.raises(JournalPoisonedError):
                w.append_prepared(_prepared(seq=w.next_seq))
        finally:
            w.close()

    def test_58_poisoned_writer_writes_no_further_bytes(self, tmp_path,
                                                        monkeypatch):
        """Z: no retry, and provably nothing appended."""
        w = self._poisoned(tmp_path, monkeypatch)
        try:
            size = os.path.getsize(w.path)
            for _ in range(3):
                with pytest.raises(JournalPoisonedError):
                    w.append_prepared(_prepared())
            assert os.path.getsize(w.path) == size
        finally:
            w.close()

    def test_59_poisoned_state_cannot_be_reset(self, tmp_path, monkeypatch):
        w = self._poisoned(tmp_path, monkeypatch)
        w.close()
        assert w.state is WriterState.POISONED     # close does not clear it

    def test_60_reopen_after_poisoning_is_refused_pre_3c(self, tmp_path,
                                                         monkeypatch):
        w = self._poisoned(tmp_path, monkeypatch)
        w.close()
        with pytest.raises(JournalExistsError):
            MutationJournalWriter.create(
                mode=JournalMode.PAPER, account_id=ACCOUNT_A, path=w.path)


class TestPreWriteFailuresDoNotPoison:
    """
    Failures provably BEFORE any byte reaches the file must leave the writer
    usable -- poisoning them would turn a caller's typo into a dead journal.
    """

    def test_61_seq_mismatch_does_not_poison(self, tmp_path):
        w = _writer(tmp_path)
        try:
            with pytest.raises(MutationJournalError, match="next sequence"):
                w.append_prepared(_prepared(seq=99))
            assert w.state is WriterState.READY
            w.append_prepared(_prepared(seq=FIRST_RECORD_SEQ))   # still usable
            assert len(_lines(w.path)) == 2
        finally:
            w.close()

    def test_62_size_bound_failure_does_not_poison(self, tmp_path):
        w = _writer(tmp_path)
        try:
            big = _prepared(symbol="S" * 5000)
            with pytest.raises(MutationJournalError, match="over the"):
                w.append_prepared(big)
            assert w.state is WriterState.READY
            assert len(_lines(w.path)) == 1        # nothing written
            w.append_prepared(_prepared())
        finally:
            w.close()

    def test_63_seq_is_not_incremented_on_failure(self, tmp_path):
        w = _writer(tmp_path)
        try:
            before = w.next_seq
            with pytest.raises(MutationJournalError):
                w.append_prepared(_prepared(seq=999))
            assert w.next_seq == before
        finally:
            w.close()

    def test_64_seq_advances_only_after_durability(self, tmp_path, monkeypatch):
        """I (sensitivity): a failed barrier must not advance next_seq."""
        w = _writer(tmp_path)
        try:
            before = w.next_seq
            monkeypatch.setattr(mj, "_durability_barrier",
                                lambda fd: (_ for _ in ()).throw(
                                    JournalDurabilityError("x")))
            with pytest.raises(JournalDurabilityError):
                w.append_prepared(_prepared(seq=before))
            assert w.next_seq == before
        finally:
            monkeypatch.undo()
            w.close()


# ---------------------------------------------------------------------------
# AA-AB: existing journals
# ---------------------------------------------------------------------------

class TestExistingJournalRefused:

    def test_65_non_empty_existing_journal_refused(self, tmp_path):
        """AA"""
        w = _writer(tmp_path)
        path = w.path
        w.close()
        with pytest.raises(JournalExistsError, match="F17-3c"):
            MutationJournalWriter.create(
                mode=JournalMode.PAPER, account_id=ACCOUNT_A, path=path)

    def test_66_empty_existing_file_refused(self, tmp_path):
        """
        AB: emptiness means creation was interrupted before the header
        became durable. Adopting it would produce a journal whose header
        durability was never established.
        """
        d = tmp_path / "mj" / "paper"
        d.mkdir(parents=True, mode=0o700)
        (d / "journal.jsonl").write_bytes(b"")
        with pytest.raises(JournalExistsError):
            MutationJournalWriter.create(
                mode=JournalMode.PAPER, account_id=ACCOUNT_A,
                path=str(d / "journal.jsonl"))

    def test_67_refusal_names_f17_3c(self, tmp_path):
        w = _writer(tmp_path)
        path = w.path
        w.close()
        with pytest.raises(JournalExistsError) as exc:
            MutationJournalWriter.create(
                mode=JournalMode.PAPER, account_id=ACCOUNT_A, path=path)
        assert "F17-3c" in str(exc.value)

    def test_68_no_tail_inspection_or_replay(self):
        """No partial replay may creep in."""
        src = (_repo_root() / "core" / "mutation_journal.py").read_text()
        for forbidden in ("def replay", "readlines", "def _read_last",
                          "seek(", "O_RDWR"):
            assert forbidden not in src, forbidden


# ---------------------------------------------------------------------------
# Sequence
# ---------------------------------------------------------------------------

class TestSequence:

    def test_69_header_is_seq_1_first_record_is_seq_2(self, tmp_path):
        w = _writer(tmp_path)
        try:
            assert HEADER_SEQ == 1 and FIRST_RECORD_SEQ == 2
            assert w.next_seq == FIRST_RECORD_SEQ
            w.append_prepared(_prepared(seq=2))
            seqs = [json.loads(ln)["payload"]["seq"] for ln in _lines(w.path)]
            assert seqs == [1, 2]
        finally:
            w.close()

    def test_70_sequence_is_journal_wide_and_contiguous(self, tmp_path):
        w = _writer(tmp_path)
        try:
            w.append_prepared(_prepared(seq=2))
            w.append_transition(new_transition_record(
                client_order_id=_prepared().client_order_id, seq=3,
                prev_state=JournalState.PREPARED,
                state=JournalState.AMBIGUOUS, transition_at=T0,
                last_observation=Observation(http_status=504)))
            w.append_prepared(_prepared(seq=4, kind=IntentKind.CLOSE))
            seqs = [json.loads(ln)["payload"]["seq"] for ln in _lines(w.path)]
            assert seqs == [1, 2, 3, 4]
        finally:
            w.close()

    def test_71_record_seq_is_never_silently_rewritten(self, tmp_path):
        w = _writer(tmp_path)
        try:
            with pytest.raises(MutationJournalError, match="never silently"):
                w.append_prepared(_prepared(seq=7))
        finally:
            w.close()


# ---------------------------------------------------------------------------
# API narrowness / no wiring
# ---------------------------------------------------------------------------

class TestApiAndWiring:

    def test_72_api_is_narrow(self):
        public = {n for n in dir(MutationJournalWriter)
                  if not n.startswith("_")}
        # The cancel writer slice added exactly two append methods and
        # nothing else: no generic `append`, no state accessor, no broker
        # handle. The census is exact so a third family cannot arrive
        # unnoticed.
        assert public == {"create", "append_prepared", "append_transition",
                          "append_cancel_prepared", "append_cancel_transition",
                          "append_prepared_at_next_seq",
                          "append_transition_at_next_seq",
                          "append_cancel_prepared_at_next_seq",
                          "append_cancel_transition_at_next_seq",
                          # Circuit-breaker L0: one atomic baseline append.
                          "append_risk_baseline_at_next_seq",
                          # Circuit-breaker L2-B: one atomic accepted-trip
                          # append, the durable halt.
                          "append_risk_trip_accepted_at_next_seq",
                          # Circuit-breaker L2-C: the read-only durable
                          # accepted trip, the provenance liquidation
                          # authorisation checks by identity. Never a setter.
                          "accepted_risk_trip",
                          # Circuit-breaker L2-D1: one atomic liquidation
                          # PREPARED append, and its read-only durable state.
                          "append_liquidation_prepared_at_next_seq",
                          "liquidation_attempt",
                          # Circuit-breaker L2-D2A: its one outcome append
                          # and the read-only durable outcome.
                          "append_liquidation_outcome_at_next_seq",
                          "liquidation_outcome",
                          # Circuit-breaker L2-R1: one non-resolving recovery
                          # observation append and its read-only latest-per-
                          # order evidence. Grants and clears nothing.
                          "append_liquidation_recovery_observation_at_next_seq",
                          "liquidation_recovery_observations",
                          # F17 Slice D: one non-resolving submission
                          # observation append and its read-only evidence
                          # (latest summary + ownership index). Grants and
                          # clears nothing.
                          "append_submission_observation_at_next_seq",
                          "submission_observations",
                          # F17 S1 Stage 1: one check-only, non-discharging
                          # submission determination append and its
                          # read-only evidence. Grants and clears nothing.
                          "append_submission_determination_at_next_seq",
                          "submission_determinations",
                          "close", "path", "mode", "fingerprint", "state",
                          "next_seq",
                          # R-W1 OD-1/OD-3: one locked, read-only predicate
                          # (ARMED or POISONED). Grants and clears nothing.
                          "durability_unresolved",
                          # FULL D8 (SC-8): eight atomic-only appends, one
                          # bounded diagnostic state read (never permission)
                          # and the journal-only selection snapshot (raises
                          # the private D8SnapshotRefused). Nothing else.
                          "append_process_epoch_opened_at_next_seq",
                          "append_d8_pass_opened_at_next_seq",
                          "append_d8_pass_not_run_at_next_seq",
                          "append_d8_target_admitted_at_next_seq",
                          "append_d8_target_skip_at_next_seq",
                          "append_d8_cancel_prepared_at_next_seq",
                          "append_d8_cancel_transition_at_next_seq",
                          "append_d8_pass_closed_at_next_seq",
                          "try_read_state", "d8_inventory_snapshot"}

    def test_73_no_raw_append_or_caller_supplied_framing(self):
        import inspect
        for name in ("append_prepared", "append_transition"):
            params = set(inspect.signature(
                getattr(MutationJournalWriter, name)).parameters)
            assert params == {"self", "record"}
        create = set(inspect.signature(
            MutationJournalWriter.create).parameters)
        for forbidden in ("checksum", "header", "next_seq", "seq",
                          "fingerprint"):
            assert forbidden not in create

    def test_74_no_broker_or_order_path_import(self):
        import ast
        src = (_repo_root() / "core" / "mutation_journal.py").read_text()
        imported = set()
        for n in ast.walk(ast.parse(src)):
            if isinstance(n, ast.Import):
                imported.update(a.name.split(".")[0] for a in n.names)
            elif isinstance(n, ast.ImportFrom) and n.module:
                imported.add(n.module.split(".")[0])
        assert "alpaca" not in imported
        assert "requests" not in imported
        for forbidden in ("submit_order", "client_order_id=", "OrderRequest"):
            assert forbidden not in src, forbidden

    def test_75_no_production_module_imports_the_writer(self):
        """
        Checked on the AST import graph.

        The earlier version used a string predicate whose `and`/`or`
        precedence made it `(A and B) or (C and D)`; it matched
        `from core.mutation_journal import X` only because
        `"mutation_journal "` happens to occur in `"mutation_journal import"`,
        and it MISSED both `import core.mutation_journal` and
        `order_executor` importing `mutation_journal_record`. Parsing the
        imports removes the guesswork.

        TWO PERMITTED IMPORTERS, ADDED ONE AT A TIME.
        `mutation_journal_replay` (F17-3c) adopts the writer's descriptor, so
        it must import it; that is the whole point of the lock handoff.
        `mutation_journal_session` selects between `create` and
        `resume_journal`, so it must import both. Neither is wired, which
        `test_75c` asserts, so the writer is still unreachable from anything
        that trades.
        """
        import ast as ast_mod
        importers = {name for name, deps in _core_import_graph().items()
                     if "mutation_journal" in deps}
        # A THIRD PERMITTED IMPORTER, ADDED THE SAME WAY: ONE AT A TIME AND
        # ONLY ONCE IT EXISTS. `mutation_journal_provisioning` imports the
        # writer module for `JournalMode`, `default_journal_path` and
        # `account_fingerprint` -- to resolve the path it will create and to
        # check the binding afterwards. It never calls `create` itself; it
        # goes through `open_journal_session` like every other caller. It is
        # also unwired from anything that trades, which `test_75c` asserts.
        expected = {"mutation_journal_replay", "mutation_journal_session"}
        if tw.provisioning_module_exists():
            expected.add(pathlib.Path(tw.PROVISIONING_MODULE).stem)
        # A FOURTH PERMITTED IMPORTER, added the same way. The bootstrap
        # helper names `JournalMode` and `default_journal_path` to resolve
        # the journal it opens; it never calls `create`.
        if tw.bootstrap_module_exists():
            expected.add(pathlib.Path(tw.BOOTSTRAP_MODULE).stem)
        # A FIFTH, CIRCUIT-BREAKER L2-B. The trip coordinator imports the two
        # PURE source-trip-key helpers -- the digest lives with the storage
        # layer's other digests -- and nothing else from this module: not
        # the writer class, not `create`. Pinned by name just below.
        expected.add("risk_trip_coordinator")
        # A SIXTH, CIRCUIT-BREAKER L2-D2B. The liquidation boundary imports
        # the PURE `liquidation_attempt_id` digest, `frame_record` (to
        # preflight an outcome against the line ceiling), and the writer's
        # error and state vocabulary. It never calls `create`, never reads
        # `next_seq`, and appends only through the two liquidation atomic
        # APIs (pinned in tests/test_journal_sequence_concurrency.py).
        expected.add("liquidation_boundary")
        # A SEVENTH, CIRCUIT-BREAKER L2-R2. The recovery reader imports the
        # writer CLASS only to exact-type-check the writer it is handed, the
        # PURE `account_fingerprint` to bind the client's own account to the
        # journal's, and the error and state vocabulary. It never calls
        # `create`, never reads `next_seq`, and appends only through the one
        # recovery-observation atomic API.
        expected.add("liquidation_recovery")
        # AN EIGHTH, F17 SLICE B. The submission-recovery OBSERVER imports
        # ONLY the PURE `account_fingerprint`, to bind the client's own
        # account to the journal's before any lookup. It holds no writer,
        # appends nothing and has zero production callers; pinned by name
        # just below.
        expected.add("submission_recovery_observer")
        # A NINTH, F17 OBSERVATION RECORDER. It imports the writer CLASS
        # only to exact-type-check the writer its borrowed session carries,
        # `WriterState` for the READY/POISONED checks, `MutationJournalError`
        # to classify an append's outcome, and the PURE `account_fingerprint`
        # to bind the client's own account. It never calls `create`, never
        # reads `next_seq`, and appends only through the one observation
        # atomic API. Pinned by name just below.
        expected.add("submission_observation_recorder")
        # A TENTH, F17 OBSERVATION COMMAND (invocation contract REVISION 1,
        # C3). The explicitly invoked PAPER command imports `JournalMode` to
        # name the mode it opens, and `MutationJournalError`/`JournalLockError`
        # to report a journal-layer refusal. It never calls `create`, never
        # holds the writer CLASS and appends nothing: its only journal write
        # path is the recorder.
        expected.add("submission_observation_command")
        # F17 S1 STAGE 1 (contract Revision 3 §9.3). The check-only
        # determination pass imports the writer CLASS only to exact-type-check
        # the writer its borrowed session carries, `WriterState`,
        # `MutationJournalError` and the PURE `account_fingerprint`; it
        # appends only through the one determination atomic API. Its command
        # imports `JournalMode` and the journal-layer errors and appends
        # nothing itself.
        expected.add("submission_determination")
        expected.add("submission_determination_command")
        # FULL D8: the shutdown coordinator imports the writer's error and
        # state VOCABULARY, the pure target-set digest and the private
        # snapshot refusal -- never the writer class, never `create`, never
        # `next_seq`. Pinned by name just below.
        expected.add("d8_shutdown")
        assert importers == expected, sorted(importers)
        d8_tree = ast_mod.parse((pathlib.Path(__file__).resolve().parent.parent
                                 / "core" / "d8_shutdown.py").read_text())
        d8_names = {a.name for n in ast_mod.walk(d8_tree)
                    if isinstance(n, ast_mod.ImportFrom)
                    and n.module == "core.mutation_journal" for a in n.names}
        assert d8_names == {"D8SnapshotRefused", "JournalDurabilityError",
                            "JournalInputTypeError", "JournalPoisonedError",
                            "MutationJournalError", "WriterState",
                            "d8_target_set_digest"}, d8_names
        import ast
        tree = ast.parse((pathlib.Path(__file__).resolve().parent.parent
                          / "core" / "risk_trip_coordinator.py").read_text())
        names = {a.name for n in ast.walk(tree)
                 if isinstance(n, ast.ImportFrom)
                 and n.module == "core.mutation_journal" for a in n.names}
        assert names == {"risk_trip_source_key",
                         "require_risk_trip_key_matches"}, names
        observer = ast.parse((pathlib.Path(__file__).resolve().parent.parent
                              / "core" / "submission_recovery_observer.py"
                              ).read_text())
        observer_names = {a.name for n in ast.walk(observer)
                          if isinstance(n, ast.ImportFrom)
                          and n.module == "core.mutation_journal"
                          for a in n.names}
        assert observer_names == {"account_fingerprint"}, observer_names
        recorder = ast.parse((pathlib.Path(__file__).resolve().parent.parent
                              / "core" / "submission_observation_recorder.py"
                              ).read_text())
        recorder_names = {a.name for n in ast.walk(recorder)
                          if isinstance(n, ast.ImportFrom)
                          and n.module == "core.mutation_journal"
                          for a in n.names}
        # R-W1 OD-3: `JournalPoisonedError` classifies an entry refusal
        # (THIS append did not start) apart from prior uncertainty.
        assert recorder_names == {"MutationJournalWriter", "WriterState",
                                  "MutationJournalError",
                                  "JournalPoisonedError",
                                  "account_fingerprint"}, recorder_names

    def test_75c_the_journal_layer_ends_in_a_leaf(self):
        """
        The permitted importers must terminate in something nothing
        consumes. Otherwise `test_75`'s allowance silently becomes a route
        from the order path into the writer.

        The leaf MOVED with the session module: replay now has exactly one
        consumer, and the session has none. Asserting the chain rather than
        "replay has no consumers" is what keeps that substitution honest.
        """
        graph = _core_import_graph()
        def consumers(target):
            return {name for name, deps in graph.items() if target in deps}

        assert consumers("mutation_journal_replay") == {
            "mutation_journal_session"}, sorted(consumers("mutation_journal_replay"))
        # THE LEAF MOVES ONE MODULE AT A TIME, AND EACH ONE IS NAMED.
        # `order_executor` holds the injected TYPE; `submission_boundary`
        # appends through it; `mutation_replay_gate` READS a session's
        # replay and writes nothing. All three are unwired. Pinning the
        # exact set is what keeps a fourth, less deliberate consumer from
        # arriving unnoticed.
        # THE COMPOSITION ROOT IS A FOURTH, DELIBERATE CONSUMER -- but only
        # once it exists. `core/mutation_runtime.py` imports the session
        # module to name `JournalSession` for its own exact-type provenance
        # check, which the pushed tripwire model both authorises and
        # requires. Admitting it CONDITIONALLY is what keeps this census
        # honest about the leaf shape before the root is written, and
        # `tw.composition_root_exists()` is the one authority on that
        # question -- the same one `test_55` already uses.
        # THE CANCELLATION BOUNDARY IS THE NEXT NAMED CONSUMER. It imports
        # the session module for the same reason the submission boundary
        # does -- it appends durable records through the writer that
        # session carries -- and it is likewise unwired, with zero
        # production callers of its own. It imports `core.mutation_journal`
        # NOT AT ALL: `JournalMode` comes from the record module precisely
        # so this addition cannot become a route into the writer module.
        expected = {"order_executor", "submission_boundary",
                    "mutation_replay_gate", "cancel_boundary"}
        if tw.composition_root_exists():
            expected.add(pathlib.Path(tw.COMPOSITION_ROOT).stem)
        # THE PROVISIONING MODULE IS A FIFTH, DELIBERATE CONSUMER -- but
        # only once it exists. `core/mutation_journal_provisioning.py` is
        # the one production module permitted to CREATE a journal, so it
        # must name both the session factory and the writer's path and
        # fingerprint helpers. Admitted conditionally, through the same
        # authority `test_55` uses, so this census still pins the exact
        # consumer set on either side of that module being authored.
        if tw.provisioning_module_exists():
            expected.add(pathlib.Path(tw.PROVISIONING_MODULE).stem)
        if tw.bootstrap_module_exists():
            expected.add(pathlib.Path(tw.BOOTSTRAP_MODULE).stem)
        # CIRCUIT-BREAKER L2-C ADDS `liquidation_permit`. It imports the
        # session module only to require `type(session) is JournalSession`
        # on the session it reads FROM its owning runtime, and it only READS
        # the writer (mode, fingerprint, accepted_risk_trip) -- never appends
        # or closes, pinned in tests/test_liquidation_permit.py. It imports
        # `core.mutation_journal` not at all. Unconditional: it exists.
        expected.add("liquidation_permit")
        # CIRCUIT-BREAKER L2-D2B ADDS `liquidation_boundary`, on the same
        # terms as `liquidation_permit`: an exact-type check on the session
        # it reads FROM its owning runtime. Unlike the authoriser it DOES
        # append -- through exactly the two liquidation atomic APIs, pinned
        # in tests/test_journal_sequence_concurrency.py.
        expected.add("liquidation_boundary")
        # F17 ADDS `submission_observation_recorder`: an exact-type check on
        # the session it BORROWS, plus `JournalOrigin`. It never opens,
        # creates or closes one, and it must itself be a leaf (asserted
        # below), so the leaf property survives.
        expected.add("submission_observation_recorder")
        # F17 OBSERVATION COMMAND (invocation contract REVISION 1, C4): the
        # explicitly invoked PAPER command opens the EXISTING journal with
        # `allow_create=False` for one recorder pass and closes it.
        expected.add("submission_observation_command")
        # F17 S1 STAGE 1: the determination pass exact-type-checks the session
        # it BORROWS; its command opens the EXISTING journal with
        # `allow_create=False` for one pass and closes it.
        expected.add("submission_determination")
        expected.add("submission_determination_command")
        assert consumers("mutation_journal_session") == expected, \
            sorted(consumers("mutation_journal_session"))
        # F17 S1 STAGE 1: the pass has exactly ONE consumer -- its command --
        # and nothing consumes the command.
        assert consumers("submission_determination") == {
            "submission_determination_command"}, \
            sorted(consumers("submission_determination"))
        assert consumers("submission_determination_command") == set(), \
            sorted(consumers("submission_determination_command"))
        # C5: the recorder has exactly ONE consumer -- that command -- and
        # nothing consumes the command itself, so the layer still ends in a
        # leaf one step further out.
        assert consumers("submission_observation_recorder") == {
            "submission_observation_command"}, \
            sorted(consumers("submission_observation_recorder"))
        assert consumers("submission_observation_command") == set(), \
            sorted(consumers("submission_observation_command"))

        # F12 S3 (owner-authorised, D4): the pure `journal_identity` leaf is
        # an approved dependency of the writer and record modules, so it is
        # the ONE module admitted to this exact reach set. It must itself
        # reach no project module, and its consumers are pinned exactly:
        # the two journal modules that re-export/delegate to it, plus the
        # two read-only S3 modules that derive a fingerprint without the
        # journal layer. No new writer or record importer is admitted.
        assert graph["journal_identity"] == set(), sorted(graph["journal_identity"])
        assert _reachable(graph, "journal_identity") == set()
        # F12 S4: `submission_boundary` joins as the fifth consumer -- its
        # read-only `provenance_binding` derives the scalar binding through
        # the leaf, never through the journal layer.
        assert consumers("journal_identity") == {
            "mutation_journal", "mutation_journal_record",
            "alpaca_client", "portfolio_snapshot", "submission_boundary"}, \
            sorted(consumers("journal_identity"))
        for module in ("mutation_journal_replay", "mutation_journal_session"):
            reach = _reachable(graph, module)
            assert reach <= {"mutation_journal", "mutation_journal_replay",
                             "mutation_journal_record", "order_intent",
                             "journal_identity"}, \
                (module, sorted(reach))

    #: F17-5 gave these two the identity, and only these two.
    IDENTITY_OWNERS = ("order_executor", "orchestrator")

    #: F17-5 journal-session injection gave exactly one module the session
    #: TYPE. It holds an injected authority; it never obtains or uses one.
    SESSION_HOLDERS = ("order_executor",)

    #: ...and the modules that therefore reach the layer transitively: the
    #: holder itself plus its only importer. No third module may appear
    #: here without a deliberate scope decision.
    SESSION_REACHERS = ("order_executor", "orchestrator")

    def test_75b_broker_facing_modules_reach_no_journal_layer(self):
        """
        Transitive, so an indirect acquisition cannot slip past.

        NARROWED BY F17-5. `order_intent` now reaches the executor and the
        orchestrator by design: the decision layer names a trade and the
        executor adopts that name. Carrying an identity is not the same as
        RECORDING or SENDING one, so what this guards is unchanged -- the
        JOURNAL layer must still reach neither, and no client_order_id may
        reach a broker request.
        """
        graph = _core_import_graph()
        for module in ("order_executor", "orchestrator", "alpaca_client",
                       "market_data", "risk_manager", "position_tracker"):
            reach = _reachable(graph, module)
            layers = ["mutation_journal", "mutation_journal_record"]
            if module not in self.IDENTITY_OWNERS:
                layers.append("order_intent")
            if module in self.SESSION_REACHERS:
            # F17-5: the executor holds the injected session TYPE, so it
            # and its ONLY importer -- the orchestrator -- reach the layer
            # transitively. Neither uses a journal capability, and the
            # orchestrator's own source names nothing from the layer at all
            # (pinned by test_48c). Every other broker-facing module stays
            # wholly disconnected, which is the property that matters.
                layers = ["order_intent"] if module not in self.IDENTITY_OWNERS else []
            for layer in layers:
                assert layer not in reach, (
                    "%s reaches %s via %s" % (module, layer, sorted(reach)))

    def test_76_order_executor_untouched(self):
        """
        NARROWED BY F17-5 JOURNAL-SESSION INJECTION. `order_executor` now
        imports the `JournalSession` TYPE so an already-open session can be
        injected into its constructor. HOLDING an authority is not USING
        one: the executor never obtains a session, never reads replay, and
        never appends. The blanket ban is therefore replaced by a check that
        pins the ONE authorized line and keeps every capability forbidden.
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
        for forbidden in ("open_journal_session", "allow_create",
                          "append_prepared", "append_transition",
                          "resume_journal", "MutationJournalWriter",
                          "new_prepared_record", "PreparedRecord"):
            assert forbidden not in src, forbidden

    def test_77_f17_remains_open(self):
        src = (_repo_root() / "core" / "alpaca_client.py").read_text()
        assert "F17 remains OPEN" in src


# ---------------------------------------------------------------------------
# AlpacaClient account accessor
# ---------------------------------------------------------------------------

class TestAccountAccessor:
    """
    The accessor must take the account id from the EXISTING health-check
    response -- adding a second `get_account` would put an extra broker
    request on the startup path for a value already in hand.
    """

    PAPER_KEY = "PKTESTKEY0000000000"
    SECRET = "test-secret"

    def _build(self, monkeypatch, account_id="acct-uuid-1", blocked=False):
        from unittest.mock import MagicMock, patch
        from core.alpaca_client import AlpacaClient
        monkeypatch.setenv("ALPACA_API_KEY", self.PAPER_KEY)
        monkeypatch.setenv("ALPACA_SECRET_KEY", self.SECRET)
        monkeypatch.delenv("ALPACA_PAPER", raising=False)
        with patch("core.alpaca_client.TradingClient") as MockTC, \
             patch("core.alpaca_client.StockHistoricalDataClient"), \
             patch("core.alpaca_client.CryptoHistoricalDataClient"):
            MockTC.return_value._retry_codes = [429, 504]
            # F17-5: a valid TradingClient double must carry the real REST
            # transport, or `_install_request_timeout` refuses startup before
            # this test reaches its own subject.
            MockTC.return_value._session = requests.Session()
            acct = MagicMock(trading_blocked=blocked, account_blocked=False,
                             equity="100.0", status="ACTIVE")
            acct.id = account_id
            MockTC.return_value.get_account.return_value = acct
            client = AlpacaClient({"broker": {"paper_trading": True}})
            return client, MockTC.return_value

    def test_78_identity_comes_from_the_existing_health_check(self, monkeypatch):
        client, trading = self._build(monkeypatch, account_id="uuid-xyz")
        assert client.account_identity() == "uuid-xyz"
        trading.get_account.assert_called_once()      # no second call

    def test_79_identity_is_stable(self, monkeypatch):
        client, _ = self._build(monkeypatch, account_id="uuid-stable")
        assert {client.account_identity() for _ in range(10)} == {"uuid-stable"}

    @pytest.mark.parametrize("bad", [None, ""])
    def test_80_missing_account_id_fails_startup(self, monkeypatch, bad):
        with pytest.raises(RuntimeError, match="account id"):
            self._build(monkeypatch, account_id=bad)

    def test_81_raw_uuid_is_not_logged(self, monkeypatch, caplog):
        import logging
        with caplog.at_level(logging.DEBUG):
            client, _ = self._build(monkeypatch, account_id="SECRET-UUID-42")
        assert "SECRET-UUID-42" not in caplog.text

    def test_82_paper_resolution_unchanged(self, monkeypatch):
        client, _ = self._build(monkeypatch)
        assert client._paper is True

    def test_83_accessor_raises_before_health_check(self):
        from core.alpaca_client import AlpacaClient
        bare = AlpacaClient.__new__(AlpacaClient)
        with pytest.raises(RuntimeError, match="account identity"):
            bare.account_identity()

    def test_84_end_to_end_fingerprint_from_accessor(self, monkeypatch):
        client, _ = self._build(monkeypatch, account_id=ACCOUNT_A)
        fp = account_fingerprint(JournalMode.PAPER, client.account_identity())
        assert fp == account_fingerprint(JournalMode.PAPER, ACCOUNT_A)


# ---------------------------------------------------------------------------
# Sensitivity controls
# ---------------------------------------------------------------------------

class TestSensitivityControls:
    """
    Each control proves a guard is REACHABLE, so its test cannot pass against
    an inert implementation. The F17-1 and F17-2 reviews each found a gate
    whose test would have passed with the gate removed.
    """

    def test_85_barrier_spy_is_not_inert(self, tmp_path, monkeypatch):
        """A: patching the barrier really does change behaviour."""
        monkeypatch.setattr(mj, "_durability_barrier",
                            lambda fd: (_ for _ in ()).throw(
                                JournalDurabilityError("proof")))
        with pytest.raises(JournalDurabilityError, match="proof"):
            _writer(tmp_path)

    def test_86_directory_fsync_spy_is_not_inert(self, tmp_path, monkeypatch):
        """B"""
        monkeypatch.setattr(mj, "_fsync_directory_fd",
                            lambda dir_fd, path: (_ for _ in ()).throw(
                                JournalDurabilityError("proof")))
        with pytest.raises(JournalDurabilityError, match="proof"):
            _writer(tmp_path)

    def test_87_thread_lock_is_actually_engaged(self, tmp_path):
        """
        C: both append AND close must enter the writer's one lock.

        An earlier revision then swapped in a no-op lock and asserted the
        append still worked -- which is true with or without a lock, so it
        proved nothing while looking like evidence. That half is removed.
        The authoritative proof that the lock is NECESSARY is the external
        `no_thread_lock` mutation (which fails `test_34`) plus the
        deterministic ordering proof in `TestCloseAppendRace`.
        """
        w = _writer(tmp_path)
        try:
            entered = []
            real_lock = w._lock

            class _Recording:
                def __enter__(self):
                    entered.append("enter")
                    return real_lock.__enter__()

                def __exit__(self, *a):
                    return real_lock.__exit__(*a)

            w._lock = _Recording()
            w.append_prepared(_prepared())
            assert entered == ["enter"], "append did not take the writer lock"

            entered.clear()
            w.close()
            assert entered == ["enter"], "close did not take the writer lock"
        finally:
            w._lock = real_lock
            w.close()

    def test_88_flock_is_actually_acquired(self, tmp_path, monkeypatch):
        """D: without flock a second lock attempt would succeed."""
        w = _writer(tmp_path)
        try:
            fd = os.open(w.path, os.O_WRONLY | os.O_APPEND)
            try:
                with pytest.raises(OSError):
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            finally:
                os.close(fd)
            # Control: after release the same call succeeds.
            w.close()
            fd = os.open(w.path, os.O_WRONLY | os.O_APPEND)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                fcntl.flock(fd, fcntl.LOCK_UN)
            finally:
                os.close(fd)
        finally:
            if w.state is not WriterState.CLOSED:
                w.close()

    def test_89_checksum_over_wrong_bytes_is_detectable(self):
        """E: an envelope-covering digest would not match the payload."""
        payload = serialize_prepared(_prepared())
        env = json.loads(frame_record(payload).decode())
        wrong = mj.hashlib.sha256(
            canonical_bytes(env)).hexdigest()[:CHECKSUM_HEX_LENGTH]
        assert env["checksum"] != wrong
        assert env["checksum"] == payload_checksum(env["payload"])

    def test_90_gitignore_instrument_can_fail(self):
        """F: the check-ignore instrument answers 'no' for a tracked path."""
        rc = subprocess.run(["git", "check-ignore", "-q", "README.md"],
                            cwd=str(_repo_root()), capture_output=True).returncode
        assert rc == 1

    def test_91_fingerprint_requirement_cannot_be_bypassed(self, tmp_path):
        """G: no code path produces a writer without an account id."""
        for bad in (None, "", "  "):
            with pytest.raises(MutationJournalError):
                MutationJournalWriter.create(
                    mode=JournalMode.PAPER, account_id=bad,
                    path=str(tmp_path / "j.jsonl"))
        assert not os.path.exists(str(tmp_path / "j.jsonl"))

    def test_92_poisoning_prevents_a_duplicate_line(self, tmp_path, monkeypatch):
        """
        H: the point of poisoning. With it, a retry after an ambiguous
        barrier failure writes nothing more.
        """
        w = _writer(tmp_path)
        try:
            monkeypatch.setattr(mj, "_durability_barrier",
                                lambda fd: (_ for _ in ()).throw(
                                    JournalDurabilityError("x")))
            with pytest.raises(JournalDurabilityError):
                w.append_prepared(_prepared())
            monkeypatch.undo()
            size = os.path.getsize(w.path)
            with pytest.raises(JournalPoisonedError):
                w.append_prepared(_prepared())
            assert os.path.getsize(w.path) == size
        finally:
            w.close()

    def test_93_existing_journal_acceptance_would_be_detectable(self, tmp_path):
        """J: creation is O_EXCL, so acceptance is structurally impossible."""
        src = (_repo_root() / "core" / "mutation_journal.py").read_text()
        assert "O_EXCL" in src
        w = _writer(tmp_path)
        path = w.path
        w.close()
        with pytest.raises(JournalExistsError):
            MutationJournalWriter.create(
                mode=JournalMode.PAPER, account_id=ACCOUNT_A, path=path)
