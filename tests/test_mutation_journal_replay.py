"""
tests/test_mutation_journal_replay.py -- audit F17-3c, verified replay.

Offline and deterministic. Every journal lives in pytest's `tmp_path`, no
test touches a network or a broker, and none mutates the paper account.

FIXTURES ARE GENUINE F17-3b OUTPUT. Almost every corruption case below is
built by writing a real journal with the real writer, closing it, then
editing exactly one thing. Hand-written approximations would test a fiction:
the whole contract is "what F17-3b actually emits is what F17-3c accepts",
and only a real journal can exercise that.

WHAT REPLAY MAY NEVER PRODUCE. `TestNoSubmissionPermission` pins the most
consequential negative: a replayed PREPARED is a reconciliation obligation
and never a licence to send. F17-3a's dual-reading rule lives or dies here.
"""
from __future__ import annotations

import ast
import errno
import fcntl
import json
import os
import pathlib
import socket
import stat as stat_module
import threading
import datetime as dt

import pytest

import core.mutation_journal as mj
import core.mutation_journal_replay as mjr
from core.mutation_journal import (
    HEADER_SEQ,
    MAX_RECORD_BYTES,
    JournalLockError,
    JournalMode,
    MutationJournalError,
    MutationJournalWriter,
    account_fingerprint,
    canonical_bytes,
    payload_checksum,
)
from core.mutation_journal_record import (
    JournalOrderType,
    JournalSide,
    JournalState,
    JournalTimeInForce,
    Observation,
    new_prepared_record,
    new_transition_record,
)
from core.mutation_journal_replay import (
    ENVELOPE_KEYS,
    HEADER_KEYS,
    IntentReplayState,
    JournalEnvironmentError,
    JournalIntegrityError,
    JournalReplayError,
    JournalTailDamageError,
    ReplayResult,
    ResumedJournal,
    TailDamage,
    resume_journal,
)
from core.order_intent import IntentKind, new_intent
from tests import f17_tripwire as tw

ACCOUNT_A = "7b2f1e04-9a1c-4c1f-8a3e-5d9b2c6f1a77"
ACCOUNT_B = "1c9d3a55-2b6e-4f80-9d11-8e7a4c2b0f31"
TRADE_A = "81753ae0-5dbc-4db3-97f9-1769a59f0b61"
T0 = dt.datetime(2026, 9, 9, 6, 34, 40, 261220, tzinfo=dt.timezone.utc)


def _repo_root() -> pathlib.Path:
    return pathlib.Path(__file__).resolve().parent.parent


def _prepared(seq, kind=IntentKind.ENTRY, ordinal=1, **over):
    kwargs = dict(symbol="SPY", side=JournalSide.BUY,
                  order_type=JournalOrderType.LIMIT,
                  time_in_force=JournalTimeInForce.DAY,
                  created_at=T0, seq=seq, qty=10.0, limit_price=655.25)
    kwargs.update(over)
    return new_prepared_record(new_intent(TRADE_A, kind, ordinal), **kwargs)


def _path(tmp_path, mode=JournalMode.PAPER):
    return str(tmp_path / "mj" / mode.value / "journal.jsonl")


def _create(tmp_path, mode=JournalMode.PAPER, account=ACCOUNT_A):
    return MutationJournalWriter.create(
        mode=mode, account_id=account, base=str(tmp_path),
        path=_path(tmp_path, mode))


def _resume(tmp_path, mode=JournalMode.PAPER, account=ACCOUNT_A):
    return resume_journal(mode=mode, account_id=account, base=str(tmp_path),
                          path=_path(tmp_path, mode))


def _header_only(tmp_path):
    _create(tmp_path).close()
    return _path(tmp_path)


def _with_records(tmp_path):
    """A real journal: header, two PREPAREDs, one ACKNOWLEDGED transition."""
    w = _create(tmp_path)
    w.append_prepared(_prepared(2))
    second = _prepared(3, IntentKind.CLOSE)
    w.append_prepared(second)
    w.append_transition(new_transition_record(
        client_order_id=second.client_order_id, seq=4,
        prev_state=JournalState.PREPARED, state=JournalState.ACKNOWLEDGED,
        transition_at=T0, broker_order_id="broker-1"))
    w.close()
    return _path(tmp_path), second.client_order_id


def _lines(path):
    return open(path, "rb").read().split(b"\n")


def _rewrite(path, lines):
    """Write raw lines back verbatim; `lines` already carries framing."""
    with open(path, "wb") as fh:
        fh.write(b"".join(lines))


def _reframe(payload):
    """Frame a payload the way 3b would, for surgical substitution."""
    return canonical_bytes({"checksum": payload_checksum(payload),
                            "payload": payload}) + b"\n"


def _replace_line(path, index, new_raw):
    raw = open(path, "rb").read().splitlines(keepends=True)
    raw[index] = new_raw
    _rewrite(path, raw)


# ---------------------------------------------------------------------------
# Offline guard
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


# ---------------------------------------------------------------------------
# A-E: valid replay
# ---------------------------------------------------------------------------

class TestValidReplay:

    def test_01_header_only_journal(self, tmp_path):
        """A/§21: a complete header alone is a valid journal."""
        _header_only(tmp_path)
        resumed = _resume(tmp_path)
        try:
            assert resumed.result.last_seq == HEADER_SEQ == 1
            assert resumed.result.next_seq == 2
            assert dict(resumed.result.intents) == {}
            assert resumed.result.reconciliation == ()
        finally:
            resumed.writer.close()

    def test_02_single_prepared(self, tmp_path):
        """B"""
        w = _create(tmp_path)
        rec = _prepared(2)
        w.append_prepared(rec)
        w.close()
        resumed = _resume(tmp_path)
        try:
            state = resumed.result.intents[rec.client_order_id]
            assert state.state is JournalState.PREPARED
            assert state.prepared == rec
            assert state.broker_order_id is None
            assert state.transition_count == 0
        finally:
            resumed.writer.close()

    def test_03_multiple_intents_and_transitions(self, tmp_path):
        """C/D"""
        _, ack_id = _with_records(tmp_path)
        resumed = _resume(tmp_path)
        try:
            r = resumed.result
            assert len(r.intents) == 2
            assert r.intents[ack_id].state is JournalState.ACKNOWLEDGED
            assert r.intents[ack_id].broker_order_id == "broker-1"
            assert r.intents[ack_id].transition_count == 1
        finally:
            resumed.writer.close()

    def test_04_next_seq_recovered(self, tmp_path):
        """E"""
        _with_records(tmp_path)
        resumed = _resume(tmp_path)
        try:
            assert resumed.result.last_seq == 4
            assert resumed.result.next_seq == 5
            assert resumed.writer.next_seq == 5
        finally:
            resumed.writer.close()

    def test_05_resumed_writer_appends_at_next_seq(self, tmp_path):
        """§29: the first resumed append must be exactly N+1."""
        _with_records(tmp_path)
        resumed = _resume(tmp_path)
        try:
            with pytest.raises(MutationJournalError, match="next sequence"):
                resumed.writer.append_prepared(_prepared(9, IntentKind.MARKET))
            resumed.writer.append_prepared(_prepared(5, IntentKind.MARKET))
            assert resumed.writer.next_seq == 6
        finally:
            resumed.writer.close()

    def test_06_replay_never_modifies_the_journal(self, tmp_path):
        path, _ = _with_records(tmp_path)
        before = open(path, "rb").read()
        resumed = _resume(tmp_path)
        resumed.writer.close()
        assert open(path, "rb").read() == before

    def test_07_round_trip_create_replay_append_replay(self, tmp_path):
        """The full lifecycle a crashed-and-restarted session would take."""
        w = _create(tmp_path)
        w.append_prepared(_prepared(2))
        w.close()
        first = _resume(tmp_path)
        first.writer.append_prepared(_prepared(3, IntentKind.CLOSE))
        first.writer.close()
        second = _resume(tmp_path)
        try:
            assert second.result.last_seq == 3
            assert len(second.result.intents) == 2
        finally:
            second.writer.close()


# ---------------------------------------------------------------------------
# §22/§4: no submission permission -- the most consequential negative
# ---------------------------------------------------------------------------

class TestNoSubmissionPermission:

    def test_08_prepared_is_a_reconciliation_obligation(self, tmp_path):
        """AF/§22: valid history, and never a licence to send."""
        w = _create(tmp_path)
        rec = _prepared(2)
        w.append_prepared(rec)
        w.close()
        resumed = _resume(tmp_path)
        try:
            r = resumed.result
            assert rec.client_order_id in r.reconciliation
            assert rec.client_order_id not in r.terminal
            assert rec.client_order_id not in r.acknowledged
        finally:
            resumed.writer.close()

    def test_09_no_result_field_implies_permission(self):
        """
        §4: structural. No field or property may read as authorisation, on
        any result type -- the shape of the API is the guard.
        """
        forbidden = ("safe_to_submit", "may_submit", "can_submit", "resubmit",
                     "retry_order", "submit", "authorized", "permission")
        for cls in (ReplayResult, IntentReplayState, ResumedJournal,
                    TailDamage):
            names = {f.lower() for f in cls._fields}
            for bad in forbidden:
                assert not any(bad in n for n in names), (cls.__name__, bad)

    def test_10_module_defines_no_permission_helper(self):
        src = (_repo_root() / "core" / "mutation_journal_replay.py").read_text()
        for node in ast.walk(ast.parse(src)):
            if isinstance(node, ast.FunctionDef):
                low = node.name.lower()
                for bad in ("submit", "resubmit", "authorize", "reconcile"):
                    assert bad not in low, node.name


# ---------------------------------------------------------------------------
# F-H: environment binding
# ---------------------------------------------------------------------------

class TestEnvironmentBinding:

    def test_11_mode_mismatch_refused(self, tmp_path):
        """F: paper journal, live process."""
        _header_only(tmp_path)
        with pytest.raises(JournalEnvironmentError, match="mode"):
            resume_journal(mode=JournalMode.LIVE, account_id=ACCOUNT_A,
                           base=str(tmp_path), path=_path(tmp_path))

    def test_12_account_mismatch_refused(self, tmp_path):
        """G"""
        _header_only(tmp_path)
        with pytest.raises(JournalEnvironmentError, match="different account"):
            _resume(tmp_path, account=ACCOUNT_B)

    def test_13_none_fingerprint_matches_nothing(self, tmp_path):
        """H: an absent fingerprint is UNVERIFIED, never a wildcard."""
        path = _header_only(tmp_path)
        raw = open(path, "rb").read().splitlines(keepends=True)
        header = json.loads(raw[0])["payload"]
        header["account_fingerprint"] = None
        _replace_line(path, 0, _reframe(header))
        with pytest.raises(JournalEnvironmentError, match="UNVERIFIED"):
            _resume(tmp_path)

    def test_14_no_override_parameter_exists(self):
        """§20: there is no force/override on the reopen path."""
        import inspect
        params = set(inspect.signature(resume_journal).parameters)
        for bad in ("force", "override", "skip_verification", "ignore_errors",
                    "repair", "truncate"):
            assert bad not in params


# ---------------------------------------------------------------------------
# I-K: header
# ---------------------------------------------------------------------------

class TestHeader:

    def test_15_empty_file_refused(self, tmp_path):
        d = tmp_path / "mj" / "paper"
        d.mkdir(parents=True)
        os.chmod(tmp_path / "mj", 0o700)
        os.chmod(d, 0o700)
        p = d / "journal.jsonl"
        p.write_bytes(b"")
        os.chmod(p, 0o600)
        with pytest.raises(JournalIntegrityError, match="empty"):
            _resume(tmp_path)

    def test_16_missing_header_refused(self, tmp_path):
        """J: a journal whose first record is not a header."""
        path, _ = _with_records(tmp_path)
        raw = open(path, "rb").read().splitlines(keepends=True)
        _rewrite(path, raw[1:])                     # drop the header
        with pytest.raises(JournalIntegrityError, match="SEQUENCE BREAK"):
            _resume(tmp_path)

    def test_16b_missing_header_refused_when_resequenced(self, tmp_path):
        """
        J, the version that actually tests the header check. Dropping the
        header alone trips the sequence check first, so renumber what is
        left: the file is now internally consistent and still has no header.
        """
        path, _ = _with_records(tmp_path)
        raw = open(path, "rb").read().splitlines(keepends=True)[1:]
        out = []
        for i, line in enumerate(raw):
            payload = json.loads(line)["payload"]
            payload["seq"] = i + 1
            out.append(_reframe(payload))
        _rewrite(path, out)
        with pytest.raises(JournalIntegrityError, match="header has keys"):
            _resume(tmp_path)

    def test_17_partial_header_is_not_recoverable_tail(self, tmp_path):
        """
        K/§14: a torn FIRST line has no verified environment-bound prefix,
        so it can never be recoverable tail damage.
        """
        path = _header_only(tmp_path)
        raw = open(path, "rb").read()
        with open(path, "wb") as fh:
            fh.write(raw[:len(raw) // 2])           # torn, no newline
        with pytest.raises(JournalIntegrityError, match="incomplete first"):
            _resume(tmp_path)

    def test_18_second_header_refused(self, tmp_path):
        """I"""
        path = _header_only(tmp_path)
        header = json.loads(open(path, "rb").read().splitlines()[0])["payload"]
        second = dict(header, seq=2)
        with open(path, "ab") as fh:
            fh.write(_reframe(second))
        with pytest.raises(JournalIntegrityError, match="second header"):
            _resume(tmp_path)

    def test_19_header_key_set_is_exact(self, tmp_path):
        path = _header_only(tmp_path)
        header = json.loads(open(path, "rb").read().splitlines()[0])["payload"]
        assert set(header) == HEADER_KEYS
        _replace_line(path, 0, _reframe(dict(header, extra="x")))
        with pytest.raises(JournalIntegrityError, match="header has keys"):
            _resume(tmp_path)

    @pytest.mark.parametrize("field,value,reason", [
        ("journal_schema", 999, "understands only 1"),
        ("id_schema", "rt2", "encodes identities as"),
        ("record_type", "prepared", "expected 'header'"),
        ("seq", 7, "SEQUENCE BREAK"),
        ("mode", "live", "bound to mode"),
        ("account_fingerprint", "f" * 32, "different account"),
    ])
    def test_20_header_field_corruption_refused(self, tmp_path, field, value,
                                                reason):
        """Each field is pinned to the gate that refuses it."""
        path = _header_only(tmp_path)
        header = json.loads(open(path, "rb").read().splitlines()[0])["payload"]
        _replace_line(path, 0, _reframe(dict(header, **{field: value})))
        with pytest.raises((JournalIntegrityError, JournalEnvironmentError),
                           match=reason):
            _resume(tmp_path)


# ---------------------------------------------------------------------------
# L-Q: strict JSON / physical framing
# ---------------------------------------------------------------------------

class TestStrictJson:

    def _corrupt_last(self, tmp_path, raw_line):
        path, _ = _with_records(tmp_path)
        raw = open(path, "rb").read().splitlines(keepends=True)
        raw[-1] = raw_line
        _rewrite(path, raw)
        return path

    def test_21_duplicate_envelope_key(self, tmp_path):
        """L: plain json.loads would silently keep the last value."""
        self._corrupt_last(
            tmp_path, b'{"checksum":"0","checksum":"1","payload":{}}\n')
        with pytest.raises(JournalIntegrityError, match="duplicate JSON key"):
            _resume(tmp_path)

    def test_22_duplicate_payload_key(self, tmp_path):
        """M: nested one level down."""
        self._corrupt_last(
            tmp_path, b'{"checksum":"0","payload":{"seq":2,"seq":9}}\n')
        with pytest.raises(JournalIntegrityError, match="duplicate JSON key"):
            _resume(tmp_path)

    def test_23_duplicate_observation_key(self, tmp_path):
        """N: nested two levels down."""
        self._corrupt_last(
            tmp_path,
            b'{"checksum":"0","payload":{"o":{"note":1,"note":2}}}\n')
        with pytest.raises(JournalIntegrityError, match="duplicate JSON key"):
            _resume(tmp_path)

    @pytest.mark.parametrize("token", [b"NaN", b"Infinity", b"-Infinity"])
    def test_24_non_standard_constants_refused(self, tmp_path, token):
        """O: json.loads accepts all three by default."""
        self._corrupt_last(
            tmp_path, b'{"checksum":"0","payload":{"x":' + token + b'}}\n')
        with pytest.raises(JournalIntegrityError, match="non-standard"):
            _resume(tmp_path)

    @pytest.mark.parametrize("body", [b"[1,2]", b'"text"', b"5", b"null"])
    def test_25_non_object_line_refused(self, tmp_path, body):
        """P: each of these parses fine as JSON."""
        self._corrupt_last(tmp_path, body + b"\n")
        with pytest.raises(JournalIntegrityError, match="not a JSON object"):
            _resume(tmp_path)

    def test_26_trailing_garbage_refused(self, tmp_path):
        """Q"""
        self._corrupt_last(tmp_path, b'{"checksum":"0","payload":{}} junk\n')
        with pytest.raises(JournalIntegrityError, match="malformed JSON"):
            _resume(tmp_path)

    def test_27_non_ascii_refused(self, tmp_path):
        self._corrupt_last(tmp_path, '{"a":"é"}\n'.encode("utf-8"))
        with pytest.raises(JournalIntegrityError, match="not ASCII"):
            _resume(tmp_path)

    def test_28_oversized_line_refused(self, tmp_path):
        """AR: no newline within MAX_RECORD_BYTES."""
        path = _header_only(tmp_path)
        with open(path, "ab") as fh:
            fh.write(b"x" * (MAX_RECORD_BYTES + 50) + b"\n")
        with pytest.raises(JournalIntegrityError, match="over the"):
            _resume(tmp_path)


# ---------------------------------------------------------------------------
# R-T: checksum and canonical bytes
# ---------------------------------------------------------------------------

class TestChecksumAndCanonical:

    def test_29_checksum_mismatch_refused(self, tmp_path):
        """R"""
        path, _ = _with_records(tmp_path)
        raw = open(path, "rb").read().splitlines(keepends=True)
        env = json.loads(raw[1])
        env["checksum"] = "0" * 32
        _replace_line(path, 1, canonical_bytes(env) + b"\n")
        with pytest.raises(JournalIntegrityError, match="CHECKSUM MISMATCH"):
            _resume(tmp_path)

    @pytest.mark.parametrize("bad", ["short", "0" * 31, "0" * 33,
                                     "A" * 32, 12345, None])
    def test_30_malformed_checksum_refused(self, tmp_path, bad):
        """S: wrong length, uppercase, or wrong type."""
        path, _ = _with_records(tmp_path)
        raw = open(path, "rb").read().splitlines(keepends=True)
        env = json.loads(raw[1])
        env["checksum"] = bad
        _replace_line(path, 1, canonical_bytes(env) + b"\n")
        with pytest.raises(JournalIntegrityError, match="malformed checksum"):
            _resume(tmp_path)

    def test_31_noncanonical_line_refused(self, tmp_path):
        """
        T/§12: semantically identical, differently spelled. The checksum
        still matches -- only the canonical-byte rule catches it.
        """
        path, _ = _with_records(tmp_path)
        raw = open(path, "rb").read().splitlines(keepends=True)
        env = json.loads(raw[1])
        loose = json.dumps(env, sort_keys=True, indent=None,
                           separators=(", ", ": ")).encode("ascii") + b"\n"
        assert loose != raw[1]
        assert json.loads(loose) == env          # same meaning
        _replace_line(path, 1, loose)
        with pytest.raises(JournalIntegrityError, match="canonical byte form"):
            _resume(tmp_path)

    def test_32_envelope_key_set_is_exact(self, tmp_path):
        path, _ = _with_records(tmp_path)
        raw = open(path, "rb").read().splitlines(keepends=True)
        env = json.loads(raw[1])
        assert set(env) == ENVELOPE_KEYS
        _replace_line(path, 1, canonical_bytes(dict(env, extra=1)) + b"\n")
        with pytest.raises(JournalIntegrityError, match="envelope at offset"):
            _resume(tmp_path)


# ---------------------------------------------------------------------------
# U-W: sequence
# ---------------------------------------------------------------------------

class TestSequence:

    def _rewrite_seq(self, tmp_path, index, new_seq):
        path, _ = _with_records(tmp_path)
        raw = open(path, "rb").read().splitlines(keepends=True)
        payload = json.loads(raw[index])["payload"]
        payload["seq"] = new_seq
        _replace_line(path, index, _reframe(payload))
        return path

    def test_33_duplicate_seq_refused(self, tmp_path):
        """U"""
        self._rewrite_seq(tmp_path, 2, 2)
        with pytest.raises(JournalIntegrityError, match="SEQUENCE BREAK"):
            _resume(tmp_path)

    def test_34_gap_refused(self, tmp_path):
        """V"""
        self._rewrite_seq(tmp_path, 2, 9)
        with pytest.raises(JournalIntegrityError, match="SEQUENCE BREAK"):
            _resume(tmp_path)

    def test_35_decrease_refused(self, tmp_path):
        """W"""
        self._rewrite_seq(tmp_path, 3, 1)
        with pytest.raises(JournalIntegrityError, match="SEQUENCE BREAK"):
            _resume(tmp_path)

    def test_36_reorder_refused(self, tmp_path):
        """W: physical lines swapped."""
        path, _ = _with_records(tmp_path)
        raw = open(path, "rb").read().splitlines(keepends=True)
        raw[1], raw[2] = raw[2], raw[1]
        _rewrite(path, raw)
        with pytest.raises(JournalIntegrityError, match="SEQUENCE BREAK"):
            _resume(tmp_path)

    @pytest.mark.parametrize("bad", [True, False, "2", 2.0, None])
    def test_37_non_int_seq_refused(self, tmp_path, bad):
        path, _ = _with_records(tmp_path)
        raw = open(path, "rb").read().splitlines(keepends=True)
        payload = json.loads(raw[1])["payload"]
        payload["seq"] = bad
        _replace_line(path, 1, _reframe(payload))
        with pytest.raises(JournalIntegrityError, match="not an int"):
            _resume(tmp_path)

    def test_38_zero_or_negative_seq_refused(self, tmp_path):
        for bad in (0, -1):
            tp = tmp_path / str(bad).replace("-", "n")
            tp.mkdir()
            path, _ = _with_records(tp)
            raw = open(path, "rb").read().splitlines(keepends=True)
            payload = json.loads(raw[1])["payload"]
            payload["seq"] = bad
            _replace_line(path, 1, _reframe(payload))
            with pytest.raises(JournalIntegrityError, match="must be > 0"):
                _resume(tp)


# ---------------------------------------------------------------------------
# X-AC: semantic replay
# ---------------------------------------------------------------------------

class TestSemanticReplay:

    def test_39_transition_before_prepared_refused(self, tmp_path):
        """X"""
        path = _header_only(tmp_path)
        orphan = new_transition_record(
            client_order_id="rt1-" + "0" * 32 + "-en-1", seq=2,
            prev_state=JournalState.PREPARED, state=JournalState.AMBIGUOUS,
            transition_at=T0)
        from core.mutation_journal_record import serialize_transition
        with open(path, "ab") as fh:
            fh.write(_reframe(serialize_transition(orphan)))
        with pytest.raises(JournalIntegrityError, match="no PREPARED record"):
            _resume(tmp_path)

    def test_40_duplicate_prepared_refused_even_if_identical(self, tmp_path):
        """
        Y/§18: physical duplication is never idempotence. The two records
        here are byte-identical apart from seq, and it is still refused.
        """
        path = _header_only(tmp_path)
        from core.mutation_journal_record import serialize_prepared
        with open(path, "ab") as fh:
            fh.write(_reframe(serialize_prepared(_prepared(2))))
            fh.write(_reframe(serialize_prepared(_prepared(3))))
        with pytest.raises(JournalIntegrityError, match="DUPLICATE PREPARED"):
            _resume(tmp_path)

    def test_41_conflicting_immutable_fields_refused(self, tmp_path):
        """Z"""
        path = _header_only(tmp_path)
        from core.mutation_journal_record import serialize_prepared
        with open(path, "ab") as fh:
            fh.write(_reframe(serialize_prepared(_prepared(2))))
            fh.write(_reframe(serialize_prepared(_prepared(3, symbol="QQQ"))))
        with pytest.raises(JournalIntegrityError, match="DUPLICATE PREPARED"):
            _resume(tmp_path)

    def test_42_illegal_transition_refused(self, tmp_path):
        """AA: rejected -> acknowledged is not a legal edge."""
        w = _create(tmp_path)
        rec = _prepared(2)
        w.append_prepared(rec)
        w.append_transition(new_transition_record(
            client_order_id=rec.client_order_id, seq=3,
            prev_state=JournalState.PREPARED, state=JournalState.REJECTED,
            transition_at=T0))
        w.close()
        path = _path(tmp_path)
        from core.mutation_journal_record import serialize_transition
        payload = {
            "journal_schema": 1, "record_type": "transition",
            "client_order_id": rec.client_order_id, "seq": 4,
            "prev_state": "rejected", "state": "acknowledged",
            "transition_at": T0.isoformat(), "broker_order_id": "b",
            "last_observation": None,
        }
        with open(path, "ab") as fh:
            fh.write(_reframe(payload))
        # F17-3a raises JournalRecordError; replay re-raises it inside its
        # own family so a caller catching JournalReplayError cannot miss it.
        with pytest.raises(JournalIntegrityError, match="REJECTED is terminal"):
            _resume(tmp_path)

    def test_43_prev_state_mismatch_refused(self, tmp_path):
        """AB"""
        w = _create(tmp_path)
        rec = _prepared(2)
        w.append_prepared(rec)
        w.close()
        payload = {
            "journal_schema": 1, "record_type": "transition",
            "client_order_id": rec.client_order_id, "seq": 3,
            "prev_state": "ambiguous", "state": "unresolved",
            "transition_at": T0.isoformat(), "broker_order_id": None,
            "last_observation": None,
        }
        with open(_path(tmp_path), "ab") as fh:
            fh.write(_reframe(payload))
        with pytest.raises(JournalIntegrityError, match="prev_state"):
            _resume(tmp_path)

    def test_44_broker_order_id_required_for_acknowledged(self, tmp_path):
        """AC"""
        w = _create(tmp_path)
        rec = _prepared(2)
        w.append_prepared(rec)
        w.close()
        payload = {
            "journal_schema": 1, "record_type": "transition",
            "client_order_id": rec.client_order_id, "seq": 3,
            "prev_state": "prepared", "state": "acknowledged",
            "transition_at": T0.isoformat(), "broker_order_id": None,
            "last_observation": None,
        }
        with open(_path(tmp_path), "ab") as fh:
            fh.write(_reframe(payload))
        with pytest.raises(JournalIntegrityError, match="broker_order_id"):
            _resume(tmp_path)

    def test_45_broker_order_id_cannot_change(self, tmp_path):
        w = _create(tmp_path)
        rec = _prepared(2)
        w.append_prepared(rec)
        w.append_transition(new_transition_record(
            client_order_id=rec.client_order_id, seq=3,
            prev_state=JournalState.PREPARED, state=JournalState.ACKNOWLEDGED,
            transition_at=T0, broker_order_id="b-1"))
        w.close()
        payload = {
            "journal_schema": 1, "record_type": "transition",
            "client_order_id": rec.client_order_id, "seq": 4,
            "prev_state": "acknowledged", "state": "closed",
            "transition_at": T0.isoformat(), "broker_order_id": "b-2",
            "last_observation": None,
        }
        with open(_path(tmp_path), "ab") as fh:
            fh.write(_reframe(payload))
        with pytest.raises(JournalIntegrityError, match="immutable once known"):
            _resume(tmp_path)

    def test_46_unknown_record_type_refused(self, tmp_path):
        path = _header_only(tmp_path)
        with open(path, "ab") as fh:
            fh.write(_reframe({"record_type": "something", "seq": 2}))
        with pytest.raises(JournalIntegrityError, match="unknown record_type"):
            _resume(tmp_path)


# ---------------------------------------------------------------------------
# AD-AE: state semantics preserved
# ---------------------------------------------------------------------------

class TestStateSemanticsPreserved:

    def test_47_lookup_reported_absent_preserved(self, tmp_path):
        """AD/§23: non-terminal, and still a reconciliation obligation."""
        w = _create(tmp_path)
        rec = _prepared(2)
        w.append_prepared(rec)
        w.append_transition(new_transition_record(
            client_order_id=rec.client_order_id, seq=3,
            prev_state=JournalState.PREPARED,
            state=JournalState.LOOKUP_REPORTED_ABSENT, transition_at=T0,
            last_observation=Observation(http_status=404,
                                         broker_code=40410000)))
        w.close()
        resumed = _resume(tmp_path)
        try:
            r = resumed.result
            assert r.intents[rec.client_order_id].state is \
                JournalState.LOOKUP_REPORTED_ABSENT
            assert rec.client_order_id in r.reconciliation
            assert rec.client_order_id not in r.terminal
        finally:
            resumed.writer.close()

    def test_48_absent_can_still_be_corrected_after_replay(self, tmp_path):
        """§23: stronger later evidence still advances it."""
        w = _create(tmp_path)
        rec = _prepared(2)
        w.append_prepared(rec)
        w.append_transition(new_transition_record(
            client_order_id=rec.client_order_id, seq=3,
            prev_state=JournalState.PREPARED,
            state=JournalState.LOOKUP_REPORTED_ABSENT, transition_at=T0))
        w.close()
        resumed = _resume(tmp_path)
        try:
            resumed.writer.append_transition(new_transition_record(
                client_order_id=rec.client_order_id, seq=4,
                prev_state=JournalState.LOOKUP_REPORTED_ABSENT,
                state=JournalState.ACKNOWLEDGED, transition_at=T0,
                broker_order_id="late-found"))
        finally:
            resumed.writer.close()
        again = _resume(tmp_path)
        try:
            assert again.result.intents[rec.client_order_id].state is \
                JournalState.ACKNOWLEDGED
        finally:
            again.writer.close()

    def test_49_acknowledged_in_neither_set(self, tmp_path):
        """AE/§24: exposed separately, never silently CLOSED."""
        _, ack_id = _with_records(tmp_path)
        resumed = _resume(tmp_path)
        try:
            r = resumed.result
            assert ack_id in r.acknowledged
            assert ack_id not in r.reconciliation
            assert ack_id not in r.terminal
            assert r.intents[ack_id].state is JournalState.ACKNOWLEDGED
        finally:
            resumed.writer.close()


# ---------------------------------------------------------------------------
# AG-AJ: tail classification -- highest priority
# ---------------------------------------------------------------------------

class TestTailClassification:

    def test_50_torn_final_fragment_is_tail_damage(self, tmp_path):
        """AG: the ONLY recoverable shape, and it still refuses to append."""
        path, _ = _with_records(tmp_path)
        before = open(path, "rb").read()
        with open(path, "ab") as fh:
            fh.write(b'{"checksum":"abc","paylo')     # torn, no newline
        after = open(path, "rb").read()
        with pytest.raises(JournalTailDamageError) as exc:
            _resume(tmp_path)
        damage = exc.value.damage
        assert isinstance(damage, TailDamage)
        assert damage.offset == len(before)
        assert damage.byte_count == 24
        # The verified prefix is still reported...
        assert exc.value.verified is not None
        assert exc.value.verified.last_seq == 4
        # ...and NOTHING was modified.
        assert open(path, "rb").read() == after

    def test_51_tail_damage_yields_no_writer(self, tmp_path):
        """§25: the API cannot represent damaged-but-usable."""
        path, _ = _with_records(tmp_path)
        with open(path, "ab") as fh:
            fh.write(b"{trunc")
        with pytest.raises(JournalTailDamageError) as exc:
            _resume(tmp_path)
        assert not hasattr(exc.value, "writer")
        assert "writer" not in ReplayResult._fields

    def test_52_tail_damage_releases_the_lock(self, tmp_path):
        """§25/§26: a failed replay leaves no ownership behind."""
        path, _ = _with_records(tmp_path)
        with open(path, "ab") as fh:
            fh.write(b"{trunc")
        with pytest.raises(JournalTailDamageError):
            _resume(tmp_path)
        fd = os.open(path, os.O_RDWR)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)   # must succeed
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)

    def test_53_newline_terminated_malformed_final_line_is_integrity(
            self, tmp_path):
        """
        AH/§20: the SAME bytes, newline-terminated, are NOT recoverable.
        A completed write cannot produce a malformed line.
        """
        path, _ = _with_records(tmp_path)
        with open(path, "ab") as fh:
            fh.write(b'{"checksum":"abc","paylo\n')
        # JournalTailDamageError is a SIBLING of JournalIntegrityError, not
        # a subclass, so this genuinely excludes the recoverable outcome.
        assert not issubclass(JournalTailDamageError, JournalIntegrityError)
        with pytest.raises(JournalIntegrityError, match="malformed JSON"):
            _resume(tmp_path)

    def test_54_valid_json_bad_checksum_at_eof_is_integrity(self, tmp_path):
        """§20: last position confers no leniency."""
        path, _ = _with_records(tmp_path)
        raw = open(path, "rb").read().splitlines(keepends=True)
        env = json.loads(raw[-1])
        env["checksum"] = "1" * 32
        with open(path, "ab") as fh:
            fh.write(canonical_bytes(env) + b"\n")
        with pytest.raises(JournalIntegrityError, match="CHECKSUM MISMATCH"):
            _resume(tmp_path)

    def test_55_middle_corruption_is_integrity(self, tmp_path):
        """
        AI: a well-formed record whose checksum no longer matches, at a
        non-final position. Nothing about it is recoverable, and the
        verified prefix ahead of it buys it nothing.
        """
        path, _ = _with_records(tmp_path)
        raw = open(path, "rb").read().splitlines(keepends=True)
        env = json.loads(raw[1])
        env["checksum"] = "a" * 32
        _replace_line(path, 1, canonical_bytes(env) + b"\n")
        with pytest.raises(JournalIntegrityError, match="CHECKSUM MISMATCH"):
            _resume(tmp_path)

    def test_56_multiple_tail_fragments_is_integrity(self, tmp_path):
        """AJ: two fragments means one of them was completed."""
        path, _ = _with_records(tmp_path)
        with open(path, "ab") as fh:
            fh.write(b"{frag-one\n{frag-two")
        # The FIRST fragment is newline-terminated, so it was completed, so
        # it is not tail damage -- and it is refused before the second one
        # is ever classified.
        with pytest.raises(JournalIntegrityError, match="malformed JSON"):
            _resume(tmp_path)

    def test_57_replay_never_truncates(self, tmp_path):
        """§19: no truncation, automatic or otherwise."""
        path, _ = _with_records(tmp_path)
        with open(path, "ab") as fh:
            fh.write(b"{torn")
        size = os.path.getsize(path)
        with pytest.raises(JournalTailDamageError):
            _resume(tmp_path)
        assert os.path.getsize(path) == size
        src = (_repo_root() / "core" / "mutation_journal_replay.py").read_text()
        for node in ast.walk(ast.parse(src)):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                assert node.func.attr not in ("truncate", "ftruncate", "unlink",
                                              "remove", "rename", "replace")


# ---------------------------------------------------------------------------
# AK-AL: locking
# ---------------------------------------------------------------------------

class TestLocking:

    def test_58_lock_held_elsewhere_refuses(self, tmp_path):
        """AK"""
        path = _header_only(tmp_path)
        holder = os.open(path, os.O_RDWR)
        try:
            fcntl.flock(holder, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with pytest.raises(JournalLockError):
                _resume(tmp_path)
        finally:
            os.close(holder)

    def test_59_lock_continuous_into_resumed_writer(self, tmp_path):
        """
        AL/§8: ownership never lapses. While the resumed writer holds the
        journal, no one else can take the lock -- proving replay handed over
        rather than released and reopened.
        """
        _header_only(tmp_path)
        resumed = _resume(tmp_path)
        try:
            probe = os.open(resumed.writer.path, os.O_RDWR)
            try:
                with pytest.raises(OSError) as exc:
                    fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
                assert exc.value.errno in (errno.EAGAIN, errno.EACCES)
            finally:
                os.close(probe)
        finally:
            resumed.writer.close()

    def test_60_lock_released_after_writer_close(self, tmp_path):
        _header_only(tmp_path)
        resumed = _resume(tmp_path)
        resumed.writer.close()
        fd = os.open(resumed.writer.path, os.O_RDWR)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)

    def test_61_no_reopen_by_path_after_verification(self):
        """
        §8: structurally, adoption receives the fd -- there is no second
        open between verification and use.
        """
        src = (_repo_root() / "core" / "mutation_journal_replay.py").read_text()
        assert "_adopt(" in src
        assert "fd=fd" in src
        opens = [n for n in ast.walk(ast.parse(src))
                 if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                 and n.func.attr == "open"]
        assert len(opens) == 1, "the journal is opened exactly once"


# ---------------------------------------------------------------------------
# AM-AQ: path, identity, permissions
# ---------------------------------------------------------------------------

class TestPathAndIdentity:

    def test_62_parent_symlink_refused_on_reopen(self, tmp_path):
        """AM: the reopen path reuses 3b's descent, not a second opener."""
        _header_only(tmp_path)
        real = tmp_path / "mj"
        moved = tmp_path / "moved"
        real.rename(moved)
        os.symlink(moved, real)
        with pytest.raises(MutationJournalError, match="SYMLINK"):
            _resume(tmp_path)

    def test_63_final_symlink_refused(self, tmp_path):
        """AN"""
        path = _header_only(tmp_path)
        target = tmp_path / "elsewhere.jsonl"
        os.rename(path, target)
        os.symlink(target, path)
        with pytest.raises(JournalReplayError, match="symlink"):
            _resume(tmp_path)

    def test_64_wrong_file_mode_refused(self, tmp_path):
        """AO"""
        path = _header_only(tmp_path)
        os.chmod(path, 0o644)
        with pytest.raises(JournalReplayError, match="mode"):
            _resume(tmp_path)

    def test_65_wrong_directory_mode_refused(self, tmp_path):
        """AP"""
        _header_only(tmp_path)
        os.chmod(tmp_path / "mj" / "paper", 0o755)
        try:
            with pytest.raises(MutationJournalError, match="mode"):
                _resume(tmp_path)
        finally:
            os.chmod(tmp_path / "mj" / "paper", 0o700)

    def test_66_hard_link_refused(self, tmp_path):
        """§27: a second name defeats every path guarantee."""
        path = _header_only(tmp_path)
        os.link(path, str(tmp_path / "second-name.jsonl"))
        with pytest.raises(JournalReplayError, match="hard link"):
            _resume(tmp_path)

    def test_67_missing_journal_refused(self, tmp_path):
        d = tmp_path / "mj" / "paper"
        d.mkdir(parents=True)
        os.chmod(tmp_path / "mj", 0o700)
        os.chmod(d, 0o700)
        with pytest.raises(JournalReplayError, match="no journal exists"):
            _resume(tmp_path)

    def test_68_replaced_file_detected(self, tmp_path, monkeypatch):
        """
        §27: the name is swapped after the fd is opened. The descriptor is
        the authority, and it no longer matches the path.
        """
        path = _header_only(tmp_path)
        real_identity = mjr._verify_file_identity

        def swap_then_verify(fd, dir_fd, filename, journal_path):
            replacement = tmp_path / "replacement.jsonl"
            replacement.write_bytes(b"")
            os.chmod(replacement, 0o600)
            os.rename(replacement, journal_path)
            return real_identity(fd, dir_fd, filename, journal_path)

        monkeypatch.setattr(mjr, "_verify_file_identity", swap_then_verify)
        with pytest.raises(JournalReplayError, match="replaced"):
            _resume(tmp_path)

    def test_69_non_regular_file_refused(self, tmp_path):
        """AQ: a FIFO at the journal path."""
        d = tmp_path / "mj" / "paper"
        d.mkdir(parents=True)
        os.chmod(tmp_path / "mj", 0o700)
        os.chmod(d, 0o700)
        fifo = d / "journal.jsonl"
        os.mkfifo(fifo, 0o600)
        # And refused AS a non-regular file. `flock` on a FIFO fails with
        # ENOTSUP, so a naive ordering would report "another writer owns the
        # journal" -- true refusal, wrong reason, and it would send an
        # operator hunting a process that does not exist.
        with pytest.raises(JournalReplayError, match="not a regular file"):
            _resume(tmp_path)


# ---------------------------------------------------------------------------
# AS-AV: streaming, cleanup, immutability
# ---------------------------------------------------------------------------

class TestStreamingAndCleanup:

    def test_70_reader_is_streaming(self):
        """AS: no whole-file read anywhere in the module."""
        src = (_repo_root() / "core" / "mutation_journal_replay.py").read_text()
        for node in ast.walk(ast.parse(src)):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                assert node.func.attr not in ("readlines", "read_text",
                                              "read_bytes")
        assert "os.pread" in src

    def test_71_large_journal_replays(self, tmp_path):
        """AS: many records, bounded memory, correct sequence throughout."""
        w = _create(tmp_path)
        for i in range(200):
            w.append_prepared(_prepared(2 + i, IntentKind.REBALANCE_LEG,
                                        ordinal=i + 1))
        w.close()
        resumed = _resume(tmp_path)
        try:
            assert len(resumed.result.intents) == 200
            assert resumed.result.last_seq == 201
            assert resumed.result.next_seq == 202
        finally:
            resumed.writer.close()

    def test_72_no_fd_leak_on_repeated_failure(self, tmp_path):
        """§26"""
        path, _ = _with_records(tmp_path)
        raw = open(path, "rb").read().splitlines(keepends=True)
        raw[1] = b'{"bad":1}\n'
        _rewrite(path, raw)

        def open_fds():
            n = 0
            for i in range(3, 256):
                try:
                    os.fstat(i)
                    n += 1
                except OSError:
                    pass
            return n

        before = open_fds()
        for _ in range(25):
            with pytest.raises(JournalIntegrityError, match="envelope"):
                _resume(tmp_path)
        assert open_fds() == before

    def test_73_failed_replay_writes_nothing(self, tmp_path):
        path, _ = _with_records(tmp_path)
        with open(path, "ab") as fh:
            fh.write(b'{"bad":1}\n')
        before = open(path, "rb").read()
        with pytest.raises(JournalIntegrityError, match="envelope"):
            _resume(tmp_path)
        assert open(path, "rb").read() == before

    def test_74_read_failure_raises(self, tmp_path, monkeypatch):
        """AT"""
        _header_only(tmp_path)
        monkeypatch.setattr(os, "pread",
                            lambda fd, n, off: (_ for _ in ()).throw(
                                OSError(errno.EIO, "device failure")))
        # Never mistaken for "the journal ends here".
        with pytest.raises(OSError, match="device failure"):
            _resume(tmp_path)


class TestResultImmutability:

    def test_75_result_types_are_immutable(self, tmp_path):
        """AU"""
        _, ack_id = _with_records(tmp_path)
        resumed = _resume(tmp_path)
        try:
            r = resumed.result
            with pytest.raises(AttributeError):
                r.last_seq = 99                    # type: ignore[misc]
            with pytest.raises(AttributeError):
                r.intents[ack_id].state = JournalState.CLOSED  # type: ignore
        finally:
            resumed.writer.close()

    def test_76_intent_mapping_is_read_only(self, tmp_path):
        _, ack_id = _with_records(tmp_path)
        resumed = _resume(tmp_path)
        try:
            with pytest.raises(TypeError):
                resumed.result.intents["x"] = None      # type: ignore[index]
            with pytest.raises(TypeError):
                del resumed.result.intents[ack_id]      # type: ignore
        finally:
            resumed.writer.close()

    def test_77_derived_sets_are_tuples(self, tmp_path):
        _with_records(tmp_path)
        resumed = _resume(tmp_path)
        try:
            for field in ("reconciliation", "terminal", "acknowledged"):
                assert isinstance(getattr(resumed.result, field), tuple)
        finally:
            resumed.writer.close()


# ---------------------------------------------------------------------------
# AW-AX: no wiring
# ---------------------------------------------------------------------------

class TestNoWiring:

    def test_78_no_broker_import(self):
        """AW"""
        src = (_repo_root() / "core" / "mutation_journal_replay.py").read_text()
        imported = set()
        for node in ast.walk(ast.parse(src)):
            if isinstance(node, ast.Import):
                imported.update(a.name.split(".")[0] for a in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
        assert "alpaca" not in imported
        assert "requests" not in imported
        assert "httpx" not in imported
        called = {n.func.attr for n in ast.walk(ast.parse(src))
                  if isinstance(n, ast.Call)
                  and isinstance(n.func, ast.Attribute)}
        for forbidden in ("submit_order", "get_order_by_client_id",
                          "get_order_by_id", "cancel_order_by_id",
                          "replace_order_by_id"):
            assert forbidden not in called, forbidden

    def test_79_only_the_session_module_imports_replay(self):
        """
        AX, with the boundary moved deliberately.

        The journal session bootstrap selects between `create` and
        `resume_journal`, so it MUST import this module. It is itself
        unwired -- `test_79b` asserts that -- so the layer still terminates
        in something nothing consumes.
        """
        core = _repo_root() / "core"
        importers = []
        for path in sorted(core.glob("*.py")):
            if path.name == "mutation_journal_replay.py":
                continue
            for node in ast.walk(ast.parse(path.read_text())):
                mod = None
                if isinstance(node, ast.ImportFrom) and node.module:
                    mod = node.module
                elif isinstance(node, ast.Import):
                    mod = node.names[0].name
                if mod and "mutation_journal_replay" in mod:
                    importers.append(path.name)
        assert importers == ["mutation_journal_session.py"], importers

    def test_79b_the_session_module_is_a_leaf(self):
        """
        The permitted importer must have no consumers of its own, or
        `test_79`'s allowance becomes a route into replay from anywhere.
        """
        core = _repo_root() / "core"
        consumers = []
        for path in sorted(core.glob("*.py")):
            if path.name == "mutation_journal_session.py":
                continue
            for node in ast.walk(ast.parse(path.read_text())):
                mod = None
                if isinstance(node, ast.ImportFrom) and node.module:
                    mod = node.module
                elif isinstance(node, ast.Import):
                    mod = node.names[0].name
                if mod and "mutation_journal_session" in mod:
                    consumers.append(path.name)
        # F17-5: exactly three consumers, all deliberate and all unwired --
        # the executor takes the TYPE only, the submission boundary appends
        # through it, and the replay gate only READS `session.replay`.
        # Pinning the exact list keeps a fourth from arriving unnoticed.
        # THE COMPOSITION ROOT IS A FOURTH, DELIBERATE CONSUMER once it
        # exists: it imports the session module to name `JournalSession`
        # for its own exact-type provenance check. Admitted conditionally,
        # through the same authority `test_55` uses, so this census still
        # pins the three-consumer leaf shape while the root is absent.
        # THE CANCELLATION BOUNDARY IS THE NEXT NAMED CONSUMER. It imports
        # the session module for the same reason the submission boundary
        # does -- it appends durable records through the writer that
        # session carries -- and it is likewise unwired, with zero
        # production callers of its own. It imports `core.mutation_journal`
        # NOT AT ALL: `JournalMode` comes from the record module precisely
        # so this addition cannot become a route into the writer module.
        expected = ["cancel_boundary.py",
                    "mutation_replay_gate.py",
                    "order_executor.py",
                    "submission_boundary.py"]
        if tw.composition_root_exists():
            expected.append(tw.COMPOSITION_ROOT)
        # THE PROVISIONING MODULE IS A FIFTH, DELIBERATE CONSUMER once it
        # exists: creating the first journal is its purpose, so it must
        # import the session factory. Admitted through the same authority,
        # so this census still pins the exact leaf shape either side of it.
        if tw.provisioning_module_exists():
            expected.append(tw.PROVISIONING_MODULE)
        if tw.bootstrap_module_exists():
            expected.append(tw.BOOTSTRAP_MODULE)
        # CIRCUIT-BREAKER L2-C ADDS `liquidation_permit`. It imports the
        # session module only to require `type(session) is JournalSession`
        # on the session it reads FROM its owning runtime, and it only READS
        # the writer (mode, fingerprint, accepted_risk_trip) -- never appends
        # or closes, pinned in tests/test_liquidation_permit.py. It imports
        # `core.mutation_journal` not at all. Unconditional: it exists.
        expected.append("liquidation_permit.py")
        # CIRCUIT-BREAKER L2-D2B ADDS `liquidation_boundary`, on the same
        # terms as `liquidation_permit`: an exact-type check on the session
        # it reads FROM its owning runtime. Unlike the authoriser it DOES
        # append -- through exactly the two liquidation atomic APIs, pinned
        # in tests/test_journal_sequence_concurrency.py.
        expected.append("liquidation_boundary.py")
        # F17 ADDS `submission_observation_recorder`: an exact-type check on
        # the session it BORROWS, plus `JournalOrigin`. It never opens,
        # creates or closes one, and its only importer is the observation
        # command (pinned in tests/test_mutation_journal.py::test_75c).
        expected.append("submission_observation_recorder.py")
        # F17 OBSERVATION COMMAND (invocation contract REVISION 1, C6): the
        # explicitly invoked PAPER command opens the EXISTING journal with
        # `allow_create=False` for one recorder pass and closes it. Nothing
        # imports the command.
        expected.append("submission_observation_command.py")
        # F17 S1 Stage 1: the check-only determination pass (borrows the
        # session) and its command (opens the EXISTING journal creation-free).
        expected.append("submission_determination.py")
        expected.append("submission_determination_command.py")
        assert consumers == sorted(expected), consumers

    def test_80_order_executor_untouched(self):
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
        for forbidden in ("resume_journal", "ReplayResult",
                          "IntentReplayState", ".replay"):
            assert forbidden not in src, forbidden

    def test_81_no_reconciler_or_symbol_lock(self):
        core = _repo_root() / "core"
        assert not (core / "order_reconciler.py").exists()
        assert not (core / "symbol_lock.py").exists()


# ---------------------------------------------------------------------------
# Sensitivity controls
# ---------------------------------------------------------------------------

class TestSensitivityControls:
    """
    Each control proves a gate is REACHABLE. Three of the last four F17
    steps shipped a gate whose test would have passed with the gate removed;
    these exist so that cannot happen quietly again.
    """

    def test_82_checksum_gate_is_reachable(self, tmp_path, monkeypatch):
        """
        A: the digest comparison, and nothing else, is what refuses a
        tampered record.

        The mutant lies about ONE payload's digest and tells the truth about
        every other, so the journal differs from a clean one in exactly the
        checksum comparison for the corrupted line. It then replays cleanly
        -- which is what test_29 would have reported as a pass had the
        comparison never been written.
        """
        path, _ = _with_records(tmp_path)
        raw = open(path, "rb").read().splitlines(keepends=True)
        env = json.loads(raw[1])
        target = env["payload"]
        env["checksum"] = "0" * 32
        _replace_line(path, 1, canonical_bytes(env) + b"\n")
        with pytest.raises(JournalIntegrityError, match="CHECKSUM MISMATCH"):
            _resume(tmp_path)

        monkeypatch.setattr(
            mjr, "payload_checksum",
            lambda p: "0" * 32 if p == target else payload_checksum(p))
        resumed = _resume(tmp_path)
        try:
            assert resumed.result.last_seq == 4
        finally:
            resumed.writer.close()

    def test_83_duplicate_key_gate_is_reachable(self):
        """B"""
        with pytest.raises(JournalIntegrityError, match="duplicate JSON key"):
            mjr._strict_json_object('{"a":1,"a":2}', "probe")
        assert json.loads('{"a":1,"a":2}') == {"a": 2}      # the default

    def test_84_sequence_gate_is_reachable(self, tmp_path, monkeypatch):
        """
        C: with `_verify_sequence` reduced to "return whatever the record
        claims" -- the check removed, nothing else changed -- a journal with
        a 4-record gap replays without complaint.
        """
        path, _ = _with_records(tmp_path)
        raw = open(path, "rb").read().splitlines(keepends=True)
        payload = json.loads(raw[2])["payload"]
        payload["seq"] = 99
        _replace_line(path, 2, _reframe(payload))
        with pytest.raises(JournalIntegrityError, match="SEQUENCE BREAK"):
            _resume(tmp_path)

        monkeypatch.setattr(mjr, "_verify_sequence",
                            lambda payload, expected, offset: payload["seq"])
        resumed = _resume(tmp_path)
        try:
            assert resumed.result.last_seq == 4   # the gap went unnoticed
        finally:
            resumed.writer.close()

    def test_85_environment_gate_is_reachable(self, tmp_path, monkeypatch):
        """D"""
        _header_only(tmp_path)
        with pytest.raises(JournalEnvironmentError):
            _resume(tmp_path, account=ACCOUNT_B)
        monkeypatch.setattr(mjr, "account_fingerprint",
                            lambda mode, acct: account_fingerprint(
                                mode, ACCOUNT_A))
        resumed = _resume(tmp_path, account=ACCOUNT_B)      # now accepted
        resumed.writer.close()

    def test_86_transition_legality_gate_is_reachable(self, tmp_path):
        """
        E: two journals identical but for the EDGE. AMBIGUOUS ->
        ACKNOWLEDGED is legal and replays; AMBIGUOUS -> REJECTED is not and
        is refused. Legality is therefore the discriminator, not the record
        shape, the key set, or the checksum -- all of which are the same.
        """
        from core.mutation_journal_record import LEGAL_TRANSITIONS

        def build(where, final_state):
            w = MutationJournalWriter.create(
                mode=JournalMode.PAPER, account_id=ACCOUNT_A,
                base=str(where), path=_path(where))
            rec = _prepared(2)
            w.append_prepared(rec)
            w.append_transition(new_transition_record(
                client_order_id=rec.client_order_id, seq=3,
                prev_state=JournalState.PREPARED,
                state=JournalState.AMBIGUOUS, transition_at=T0))
            w.close()
            payload = {
                "journal_schema": 1, "record_type": "transition",
                "client_order_id": rec.client_order_id, "seq": 4,
                "prev_state": "ambiguous", "state": final_state.value,
                "transition_at": T0.isoformat(),
                "broker_order_id": "b" if final_state is
                JournalState.ACKNOWLEDGED else None,
                "last_observation": None,
            }
            with open(_path(where), "ab") as fh:
                fh.write(_reframe(payload))

        legal_dir = tmp_path / "legal"
        legal_dir.mkdir()
        assert JournalState.ACKNOWLEDGED in \
            LEGAL_TRANSITIONS[JournalState.AMBIGUOUS]
        build(legal_dir, JournalState.ACKNOWLEDGED)
        resumed = resume_journal(mode=JournalMode.PAPER, account_id=ACCOUNT_A,
                                 base=str(legal_dir), path=_path(legal_dir))
        resumed.writer.close()

        illegal_dir = tmp_path / "illegal"
        illegal_dir.mkdir()
        assert JournalState.REJECTED not in \
            LEGAL_TRANSITIONS[JournalState.AMBIGUOUS]
        build(illegal_dir, JournalState.REJECTED)
        with pytest.raises(JournalIntegrityError, match="illegal"):
            resume_journal(mode=JournalMode.PAPER, account_id=ACCOUNT_A,
                           base=str(illegal_dir), path=_path(illegal_dir))

    def test_87_prepared_never_grants_permission(self, tmp_path):
        """
        F: behavioural, not textual. A replayed PREPARED lands in
        `reconciliation` and nowhere that could read as permission.
        """
        w = _create(tmp_path)
        rec = _prepared(2)
        w.append_prepared(rec)
        w.close()
        resumed = _resume(tmp_path)
        try:
            r = resumed.result
            assert r.reconciliation == (rec.client_order_id,)
            assert r.terminal == () and r.acknowledged == ()
        finally:
            resumed.writer.close()

    def test_88_absent_state_not_terminal_after_replay(self, tmp_path):
        """
        G: non-terminal is only meaningful if something can still leave it.
        A single 404 is broker testimony, not proof of non-existence, so the
        upward edge to ACKNOWLEDGED must exist and replay must place the
        intent in `reconciliation`.
        """
        from core.mutation_journal_record import (
            LEGAL_TRANSITIONS, RECONCILIATION_STATES, TERMINAL_STATES)
        absent = JournalState.LOOKUP_REPORTED_ABSENT
        assert absent not in TERMINAL_STATES
        assert absent in RECONCILIATION_STATES
        assert JournalState.ACKNOWLEDGED in LEGAL_TRANSITIONS[absent]

    def test_89_lock_continuity_is_observable(self, tmp_path):
        """
        H: if replay released the lock before handing over, this probe
        would succeed while the writer believed it owned the journal.
        """
        _header_only(tmp_path)
        resumed = _resume(tmp_path)
        try:
            fd = os.open(resumed.writer.path, os.O_RDWR)
            try:
                with pytest.raises(OSError):
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            finally:
                os.close(fd)
        finally:
            resumed.writer.close()

    def test_90_parent_symlink_gate_is_reachable(self, tmp_path):
        """I"""
        _header_only(tmp_path)
        real = tmp_path / "mj"
        moved = tmp_path / "moved"
        real.rename(moved)
        os.symlink(moved, real)
        with pytest.raises(MutationJournalError, match="SYMLINK"):
            _resume(tmp_path)

    def test_91_malformed_terminated_tail_is_not_recoverable(self, tmp_path):
        """
        J: the discriminator is the NEWLINE, and nothing else. Same bytes,
        one with and one without.
        """
        fragment = b'{"checksum":"abc","paylo'
        a = tmp_path / "a"
        a.mkdir()
        path_a, _ = _with_records(a)
        with open(path_a, "ab") as fh:
            fh.write(fragment)
        with pytest.raises(JournalTailDamageError):
            _resume(a)

        b = tmp_path / "b"
        b.mkdir()
        path_b, _ = _with_records(b)
        with open(path_b, "ab") as fh:
            fh.write(fragment + b"\n")
        with pytest.raises(JournalIntegrityError):
            _resume(b)

    def test_92_caller_cannot_supply_next_seq(self):
        """K"""
        import inspect
        params = set(inspect.signature(resume_journal).parameters)
        assert "next_seq" not in params
        assert "seq" not in params
        public = {n for n in dir(MutationJournalWriter) if not n.startswith("_")}
        assert "_adopt" not in public

    def test_93_duplicate_prepared_is_not_collapsed(self, tmp_path):
        """L: behavioural -- two physical PREPAREDs never become one."""
        path = _header_only(tmp_path)
        from core.mutation_journal_record import serialize_prepared
        with open(path, "ab") as fh:
            fh.write(_reframe(serialize_prepared(_prepared(2))))
            fh.write(_reframe(serialize_prepared(_prepared(3))))
        with pytest.raises(JournalIntegrityError, match="DUPLICATE PREPARED"):
            _resume(tmp_path)


# ---------------------------------------------------------------------------
# Read-window stability -- F17-3c review correction 2
# ---------------------------------------------------------------------------

def _noncooperating_write(path, data, *, truncate=False):
    """
    Write to the journal through a descriptor that NEVER takes the lock.

    This is what makes the scenario real rather than theoretical: `flock` is
    advisory, so a process that simply does not ask is not refused. No
    subprocess is needed for that -- the lock is held per open-file
    description, so a second descriptor here ignores it exactly as another
    process would.
    """
    fd = os.open(path, os.O_RDWR)
    try:
        if truncate:
            os.ftruncate(fd, 0)
        os.lseek(fd, 0, os.SEEK_END if not truncate else os.SEEK_SET)
        os.write(fd, data)
    finally:
        os.close(fd)


def _gate_replay_at(monkeypatch, line_index, action):
    """
    Run *action* between two reads, deterministically.

    No sleeps and no threads: the physical reader is a generator, so pausing
    replay is just not asking it for the next line yet. `action` runs after
    `line_index` lines have been handed to the verifier and before the next
    `pread` is issued.
    """
    real = mjr._iter_physical_lines

    def gated(fd):
        for i, item in enumerate(real(fd)):
            if i == line_index:
                action()
            yield item

    monkeypatch.setattr(mjr, "_iter_physical_lines", gated)


def _long_journal(tmp_path, n=40):
    """A genuine 3b journal with enough records to truncate meaningfully."""
    w = _create(tmp_path)
    for i in range(n):
        w.append_prepared(_prepared(2 + i, IntentKind.REBALANCE_LEG,
                                    ordinal=i + 1))
    w.close()
    return _path(tmp_path)


class TestReadWindowStability:
    """
    The journal's length must not move while replay is reading it.

    Review demonstrated the failure this closes: a 41-record journal
    truncated mid-replay was accepted as a complete 10-record journal and a
    writer was adopted at the shortened sequence, discarding thirty-one
    records and every reconciliation obligation they carried.
    """

    def test_94_baseline_long_journal_replays(self, tmp_path):
        """Positive control: untouched, the same fixture replays cleanly."""
        _long_journal(tmp_path, 40)
        resumed = _resume(tmp_path)
        try:
            assert resumed.result.last_seq == 41
            assert len(resumed.result.intents) == 40
        finally:
            resumed.writer.close()

    def test_95_truncation_during_replay_refused(self, tmp_path, monkeypatch):
        """
        §8: the exact reproduction from review, now fail-closed.
        """
        path = _long_journal(tmp_path, 40)
        keep = b"".join(open(path, "rb").read().splitlines(keepends=True)[:10])

        def truncate():
            _noncooperating_write(path, keep, truncate=True)

        _gate_replay_at(monkeypatch, 3, truncate)
        with pytest.raises(JournalIntegrityError,
                           match="FILE SIZE CHANGED DURING REPLAY") as exc:
            _resume(tmp_path)
        assert "shrank" in str(exc.value)

        # No writer of any kind escaped, and no usable sequence was exposed.
        assert not hasattr(exc.value, "writer")
        assert not hasattr(exc.value, "next_seq")
        assert not isinstance(exc.value, JournalTailDamageError)

        # The file is exactly as the outside process left it: replay neither
        # restored it nor finished the truncation.
        assert open(path, "rb").read() == keep

        # And the lock and descriptor were released.
        fd = os.open(path, os.O_RDWR)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)

    def test_96_truncation_to_zero_during_replay_refused(self, tmp_path,
                                                         monkeypatch):
        """
        Reported as a size change, NOT as "the journal is empty".

        A concurrent truncation can imitate every benign shape -- empty
        file, missing header, torn tail -- so the size check is placed
        before any of them is diagnosed.
        """
        path = _long_journal(tmp_path, 20)
        _gate_replay_at(monkeypatch, 2,
                        lambda: _noncooperating_write(path, b"", truncate=True))
        with pytest.raises(JournalIntegrityError,
                           match="FILE SIZE CHANGED DURING REPLAY"):
            _resume(tmp_path)

    def test_97_growth_during_replay_refused(self, tmp_path, monkeypatch):
        """
        §9: symmetric. A journal that GREW under an exclusive lock is
        refused too, even though the appended record is perfectly valid --
        which is the point, because a valid record from an unknown writer is
        worse news than a corrupt one, not better.
        """
        from core.mutation_journal_record import serialize_prepared

        path = _long_journal(tmp_path, 40)
        extra = _reframe(serialize_prepared(
            _prepared(42, IntentKind.MARKET)))

        def grow():
            _noncooperating_write(path, extra)

        _gate_replay_at(monkeypatch, 3, grow)
        with pytest.raises(JournalIntegrityError,
                           match="FILE SIZE CHANGED DURING REPLAY") as exc:
            _resume(tmp_path)
        assert "grew" in str(exc.value)

    def test_98_growth_after_the_read_pass_refused(self, tmp_path,
                                                   monkeypatch):
        """
        The check runs again immediately before adoption, so a change that
        lands after the last read is still caught.

        ANCHORED ON `ReplayResult` CONSTRUCTION, which is the window between
        the post-read size check and adoption. It previously hooked
        `_replay_payloads`, a private helper the streaming fold replaced;
        the property under test -- gate B, not gate A -- is unchanged, and
        the assertion still pins "before writer adoption" so a mutation that
        collapsed the two gates would fail here.
        """
        from core.mutation_journal_record import serialize_prepared

        path = _long_journal(tmp_path, 5)
        extra = _reframe(serialize_prepared(_prepared(7, IntentKind.MARKET)))
        real = mjr.ReplayResult

        def spy(*args, **kwargs):
            out = real(*args, **kwargs)
            _noncooperating_write(path, extra)   # after every read, pre-adopt
            return out

        monkeypatch.setattr(mjr, "ReplayResult", spy)
        with pytest.raises(JournalIntegrityError,
                           match="before writer adoption"):
            _resume(tmp_path)

    def test_99_size_gate_is_symmetric_and_reported_precisely(self, tmp_path):
        """The helper itself, both directions, on a real locked descriptor."""
        path = _header_only(tmp_path)
        fd = os.open(path, os.O_RDWR)
        try:
            size = os.fstat(fd).st_size
            mjr._require_stable_size(fd, size, path, "probe")   # no raise
            with pytest.raises(JournalIntegrityError, match="grew"):
                mjr._require_stable_size(fd, size - 1, path, "probe")
            with pytest.raises(JournalIntegrityError, match="shrank"):
                mjr._require_stable_size(fd, size + 1, path, "probe")
        finally:
            os.close(fd)

    def test_100_size_gate_sensitivity_control(self, tmp_path, monkeypatch):
        """
        §10, behavioural: with the gate neutered -- and nothing else changed
        -- the truncated journal is ACCEPTED at the shortened sequence, which
        is precisely the review finding this correction closes.
        """
        path = _long_journal(tmp_path, 40)
        keep = b"".join(open(path, "rb").read().splitlines(keepends=True)[:10])

        monkeypatch.setattr(mjr, "_require_stable_size",
                            lambda fd, expected, path, when: None)
        _gate_replay_at(monkeypatch, 3,
                        lambda: _noncooperating_write(path, keep,
                                                      truncate=True))
        resumed = _resume(tmp_path)
        try:
            # The old, dangerous behaviour, reproduced on demand.
            assert resumed.result.last_seq == 10
            assert len(resumed.result.intents) == 9
            assert resumed.writer.next_seq == 11
        finally:
            resumed.writer.close()

    def test_101_stable_torn_tail_is_still_tail_damage(self, tmp_path):
        """
        §11: the new gate must not swallow the torn-tail contract. This
        journal is stable from open to close and ends in a fragment, so it
        is still classified as recoverable-shape damage.
        """
        path, _ = _with_records(tmp_path)
        with open(path, "ab") as fh:
            fh.write(b'{"checksum":"abc","paylo')
        with pytest.raises(JournalTailDamageError) as exc:
            _resume(tmp_path)
        assert exc.value.damage.byte_count == 24
        assert exc.value.verified.last_seq == 4

    def test_102_torn_tail_created_during_replay_is_integrity(self, tmp_path,
                                                              monkeypatch):
        """
        §11's discriminator: the SAME final shape, arrived at two ways.

        A fragment that was already there when replay started is tail
        damage; a fragment that appeared while replay was reading is a live
        unknown writer, and that is an integrity refusal.
        """
        path = _long_journal(tmp_path, 10)
        _gate_replay_at(monkeypatch, 2,
                        lambda: _noncooperating_write(path, b'{"checksum":"a'))
        with pytest.raises(JournalIntegrityError,
                           match="FILE SIZE CHANGED DURING REPLAY") as exc:
            _resume(tmp_path)
        assert not isinstance(exc.value, JournalTailDamageError)

    def test_103_no_repair_retry_or_truncate_on_size_change(self, tmp_path,
                                                            monkeypatch):
        """Refusing once is the whole behaviour: no second attempt."""
        path = _long_journal(tmp_path, 20)
        keep = b"".join(open(path, "rb").read().splitlines(keepends=True)[:6])
        calls = []
        real = mjr._iter_physical_lines

        def gated(fd):
            calls.append(1)
            for i, item in enumerate(real(fd)):
                if i == 2:
                    _noncooperating_write(path, keep, truncate=True)
                yield item

        monkeypatch.setattr(mjr, "_iter_physical_lines", gated)
        with pytest.raises(JournalIntegrityError):
            _resume(tmp_path)
        assert len(calls) == 1, "replay must not retry itself"
        assert open(path, "rb").read() == keep


# ---------------------------------------------------------------------------
# Exception family -- F17-3c review correction 1
# ---------------------------------------------------------------------------

class TestSemanticExceptionFamily:
    """
    Corruption from the record and identity layers must arrive as this
    module's own exception type.

    Review reproduced the escape: F17-3a's deserializers rebuild the intent
    identity through F17-2, so a corrupt `trade_id` or an out-of-range
    `ordinal` raised `OrderIntentError` -- a `ValueError` subclass sharing no
    base with `JournalReplayError`. A caller wrapping `resume_journal` in the
    documented family got an unhandled exception on the startup path.
    """

    @staticmethod
    def _journal_with(tmp_path, mutate):
        from core.mutation_journal_record import serialize_prepared
        path = _header_only(tmp_path)
        payload = serialize_prepared(_prepared(2))
        mutate(payload)
        with open(path, "ab") as fh:
            fh.write(_reframe(payload))
        return path

    @pytest.mark.parametrize("field,value,label", [
        ("trade_id", "not-a-uuid", "malformed trade_id"),
        ("trade_id", TRADE_A.upper(), "non-canonical trade_id"),
        ("trade_id", "", "empty trade_id"),
        ("trade_id", "0" * 40, "wrong-length trade_id"),
        ("ordinal", 10 ** 20, "ordinal overflow"),
        ("ordinal", 1_000_000, "ordinal above MAX_ORDINAL"),
        ("ordinal", 0, "ordinal below range"),
        ("kind", "entry", "invalid intent kind"),
        ("kind", "zz", "unknown intent kind"),
        ("qty", -5.0, "numeric semantic corruption"),
        ("symbol", "", "empty symbol"),
    ])
    def test_104_semantic_corruption_stays_in_the_family(
            self, tmp_path, field, value, label):
        self._journal_with(tmp_path, lambda p: p.__setitem__(field, value))
        with pytest.raises(JournalIntegrityError, match="not a valid F17-3a"):
            _resume(tmp_path)

    def test_105_illegal_transition_stays_in_the_family(self, tmp_path):
        w = _create(tmp_path)
        rec = _prepared(2)
        w.append_prepared(rec)
        w.append_transition(new_transition_record(
            client_order_id=rec.client_order_id, seq=3,
            prev_state=JournalState.PREPARED, state=JournalState.REJECTED,
            transition_at=T0))
        w.close()
        payload = {
            "journal_schema": 1, "record_type": "transition",
            "client_order_id": rec.client_order_id, "seq": 4,
            "prev_state": "rejected", "state": "acknowledged",
            "transition_at": T0.isoformat(), "broker_order_id": "b",
            "last_observation": None,
        }
        with open(_path(tmp_path), "ab") as fh:
            fh.write(_reframe(payload))
        with pytest.raises(JournalIntegrityError, match="REJECTED is terminal"):
            _resume(tmp_path)

    def test_106_no_raw_value_error_escapes(self, tmp_path):
        """
        Swept across every field of a PREPARED payload with a range of
        hostile values: nothing may leave as a bare ValueError.
        """
        from core.mutation_journal_record import serialize_prepared
        good = serialize_prepared(_prepared(2))
        hostile = ["", "x", 0, -1, 1.5, True, None, [], {}, "0" * 40,
                   TRADE_A.upper(), "not-a-uuid", 10 ** 20, "rt9-x-en-1"]
        escapes = []
        for field in good:
            if field in ("record_type", "seq", "journal_schema"):
                continue
            for bad in hostile:
                d = tmp_path / ("%s_%s" % (field, abs(hash(repr(bad)))))
                d.mkdir()
                self._journal_with(d, lambda p: p.__setitem__(field, bad))
                try:
                    resumed = resume_journal(
                        mode=JournalMode.PAPER, account_id=ACCOUNT_A,
                        base=str(d), path=_path(d))
                    resumed.writer.close()
                except MutationJournalError:
                    pass                       # the documented root
                except Exception as exc:       # noqa: BLE001 - that is the test
                    escapes.append((field, bad, type(exc).__name__))
        assert escapes == [], escapes

    def test_107_semantic_families_are_named_not_blanket(self):
        """
        The wrapper must name the families it translates. Catching
        `Exception` would relabel this module's OWN bugs -- a TypeError in
        replay logic -- as corruption in the operator's journal.
        """
        from core.mutation_journal_record import JournalRecordError
        from core.order_intent import OrderIntentError
        assert mjr._SEMANTIC_ERRORS == (JournalRecordError, OrderIntentError)
        for exc_type in mjr._SEMANTIC_ERRORS:
            assert issubclass(exc_type, ValueError)
            assert not issubclass(exc_type, JournalReplayError)

        src = (_repo_root() / "core" / "mutation_journal_replay.py").read_text()
        handlers = [h for node in ast.walk(ast.parse(src))
                    if isinstance(node, ast.Try) for h in node.handlers]
        caught = set()
        for h in handlers:
            for name in (h.type.elts if isinstance(h.type, ast.Tuple)
                         else [h.type]):
                caught.add(getattr(name, "id", None)
                           or getattr(name, "attr", None))
        assert "Exception" not in caught
        assert "BaseException" not in caught

    def test_108_mutation_journal_error_is_the_one_root(self, tmp_path):
        """
        The documented catch point, asserted on the hierarchy rather than
        on the docstring.
        """
        for cls in (JournalReplayError, JournalIntegrityError,
                    JournalEnvironmentError, JournalTailDamageError,
                    JournalLockError):
            assert issubclass(cls, MutationJournalError), cls.__name__
        # ...and the two that are NOT under JournalReplayError, which is why
        # the contract names the root and not that class.
        assert not issubclass(JournalLockError, JournalReplayError)
        _header_only(tmp_path)
        real = tmp_path / "mj"
        moved = tmp_path / "moved"
        real.rename(moved)
        os.symlink(moved, real)
        with pytest.raises(MutationJournalError, match="SYMLINK") as exc:
            _resume(tmp_path)
        assert not isinstance(exc.value, JournalReplayError)


# ---------------------------------------------------------------------------
# JournalNotFoundError -- the narrow absence signal
# ---------------------------------------------------------------------------

class TestNotFoundTypeSeparation:
    """
    `JournalNotFoundError` must mean FILE ABSENCE and nothing else.

    It is the only replay outcome from which a caller may reach journal
    CREATION, so every condition that shares its base class must be proven
    NOT to raise it. Before it existed, absence was a plain
    `JournalReplayError` -- identical by type to nine other refusals, and to
    three more through subclassing.
    """

    def test_109_absent_journal_raises_the_narrow_type(self, tmp_path):
        d = tmp_path / "mj" / "paper"
        d.mkdir(parents=True)
        os.chmod(tmp_path / "mj", 0o700)
        os.chmod(d, 0o700)
        with pytest.raises(mjr.JournalNotFoundError,
                           match="no journal exists") as exc:
            _resume(tmp_path)
        assert type(exc.value) is mjr.JournalNotFoundError

    def test_110_absent_with_no_directories_at_all(self, tmp_path):
        """The descent creates the components, then absence is reported."""
        with pytest.raises(mjr.JournalNotFoundError, match="no journal exists"):
            _resume(tmp_path)

    def test_111_hierarchy_is_unchanged(self):
        """
        Subclassing `JournalReplayError` keeps `MutationJournalError` the
        single documented root, so no existing caller changes behaviour.
        """
        assert issubclass(mjr.JournalNotFoundError, JournalReplayError)
        assert issubclass(mjr.JournalNotFoundError, MutationJournalError)
        for other in (JournalIntegrityError, JournalEnvironmentError,
                      JournalTailDamageError):
            assert not issubclass(mjr.JournalNotFoundError, other)
            assert not issubclass(other, mjr.JournalNotFoundError)
        assert "JournalNotFoundError" in mjr.__all__

    def test_112_raised_at_exactly_one_site(self):
        """A second translation cannot be added quietly."""
        src = (_repo_root() / "core" / "mutation_journal_replay.py").read_text()
        sites = [n.lineno for n in ast.walk(ast.parse(src))
                 if isinstance(n, ast.Raise) and isinstance(n.exc, ast.Call)
                 and getattr(n.exc.func, "id", None) == "JournalNotFoundError"]
        assert len(sites) == 1, sites

    def test_113_not_raised_for_an_empty_existing_journal(self, tmp_path):
        d = tmp_path / "mj" / "paper"
        d.mkdir(parents=True)
        os.chmod(tmp_path / "mj", 0o700)
        os.chmod(d, 0o700)
        p = d / "journal.jsonl"
        p.write_bytes(b"")
        os.chmod(p, 0o600)
        with pytest.raises(JournalIntegrityError, match="is empty") as exc:
            _resume(tmp_path)
        assert not isinstance(exc.value, mjr.JournalNotFoundError)

    @pytest.mark.parametrize("label,exc_type,match", [
        ("wrong file mode", JournalReplayError, "mode"),
        ("final symlink", JournalReplayError, "symlink"),
        ("hard link", JournalReplayError, "hard link"),
        ("fifo", JournalReplayError, "not a regular file"),
        ("wrong account", JournalEnvironmentError, "different account"),
        ("torn tail", JournalTailDamageError, "incomplete record"),
        ("corrupt checksum", JournalIntegrityError, "CHECKSUM MISMATCH"),
        ("corrupt header", JournalIntegrityError, "header has keys"),
        ("bad mode argument", JournalReplayError, "JournalMode member"),
        ("lock conflict", JournalLockError, "already owns"),
        ("directory permission", MutationJournalError, "could not open"),
    ])
    def test_114_not_raised_for_any_other_condition(self, tmp_path, label,
                                                    exc_type, match):
        """
        Every condition that would be catastrophic to read as absence. Each
        asserts BOTH the intended type and that it is not the narrow one.
        """
        held = []
        restore = []
        account = ACCOUNT_A
        mode = JournalMode.PAPER

        if label == "wrong file mode":
            os.chmod(_header_only(tmp_path), 0o644)
        elif label == "final symlink":
            path = _header_only(tmp_path)
            target = tmp_path / "elsewhere.jsonl"
            os.rename(path, target)
            os.symlink(target, path)
        elif label == "hard link":
            os.link(_header_only(tmp_path), str(tmp_path / "second.jsonl"))
        elif label == "fifo":
            d = tmp_path / "mj" / "paper"
            d.mkdir(parents=True)
            os.chmod(tmp_path / "mj", 0o700)
            os.chmod(d, 0o700)
            os.mkfifo(d / "journal.jsonl", 0o600)
        elif label == "wrong account":
            _header_only(tmp_path)
            account = ACCOUNT_B
        elif label == "torn tail":
            path, _ = _with_records(tmp_path)
            with open(path, "ab") as fh:
                fh.write(b"{torn")
        elif label == "corrupt checksum":
            path, _ = _with_records(tmp_path)
            raw = open(path, "rb").read().splitlines(keepends=True)
            env = json.loads(raw[1])
            env["checksum"] = "a" * 32
            _replace_line(path, 1, canonical_bytes(env) + b"\n")
        elif label == "corrupt header":
            path = _header_only(tmp_path)
            header = json.loads(open(path, "rb").read().splitlines()[0])["payload"]
            _replace_line(path, 0, _reframe(dict(header, extra="x")))
        elif label == "bad mode argument":
            _header_only(tmp_path)
            mode = "paper"
        elif label == "lock conflict":
            path = _header_only(tmp_path)
            fd = os.open(path, os.O_RDWR)
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            held.append(fd)
        elif label == "directory permission":
            _header_only(tmp_path)
            d = tmp_path / "mj" / "paper"
            os.chmod(d, 0o000)
            restore.append(d)

        try:
            with pytest.raises(exc_type, match=match) as exc:
                resume_journal(mode=mode, account_id=account,
                               base=str(tmp_path), path=_path(tmp_path))
            assert not isinstance(exc.value, mjr.JournalNotFoundError), (
                "%s must never be reported as journal absence" % label)
        finally:
            for fd in held:
                os.close(fd)
            for d in restore:
                os.chmod(d, 0o700)

    def test_115_file_removed_after_open_is_not_absence(self, tmp_path,
                                                        monkeypatch):
        """
        A journal unlinked after it was opened is a live mutation under us,
        not absence. It must not become creation authority.

        The `st_nlink` check catches it first -- the open descriptor now
        refers to an inode with ZERO names -- which is a stricter refusal
        than the stat-by-name comparison would give, and arrives earlier.
        Either way the type is not absence, which is the property under
        test.
        """
        path = _header_only(tmp_path)
        real_identity = mjr._verify_file_identity

        def remove_then_verify(fd, dir_fd, filename, journal_path):
            os.unlink(journal_path)
            return real_identity(fd, dir_fd, filename, journal_path)

        monkeypatch.setattr(mjr, "_verify_file_identity", remove_then_verify)
        with pytest.raises(JournalReplayError, match="has 0 hard links") as exc:
            _resume(tmp_path)
        assert not isinstance(exc.value, mjr.JournalNotFoundError)

    def test_116_open_failure_other_than_enoent_is_not_absence(
            self, tmp_path, monkeypatch):
        """
        EACCES, EPERM, EMFILE: "could not inspect" is never "does not
        exist". Injected at the syscall so the errno is exact.
        """
        _header_only(tmp_path)
        real_open = os.open

        def refusing_open(name, flags, *a, **kw):
            if isinstance(name, str) and name.endswith("journal.jsonl"):
                raise OSError(errno.EACCES, "permission denied")
            return real_open(name, flags, *a, **kw)

        monkeypatch.setattr(os, "open", refusing_open)
        with pytest.raises(JournalReplayError, match="could not open") as exc:
            _resume(tmp_path)
        assert not isinstance(exc.value, mjr.JournalNotFoundError)


# ---------------------------------------------------------------------------
# Streaming semantic fold -- memory, precedence, and the DAG it relies on
# ---------------------------------------------------------------------------

def _chain_journal(tmp_path, n_intents, per_intent):
    """
    `n_intents` intents with `per_intent` accepted records each.

    `per_intent=1` is PREPARED alone; `per_intent=6` walks the full legal
    chain, which `TestTransitionGraph` proves is the longest one the state
    model permits.
    """
    from core.mutation_journal_record import (serialize_prepared,
                                              serialize_transition,
                                              new_prepared_record)
    import uuid as _uuid

    chain = [JournalState.AMBIGUOUS, JournalState.UNRESOLVED,
             JournalState.LOOKUP_REPORTED_ABSENT, JournalState.ACKNOWLEDGED,
             JournalState.CLOSED]
    path = _header_only(tmp_path)
    seq = 2
    lines = []
    for i in range(n_intents):
        intent = new_intent(str(_uuid.UUID(int=i)), IntentKind.REBALANCE_LEG,
                            (i % 999_999) + 1)
        rec = new_prepared_record(
            intent, symbol="SPY", side=JournalSide.BUY,
            order_type=JournalOrderType.LIMIT,
            time_in_force=JournalTimeInForce.DAY, created_at=T0, seq=seq,
            qty=10.0, limit_price=655.25)
        lines.append(mj.frame_record(serialize_prepared(rec)))
        seq += 1
        prev = JournalState.PREPARED
        for k in range(per_intent - 1):
            nxt = chain[k]
            lines.append(mj.frame_record(serialize_transition(
                new_transition_record(
                    client_order_id=rec.client_order_id, seq=seq,
                    prev_state=prev, state=nxt, transition_at=T0,
                    broker_order_id=("b-%d" % i)
                    if nxt is JournalState.ACKNOWLEDGED else None))))
            prev = nxt
            seq += 1
    with open(path, "ab") as fh:
        fh.write(b"".join(lines))
    return path


class TestTransitionGraph:
    """
    Duplicate-TRANSITION detection now provably depends on the state graph
    being acyclic, so the property is pinned rather than assumed.

    With no cycle, no state is ever revisited, so a repeated
    `(prev_state, state)` edge finds the reconstructed state already
    advanced and fails the `prev_state` match. If a future edge introduced a
    cycle that reasoning would silently stop holding -- and this test would
    fail first.
    """

    def test_117_legal_transitions_is_acyclic(self):
        """Traversed, not compared to a hard-coded copy."""
        from core.mutation_journal_record import LEGAL_TRANSITIONS

        WHITE, GREY, BLACK = 0, 1, 2
        colour = {s: WHITE for s in LEGAL_TRANSITIONS}

        def visit(node, stack):
            colour[node] = GREY
            for nxt in LEGAL_TRANSITIONS.get(node, ()):
                if colour.get(nxt, WHITE) is GREY:
                    raise AssertionError(
                        "cycle in LEGAL_TRANSITIONS: %s -> %s"
                        % (" -> ".join(s.name for s in stack + [node]),
                           nxt.name))
                if colour.get(nxt, WHITE) == WHITE:
                    visit(nxt, stack + [node])
            colour[node] = BLACK

        for state in LEGAL_TRANSITIONS:
            if colour[state] == WHITE:
                visit(state, [])

    def test_118_longest_path_bounds_records_per_intent(self):
        """
        The bound the memory claim rests on: an intent contributes at most
        six accepted records, so `records <= 6 * intents + 1`.

        Pinned as an EXACT figure deliberately. If a future edge lengthens
        the chain the bound changes, and the docstring quoting it must be
        revisited rather than quietly drifting.
        """
        from core.mutation_journal_record import LEGAL_TRANSITIONS

        def longest(state, seen):
            best = 0
            for nxt in LEGAL_TRANSITIONS.get(state, ()):
                assert nxt not in seen, "cycle -- see test_117"
                best = max(best, 1 + longest(nxt, seen | {nxt}))
            return best

        depth = longest(JournalState.PREPARED, {JournalState.PREPARED})
        assert depth == 5, depth
        assert 1 + depth == 6

    def test_119_a_repeated_edge_cannot_be_legal_twice(self, tmp_path):
        """
        The behavioural consequence: replaying the same transition twice is
        refused by `prev_state`, with no stored history involved.
        """
        from core.mutation_journal_record import serialize_transition

        w = _create(tmp_path)
        rec = _prepared(2)
        w.append_prepared(rec)
        w.append_transition(new_transition_record(
            client_order_id=rec.client_order_id, seq=3,
            prev_state=JournalState.PREPARED, state=JournalState.AMBIGUOUS,
            transition_at=T0))
        w.close()
        repeat = serialize_transition(new_transition_record(
            client_order_id=rec.client_order_id, seq=4,
            prev_state=JournalState.PREPARED, state=JournalState.AMBIGUOUS,
            transition_at=T0))
        with open(_path(tmp_path), "ab") as fh:
            fh.write(_reframe(repeat))
        with pytest.raises(JournalIntegrityError, match="prev_state"):
            _resume(tmp_path)


class TestStreamingFoldMemory:
    """
    Peak replay memory must scale with INTENTS, not with records.

    Expressed as a ratio between two journals with the same intent count and
    different record counts, so no absolute byte figure is baked in.
    Measured on this machine: 3.515 under the old collect-all
    implementation, 1.220 under the streaming fold. The 2.0 threshold sits
    clear of both.
    """

    #: Journals are 2000 intents at 1 and at 6 records each -- the widest
    #: record-to-intent spread the state DAG permits (see test_118).
    INTENTS = 2000
    MAX_RATIO = 2.0

    @staticmethod
    def _peak(tmp_path, n_intents, per_intent):
        import gc
        import tracemalloc

        _chain_journal(tmp_path, n_intents, per_intent)
        gc.collect()
        tracemalloc.start()
        try:
            resumed = _resume(tmp_path)
            _, peak = tracemalloc.get_traced_memory()
            n = len(resumed.result.intents)
            last = resumed.result.last_seq
            resumed.writer.close()
        finally:
            tracemalloc.stop()
        return peak, n, last

    def test_120_peak_memory_scales_with_intents_not_records(self, tmp_path):
        a_dir = tmp_path / "a"
        a_dir.mkdir()
        b_dir = tmp_path / "b"
        b_dir.mkdir()

        peak_a, n_a, last_a = self._peak(a_dir, self.INTENTS, 1)
        peak_b, n_b, last_b = self._peak(b_dir, self.INTENTS, 6)

        # Same authority either way -- the memory win must not come from
        # dropping intent state (work order 26).
        assert n_a == n_b == self.INTENTS
        assert last_a == self.INTENTS + 1
        assert last_b == self.INTENTS * 6 + 1

        ratio = peak_b / peak_a
        assert ratio < self.MAX_RATIO, (
            "peak memory grew %.3fx for 6x the records at the same intent "
            "count (%d -> %d bytes); whole-journal payload retention looks "
            "reintroduced" % (ratio, peak_a, peak_b))

    def test_121_peak_tracks_the_retained_result(self, tmp_path):
        """
        Stated directly rather than only as a ratio: what stays live during
        replay is close to what the result keeps afterwards.
        """
        import gc
        import tracemalloc

        _chain_journal(tmp_path, 500, 6)
        gc.collect()
        tracemalloc.start()
        try:
            resumed = _resume(tmp_path)
            _, peak = tracemalloc.get_traced_memory()
            resumed.writer.close()
            result = resumed.result
            del resumed
            gc.collect()
            retained, _ = tracemalloc.get_traced_memory()
            assert len(result.intents) == 500
        finally:
            tracemalloc.stop()
        assert peak < retained * 3, (peak, retained)

    def test_122_no_whole_journal_payload_collection_exists(self):
        """
        Structural backstop for the behavioural test above: no list or dict
        in `resume_journal` accumulates once per record.
        """
        src = (_repo_root() / "core" / "mutation_journal_replay.py").read_text()
        fn = next(n for n in ast.parse(src).body
                  if isinstance(n, ast.FunctionDef)
                  and n.name == "resume_journal")
        appends = [ast.unparse(n) for n in ast.walk(fn)
                   if isinstance(n, ast.Call)
                   and isinstance(n.func, ast.Attribute)
                   and n.func.attr in ("append", "extend", "add")]
        assert appends == [], appends
        assert "_replay_payloads(" not in src


class TestSizeChangePrecedence:
    """
    A concurrent truncation can imitate a semantic break exactly. Reporting
    the imitation would send an operator to inspect bytes that are fine, so
    the size-change error wins.

    This mattered only after the fold moved inside the read loop: before
    that, semantic failures ran after the post-read size check and lost to
    it by construction.
    """

    def test_123_size_change_beats_a_semantic_fold_error(self, tmp_path,
                                                         monkeypatch):
        """
        Deterministic, no sleeps.

        THE FILE GROWS RATHER THAN SHRINKS, AND THAT IS DELIBERATE. A first
        version truncated the journal at a gated read point and passed with
        the precedence wrapper REMOVED -- because `pread` fetches
        MAX_RECORD_BYTES at a time, roughly nine records of this size, so
        the reader had already buffered past the gate and never reached a
        semantic error at all. It was asserting the post-read size check,
        not the wrapper.

        Appending instead puts the poisoned record BEYOND anything buffered:
        the reader must issue a fresh `pread` to see it, the fold then
        raises on an orphan transition, and the wrapper is the only thing
        that can turn that into the size-change refusal.
        """
        from core.mutation_journal_record import serialize_transition

        path = _chain_journal(tmp_path, 20, 1)
        # Physically valid, correctly sequenced (header=1, 20 prepared =
        # 2..21, so 22 is next), and semantically an orphan.
        poison = _reframe(serialize_transition(new_transition_record(
            client_order_id="rt1-" + "0" * 32 + "-en-1", seq=22,
            prev_state=JournalState.PREPARED, state=JournalState.AMBIGUOUS,
            transition_at=T0)))

        _gate_replay_at(monkeypatch, 3,
                        lambda: _noncooperating_write(path, poison))
        with pytest.raises(JournalIntegrityError,
                           match="FILE SIZE CHANGED DURING REPLAY") as exc:
            _resume(tmp_path)
        assert "grew" in str(exc.value)
        assert "no PREPARED record" not in str(exc.value)

    def test_123b_the_same_poison_is_a_fold_error_when_size_is_stable(
            self, tmp_path):
        """
        The control for test_123: the identical record, already present when
        replay starts, IS a semantic fold error. So test_123 is measuring
        precedence, not the poison being harmless.
        """
        from core.mutation_journal_record import serialize_transition

        path = _chain_journal(tmp_path, 20, 1)
        with open(path, "ab") as fh:
            fh.write(_reframe(serialize_transition(new_transition_record(
                client_order_id="rt1-" + "0" * 32 + "-en-1", seq=22,
                prev_state=JournalState.PREPARED,
                state=JournalState.AMBIGUOUS, transition_at=T0))))
        with pytest.raises(JournalIntegrityError,
                           match="no PREPARED record") as exc:
            _resume(tmp_path)
        assert "FILE SIZE CHANGED" not in str(exc.value)

    def test_124_a_stable_semantic_error_still_reports_itself(self, tmp_path):
        """
        The other half: with the file stable, the semantic error must NOT be
        replaced by anything. A precedence wrapper that always consulted the
        size check would still pass test_123 and fail here.
        """
        from core.mutation_journal_record import serialize_transition

        path = _header_only(tmp_path)
        with open(path, "ab") as fh:
            fh.write(_reframe(serialize_transition(new_transition_record(
                client_order_id="rt1-" + "0" * 32 + "-en-1", seq=2,
                prev_state=JournalState.PREPARED,
                state=JournalState.AMBIGUOUS, transition_at=T0))))
        with pytest.raises(JournalIntegrityError,
                           match="no PREPARED record") as exc:
            _resume(tmp_path)
        assert "FILE SIZE CHANGED" not in str(exc.value)

    def test_125_physical_failure_precedence_is_unchanged(self, tmp_path):
        """
        The wrapper is on the SEMANTIC path only. A physical-line failure
        with no size change still reports itself, exactly as before the
        refactor.
        """
        path = _chain_journal(tmp_path, 20, 1)
        raw = open(path, "rb").read().splitlines(keepends=True)
        env = json.loads(raw[5])
        env["checksum"] = "a" * 32
        _replace_line(path, 5, canonical_bytes(env) + b"\n")
        with pytest.raises(JournalIntegrityError, match="CHECKSUM MISMATCH"):
            _resume(tmp_path)
