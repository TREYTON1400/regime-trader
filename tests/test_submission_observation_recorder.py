"""
tests/test_submission_observation_recorder.py -- F17 observer-to-journal
adapter (approved contract REVISION 3, sha256 05d8606e...).

Real temporary PAPER journals through the real writer and verified replay;
an exact `AlpacaClient` built with `__new__` whose `_trading` exposes only
`get_order_by_client_id`; a stepping clock; network and broker mutation
entry points trapped. Helper threads are event-sequenced and joined with a
timeout, so a deadlock fails instead of hanging.

  * K1-K10: committed behaviour the contract relies on;
  * A1-A50: recorder behaviour, concurrency, the recorder guard and module
    identity;
  * F1-F18: fault injection and three-set durability reporting;
  * census: the recorder's imports, client and writer surfaces, text and
    AST constraints, and the repository-wide import-route census.

INJECTION POINTS FOR "THE LOOKUP RAISES". The genuine client converts every
ordinary `Exception` raised INSIDE `_trading` into an INCONCLUSIVE result
(committed behaviour, pinned by K11). So an ordinary exception that must
escape the lookup is injected where it genuinely escapes: in the client's
own `_rate_limit` (before the converting `try`) or in order conversion
(`_order_to_dict`, after it). Interrupts escape from `_trading` itself.
"""
import ast
import collections
import datetime as dt
import gc
import hashlib
import importlib
import importlib.util
import os
import pathlib
import re
import runpy
import signal
import socket
import sys
import threading
import time
import types
import uuid
import warnings
from types import MappingProxyType

import pytest

import core.mutation_journal as J
import core.mutation_journal_record as R
import core.submission_observation_recorder as REC
import core.submission_recovery_observer as OBS
from core.alpaca_client import (
    AlpacaClient,
    OrderEvidenceResult,
    OrderLookupIdentityError,
    OrderLookupOutcome,
    OrderLookupResult,
)
from core.mutation_journal import (
    JournalDurabilityError,
    JournalPoisonedError,
    MutationJournalError,
    MutationJournalWriter,
    WriterState,
)
from core.mutation_journal_record import (
    JOURNAL_SCHEMA,
    SEQ_UNASSIGNED,
    JournalMode,
    JournalOrderType,
    JournalSide,
    JournalState,
    JournalTimeInForce,
    SubmissionObservationKind as K,
    SubmissionOrderStatus as St,
    TransitionRecord,
    new_prepared_record,
)
from core.mutation_journal_replay import JournalTailDamageError, resume_journal
from core.mutation_journal_session import (
    JournalOrigin,
    JournalSession,
    open_journal_session,
)
from core.mutation_replay_gate import (
    ReplayEligibility,
    classify_replay_eligibility,
)
from core.order_intent import IntentKind, new_intent
from core.submission_observation_recorder import (
    RecordingRefusal,
    RecordingStatus,
    SubmissionObservationAppendUncertain,
    SubmissionObservationRecorderDefect,
    SubmissionObservationRecording,
    SubmissionObservationRecordingRefused,
    UnrecordedReason,
    record_submission_observations,
)
from core.submission_recovery_observer import (
    AbortReason,
    ObservationKind,
    SubmissionObservationAborted,
    observe_submission_debt,
)

ACCOUNT = "7b2f1e04-9a1c-4c1f-8a3e-5d9b2c6f1a77"
OTHER_ACCOUNT = "1c9d3a55-2b6e-4f80-9d11-8e7a4c2b0f31"
TRADE = "81753ae0-5dbc-4db3-97f9-1769a59f0b61"
T0 = dt.datetime(2026, 10, 23, 14, 30, tzinfo=dt.timezone.utc)
UTC = dt.timezone.utc
S = JournalState
PAPER = JournalMode.PAPER
FP = J.account_fingerprint(PAPER, ACCOUNT)
REPO = pathlib.Path(__file__).resolve().parent.parent
X = "a1b2c3d4-5e6f-4a7b-8c9d-0e1f2a3b4c5d"
Y = "b2c3d4e5-6f70-4b8c-9d0e-1f2a3b4c5d6e"
INT64_MAX = 2 ** 63 - 1
JOIN = 10.0


# ---------------------------------------------------------------------------
# Traps
# ---------------------------------------------------------------------------

BROKER_CALLS = []
RECORDER_CLOSES = []


@pytest.fixture(autouse=True)
def _offline_and_no_recorder_close(monkeypatch):
    """No network, no broker mutation, and the recorder never closes."""
    from alpaca.trading.client import TradingClient
    BROKER_CALLS.clear()
    RECORDER_CLOSES.clear()

    def bomb(name):
        def _boom(*a, **k):
            BROKER_CALLS.append(name)
            raise AssertionError("real broker access attempted: %s" % name)
        return _boom

    monkeypatch.setattr(socket, "create_connection",
                        bomb("socket.create_connection"))
    monkeypatch.setattr(socket.socket, "connect", bomb("socket.connect"))
    monkeypatch.setattr(socket.socket, "connect_ex", bomb("socket.connect_ex"))
    for name in ("submit_order", "cancel_order", "cancel_all_orders",
                 "liquidate_all", "_mutate_once", "get_position",
                 "get_positions"):
        if hasattr(AlpacaClient, name):
            monkeypatch.setattr(AlpacaClient, name, bomb("client." + name))
    for name in ("submit_order", "cancel_order_by_id", "cancel_orders",
                 "replace_order_by_id", "close_all_positions",
                 "close_position", "get_order_by_id",
                 "get_order_by_client_id"):
        if hasattr(TradingClient, name):
            monkeypatch.setattr(TradingClient, name, bomb("sdk." + name))

    original_close = MutationJournalWriter.close

    def spying_close(self):
        # The recorder closing directly, or through `JournalSession.close`.
        # A test callback that closes while a pass is on the stack is the
        # caller here, not the recorder.
        caller = sys._getframe(1)
        for frame in (caller, caller.f_back):
            if frame is not None and frame.f_code.co_filename == REC.__file__:
                RECORDER_CLOSES.append(frame.f_code.co_name)
        return original_close(self)

    monkeypatch.setattr(MutationJournalWriter, "close", spying_close)
    yield
    assert BROKER_CALLS == [], BROKER_CALLS
    assert RECORDER_CLOSES == [], RECORDER_CLOSES
    assert REC._GUARD_SLOT == {}, "a test left the recorder guard held"


@pytest.fixture
def sessions():
    """Sessions the TEST owns and closes; the recorder never does."""
    opened = []
    yield opened
    for s in opened:
        s.close()


# ---------------------------------------------------------------------------
# Journal builders
# ---------------------------------------------------------------------------

def _path(base):
    return str(pathlib.Path(base) / "mj" / "paper" / "journal.jsonl")


def _sha(base):
    return hashlib.sha256(pathlib.Path(_path(base)).read_bytes()).hexdigest()


def _rows(base):
    return pathlib.Path(_path(base)).read_text().count(
        '"record_type":"submission_recovery_observation"')


def _prep(ordinal, *, qty=1.0, notional=None,
          order_type=JournalOrderType.LIMIT, limit_price=100.0):
    return new_prepared_record(
        new_intent(TRADE, IntentKind.ENTRY, ordinal), symbol="SPY",
        side=JournalSide.BUY, order_type=order_type,
        time_in_force=JournalTimeInForce.DAY, created_at=T0,
        seq=SEQ_UNASSIGNED, qty=qty, notional=notional,
        limit_price=limit_price if order_type is JournalOrderType.LIMIT
        else None)


def _tr(cid, prev, state, broker=None):
    return TransitionRecord(
        journal_schema=JOURNAL_SCHEMA, client_order_id=cid,
        seq=SEQ_UNASSIGNED, prev_state=prev, state=state, transition_at=T0,
        broker_order_id=broker, last_observation=None)


_PATHS = {
    S.PREPARED: [],
    S.AMBIGUOUS: [(S.PREPARED, S.AMBIGUOUS)],
    S.UNRESOLVED: [(S.PREPARED, S.UNRESOLVED)],
    S.LOOKUP_REPORTED_ABSENT: [(S.PREPARED, S.LOOKUP_REPORTED_ABSENT)],
    S.ACKNOWLEDGED: [(S.PREPARED, S.ACKNOWLEDGED)],
    S.REJECTED: [(S.PREPARED, S.REJECTED)],
}


def build(base, specs):
    """specs: (ordinal, state, prep_kwargs, broker_id). Returns cids by
    ordinal. The journal is closed afterwards."""
    pathlib.Path(base).mkdir(mode=0o700, parents=True, exist_ok=True)
    w = MutationJournalWriter.create(mode=PAPER, account_id=ACCOUNT,
                                     base=str(base), path=_path(base))
    ids = {}
    try:
        for ordinal, final, kwargs, broker in specs:
            p = w.append_prepared_at_next_seq(_prep(ordinal, **kwargs))
            ids[ordinal] = p.client_order_id
            for prev, nxt in _PATHS[final]:
                bid = broker if nxt in (S.ACKNOWLEDGED, S.UNRESOLVED) else None
                w.append_transition_at_next_seq(
                    _tr(p.client_order_id, prev, nxt, bid))
    finally:
        w.close()
    return ids


def open_session(base, sessions):
    s = open_journal_session(mode=PAPER, account_id=ACCOUNT, base=str(base),
                             path=_path(base))
    sessions.append(s)
    return s


def fresh_replay(base):
    resumed = resume_journal(mode=PAPER, account_id=ACCOUNT, base=str(base),
                             path=_path(base))
    resumed.writer.close()
    return resumed.result


def journal(base, sessions, n=3, state=S.AMBIGUOUS, **kwargs):
    ids = build(base, [(i, state, kwargs, None) for i in range(1, n + 1)])
    return sorted(ids.values()), open_session(base, sessions)


# ---------------------------------------------------------------------------
# The exact client
# ---------------------------------------------------------------------------

class APIError(Exception):
    """Shaped like alpaca-py's: `status_code` and a `code` property."""

    def __init__(self, status, code=None):
        super().__init__("broker said no")
        self.status_code = status
        self._code = code

    @property
    def code(self):
        return self._code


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

    def __init__(self, answers=None, log=None):
        object.__setattr__(self, "answers", dict(answers or {}))
        object.__setattr__(self, "calls", [])
        object.__setattr__(self, "touched", [])
        object.__setattr__(self, "log", log)

    def __getattr__(self, name):
        self.touched.append(name)
        raise AttributeError("_trading.%s is not exposed" % name)

    def get_order_by_client_id(self, client_order_id):
        self.calls.append(client_order_id)
        if self.log is not None:
            self.log.append(("lookup", client_order_id))
        answer = self.answers.get(client_order_id)
        if answer is None:
            answer = sdk_order(client_order_id)
        if callable(answer) and not isinstance(answer, BaseException):
            answer = answer(client_order_id)
        if isinstance(answer, BaseException):
            raise answer
        return answer


def client_for(trading, *, paper=True, account=ACCOUNT, rate_limit=None):
    client = AlpacaClient.__new__(AlpacaClient)
    client._paper = paper
    client._account_id = account
    client._trading = trading
    client._with_retry = lambda fn, *a, **k: fn(*a, **k)
    client._rate_limit = rate_limit or (lambda: None)
    return client


class Stepper:
    """Advances one second per call; logs each reading."""

    def __init__(self, start=T0 + dt.timedelta(hours=1), log=None,
                 values=None):
        self.now, self.calls, self.log = start, 0, log
        self.values = list(values or [])

    def __call__(self):
        self.calls += 1
        if self.values:
            value = self.values.pop(0)
            if isinstance(value, BaseException):
                raise value
            if callable(value):
                value = value()
        else:
            value, self.now = self.now, self.now + dt.timedelta(seconds=1)
        if self.log is not None:
            self.log.append(("clock", value))
        return value


def run(session, client, clock=None):
    return record_submission_observations(session=session, client=client,
                                          clock=clock or Stepper())


def found(**over):
    return lambda cid: sdk_order(cid, **over)


def absent():
    return APIError(404, 40410000)


def evidence(cid, *, absent=False, **over):
    """An exact `OrderEvidenceResult`, valid unless *over* breaks it. Fields
    are set past the constructor so impossible shapes can be built."""
    made = OrderEvidenceResult(
        outcome=OrderLookupOutcome.ABSENT, client_order_id=cid,
        http_status=404, broker_code=40410000) if absent else \
        OrderEvidenceResult(outcome=OrderLookupOutcome.FOUND,
                            client_order_id=cid, order={},
                            filled_qty_present=True, legs_present=False)
    for name, value in over.items():
        object.__setattr__(made, name, value)
    return made


# ===========================================================================
# K. Committed behaviour the contract relies on
# ===========================================================================

class TestCommittedBehaviour:

    def test_k1_writer_lock_is_one_plain_lock_and_no_pass_primitive(
            self, tmp_path, sessions):
        _, s = journal(tmp_path, sessions, n=1)
        assert type(s.writer._lock) is type(threading.Lock())
        # FULL D8: exactly three RECORD-named appends contain "pass_" (the
        # D8 pass record family). They are exempt from "pass_" ONLY; they
        # remain subject to lease/exclusive/hold/batch.
        d8_record_appends = {"append_d8_pass_opened_at_next_seq",
                             "append_d8_pass_not_run_at_next_seq",
                             "append_d8_pass_closed_at_next_seq"}
        assert d8_record_appends <= set(dir(s.writer))

        def primitive(name):
            if re.search(r"lease|exclusive|hold|batch", name):
                return True
            return bool(re.search(r"pass_", name)) and \
                name not in d8_record_appends
        # inline negative controls
        assert primitive("pass_lock") and primitive("append_pass_batch")
        assert primitive("hold_append_d8_pass_opened_at_next_seq")
        assert not primitive("append_d8_pass_opened_at_next_seq")
        for obj in (s.writer, s):
            for name in (n for n in dir(obj) if not n.startswith("_")):
                assert not primitive(name), name

    def test_k2_close_runs_in_another_thread_without_blocking(
            self, tmp_path, sessions):
        _, s = journal(tmp_path, sessions, n=1)
        t = threading.Thread(target=s.close)
        t.start()
        t.join(JOIN)
        assert not t.is_alive()
        assert s.writer.state is WriterState.CLOSED

    def _record(self, s, cid, state=S.AMBIGUOUS):
        replay = s.replay
        intent = replay.intents[cid]
        return R.SubmissionRecoveryObservationRecord(
            journal_schema=JOURNAL_SCHEMA, client_order_id=cid,
            prepared_seq=intent.prepared.seq,
            prepared_digest=replay.prepared_digests[cid],
            observed_state=state, account_fingerprint=FP, mode=PAPER,
            kind=K.ABSENT, broker_order_id=None,
            candidate_broker_order_id=None, order_status=None,
            filled_quantity=None, mismatched_fields=(),
            evidence=R.SubmissionLookupEvidence(404, 40410000, "APIError"),
            observed_at=T0 + dt.timedelta(hours=1), seq=SEQ_UNASSIGNED)

    def test_k3_append_after_close_is_refused_pre_write(
            self, tmp_path, sessions):
        (cid,), s = journal(tmp_path, sessions, n=1)
        before = _sha(tmp_path)
        s.close()
        with pytest.raises(MutationJournalError) as info:
            s.writer.append_submission_observation_at_next_seq(
                self._record(s, cid))
        assert not isinstance(info.value, JournalPoisonedError)
        assert s.writer.state is WriterState.CLOSED
        assert _sha(tmp_path) == before

    def test_k4_stale_observed_state_is_refused_pre_write(
            self, tmp_path, sessions):
        (cid,), s = journal(tmp_path, sessions, n=1)
        s.writer.append_transition_at_next_seq(
            _tr(cid, S.AMBIGUOUS, S.UNRESOLVED))
        before = _sha(tmp_path)
        with pytest.raises(MutationJournalError):
            s.writer.append_submission_observation_at_next_seq(
                self._record(s, cid))
        assert s.writer.state is WriterState.READY
        assert _sha(tmp_path) == before

    def test_k5_to_k8_write_barrier_and_publication_faults(
            self, tmp_path, sessions, monkeypatch):
        outcomes = {}
        for label, inject in (("write", "write"), ("partial", "partial"),
                              ("barrier", "barrier"),
                              ("interrupt-barrier", "interrupt-barrier"),
                              ("after", "after")):
            base = tmp_path / label
            (cid,), s = journal(base, sessions, n=1)
            with Faults(monkeypatch, inject, at=1):
                with pytest.raises(BaseException) as info:
                    s.writer.append_submission_observation_at_next_seq(
                        self._record(s, cid))
            assert s.writer.state is WriterState.POISONED, label
            s.close()
            assert s.writer.state is WriterState.POISONED       # K8
            try:
                outcomes[label] = (type(info.value).__name__,
                                   len(fresh_replay(base)
                                       .submission_observations.latest))
            except JournalTailDamageError:
                outcomes[label] = (type(info.value).__name__, "torn")
        assert outcomes == {
            "write": ("JournalDurabilityError", 0),                 # K5
            "partial": ("JournalDurabilityError", "torn"),          # K6
            "barrier": ("JournalDurabilityError", 1),               # K7
            "interrupt-barrier": ("KeyboardInterrupt", 1),          # K7
            "after": ("RuntimeError", 1),                           # K7
        }, outcomes

    def test_k9_subclass_fields_refused_before_foreign_eq(
            self, tmp_path, sessions):
        (cid,), s = journal(tmp_path, sessions, n=1)
        ran = []

        class Sneaky(str):
            def __eq__(self, other):
                ran.append(1)
                return str.__eq__(self, other)
            __hash__ = str.__hash__

        before = _sha(tmp_path)
        with pytest.raises(MutationJournalError):
            s.writer.append_submission_observation_at_next_seq(
                self._record(s, cid)._replace(client_order_id=Sneaky(cid)))
        assert ran == [] and s.writer.state is WriterState.READY
        assert _sha(tmp_path) == before

    def test_k10_exact_client_conversion_and_observer_shapes(
            self, tmp_path):
        cid = build(tmp_path, [(1, S.AMBIGUOUS, {}, None)])[1]
        replay = fresh_replay(tmp_path)

        class BadStr:
            def __str__(self):
                raise TypeError("no")

        for over, exc in ((dict(qty=10 ** 400), OverflowError),
                          (dict(qty="abc"), ValueError),
                          (dict(id=BadStr()), TypeError)):
            client = client_for(Trading({cid: found(**over)}))
            with pytest.raises(exc):
                client.lookup_order_evidence_by_client_order_id(cid)

        class D(dict):
            client_order_id = cid

        body = D(id=str(uuid.uuid4()), client_order_id=cid, symbol="SPY",
                 side="buy", type="limit", qty=1.0, filled_qty=10 ** 400,
                 filled_avg_price=None, limit_price=100.0, stop_price=None,
                 status="new", time_in_force="day")
        with pytest.raises(OverflowError):
            observe_submission_debt(replay=replay, client=client_for(
                Trading({cid: lambda c: body})))

        client = client_for(Trading())
        client.lookup_order_evidence_by_client_order_id = lambda c: object()
        report = observe_submission_debt(replay=replay, client=client)
        assert report.observations[0].kind is \
            ObservationKind.LOOKUP_INCONCLUSIVE

        class Raising(OrderEvidenceResult):
            @property
            def outcome(self):
                raise LookupError("boom")

        client.lookup_order_evidence_by_client_order_id = lambda c: Raising.__new__(
            Raising)
        # Only the exact type is evidence; the subclass is never read.
        report = observe_submission_debt(replay=replay, client=client)
        assert report.observations[0].kind is \
            ObservationKind.LOOKUP_INCONCLUSIVE

        client.lookup_order_evidence_by_client_order_id = lambda c: OrderEvidenceResult(
            outcome=OrderLookupOutcome.ABSENT, client_order_id=c)
        report = observe_submission_debt(replay=replay, client=client)
        assert report.observations[0].kind is ObservationKind.ABSENT

    def test_k11_ordinary_trading_exceptions_become_inconclusive(
            self, tmp_path):
        """The genuine client converts an ordinary exception raised inside
        `_trading` into a well-shaped INCONCLUSIVE; interrupts escape."""
        cid = build(tmp_path, [(1, S.AMBIGUOUS, {}, None)])[1]
        for exc in (ValueError("v"), RuntimeError("r"), TypeError("t")):
            result = client_for(Trading({cid: exc})) \
                .lookup_order_evidence_by_client_order_id(cid)
            assert result.outcome is OrderLookupOutcome.INCONCLUSIVE
            assert result.exception_type == type(exc).__name__
            assert REC._lookup_shape_ok(result, cid)
        for exc in (KeyboardInterrupt(), SystemExit(2)):
            with pytest.raises(type(exc)):
                client_for(Trading({cid: exc})) \
                    .lookup_order_evidence_by_client_order_id(cid)


# ---------------------------------------------------------------------------
# Fault injection on the writer module's own os/fcntl references
# ---------------------------------------------------------------------------

class Faults:
    """
    Inject one fault at the *at*-th journal write/barrier/append after
    entry: 'write' (OSError before any byte), 'partial' (half the bytes,
    then OSError), 'barrier' (F_FULLFSYNC/fsync OSError), 'interrupt-write',
    'interrupt-barrier' (KeyboardInterrupt after the real barrier), 'after'
    (RuntimeError after durability, before publication).
    """

    def __init__(self, monkeypatch, kind, at):
        # A PRIVATE patcher: undoing it must not undo the test's own traps.
        self.mp, self.kind, self.at = pytest.MonkeyPatch(), kind, at
        self.writes = self.barriers = self.appends = 0

    def __enter__(self):
        real_os, real_fcntl = J.os, J.fcntl
        faults = self

        class FakeOS:
            def __getattr__(self, name):
                return getattr(real_os, name)

            def write(self, fd, data):
                faults.writes += 1
                if faults.writes == faults.at:
                    if faults.kind == "write":
                        raise OSError(5, "injected write failure")
                    if faults.kind == "interrupt-write":
                        raise KeyboardInterrupt()
                    if faults.kind == "partial":
                        real_os.write(fd, bytes(data)[:len(data) // 2])
                        raise OSError(5, "injected partial write")
                return real_os.write(fd, data)

            def fsync(self, fd):
                faults._barrier()
                return real_os.fsync(fd)

        class FakeFcntl:
            def __getattr__(self, name):
                return getattr(real_fcntl, name)

            def fcntl(self, fd, cmd, *a):
                if cmd == getattr(real_fcntl, "F_FULLFSYNC", None):
                    faults._barrier()
                    result = real_fcntl.fcntl(fd, cmd, *a)
                    faults._after_barrier()
                    return result
                return real_fcntl.fcntl(fd, cmd, *a)

        self.mp.setattr(J, "os", FakeOS())
        self.mp.setattr(J, "fcntl", FakeFcntl())
        real_locked = MutationJournalWriter._append_payload_locked

        def locked(writer, payload, seq):
            real_locked(writer, payload, seq)
            faults.appends += 1
            if faults.kind == "after" and faults.appends == faults.at:
                raise RuntimeError("injected after durability")

        self.mp.setattr(MutationJournalWriter, "_append_payload_locked",
                        locked)
        return self

    def _barrier(self):
        self.barriers += 1
        if self.kind == "barrier" and self.barriers == self.at:
            raise OSError(5, "injected barrier failure")

    def _after_barrier(self):
        if self.kind == "interrupt-barrier" and self.barriers == self.at:
            raise KeyboardInterrupt()

    def __exit__(self, *exc):
        self.mp.undo()
        return False


# ===========================================================================
# A. Recorder behaviour
# ===========================================================================

def mixed_answers(ids):
    """Every kind, in id order."""
    kinds = [
        found(status="filled", filled_qty=1, filled_avg_price=100),
        found(status="canceled"),
        found(status="new"),
        found(status="mystery"),
        found(qty=2),
        absent(),
        APIError(503),
        APIError(403, 40310000),
    ]
    return {cid: kinds[i % len(kinds)] for i, cid in enumerate(ids)}


EXPECTED_KINDS = [K.TERMINAL_FILLED, K.TERMINAL_DEAD, K.WORKING,
                  K.UNKNOWN_STATUS, K.INCONSISTENT_FIELDS, K.ABSENT,
                  K.LOOKUP_INCONCLUSIVE, K.LOOKUP_PERMANENT_FAILURE]


class TestRecording:

    def test_a1_every_kind_and_a_mixed_batch(self, tmp_path, sessions):
        ids, s = journal(tmp_path, sessions, n=8)
        trading = Trading(mixed_answers(ids))
        result = run(s, client_for(trading))
        assert result == SubmissionObservationRecording(
            status=RecordingStatus.RECORDED, lookups=8, recorded=tuple(ids),
            unrecorded_reason=None, unrecorded_client_order_id=None,
            not_attempted=(), obligations_remaining_blocking=tuple(ids))
        assert trading.calls == ids and trading.touched == []
        latest = s.writer.submission_observations.latest
        assert [r.kind for r in latest] == EXPECTED_KINDS
        s.close()
        assert [r.kind for r in fresh_replay(tmp_path)
                .submission_observations.latest] == EXPECTED_KINDS

    def test_a5_records_are_bound_to_the_writers_prepared(
            self, tmp_path, sessions):
        ids, s = journal(tmp_path, sessions, n=3)
        run(s, client_for(Trading()))
        for record in s.writer.submission_observations.latest:
            intent = s.replay.intents[record.client_order_id]
            assert record.prepared_seq == intent.prepared.seq
            assert record.prepared_digest == \
                s.replay.prepared_digests[record.client_order_id] == \
                J.submission_prepared_digest(
                    R.serialize_prepared(intent.prepared))
            assert record.observed_state is intent.state
            assert record.account_fingerprint == s.writer.fingerprint == FP
            assert record.mode is s.writer.mode is PAPER

    def test_a7_forged_detached_replay_is_refused_by_the_writer(
            self, tmp_path, sessions):
        ids, s = journal(tmp_path, sessions, n=2)
        first = ids[0]
        forgeries = {
            "digest": s.replay._replace(prepared_digests=MappingProxyType({
                **s.replay.prepared_digests, first: "0" * 64})),
            "seq": s.replay._replace(intents=MappingProxyType({
                **s.replay.intents, first: s.replay.intents[first]._replace(
                    prepared=s.replay.intents[first].prepared._replace(
                        seq=999))})),
            "state": s.replay._replace(intents=MappingProxyType({
                **s.replay.intents, first: s.replay.intents[first]._replace(
                    state=S.UNRESOLVED)})),
        }
        for label, forged in forgeries.items():
            before = _sha(tmp_path)
            session = JournalSession(writer=s.writer,
                                     origin=JournalOrigin.RESUMED,
                                     replay=forged)
            result = run(session, client_for(Trading()))
            assert result.status is RecordingStatus.STOPPED, label
            assert result.unrecorded_reason is UnrecordedReason.APPEND_REFUSED
            assert result.unrecorded_client_order_id == first
            assert result.recorded == () and result.not_attempted == (ids[1],)
            assert _sha(tmp_path) == before
            assert s.writer.state is WriterState.READY

    def test_a8_per_lookup_clock_is_read_after_each_lookup(
            self, tmp_path, sessions):
        ids, s = journal(tmp_path, sessions, n=3)
        log = []
        clock = Stepper(log=log)
        run(s, client_for(Trading(log=log)), clock)
        assert [e[0] for e in log] == ["clock"] + ["lookup", "clock"] * 3
        assert [e[1] for e in log if e[0] == "lookup"] == ids
        readings = [e[1] for e in log if e[0] == "clock"][1:]
        stamps = [r.observed_at for r in s.writer.submission_observations.latest]
        assert stamps == readings and len(set(stamps)) == 3

    @pytest.mark.parametrize("bad,reason", [
        (T0 + dt.timedelta(minutes=1), UnrecordedReason.CLOCK_REGRESSION),
        (dt.datetime(2026, 10, 23, 16), UnrecordedReason.CLOCK_INVALID),
        (type("Sub", (dt.datetime,), {})(2026, 10, 23, 16, tzinfo=UTC),
         UnrecordedReason.CLOCK_INVALID),
        (dt.datetime(2026, 10, 23, 16,
                     tzinfo=dt.timezone(dt.timedelta(hours=1))),
         UnrecordedReason.CLOCK_INVALID),
        ("2026-10-23", UnrecordedReason.CLOCK_INVALID),
    ], ids=["regression", "naive", "subclass", "non-utc", "string"])
    def test_a8_a36_invalid_per_lookup_clock_stops_with_zero_writes(
            self, tmp_path, sessions, bad, reason):
        ids, s = journal(tmp_path, sessions, n=3)
        start = T0 + dt.timedelta(hours=1)
        clock = Stepper(values=[start, start + dt.timedelta(seconds=1), bad])
        trading = Trading()
        before = _sha(tmp_path)
        result = run(s, client_for(trading), clock)
        assert (result.status, result.unrecorded_reason,
                result.unrecorded_client_order_id) == (
            RecordingStatus.NOT_RECORDED, reason, ids[1])
        assert result.lookups == 2 and trading.calls == ids[:2]
        assert result.not_attempted == (ids[0], ids[2])
        assert _sha(tmp_path) == before

    def test_a9_candidate_equal_to_a_transition_held_id_aborts(
            self, tmp_path, sessions):
        ids = build(tmp_path, [(1, S.AMBIGUOUS, {}, None),
                               (2, S.UNRESOLVED, {}, X)])
        s = open_session(tmp_path, sessions)
        before = _sha(tmp_path)
        with pytest.raises(SubmissionObservationAborted) as info:
            run(s, client_for(Trading({ids[1]: found(id=X, qty=2),
                                       ids[2]: found(id=X)})))
        assert info.value.reason is AbortReason.BROKER_ID_CONFLICT
        assert _sha(tmp_path) == before

    def _reserve_then_candidate(self, base, sessions):
        ids = build(base, [(1, S.AMBIGUOUS, {}, None),
                           (2, S.AMBIGUOUS, {}, None)])
        a, b = ids[1], ids[2]
        s = open_session(base, sessions)
        first = run(s, client_for(Trading({a: absent(), b: found(id=X)})))
        assert first.status is RecordingStatus.RECORDED
        assert dict(s.writer.submission_observations.owners) == {X: b}
        return s, a, b

    @pytest.mark.parametrize("fresh", [False, True], ids=["same", "fresh"])
    def test_a10_candidate_reserved_by_another_intent_is_refused(
            self, tmp_path, sessions, fresh):
        s, a, b = self._reserve_then_candidate(tmp_path, sessions)
        if fresh:
            s.close()
            s = open_session(tmp_path, sessions)
        before = _sha(tmp_path)
        result = run(s, client_for(Trading({a: found(id=X, qty=2),
                                            b: absent()})))
        assert (result.status, result.unrecorded_reason) == (
            RecordingStatus.NOT_RECORDED, UnrecordedReason.OWNERSHIP_CONFLICT)
        assert result.unrecorded_client_order_id == a
        assert _sha(tmp_path) == before

    def test_a11_writer_is_the_backstop_when_preflight_is_disabled(
            self, tmp_path, sessions, monkeypatch):
        s, a, b = self._reserve_then_candidate(tmp_path, sessions)
        monkeypatch.setattr(REC, "_preflight", lambda *a, **k: None)
        before = _sha(tmp_path)
        result = run(s, client_for(Trading({a: found(id=X, qty=2),
                                            b: absent()})))
        assert (result.status, result.unrecorded_reason,
                result.unrecorded_client_order_id) == (
            RecordingStatus.STOPPED, UnrecordedReason.APPEND_REFUSED, a)
        # Sorted order decides whether b's ABSENT was appended first.
        assert result.recorded == ((b,) if b < a else ())
        assert (_sha(tmp_path) == before) is (b > a)

    def test_a12_two_intents_found_with_one_id_abort(self, tmp_path,
                                                     sessions):
        ids, s = journal(tmp_path, sessions, n=2)
        before = _sha(tmp_path)
        with pytest.raises(SubmissionObservationAborted) as info:
            run(s, client_for(Trading({c: found(id=X) for c in ids})))
        assert info.value.reason is AbortReason.BROKER_ID_CONFLICT
        assert _sha(tmp_path) == before
        s.close()
        assert dict(fresh_replay(tmp_path).submission_observations.owners) \
            == {}

    def test_a13_inconsistent_record_carries_a_check_only_candidate(
            self, tmp_path, sessions):
        (cid,), s = journal(tmp_path, sessions, n=1)
        run(s, client_for(Trading({cid: found(id=X, qty=2)})))
        s.close()
        state = fresh_replay(tmp_path).submission_observations
        (record,) = state.latest
        assert record.kind is K.INCONSISTENT_FIELDS
        assert record.broker_order_id is None
        assert record.candidate_broker_order_id == X
        assert dict(state.owners) == {} and dict(state.reservations) == {}

    def test_a14_maximal_and_minimal_round_trip(self, tmp_path, sessions):
        ids, s = journal(tmp_path, sessions, n=6)
        answers = {
            ids[0]: found(status="filled", filled_qty=1,
                          filled_avg_price=1e308),
            ids[1]: found(status="partially_filled", filled_qty=1,
                          filled_avg_price=0.5),
            ids[2]: found(symbol="QQQ", side="sell", order_type="market",
                          qty=2, time_in_force="gtc", stop_price=1,
                          filled_qty=5, id="not-a-uuid"),
            ids[3]: APIError(999, INT64_MAX),
            ids[4]: APIError(503),
            ids[5]: APIError(422, -(2 ** 63)),
        }
        run(s, client_for(Trading(answers)))
        written = s.writer.submission_observations.latest
        s.close()
        replayed = fresh_replay(tmp_path).submission_observations.latest
        assert len(replayed) == 6
        assert [r._replace(seq=0) for r in replayed] == \
            [r._replace(seq=0) for r in written]
        assert replayed[2].mismatched_fields == tuple(sorted(
            replayed[2].mismatched_fields))
        assert replayed[3].evidence == R.SubmissionLookupEvidence(
            999, INT64_MAX, "APIError")

    def test_a15_mismatched_fields_are_recorded_sorted(self, tmp_path,
                                                       sessions):
        (cid,), s = journal(tmp_path, sessions, n=1)
        run(s, client_for(Trading({cid: found(
            id="nope", symbol="QQQ", qty=2, filled_qty=-1)})))
        (record,) = s.writer.submission_observations.latest
        assert record.mismatched_fields == (
            "filled_qty", "id", "qty", "symbol")

    @pytest.mark.parametrize("status", sorted(
        OBS._FILLED_STATUSES | OBS._TERMINAL_DEAD_STATUSES
        | OBS._KNOWN_LIVE_STATUSES) + ["mystery"])
    def test_a16_status_mapping(self, tmp_path, sessions, status):
        (cid,), s = journal(tmp_path, sessions, n=1)
        fill = 1 if status in OBS._FILLED_STATUSES else 0
        run(s, client_for(Trading({cid: found(
            status=status, filled_qty=fill,
            filled_avg_price=100 if fill else None)})))
        (record,) = s.writer.submission_observations.latest
        if status == "mystery":
            assert record.kind is K.UNKNOWN_STATUS
            assert record.order_status is St.UNRECOGNIZED
        else:
            assert record.order_status is St(status)

    def test_a17_trailing_newline_exception_name(self, tmp_path, sessions,
                                                 monkeypatch):
        class Foo(Exception):
            pass
        Foo.__name__ = "Foo\n"
        ids, s = journal(tmp_path, sessions, n=1)
        run(s, client_for(Trading({ids[0]: Foo()})))
        (record,) = s.writer.submission_observations.latest
        assert record.kind is K.LOOKUP_INCONCLUSIVE
        assert record.evidence.exception_type is None

        old = re.compile(r"^[A-Za-z_][A-Za-z0-9_.]{0,63}$")
        monkeypatch.setattr(OBS, "_bounded_exception_name", lambda v: (
            v if type(v) is str and old.match(v) else None))
        before = _sha(tmp_path)
        result = run(s, client_for(Trading({ids[0]: Foo()})))
        assert (result.status, result.unrecorded_reason) == (
            RecordingStatus.NOT_RECORDED,
            UnrecordedReason.EVIDENCE_UNREPRESENTABLE)
        assert _sha(tmp_path) == before

    @pytest.mark.parametrize("answer", [
        found(filled_qty=-0.0), APIError(1000), APIError(503, 2 ** 63),
    ], ids=["negative-zero", "http-1000", "code-2^63"])
    def test_a18_unrepresentable_evidence_is_refused_never_clamped(
            self, tmp_path, sessions, answer):
        (cid,), s = journal(tmp_path, sessions, n=1)
        before = _sha(tmp_path)
        result = run(s, client_for(Trading({cid: answer})))
        assert (result.status, result.unrecorded_reason,
                result.unrecorded_client_order_id) == (
            RecordingStatus.NOT_RECORDED,
            UnrecordedReason.EVIDENCE_UNREPRESENTABLE, cid)
        assert result.lookups == 1 and _sha(tmp_path) == before

    def test_a19_a33_recorded_evidence_leaves_every_obligation_blocking(
            self, tmp_path, sessions):
        ids, s = journal(tmp_path, sessions, n=3)
        before = classify_replay_eligibility(s)
        result = run(s, client_for(Trading({c: found(
            status="filled", filled_qty=1, filled_avg_price=100)
            for c in ids})))
        assert result.status is RecordingStatus.RECORDED
        assert_still_blocked(tmp_path, s, before, sessions)

    def test_a20_no_vocabulary_implies_safety(self, tmp_path, sessions):
        banned = re.compile(r"safe|resolv|clear|admit|eligib|authori")
        names = list(SubmissionObservationRecording._fields)
        names += [n for n in dir(SubmissionObservationAppendUncertain(
            recorded=(), uncertain_client_order_id="x", not_attempted=(),
            lookups=0, obligations_remaining_blocking=(),
            cause=RuntimeError())) if not n.startswith("_")]
        for enum in (RecordingStatus, UnrecordedReason, RecordingRefusal):
            names += [m.name for m in enum] + [m.value for m in enum]
        assert not [n for n in names if banned.search(n.lower())], names
        ids, s = journal(tmp_path, sessions, n=2)
        result = run(s, client_for(Trading()))
        assert result.obligations_remaining_blocking == tuple(ids)

    def test_a21_repeated_passes_accumulate(self, tmp_path, sessions):
        ids = build(tmp_path, [(1, S.AMBIGUOUS, {}, None),
                               (2, S.AMBIGUOUS, {}, None)])
        a, b = ids[1], ids[2]
        s = open_session(tmp_path, sessions)
        run(s, client_for(Trading({a: found(id=X), b: absent()})))
        first_bytes = pathlib.Path(_path(tmp_path)).read_bytes()
        run(s, client_for(Trading({a: found(id=X), b: found(id=Y)})))
        s.close()
        s2 = open_session(tmp_path, sessions)
        run(s2, client_for(Trading({a: absent(), b: found(id=Y)})))
        s2.close()
        later = pathlib.Path(_path(tmp_path)).read_bytes()
        assert later.startswith(first_bytes)
        state = fresh_replay(tmp_path).submission_observations
        assert _rows(tmp_path) == 6
        assert {r.client_order_id: r.kind for r in state.latest} == {
            a: K.ABSENT, b: K.WORKING}
        assert dict(state.owners) == {X: a, Y: b}

    def test_a22_order_and_the_one_lookup_bound(self, tmp_path, sessions):
        ids = build(tmp_path, [(n, S.AMBIGUOUS, {}, None)
                               for n in range(1, 6)])
        s = open_session(tmp_path, sessions)
        trading = Trading()
        run(s, client_for(trading))
        assert trading.calls == sorted(ids.values())
        proxy = REC._LookupProxy(
            client=client_for(Trading()), writer=s.writer, clock=Stepper(),
            obligations=dict(s.replay.intents),
            previous=T0)
        first = sorted(ids.values())[0]
        proxy.lookup_order_evidence_by_client_order_id(first)
        with pytest.raises(SubmissionObservationRecorderDefect):
            proxy.lookup_order_evidence_by_client_order_id(first)
        with pytest.raises(SubmissionObservationRecorderDefect):
            proxy.lookup_order_evidence_by_client_order_id("not-an-obligation")

    def test_a23_no_obligations(self, tmp_path, sessions):
        build(tmp_path, [(1, S.ACKNOWLEDGED, {}, X),
                         (2, S.REJECTED, {}, None)])
        s = open_session(tmp_path, sessions)
        clock, trading = Stepper(), Trading()
        result = run(s, client_for(trading), clock)
        assert result.status is RecordingStatus.NO_OBLIGATIONS
        assert result.lookups == 0 and clock.calls == 0 and trading.calls == []
        # Completeness is still validated by the observer.
        forged = s.replay._replace(intents=MappingProxyType({
            **s.replay.intents, "x" * 10: s.replay.intents[
                sorted(s.replay.intents)[0]]}))
        with pytest.raises(SubmissionObservationAborted):
            run(JournalSession(writer=s.writer, origin=JournalOrigin.RESUMED,
                               replay=forged), client_for(trading), clock)
        assert clock.calls == 0 and trading.calls == []


def assert_still_blocked(base, s, before, sessions):
    """A19/A33: a fresh replay and gate are exactly as blocked as before."""
    s.close()
    s2 = open_session(base, sessions)
    after = classify_replay_eligibility(s2)
    assert after.eligibility is ReplayEligibility.RECONCILIATION_REQUIRED
    assert after == before
    replay = s2.replay
    assert replay.reconciliation == s.replay.reconciliation
    assert {c: i.state for c, i in replay.intents.items()} == \
        {c: i.state for c, i in s.replay.intents.items()}
    assert replay.accepted_risk_trip is None
    assert replay.cancel_reconciliation == s.replay.cancel_reconciliation
    assert replay.liquidation_reconciliation == \
        s.replay.liquidation_reconciliation


# ===========================================================================
# Refusals before any lookup (A2, A6, D1-D8)
# ===========================================================================

class TestRefusals:

    def _unchanged(self, base, s, before, trading):
        assert _sha(base) == before
        assert trading.calls == []
        assert s.writer.submission_observations is self.state

    def _expect(self, base, s, call, reason=None, exc=None):
        trading = Trading()
        self.state = s.writer.submission_observations
        before = _sha(base)
        with pytest.raises(exc or SubmissionObservationRecordingRefused) as i:
            call(trading)
        if reason is not None:
            assert i.value.reason is reason
        assert ACCOUNT not in str(i.value) and FP not in str(i.value)
        self._unchanged(base, s, before, trading)
        return i.value

    def test_a2_d1_busy_guard(self, tmp_path, sessions):
        _, s = journal(tmp_path, sessions)
        token = REC._PassToken()
        REC._claim_guard(token)
        try:
            self._expect(tmp_path, s, lambda t: run(s, client_for(t)),
                         RecordingRefusal.RECORDER_BUSY)
        finally:
            REC._release_guard(token)

    def test_a2_d2_invalid_sessions(self, tmp_path, sessions):
        _, s = journal(tmp_path, sessions)
        Sub = type("Sub", (JournalSession,), {})
        for bad in (Sub(s.writer, JournalOrigin.RESUMED, s.replay),
                    JournalSession(s.writer, JournalOrigin.CREATED, None),
                    JournalSession(s.writer, JournalOrigin.RESUMED, None),
                    JournalSession(s.writer, "resumed", s.replay),
                    s.writer, None):
            self._expect(tmp_path, s, lambda t: run(bad, client_for(t)),
                         RecordingRefusal.INVALID_SESSION)

    def test_a2_d3_writer_not_ready(self, tmp_path, sessions):
        _, s = journal(tmp_path, sessions)
        s.writer._poison()
        self._expect(tmp_path, s, lambda t: run(s, client_for(t)),
                     RecordingRefusal.WRITER_NOT_READY)
        s.close()
        self._expect(tmp_path, s, lambda t: run(s, client_for(t)),
                     RecordingRefusal.WRITER_NOT_READY)

    def test_a6_d4_provenance(self, tmp_path, sessions):
        _, s = journal(tmp_path, sessions)
        live = JournalSession(s.writer, JournalOrigin.RESUMED,
                              s.replay._replace(mode=JournalMode.LIVE))

        class Duck:
            is_paper = True

            def account_identity(self):
                return ACCOUNT

            def lookup_order_evidence_by_client_order_id(self, cid):
                raise AssertionError("duck reached")

        def overridden(name):
            def call(t):
                client = client_for(t)
                setattr(client, name, lambda *a: ACCOUNT)
                return run(s, client)
            return call

        cases = [
            lambda t: run(s, client_for(t, paper=False)),
            lambda t: run(s, client_for(t, account=OTHER_ACCOUNT)),
            lambda t: run(s, client_for(t, account="   ")),
            lambda t: run(s, Duck()),
            lambda t: run(live, client_for(t)),
            overridden("lookup_order_evidence_by_client_order_id"),
            overridden("account_identity"),
        ]
        for call in cases:
            self._expect(tmp_path, s, call,
                         RecordingRefusal.PROVENANCE_MISMATCH)

    def test_a2_d5_f10_client_identity_raises_propagate(self, tmp_path,
                                                        sessions):
        _, s = journal(tmp_path, sessions)

        def no_mode(t):
            client = client_for(t)
            del client._paper
            return run(s, client)

        def no_account(t):
            client = client_for(t)
            del client._account_id
            return run(s, client)

        for call in (no_mode, no_account):
            self._expect(tmp_path, s, call, exc=RuntimeError)

    def test_a2_d6_malformed_binding(self, tmp_path, sessions):
        ids, s = journal(tmp_path, sessions)
        for digest in ("zz", "A" * 64, None, 7):
            digests = dict(s.replay.prepared_digests)
            if digest is None:
                del digests[ids[0]]
            else:
                digests[ids[0]] = digest
            bad = JournalSession(s.writer, JournalOrigin.RESUMED,
                                 s.replay._replace(
                                     prepared_digests=MappingProxyType(
                                         digests)))
            self._expect(tmp_path, s, lambda t: run(bad, client_for(t)),
                         RecordingRefusal.INVALID_BINDING)

    def test_a2_d7_a34_a35_entry_clock_raises_propagate(self, tmp_path,
                                                        sessions):
        _, s = journal(tmp_path, sessions)
        for exc in (RuntimeError("clock"), KeyboardInterrupt(), SystemExit(4)):
            raised = self._expect(
                tmp_path, s,
                lambda t: run(s, client_for(t), Stepper(values=[exc])),
                exc=type(exc))
            assert raised is exc
            assert s.writer.state is WriterState.READY

    @pytest.mark.parametrize("value,reason", [
        (dt.datetime(2026, 10, 23, 16), RecordingRefusal.CLOCK_INVALID),
        (T0 - dt.timedelta(seconds=1), RecordingRefusal.CLOCK_REGRESSION),
        (None, RecordingRefusal.CLOCK_INVALID),
    ], ids=["naive", "before-prepared", "none"])
    def test_a2_d8_entry_clock_values(self, tmp_path, sessions, value,
                                      reason):
        _, s = journal(tmp_path, sessions)
        self._expect(tmp_path, s,
                     lambda t: run(s, client_for(t),
                                   Stepper(values=[lambda: value])), reason)

    def test_a4_messages_name_no_account(self, tmp_path, sessions):
        ids, s = journal(tmp_path, sessions, n=2)
        texts = []
        for reason in RecordingRefusal:
            texts.append(str(SubmissionObservationRecordingRefused(reason)))
        texts.append(str(SubmissionObservationRecorderDefect(1)))
        texts.append(str(SubmissionObservationAppendUncertain(
            recorded=(ids[0],), uncertain_client_order_id=ids[1],
            not_attempted=(), lookups=2, obligations_remaining_blocking=(),
            cause=RuntimeError(ACCOUNT))))
        texts.append(repr(run(s, client_for(Trading()))))
        for text in texts:
            assert ACCOUNT not in text and FP not in text, text


# ===========================================================================
# Concurrency and interleavings (A25-A32, A37-A40)
# ===========================================================================

class Blocking:
    """A `_trading` answer that blocks until released, after signalling."""

    def __init__(self):
        self.entered, self.release = threading.Event(), threading.Event()

    def __call__(self, cid):
        self.entered.set()
        assert self.release.wait(JOIN)
        return sdk_order(cid)


def in_thread(fn):
    box = {}

    def target():
        try:
            box["value"] = fn()
        except BaseException as exc:  # noqa: B902 -- reported to the test
            box["error"] = exc
    t = threading.Thread(target=target)
    t.start()
    return t, box


class TestConcurrency:

    def test_a25_close_during_lookup_is_not_excluded(self, tmp_path,
                                                     sessions):
        ids, s = journal(tmp_path, sessions, n=3)
        gate = Blocking()
        trading = Trading({ids[0]: gate})
        before = _sha(tmp_path)
        t, box = in_thread(lambda: run(s, client_for(trading)))
        assert gate.entered.wait(JOIN)
        closer = threading.Thread(target=s.close)
        closer.start()
        closer.join(JOIN)
        assert not closer.is_alive(), "close was excluded by the pass"
        gate.release.set()
        t.join(JOIN)
        result = box["value"]
        assert (result.status, result.unrecorded_reason) == (
            RecordingStatus.NOT_RECORDED, UnrecordedReason.WRITER_NOT_READY)
        assert result.lookups == 1 == len(trading.calls)
        assert result.not_attempted == tuple(ids)
        assert _sha(tmp_path) == before
        assert s.writer.state is WriterState.CLOSED

    @pytest.mark.parametrize("k", [0, 1, 2])
    def test_a26_f9_close_between_appends_stops_with_a_definite_prefix(
            self, tmp_path, sessions, k):
        ids, s = journal(tmp_path, sessions, n=3)
        real = s.writer.append_submission_observation_at_next_seq
        calls = []

        def append(record):
            if len(calls) == k:
                t = threading.Thread(target=s.close)
                t.start()
                t.join(JOIN)
            calls.append(record.client_order_id)
            return real(record)

        s.writer.append_submission_observation_at_next_seq = append
        result = run(s, client_for(Trading()))
        assert (result.status, result.unrecorded_reason) == (
            RecordingStatus.STOPPED, UnrecordedReason.APPEND_REFUSED)
        assert result.recorded == tuple(ids[:k])
        assert result.unrecorded_client_order_id == ids[k]
        assert result.not_attempted == tuple(ids[k + 1:])
        assert s.writer.state is WriterState.CLOSED
        assert len(fresh_replay(tmp_path).submission_observations.latest) \
            == k

    def test_a27_concurrent_invocation_is_refused_immediately(
            self, tmp_path, sessions):
        ids, s = journal(tmp_path, sessions, n=2)
        gate = Blocking()
        t, box = in_thread(lambda: run(s, client_for(
            Trading({ids[0]: gate}))))
        assert gate.entered.wait(JOIN)
        other = Trading()
        started = time.monotonic()
        with pytest.raises(SubmissionObservationRecordingRefused) as info:
            run(s, client_for(other))
        assert time.monotonic() - started < 1.0
        assert info.value.reason is RecordingRefusal.RECORDER_BUSY
        assert other.calls == []
        gate.release.set()
        t.join(JOIN)
        assert box["value"].status is RecordingStatus.RECORDED
        assert run(s, client_for(Trading())).status is \
            RecordingStatus.RECORDED

    def test_a28_recursive_invocation_from_the_client(self, tmp_path,
                                                      sessions):
        ids, s = journal(tmp_path, sessions, n=2)
        inner = Trading()

        def recurse():
            run(s, client_for(inner))

        before = _sha(tmp_path)
        with pytest.raises(SubmissionObservationRecordingRefused) as info:
            run(s, client_for(Trading(), rate_limit=recurse))
        assert info.value.reason is RecordingRefusal.RECORDER_BUSY
        assert inner.calls == [] and _sha(tmp_path) == before
        assert run(s, client_for(Trading())).status is \
            RecordingStatus.RECORDED

    def test_a28_variant_inner_refusal_releases_nothing(self, tmp_path,
                                                        sessions):
        ids, s = journal(tmp_path, sessions, n=1)
        seen = {}

        def recurse_and_swallow():
            try:
                run(s, client_for(Trading()))
            except SubmissionObservationRecordingRefused as exc:
                seen["inner"] = exc.reason
            t, box = in_thread(lambda: run(s, client_for(Trading())))
            t.join(JOIN)
            seen["other"] = getattr(box.get("error"), "reason", box)

        result = run(s, client_for(Trading(), rate_limit=recurse_and_swallow))
        assert result.status is RecordingStatus.RECORDED
        assert seen == {"inner": RecordingRefusal.RECORDER_BUSY,
                        "other": RecordingRefusal.RECORDER_BUSY}, seen

    @pytest.mark.parametrize("position", [0, 2], ids=["entry", "per-lookup"])
    def test_a29_recursive_invocation_from_the_clock(self, tmp_path,
                                                     sessions, position):
        ids, s = journal(tmp_path, sessions, n=2)
        start = T0 + dt.timedelta(hours=1)

        def recurse():
            run(s, client_for(Trading()))

        values = [start, start + dt.timedelta(seconds=1)]
        values.insert(position, recurse)
        before = _sha(tmp_path)
        with pytest.raises(SubmissionObservationRecordingRefused) as info:
            run(s, client_for(Trading()), Stepper(values=values))
        assert info.value.reason is RecordingRefusal.RECORDER_BUSY
        assert _sha(tmp_path) == before
        assert run(s, client_for(Trading())).status is \
            RecordingStatus.RECORDED

    def test_a30_state_change_during_lookup_stops_at_that_record(
            self, tmp_path, sessions):
        ids, s = journal(tmp_path, sessions, n=3)
        j = ids[1]

        def transition_then_answer(cid):
            s.writer.append_transition_at_next_seq(
                _tr(cid, S.AMBIGUOUS, S.UNRESOLVED))
            return sdk_order(cid)

        result = run(s, client_for(Trading({j: transition_then_answer})))
        assert (result.status, result.unrecorded_reason,
                result.unrecorded_client_order_id) == (
            RecordingStatus.STOPPED, UnrecordedReason.APPEND_REFUSED, j)
        assert result.recorded == (ids[0],)
        assert [r.client_order_id
                for r in s.writer.submission_observations.latest] == [ids[0]]

    def test_a31_f8_transition_held_id_conflict_during_the_pass(
            self, tmp_path, sessions):
        ids = build(tmp_path, [(1, S.AMBIGUOUS, {}, None),
                               (2, S.AMBIGUOUS, {}, None)])
        a, b = ids[1], ids[2]
        s = open_session(tmp_path, sessions)

        def b_takes_x_then_answer(cid):
            s.writer.append_transition_at_next_seq(
                _tr(b, S.AMBIGUOUS, S.UNRESOLVED, X))
            return sdk_order(cid, id=X)

        result = run(s, client_for(Trading({a: b_takes_x_then_answer,
                                            b: absent()})))
        # Whichever record the writer reaches first is refused: a's id is
        # now transition-held by b, and b's observed state is stale.
        assert result.status is RecordingStatus.STOPPED
        assert result.unrecorded_reason is UnrecordedReason.APPEND_REFUSED
        assert a not in result.recorded
        assert X not in dict(s.writer.submission_observations.owners)
        assert dict(s.writer.submission_observations.reservations) == {}

    @pytest.mark.parametrize("where", ["client", "clock"])
    def test_a32_callback_closes_the_session(self, tmp_path, sessions,
                                             where):
        ids, s = journal(tmp_path, sessions, n=2)
        before = _sha(tmp_path)
        start = T0 + dt.timedelta(hours=1)

        def closing(cid=None):
            s.close()
            return sdk_order(cid) if cid else start + dt.timedelta(seconds=1)

        if where == "client":
            result = run(s, client_for(Trading({ids[0]: closing})))
        else:
            result = run(s, client_for(Trading()),
                         Stepper(values=[start, closing]))
        assert (result.status, result.unrecorded_reason) == (
            RecordingStatus.NOT_RECORDED, UnrecordedReason.WRITER_NOT_READY)
        assert result.lookups == 1 and _sha(tmp_path) == before

    @pytest.mark.parametrize("make", [
        lambda c: OrderEvidenceResult.__new__(type(
            "Sub", (OrderEvidenceResult,), {})),
        lambda c: OrderLookupResult(outcome=OrderLookupOutcome.FOUND,
                                    client_order_id=c, order={}),
        lambda c: evidence(c, outcome="found"),
        lambda c: evidence(c.encode(), absent=True),
        lambda c: evidence(c + "x", absent=True),
        lambda c: evidence(c, order=[1]),
        lambda c: evidence(c, order=type("D", (dict,), {})()),
        lambda c: evidence(c, order={"qty": 1}),
        lambda c: evidence(c, order={"qty": "1"}),
        lambda c: evidence(c, order={"filled_qty": True}),
        lambda c: evidence(c, http_status=200),
        lambda c: evidence(c, absent=True, http_status=None,
                           broker_code=None),
        lambda c: evidence(c, absent=True, broker_code=True),
        lambda c: evidence(c, absent=True,
                           outcome=OrderLookupOutcome.PERMANENT_FAILURE),
        lambda c: evidence(c, absent=True,
                           outcome=OrderLookupOutcome.INCONCLUSIVE),
        lambda c: evidence(c, absent=True, http_status=None,
                           broker_code=None, order={},
                           outcome=OrderLookupOutcome.INCONCLUSIVE),
        lambda c: evidence(c, absent=True, http_status=None,
                           broker_code=None, exception_type=7,
                           outcome=OrderLookupOutcome.INCONCLUSIVE),
        lambda c: evidence(c, filled_qty_present=None),
        lambda c: evidence(c, filled_qty_present=1),
        lambda c: evidence(c, filled_qty_present="False"),
        lambda c: evidence(c, legs_present=None),
        lambda c: evidence(c, order_class=7),
        lambda c: evidence(c, replaces=uuid.uuid4()),
        lambda c: evidence(c, replaced_by=b"x"),
        lambda c: evidence(c, absent=True, filled_qty_present=False),
        lambda c: evidence(c, absent=True, legs_present=False),
    ], ids=["subclass", "old-result-type", "non-member", "bytes-id",
            "other-id", "list-order", "dict-subclass", "int-qty", "str-qty",
            "bool-fill", "found-with-status", "bare-absent", "bool-code",
            "permanent-404", "inconclusive-absent-shape",
            "inconclusive-with-order", "int-exception-name",
            "presence-none", "presence-int", "presence-str", "legs-none",
            "int-order-class", "uuid-replaces", "bytes-replaced-by",
            "absent-with-presence", "absent-with-legs"])
    def test_a37_malformed_results_stop_before_classification(
            self, tmp_path, sessions, make):
        ids, s = journal(tmp_path, sessions, n=2)
        client = client_for(Trading())
        real = client.lookup_order_evidence_by_client_order_id
        made = []

        # The shape check runs on what the genuine lookup returns; replace
        # that return on the CLASS so the instance-override refusal (D4)
        # stays out of the way.
        def lookup(self, cid):
            real(cid)
            made.append(cid)
            return make(cid)

        before = _sha(tmp_path)
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(AlpacaClient, "lookup_order_evidence_by_client_order_id",
                       lookup)
            result = run(s, client)
        assert (result.status, result.unrecorded_reason,
                result.unrecorded_client_order_id) == (
            RecordingStatus.NOT_RECORDED,
            UnrecordedReason.MALFORMED_LOOKUP_RESULT, ids[0])
        assert made == [ids[0]] and result.lookups == 1
        assert _sha(tmp_path) == before

    def test_a38_conversion_overflow(self, tmp_path, sessions):
        ids, s = journal(tmp_path, sessions, n=1)
        before = _sha(tmp_path)
        with pytest.raises(OverflowError):
            run(s, client_for(Trading({ids[0]: found(qty=10 ** 400)})))

        class D(dict):
            client_order_id = ids[0]

        body = D(id=str(uuid.uuid4()), client_order_id=ids[0],
                 filled_qty=10 ** 400)
        result = run(s, client_for(Trading({ids[0]: lambda c: body})))
        assert result.unrecorded_reason is \
            UnrecordedReason.MALFORMED_LOOKUP_RESULT
        assert _sha(tmp_path) == before

    def test_a39_f5_f17_lookup_exceptions_and_interrupts_propagate(
            self, tmp_path, sessions):
        ids, s = journal(tmp_path, sessions, n=3)
        before = _sha(tmp_path)
        cases = [(KeyboardInterrupt(), "trading"), (SystemExit(3), "trading"),
                 (ValueError("v"), "rate"), (TypeError("t"), "rate"),
                 (RuntimeError("r"), "rate")]
        for exc, where in cases:
            if where == "trading":
                trading = Trading({ids[1]: exc})
                client = client_for(trading)
            else:
                trading = Trading()
                count = []

                def rate(exc=exc, count=count):
                    count.append(1)
                    if len(count) == 2:
                        raise exc
                client = client_for(trading, rate_limit=rate)
            with pytest.raises(type(exc)) as info:
                run(s, client)
            assert info.value is exc
            assert len(trading.calls) == (2 if where == "trading" else 1)
        for over, exc_type in ((dict(qty="abc"), ValueError),
                               (dict(qty=10 ** 400), OverflowError)):
            with pytest.raises(exc_type):
                run(s, client_for(Trading({ids[2]: found(**over)})))
        assert _sha(tmp_path) == before
        assert s.writer.state is WriterState.READY

    def test_a40_guard_released_and_session_untouched_after_every_path(
            self, tmp_path, sessions):
        ids, s = journal(tmp_path, sessions, n=2)
        for client, clock in (
                (client_for(Trading({ids[0]: KeyboardInterrupt()})), None),
                (client_for(Trading()), Stepper(values=[RuntimeError()])),
                (client_for(Trading({ids[0]: found(qty=10 ** 400)})), None),
                (client_for(Trading(), paper=False), None)):
            with pytest.raises(BaseException):
                run(s, client, clock)
            assert REC._GUARD_SLOT == {}
            assert s.writer.state is WriterState.READY
        assert run(s, client_for(Trading())).status is \
            RecordingStatus.RECORDED

    def test_a40_proxy_residual_mutation_after_the_check(self, tmp_path,
                                                         sessions):
        """DOCUMENTED RESIDUAL, NOT ASSERTED SAFE: a result object mutated
        by a foreign thread after the shape check is outside the contract.
        Here the mutation happens inside the observer's own call; the
        mutated value is what gets classified."""
        ids, s = journal(tmp_path, sessions, n=1)
        real = OBS.classify_observation

        def mutate_then_classify(**kw):
            object.__setattr__(kw["result"], "http_status", 999)
            return real(**kw)

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(OBS, "classify_observation", mutate_then_classify)
            run(s, client_for(Trading({ids[0]: APIError(503)})))
        (record,) = s.writer.submission_observations.latest
        assert record.evidence.http_status == 999


# ===========================================================================
# The client's exception boundary (contract revision 4, §5.4; A51)
# ===========================================================================

def admission_inputs(replay):
    """Everything a recorded observation must leave unchanged."""
    return (
        replay.reconciliation,
        {c: (i.state, i.broker_order_id, i.prepared)
         for c, i in replay.intents.items()},
        dict(replay.prepared_digests), replay.terminal, replay.acknowledged,
        replay.cancel_reconciliation, replay.liquidation_reconciliation,
        replay.accepted_risk_trip, replay.mutation_reconciliation_required)


class TestClientBoundary:
    """
    The genuine `AlpacaClient` converts an ordinary exception raised INSIDE
    its `_trading` call into a shaped result; `_rate_limit` runs before that
    conversion. Both sides are exercised through the unmodified genuine
    lookup: nothing is forced through the layer that catches.
    """

    def _seen_results(self, monkeypatch):
        """Spy on what the genuine lookup returned to the proxy."""
        seen = []
        real = REC._lookup_shape_ok

        def spy(result, cid):
            ok = real(result, cid)
            seen.append((type(result), result.outcome, result.http_status,
                         result.broker_code, result.exception_type, ok))
            return ok

        monkeypatch.setattr(REC, "_lookup_shape_ok", spy)
        return seen

    def test_a51_nested_refusal_inside_trading_is_recorded_inconclusive(
            self, tmp_path, sessions, monkeypatch):
        (cid,), s = journal(tmp_path, sessions, n=1)
        before_gate = classify_replay_eligibility(s)
        before_inputs = admission_inputs(s.replay)
        before_rows = _rows(tmp_path)
        inner_trading = Trading()
        inner = {}

        def nested(c):
            # Nothing has been appended when the nested call is made.
            inner["rows_at_call"] = _rows(tmp_path)
            try:
                run(s, client_for(inner_trading))
            except SubmissionObservationRecordingRefused as exc:
                inner["reason"] = exc.reason
                inner["rows_after"] = _rows(tmp_path)
                raise
            inner["admitted"] = True

        seen = self._seen_results(monkeypatch)
        client = client_for(Trading({cid: nested}))
        # The genuine lookup method, not an override.
        assert type(client) is AlpacaClient
        assert "lookup_order_evidence_by_client_order_id" not in vars(client)
        result = run(s, client)

        # Inner: refused before any lookup or append of its own.
        assert inner == {"rows_at_call": before_rows,
                         "reason": RecordingRefusal.RECORDER_BUSY,
                         "rows_after": before_rows}
        assert inner_trading.calls == []
        # The client converted it through its genuine path: a returned,
        # exact, shape-valid INCONCLUSIVE naming the class, no codes.
        assert seen == [(OrderEvidenceResult, OrderLookupOutcome.INCONCLUSIVE,
                         None, None,
                         "SubmissionObservationRecordingRefused", True)]
        # Outer: exactly one durable LOOKUP_INCONCLUSIVE.
        assert result.status is RecordingStatus.RECORDED
        assert result.recorded == (cid,) and result.lookups == 1
        assert _rows(tmp_path) == before_rows + 1
        (record,) = s.writer.submission_observations.latest
        assert record.kind is K.LOOKUP_INCONCLUSIVE
        assert record.evidence == R.SubmissionLookupEvidence(
            None, None, "SubmissionObservationRecordingRefused")
        assert record.broker_order_id is None
        assert record.candidate_broker_order_id is None
        assert record.order_status is None and record.filled_quantity is None
        # Guard released: a later invocation is admitted.
        assert REC._GUARD_SLOT == {}
        assert run(s, client_for(Trading())).status is \
            RecordingStatus.RECORDED
        # Fresh replay: every obligation still blocking, admission inputs
        # identical, the durable evidence present.
        s.close()
        s2 = open_session(tmp_path, sessions)
        assert admission_inputs(s2.replay) == before_inputs
        after_gate = classify_replay_eligibility(s2)
        assert after_gate == before_gate
        assert after_gate.eligibility is \
            ReplayEligibility.RECONCILIATION_REQUIRED
        kinds = [r.kind for r in s2.replay.submission_observations.latest]
        assert kinds == [K.WORKING]                 # latest = the later pass
        assert dict(s2.replay.submission_observations.owners) == {
            sdk_order(cid).id: cid}
        assert _rows(tmp_path) == before_rows + 2

    def test_a51b_nested_refusal_from_rate_limit_propagates(
            self, tmp_path, sessions, monkeypatch):
        (cid,), s = journal(tmp_path, sessions, n=1)
        before_sha, before_state = _sha(tmp_path), \
            s.writer.submission_observations
        before_inputs = admission_inputs(s.replay)
        inner_trading, outer_trading = Trading(), Trading()
        raised = []

        def nested():
            try:
                run(s, client_for(inner_trading))
            except SubmissionObservationRecordingRefused as exc:
                raised.append(exc)
                raise

        seen = self._seen_results(monkeypatch)
        with pytest.raises(SubmissionObservationRecordingRefused) as info:
            run(s, client_for(outer_trading, rate_limit=nested))
        # Propagated unchanged: the same object the inner call raised.
        assert raised and info.value is raised[0]
        assert info.value.reason is RecordingRefusal.RECORDER_BUSY
        # No lookup reached either `_trading`; nothing was shaped or written.
        assert inner_trading.calls == [] and outer_trading.calls == []
        assert seen == []
        assert _sha(tmp_path) == before_sha
        assert s.writer.submission_observations is before_state
        assert s.writer.state is WriterState.READY
        # Guard cleanup.
        assert REC._GUARD_SLOT == {}
        assert run(s, client_for(Trading())).status is \
            RecordingStatus.RECORDED
        s.close()
        assert admission_inputs(fresh_replay(tmp_path)) == before_inputs


# ===========================================================================
# G1. An unreported fill (SDK `filled_qty` None) is never recorded as zero
# ===========================================================================

class TestUnreportedFill:

    def test_g1_valid_envelopes_pass_the_shape_check(self):
        """The malformed table's base shapes are themselves accepted."""
        assert REC._lookup_shape_ok(evidence("c"), "c")
        assert REC._lookup_shape_ok(evidence("c", filled_qty_present=False),
                                    "c")
        assert REC._lookup_shape_ok(evidence("c", absent=True), "c")

    @pytest.mark.parametrize("status", ["canceled", "expired", "new",
                                        "mystery", "filled"])
    def test_g1_recorded_as_a_check_only_candidate_and_debt_survives(
            self, tmp_path, sessions, status):
        (cid,), s = journal(tmp_path, sessions, n=1)
        before, inputs = classify_replay_eligibility(s), \
            admission_inputs(s.replay)
        result = run(s, client_for(Trading({cid: found(
            id=X, status=status, filled_qty=None)})))
        assert result.status is RecordingStatus.RECORDED
        assert result.obligations_remaining_blocking == (cid,)
        assert_still_blocked(tmp_path, s, before, sessions)
        replay = sessions[-1].replay
        assert admission_inputs(replay) == inputs
        state = replay.submission_observations
        (record,) = state.latest
        assert record.kind is K.INCONSISTENT_FIELDS
        assert record.mismatched_fields == ("filled_qty",)
        assert record.broker_order_id is None
        assert record.candidate_broker_order_id == X
        assert record.order_status is None and record.filled_quantity is None
        assert dict(state.owners) == {} and dict(state.reservations) == {}
        assert dict(state.candidates) == {X: frozenset({cid})}

    def test_g1_explicit_zero_and_partial_fill_are_unchanged(
            self, tmp_path, sessions):
        ids, s = journal(tmp_path, sessions, n=2)
        run(s, client_for(Trading({
            ids[0]: found(id=X, status="canceled", filled_qty=0),
            ids[1]: found(id=Y, status="canceled", filled_qty="0.4",
                          filled_avg_price="100")})))
        s.close()
        state = fresh_replay(tmp_path).submission_observations
        assert [(r.kind, r.broker_order_id, r.filled_quantity)
                for r in state.latest] == [(K.TERMINAL_DEAD, X, 0.0),
                                           (K.TERMINAL_DEAD, Y, 0.4)]
        assert dict(state.owners) == {X: ids[0], Y: ids[1]}

    def test_g1_a_candidate_reserves_nothing_against_another_intent(
            self, tmp_path, sessions):
        ids, s = journal(tmp_path, sessions, n=2)
        a, b = ids
        assert run(s, client_for(Trading({
            a: found(id=X, filled_qty=None), b: absent()}))).status is \
            RecordingStatus.RECORDED
        assert run(s, client_for(Trading({
            a: absent(), b: found(id=X)}))).status is RecordingStatus.RECORDED
        s.close()
        state = fresh_replay(tmp_path).submission_observations
        assert dict(state.owners) == {X: b}
        assert dict(state.candidates) == {X: frozenset({a})}

    def test_g1_candidate_conflicts_write_nothing(self, tmp_path, sessions):
        ids = build(tmp_path, [(1, S.AMBIGUOUS, {}, None),
                               (2, S.UNRESOLVED, {}, X),
                               (3, S.AMBIGUOUS, {}, None)])
        s = open_session(tmp_path, sessions)
        ok = {ids[1]: absent(), ids[2]: found(id=X), ids[3]: absent()}
        # Held through a transition: the observer aborts.
        before = _sha(tmp_path)
        with pytest.raises(SubmissionObservationAborted) as info:
            run(s, client_for(Trading({**ok, ids[1]: found(
                id=X, filled_qty=None)})))
        assert info.value.reason is AbortReason.BROKER_ID_CONFLICT
        assert _sha(tmp_path) == before
        # Reserved by an earlier observation: the preflight refuses.
        assert run(s, client_for(Trading({**ok, ids[3]: found(id=Y)}))
                   ).status is RecordingStatus.RECORDED
        before = _sha(tmp_path)
        result = run(s, client_for(Trading({**ok, ids[1]: found(
            id=Y, filled_qty=None)})))
        assert (result.status, result.unrecorded_reason,
                result.unrecorded_client_order_id) == (
            RecordingStatus.NOT_RECORDED, UnrecordedReason.OWNERSHIP_CONFLICT,
            ids[1])
        assert _sha(tmp_path) == before

    def test_g1_a_wrong_identity_still_aborts(self, tmp_path, sessions):
        (cid,), s = journal(tmp_path, sessions, n=1)
        before = _sha(tmp_path)
        with pytest.raises(SubmissionObservationAborted) as info:
            run(s, client_for(Trading({cid: lambda c: sdk_order(
                c + "-other", filled_qty=None)})))
        assert info.value.reason is AbortReason.IDENTITY_MISMATCH
        assert _sha(tmp_path) == before

    def test_g1_absent_attribute_and_unconvertible_value_still_raise(
            self, tmp_path, sessions):
        """Existing fail-closed behaviour, not reclassified as missing."""
        (cid,), s = journal(tmp_path, sessions, n=1)
        before = _sha(tmp_path)

        def no_attribute(c):
            order = sdk_order(c)
            del order.filled_qty
            return order

        for answer, exc in ((no_attribute, AttributeError),
                            (found(filled_qty="abc"), ValueError)):
            with pytest.raises(exc):
                run(s, client_for(Trading({cid: answer})))
        assert _sha(tmp_path) == before
        assert s.writer.state is WriterState.READY

    def test_g1_the_old_lookup_is_never_called(self, tmp_path, sessions,
                                               monkeypatch):
        def bomb(self, cid):
            raise AssertionError("old lookup reached")
        monkeypatch.setattr(AlpacaClient, "lookup_order_by_client_order_id",
                            bomb)
        ids, s = journal(tmp_path, sessions, n=2)
        trading = Trading()
        assert run(s, client_for(trading)).status is RecordingStatus.RECORDED
        assert trading.calls == ids


# ===========================================================================
# F. Fault injection and three-set durability reporting
# ===========================================================================

class TestFaults:

    def _pass(self, base, sessions, monkeypatch, kind, k, n=3):
        ids, s = journal(base, sessions, n=n)
        with Faults(monkeypatch, kind, at=k):
            with pytest.raises(BaseException) as info:
                run(s, client_for(Trading()))
        return ids, s, info.value

    @pytest.mark.parametrize("kind,truth", [
        ("write", 0), ("partial", "torn"), ("barrier", 1), ("after", 1)])
    @pytest.mark.parametrize("k", [1, 2])
    def test_f1_to_f4_uncertain_append(self, tmp_path, sessions,
                                       monkeypatch, kind, truth, k):
        ids, s, exc = self._pass(tmp_path, sessions, monkeypatch, kind, k)
        assert type(exc) is SubmissionObservationAppendUncertain
        assert exc.recorded == tuple(ids[:k - 1])
        assert exc.uncertain_client_order_id == ids[k - 1]
        assert exc.not_attempted == tuple(ids[k:])
        assert exc.obligations_remaining_blocking == tuple(ids)
        assert exc.lookups == 3
        assert exc.__cause__ is exc.cause
        assert set(exc.recorded) | {exc.uncertain_client_order_id} | \
            set(exc.not_attempted) == set(ids)
        assert s.writer.state is WriterState.POISONED
        s.close()                                            # F12: test only
        try:
            replay = fresh_replay(tmp_path)
            assert truth != "torn"
            assert len(replay.submission_observations.latest) == \
                k - 1 + truth
            assert replay.reconciliation == s.replay.reconciliation
            s2 = open_session(tmp_path, sessions)            # F12
            assert s2.writer.state is WriterState.READY
        except JournalTailDamageError:
            assert truth == "torn"

    def test_f6_interrupt_between_appends(self, tmp_path, sessions):
        ids, s = journal(tmp_path, sessions, n=3)
        real = s.writer.append_submission_observation_at_next_seq
        done = []

        def append(record):
            result = real(record)
            done.append(1)
            if len(done) == 1:
                raise KeyboardInterrupt()
            return result

        s.writer.append_submission_observation_at_next_seq = append
        with pytest.raises(KeyboardInterrupt) as info:
            run(s, client_for(Trading()))
        assert type(info.value) is KeyboardInterrupt
        assert s.writer.state is WriterState.READY
        assert len(fresh_replay_after(tmp_path, s)) == 1

    @pytest.mark.parametrize("kind", ["interrupt-write", "interrupt-barrier"])
    def test_f7_interrupt_inside_write_or_barrier(self, tmp_path, sessions,
                                                  monkeypatch, kind):
        ids, s, exc = self._pass(tmp_path, sessions, monkeypatch, kind, 2)
        assert type(exc) is KeyboardInterrupt
        assert s.writer.state is WriterState.POISONED

    def test_f11_identity_mismatch_aborts(self, tmp_path, sessions):
        ids, s = journal(tmp_path, sessions, n=2)
        before = _sha(tmp_path)
        with pytest.raises(SubmissionObservationAborted) as info:
            run(s, client_for(Trading({ids[0]: lambda c: sdk_order(
                c, client_order_id="someone-else")})))
        assert info.value.reason is AbortReason.IDENTITY_MISMATCH
        assert _sha(tmp_path) == before

    def test_f13_another_appender_poisons_before_ours(
            self, tmp_path, sessions, monkeypatch):
        ids, s = journal(tmp_path, sessions, n=3)
        real = s.writer.append_submission_observation_at_next_seq
        calls = []

        def append(record):
            calls.append(1)
            if len(calls) == 2:
                with Faults(monkeypatch, "write", at=1):
                    with pytest.raises(JournalDurabilityError):
                        s.writer.append_transition_at_next_seq(
                            _tr(ids[2], S.AMBIGUOUS, S.UNRESOLVED))
            return real(record)

        s.writer.append_submission_observation_at_next_seq = append
        # R-W1 OD-3: OUR append was refused at entry and did not start; the
        # EARLIER append is what is unresolved. Not a clean refusal and not
        # a claim that our record is uncertain.
        result = run(s, client_for(Trading()))
        assert result.status is RecordingStatus.STOPPED
        assert result.unrecorded_reason is \
            UnrecordedReason.PRIOR_APPEND_UNCERTAIN
        assert result.recorded == (ids[0],)
        assert result.unrecorded_client_order_id == ids[1]
        assert result.not_attempted == (ids[2],)

    def test_f14_append_waits_for_another_lock_holder(self, tmp_path,
                                                      sessions):
        ids, s = journal(tmp_path, sessions, n=2)
        held, release = threading.Event(), threading.Event()

        def hold():
            with s.writer._lock:
                held.set()
                release.wait(JOIN)

        holder = threading.Thread(target=hold)
        real = s.writer.append_submission_observation_at_next_seq

        def append(record):
            if not holder.is_alive() and not held.is_set():
                holder.start()
                assert held.wait(JOIN)
                threading.Timer(0.2, release.set).start()
            return real(record)

        s.writer.append_submission_observation_at_next_seq = append
        t, box = in_thread(lambda: run(s, client_for(Trading())))
        t.join(JOIN)
        holder.join(JOIN)
        assert not t.is_alive()
        assert box["value"].status is RecordingStatus.RECORDED

    def test_f15_observation_state_read_raises(self, tmp_path, sessions,
                                               monkeypatch):
        ids, s = journal(tmp_path, sessions, n=2)
        boom = LookupError("state")

        def raiser(self):
            raise boom

        monkeypatch.setattr(MutationJournalWriter, "submission_observations",
                            property(raiser))
        before = _sha(tmp_path)
        with pytest.raises(LookupError) as info:
            run(s, client_for(Trading()))
        assert info.value is boom and _sha(tmp_path) == before

    def test_f16_per_lookup_clock_raises(self, tmp_path, sessions):
        ids, s = journal(tmp_path, sessions, n=3)
        start = T0 + dt.timedelta(hours=1)
        boom = RuntimeError("clock")
        trading = Trading()
        with pytest.raises(RuntimeError) as info:
            run(s, client_for(trading),
                Stepper(values=[start, start + dt.timedelta(seconds=1),
                                boom]))
        assert info.value is boom and trading.calls == ids[:2]
        assert s.writer.submission_observations.latest == ()

    def test_f18_a_foreign_pass_stop_is_not_a_stop(self, tmp_path,
                                                   sessions):
        ids, s = journal(tmp_path, sessions, n=2)
        foreign = REC._PassStop(object(),
                                UnrecordedReason.WRITER_NOT_READY, None)

        def rate():
            raise foreign

        with pytest.raises(REC._PassStop) as info:
            run(s, client_for(Trading(), rate_limit=rate))
        assert info.value is foreign


def fresh_replay_after(base, s):
    s.close()
    return fresh_replay(base).submission_observations.latest


# ===========================================================================
# The recorder guard (A41-A50). The pass body is stubbed.
# ===========================================================================

class Injected(KeyboardInterrupt):
    """Private marker; never a real Ctrl-C."""


class RaiseInjector:
    """Raise `Injected` before the n-th traced bytecode of *codes*."""

    def __init__(self, codes, n):
        self.codes, self.n, self.count, self.where = codes, n, 0, None

    def glob(self, frame, event, arg):
        if event == "call" and frame.f_code in self.codes:
            frame.f_trace_opcodes = True
            frame.f_trace_lines = False
            return self.local
        return None

    def local(self, frame, event, arg):
        if event == "opcode":
            self.count += 1
            if self.count == self.n:
                self.where = (frame.f_code.co_name, frame.f_lasti)
                raise Injected()
        return self.local


GUARD_CODES = {REC.record_submission_observations.__code__,
               REC._claim_guard.__code__, REC._release_guard.__code__}


def guard_state():
    ref = REC._GUARD_SLOT.get(REC._GUARD_KEY)
    if ref is None:
        return "free"
    return "live" if ref() is not None else "orphaned"


def stub_call():
    return record_submission_observations(session=None, client=None)


@pytest.fixture
def stubbed(monkeypatch):
    monkeypatch.setattr(REC, "_run_pass", lambda *a: "done")


def next_entry():
    try:
        return stub_call()
    except SubmissionObservationRecordingRefused as exc:
        return exc.reason


class TestGuard:

    def test_a41_one_interrupt_at_any_boundary_never_strands(
            self, stubbed):
        unraisable = []
        old_hook = sys.unraisablehook
        sys.unraisablehook = unraisable.append
        outcomes = collections.Counter()
        regions = set()
        try:
            n = 0
            while True:
                n += 1
                inj = RaiseInjector(GUARD_CODES, n)
                in_handler = None
                sys.settrace(inj.glob)
                try:
                    stub_call()
                except Injected:
                    in_handler = guard_state()
                finally:
                    sys.settrace(None)
                if inj.where is None:
                    break
                outcomes[in_handler] += 1
                regions.add(inj.where[0])
                assert in_handler == "free", (n, inj.where)
                assert next_entry() == "done", (n, inj.where)
        finally:
            sys.unraisablehook = old_hook
        assert n > 30 and outcomes == {"free": n - 1}, (n, outcomes)
        assert regions == {"record_submission_observations", "_claim_guard",
                           "_release_guard"}
        assert unraisable == []

    def test_a41_injections_land_in_e2_and_e4a(self, stubbed, monkeypatch):
        """Ownership-committed (E2) and attempt-1-before-delete (E4a)
        boundaries are reached, identified by observed state."""
        e2 = e4a = 0
        n = 0
        observed = {}
        real_release = REC._release_guard

        def watching_release(token):
            observed.setdefault("attempts", []).append(guard_state())
            return real_release(token)

        monkeypatch.setattr(REC, "_release_guard", watching_release)
        codes = {REC.record_submission_observations.__code__,
                 REC._claim_guard.__code__, real_release.__code__}
        while True:
            n += 1
            observed.clear()
            inj = RaiseInjector(codes, n)
            sys.settrace(inj.glob)
            try:
                stub_call()
            except Injected:
                pass
            finally:
                sys.settrace(None)
            if inj.where is None:
                break
            attempts = observed.get("attempts", [])
            if inj.where[0] == "_claim_guard" and attempts[:1] == ["live"]:
                e2 += 1
            if inj.where[0] == "_release_guard" and \
                    attempts == ["live", "live"]:
                e4a += 1
            assert guard_state() == "free"
        assert e2 > 0 and e4a > 0, (e2, e4a)

    def test_a42_single_interrupt_in_attempt_one_retained(self, stubbed):
        inj = RaiseInjector({REC._release_guard.__code__}, 1)
        kept = None
        sys.settrace(inj.glob)
        try:
            stub_call()
        except Injected as exc:
            kept = exc
        finally:
            sys.settrace(None)
        assert kept is not None and guard_state() == "free"
        assert next_entry() == "done"
        del kept

    def test_a43_repeated_interruption_inside_cleanup(self, stubbed,
                                                      monkeypatch):
        cleanup_start = min(
            i.offset for i in __import__("dis").get_instructions(
                REC.record_submission_observations)
            if i.argval == "_release_guard")
        real_slot = REC._GUARD_SLOT
        unraisable = []
        old_hook = sys.unraisablehook
        sys.unraisablehook = unraisable.append

        class FaultySlot(dict):
            def __init__(self, inj):
                super().__init__()
                self.inj, self.second = inj, False

            def get(self, *a):
                if self.inj.where is not None and not self.second:
                    self.second = True
                    raise Injected()
                return dict.get(self, *a)

        stranded, free = [], 0
        try:
            n = 0
            while True:
                n += 1
                inj = RaiseInjector(GUARD_CODES, n)
                slot = FaultySlot(inj)
                monkeypatch.setattr(REC, "_GUARD_SLOT", slot)
                kept = None
                sys.settrace(inj.glob)
                try:
                    stub_call()
                except Injected as exc:
                    kept = exc
                finally:
                    sys.settrace(None)
                if inj.where is None:
                    break
                slot.inj = RaiseInjector(set(), 0)
                if dict.get(slot, REC._GUARD_KEY) is None:
                    free += 1
                    continue
                in_cleanup = inj.where[0] == "_release_guard" or (
                    inj.where[1] >= cleanup_start)
                assert in_cleanup and slot.second, inj.where
                retained = next_entry()
                del kept
                gc.collect()
                dropped = next_entry()
                gc.collect()
                stranded.append((retained, dropped, next_entry()))
        finally:
            monkeypatch.setattr(REC, "_GUARD_SLOT", real_slot)
            sys.unraisablehook = old_hook
        assert stranded and free > 0
        assert set(stranded) == {(RecordingRefusal.RECORDER_BUSY,
                                  RecordingRefusal.RECORDER_GUARD_ORPHANED,
                                  RecordingRefusal.RECORDER_GUARD_ORPHANED)}
        assert unraisable == []
        assert next_entry() == "done"

    def test_a44_fault_free_contention(self, monkeypatch):
        lock = threading.Lock()
        active, peak = [0], [0]
        counts = collections.Counter()

        def body(*a):
            with lock:
                active[0] += 1
                peak[0] = max(peak[0], active[0])
            for _ in range(50):
                pass
            with lock:
                active[0] -= 1
            return "done"

        monkeypatch.setattr(REC, "_run_pass", body)
        barrier = threading.Barrier(8)

        def worker():
            barrier.wait()
            for _ in range(3000):
                try:
                    stub_call()
                    counts["entered"] += 1
                except SubmissionObservationRecordingRefused as exc:
                    counts[exc.reason] += 1

        interval = sys.getswitchinterval()
        sys.setswitchinterval(1e-6)
        threads = [threading.Thread(target=worker) for _ in range(8)]
        try:
            for t in threads:
                t.start()
            for t in threads:
                t.join(60)
        finally:
            sys.setswitchinterval(interval)
        assert not any(t.is_alive() for t in threads)
        assert peak[0] == 1
        assert counts[RecordingRefusal.RECORDER_BUSY] > 0
        assert counts[RecordingRefusal.RECORDER_GUARD_ORPHANED] == 0
        assert guard_state() == "free" and next_entry() == "done"

    def test_a45_body_exceptions_and_interrupts(self, monkeypatch):
        for exc in (ValueError("v"), TypeError("t"), RuntimeError("r"),
                    OverflowError("o"), KeyboardInterrupt(), SystemExit(3),
                    GeneratorExit()):
            def body(*a, exc=exc):
                raise exc
            monkeypatch.setattr(REC, "_run_pass", body)
            with pytest.raises(BaseException) as info:
                stub_call()
            assert info.value is exc and guard_state() == "free"
        monkeypatch.setattr(REC, "_run_pass", lambda *a: "done")
        assert next_entry() == "done"

    def test_a46_no_diversion_on_the_concurrent_refusal_path(
            self, monkeypatch):
        kept, entered, release = [], threading.Event(), threading.Event()

        def owner_body(*a):
            def refuse():
                try:
                    stub_call()
                except SubmissionObservationRecordingRefused as exc:
                    kept.append(exc)              # retained (e.g. logged)
            t = threading.Thread(target=refuse)
            t.start()
            t.join(JOIN)
            return "owner"

        monkeypatch.setattr(REC, "_run_pass", owner_body)
        unraisable, late = [], []
        returned = []

        def tracer(frame, event, arg):
            if event == "call" and frame.f_code.co_filename == REC.__file__:
                if returned:
                    late.append(frame.f_code.co_name)
            if event == "return" and frame.f_code is \
                    REC.record_submission_observations.__code__:
                returned.append(1)
            return tracer

        old_hook = sys.unraisablehook
        sys.unraisablehook = unraisable.append
        sys.settrace(tracer)
        try:
            assert stub_call() == "owner"
            kept.clear()
            gc.collect()
        finally:
            sys.settrace(None)
            sys.unraisablehook = old_hook
        assert late == [] and unraisable == []
        assert guard_state() == "free"

    def test_a49_real_signal_stress(self, stubbed):
        if not hasattr(signal, "setitimer") or \
                threading.current_thread() is not threading.main_thread():
            pytest.skip("POSIX real-signal stress needs the main thread")
        armed = [False]
        landed = collections.Counter()
        anomalies, unraisable = [0], []

        def on_alarm(signum, frame):
            if armed[0]:
                armed[0] = False
                raise Injected()

        old = signal.signal(signal.SIGALRM, on_alarm)
        old_hook = sys.unraisablehook
        sys.unraisablehook = unraisable.append
        deadline = time.monotonic() + 2.0
        signal.setitimer(signal.ITIMER_REAL, 0.00005, 0.00005)
        try:
            while time.monotonic() < deadline:
                if REC._GUARD_SLOT:
                    anomalies[0] += 1
                    REC._GUARD_SLOT.clear()
                try:
                    armed[0] = True
                    stub_call()
                    armed[0] = False
                except Injected as exc:
                    tb = exc.__traceback__
                    names = []
                    while tb is not None:
                        names.append(tb.tb_frame.f_code.co_name)
                        tb = tb.tb_next
                    landed[names[-2] if names[-1] == "on_alarm"
                           else names[-1]] += 1
        finally:
            armed[0] = False
            signal.setitimer(signal.ITIMER_REAL, 0, 0)
            signal.signal(signal.SIGALRM, old)
            sys.unraisablehook = old_hook
        inside = sum(v for k, v in landed.items() if k in (
            "record_submission_observations", "_claim_guard",
            "_release_guard"))
        assert anomalies[0] == 0 and unraisable == []
        assert inside > 0, dict(landed)
        assert next_entry() == "done"

    def test_a50_idempotent_identity_checked_release(self, stubbed):
        mine, other = REC._PassToken(), REC._PassToken()
        REC._claim_guard(mine)
        REC._release_guard(other)
        assert guard_state() == "live"
        REC._release_guard(mine)
        REC._claim_guard(other)
        REC._release_guard(mine)                  # stale second attempt
        assert REC._GUARD_SLOT[REC._GUARD_KEY]() is other
        REC._release_guard(other)
        assert guard_state() == "free"


# ===========================================================================
# Module identity (A47)
# ===========================================================================

class TestModuleIdentity:

    def test_a47_alias_path_and_main_loading_are_refused(self):
        path = REC.__file__
        spec = importlib.util.spec_from_file_location(
            "_recorder_alias", path)
        with pytest.raises(ImportError, match="alias or path loading"):
            spec.loader.exec_module(importlib.util.module_from_spec(spec))
        with pytest.raises(ImportError):
            runpy.run_path(path)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            with pytest.raises(ImportError):
                runpy.run_module("core.submission_observation_recorder",
                                 run_name="__main__")
        assert sys.modules["core.submission_observation_recorder"] is REC

    def test_a47_reload_is_refused_and_exclusion_survives(self,
                                                          monkeypatch):
        entered, release = threading.Event(), threading.Event()

        def holding(*a):
            entered.set()
            assert release.wait(JOIN)
            return "held"

        monkeypatch.setattr(REC, "_run_pass", holding)
        slot, claim = REC._GUARD_SLOT, REC._claim_guard
        t, box = in_thread(stub_call)
        assert entered.wait(JOIN)
        try:
            with pytest.raises(ImportError, match="reloading"):
                importlib.reload(REC)
            assert REC._GUARD_SLOT is slot and REC._claim_guard is claim
            assert sys.modules["core.submission_observation_recorder"] is REC
            with pytest.raises(SubmissionObservationRecordingRefused) as info:
                stub_call()
            assert info.value.reason is RecordingRefusal.RECORDER_BUSY
        finally:
            release.set()
            t.join(JOIN)
        assert box["value"] == "held"


# ===========================================================================
# Census (A24, A48)
# ===========================================================================

RECORDER = REPO / "core" / "submission_observation_recorder.py"


def _tree():
    return ast.parse(RECORDER.read_text())


def _production_files():
    return sorted((REPO / "core").glob("*.py")) + [
        p for p in (REPO / "main.py", REPO / "streamlit_app.py")
        if p.exists()]


def _attrs_on(tree, *roots):
    """Attribute names read off `name` or `self.name` for each root."""
    found = set()
    for n in ast.walk(tree):
        if not isinstance(n, ast.Attribute):
            continue
        v = n.value
        if isinstance(v, ast.Name) and v.id in roots:
            found.add(n.attr)
        if isinstance(v, ast.Attribute) and isinstance(v.value, ast.Name) \
                and v.value.id == "self" and v.attr in roots:
            found.add(n.attr)
    return found


class TestCensus:

    def test_a24_zero_production_callers(self):
        hits = []
        for f in _production_files():
            if f == RECORDER:
                continue
            for n in ast.walk(ast.parse(f.read_text())):
                if isinstance(n, ast.ImportFrom) and n.module and \
                        "submission_observation_recorder" in n.module:
                    hits.append(f.name)
                if isinstance(n, ast.Import) and any(
                        "submission_observation_recorder" in a.name
                        for a in n.names):
                    hits.append(f.name)
                if isinstance(n, (ast.Name, ast.Attribute)) and getattr(
                        n, "id", getattr(n, "attr", "")) == \
                        "record_submission_observations":
                    hits.append(f.name)
        # F17 OBSERVATION COMMAND (invocation contract REVISION 1, C8): the
        # ONE sanctioned production caller -- exactly one import of this
        # module and exactly one reference to the entry point (its single
        # call), both in the explicitly invoked PAPER command. Nothing else.
        assert hits == ["submission_observation_command.py",
                        "submission_observation_command.py"], hits

    def test_a24_imports(self):
        modules = {n.module for n in ast.walk(_tree())
                   if isinstance(n, ast.ImportFrom)}
        plain = {a.name for n in ast.walk(_tree())
                 if isinstance(n, ast.Import) for a in n.names}
        assert {m for m in modules if m and m.startswith("core.")} == {
            "core.alpaca_client", "core.mutation_journal",
            "core.mutation_journal_record", "core.mutation_journal_session",
            "core.submission_recovery_observer"}, modules
        assert plain == {"datetime", "logging", "weakref"}, plain
        assert "threading" not in plain | modules

    def test_a24_client_and_writer_surfaces(self):
        tree = _tree()
        assert _attrs_on(tree, "client", "_client") == {
            "is_paper", "account_identity",
            "lookup_order_evidence_by_client_order_id"}
        assert _attrs_on(tree, "writer", "_writer") == {
            "state", "mode", "fingerprint", "submission_observations",
            "append_submission_observation_at_next_seq",
            # R-W1 OD-3: read-only unresolved-durability predicate.
            "durability_unresolved"}

    def test_a24_names_nothing_banned(self):
        names = set()
        for n in ast.walk(_tree()):
            if isinstance(n, ast.Attribute):
                names.add(n.attr)
            elif isinstance(n, ast.Name):
                names.add(n.id)
        banned = {"next_seq", "append_prepared", "append_transition",
                  "close", "_trading", "_with_retry", "_mutate_once",
                  "submit_order", "cancel_order", "cancel_orders",
                  "liquidate_all", "replace_order_by_id", "revoke", "grant",
                  "evaluate", "consume_trip", "last_observation",
                  "UNRESOLVED", "classify_observation"}
        assert not names & banned, names & banned
        assert not [n for n in names if re.match(
            r"append_(cancel|liquidation|risk)_", n)]
        assert "lookup_order_by_broker_order_id" not in RECORDER.read_text()

    def test_a48_guard_shape(self):
        tree = _tree()
        body = tree.body
        checks = [i for i, n in enumerate(body) if isinstance(n, ast.If)]
        defs = [i for i, n in enumerate(body)
                if isinstance(n, (ast.FunctionDef, ast.ClassDef, ast.Assign,
                                  ast.AnnAssign))]
        assert len(checks) >= 2 and checks[1] < min(defs)
        assert "__name__" in ast.dump(body[checks[0]])
        assert "_GUARD_SLOT" in ast.dump(body[checks[1]])
        # Mutation sites of the slot.
        sites = []
        for fn in (n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)):
            for n in ast.walk(fn):
                if isinstance(n, ast.Call) and isinstance(
                        n.func, ast.Attribute) and isinstance(
                        n.func.value, ast.Name) and \
                        n.func.value.id == "_GUARD_SLOT" and \
                        n.func.attr not in ("get",):
                    sites.append((fn.name, n.func.attr))
                if isinstance(n, ast.Delete):
                    sites.append((fn.name, "del"))
        assert sorted(sites) == [("_claim_guard", "setdefault"),
                                 ("_release_guard", "del")], sites
        # No finalization hook of any kind.
        text = RECORDER.read_text()
        for n in ast.walk(tree):
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) \
                    and n.func.attr == "ref":
                assert len(n.args) == 1 and not n.keywords
        for word in ("finalize", "WeakValueDictionary", "WeakKeyDictionary",
                     "__del__", "atexit", "reset", "force_release"):
            assert not any(isinstance(n, (ast.Name, ast.Attribute,
                                          ast.FunctionDef)) and word in (
                getattr(n, "id", "") + getattr(n, "attr", "")
                + getattr(n, "name", "")) for n in ast.walk(tree)), word
        assert "import atexit" not in text
        # The entry point: two nested try/finally, each releasing the token,
        # and the token appears nowhere else.
        (entry,) = [n for n in body if isinstance(n, ast.FunctionDef)
                    and n.name == "record_submission_observations"]
        outer = [n for n in entry.body if isinstance(n, ast.Try)]
        assert len(outer) == 1 and len(outer[0].body) == 1
        inner = outer[0].body[0]
        assert isinstance(inner, ast.Try)
        for clause in (outer[0].finalbody, inner.finalbody):
            assert ast.dump(clause[0]) == ast.dump(ast.parse(
                "_release_guard(token)").body[0])
        assert ast.dump(inner.body[0]) == ast.dump(ast.parse(
            "_claim_guard(token)").body[0])
        uses = [n for n in ast.walk(entry)
                if isinstance(n, ast.Name) and n.id == "token"]
        assert len(uses) == 4, len(uses)       # assignment, claim, 2 releases
        for fn in (n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)
                   and n.name not in ("record_submission_observations",
                                      "_claim_guard", "_release_guard")):
            assert not any(isinstance(n, ast.Name) and n.id == "token"
                           for n in ast.walk(fn)), fn.name

    def test_a48_import_route_census(self):
        """No repository file reloads, path-loads, runpy-runs or edits
        `sys.modules` for the recorder, or imports a subinterpreter API.
        The single allowance is this file's A47 refusal tests."""
        risky = {"reload", "spec_from_file_location", "module_from_spec",
                 "run_path", "run_module", "run_code", "exec_module"}
        this = pathlib.Path(__file__).resolve()
        violations = []
        files = [p for p in REPO.rglob("*.py")
                 if ".venv" not in p.parts and "site-packages" not in p.parts
                 and ".git" not in p.parts]
        for f in files:
            text = f.read_text(errors="replace")
            try:
                tree = ast.parse(text)
            except SyntaxError:
                continue
            for n in ast.walk(tree):
                if isinstance(n, (ast.Import, ast.ImportFrom)):
                    mods = [a.name for a in n.names] + [
                        getattr(n, "module", None) or ""]
                    if any(m in ("_xxsubinterpreters", "interpreters")
                           for m in mods):
                        violations.append((f.name, "subinterpreter"))
            if "submission_observation_recorder" not in text:
                continue
            allowed = set()
            if f.resolve() == this:
                for fn in ast.walk(tree):
                    if isinstance(fn, ast.FunctionDef) and \
                            fn.name.startswith("test_a47_"):
                        allowed.update(id(n) for n in ast.walk(fn))
            # A SOURCE census, not runtime enforcement: a call is flagged
            # when its own text names the recorder (or, in this file, when
            # it is outside the A47 refusal tests).
            for n in ast.walk(tree):
                if not isinstance(n, (ast.Call, ast.Subscript, ast.Delete)):
                    continue
                code = ast.unparse(n)
                names_it = re.search(r"recorder|\bREC\b", code,
                                     re.IGNORECASE)
                if isinstance(n, ast.Call) and isinstance(
                        n.func, ast.Attribute) and n.func.attr in risky \
                        and id(n) not in allowed and (
                            names_it or f.resolve() == this):
                    violations.append((f.name, n.func.attr, n.lineno))
                if isinstance(n, ast.Subscript) and \
                        ast.unparse(n.value) == "sys.modules" and \
                        not isinstance(n.ctx, ast.Load) and names_it:
                    violations.append((f.name, "sys.modules", n.lineno))
                if isinstance(n, ast.Call) and isinstance(
                        n.func, ast.Attribute) and n.func.attr == "pop" and \
                        ast.unparse(n.func.value) == "sys.modules" and \
                        names_it:
                    violations.append((f.name, "sys.modules.pop", n.lineno))
        assert violations == [], violations
