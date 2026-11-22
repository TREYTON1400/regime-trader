"""
FULL D8 (scratch discovery): process epoch (startup step 7a) and the shared
builders the other proposed `tests/test_d8_*.py` modules import.

Real temporary journals, a real `MutationRuntime`, a scripted client double.
No network: the harness traps sockets and this module adds its own guard.
"""
from __future__ import annotations

import ast
import pathlib
import socket
import threading
from datetime import datetime, timezone

import pytest

from core.alpaca_client import BrokerOrderLookupResult, OrderLookupOutcome
from core.d8_shutdown import (
    EpochState,
    EpochStateError,
    REVOKE_REASON_EPOCH_PROVENANCE_UNAVAILABLE,
)
from core.mutation_authority import MutationAuthorityState
from core.mutation_journal import JournalMode, MutationJournalError
from core.mutation_journal_record import (
    JournalOrderType,
    JournalSide,
    JournalState,
    JournalTimeInForce,
    ProcessEpochOpenedRecord,
    new_prepared_record,
    new_transition_record,
)
from core.mutation_journal_replay import resume_journal
from core.mutation_journal_session import open_journal_session
from core.mutation_replay_gate import ReplayEligibility
from core.mutation_runtime import MutationRuntime
from core.order_executor import OrderExecutor
from core.order_intent import IntentKind, new_intent

ACCOUNT = "acct-d8-0001"
NOW = datetime(2026, 11, 19, 12, 0, 0, tzinfo=timezone.utc)


def trade(i: int) -> str:
    return "%08x-0000-4000-8000-%012x" % (0xD8000000 + i, i)


def broker(i: int) -> str:
    return "%08x-1111-4111-8111-%012x" % (0xB0000000 + i, i)


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    def _boom(*a, **k):
        raise AssertionError("D8 tests must not reach the network")
    monkeypatch.setattr(socket.socket, "connect", _boom, raising=False)
    monkeypatch.setattr(socket, "create_connection", _boom, raising=False)
    yield


def journal_path(tmp_path) -> pathlib.Path:
    return tmp_path / "mj" / "paper" / "journal.jsonl"


def open_session(tmp_path, *, create=False):
    return open_journal_session(
        mode=JournalMode.PAPER, account_id=ACCOUNT, base=str(tmp_path),
        path=str(journal_path(tmp_path)), allow_create=create)


def write_acknowledged(writer, i: int):
    """One intent PREPARED -> ACKNOWLEDGED with broker id `broker(i)`."""
    rec = new_prepared_record(
        new_intent(trade(i), IntentKind.ENTRY, 1), symbol="SPY",
        side=JournalSide.BUY, order_type=JournalOrderType.LIMIT,
        time_in_force=JournalTimeInForce.DAY, created_at=NOW,
        seq=writer.next_seq, qty=10.0, limit_price=100.05)
    writer.append_prepared(rec)
    writer.append_transition(new_transition_record(
        client_order_id=rec.client_order_id, seq=writer.next_seq,
        prev_state=JournalState.PREPARED, state=JournalState.ACKNOWLEDGED,
        transition_at=NOW, broker_order_id=broker(i)))
    return rec.client_order_id


def fresh_runtime(tmp_path) -> MutationRuntime:
    session = open_session(tmp_path, create=not journal_path(
        tmp_path).exists())
    return MutationRuntime(session=session)


def open_epoch(runtime: MutationRuntime):
    return runtime.open_process_epoch(
        expected_next_seq=runtime.session.replay.next_seq
        if runtime.session.replay is not None
        else runtime.session.writer.next_seq)


def lookup_result(order_id, outcome="FOUND", status="new"):
    o = getattr(OrderLookupOutcome, outcome)
    if o is OrderLookupOutcome.FOUND:
        return BrokerOrderLookupResult(outcome=o, broker_order_id=order_id,
                                       order={"id": order_id,
                                              "status": status})
    return BrokerOrderLookupResult(outcome=o, broker_order_id=order_id)


class Status(Exception):
    def __init__(self, status):
        super().__init__("broker returned %s" % status)
        self.status_code = status


class D8Client:
    """Scripted lookup/cancel double. Records every call."""

    def __init__(self, *, lookups=None, cancel=None):
        self.is_paper = True
        self.lookups = lookups or {}
        self.cancel = cancel or {}
        self.looked_up = []
        self.cancelled = []
        self.events = []

    def lookup_order_by_broker_order_id(self, order_id):
        self.looked_up.append(order_id)
        self.events.append(("lookup", order_id))
        script = self.lookups.get(order_id, ("FOUND", "new"))
        if isinstance(script, BaseException):
            raise script
        return lookup_result(order_id, *script)

    def cancel_order(self, order_id):
        self.cancelled.append(order_id)
        self.events.append(("cancel", order_id))
        script = self.cancel.get(order_id)
        if script is not None:
            raise script
        return True


class _Risk:
    pass


def executor_for(runtime, client) -> OrderExecutor:
    return OrderExecutor(
        client, _Risk(),
        config={"broker": {"paper_trading": True,
                           "order_timeout_seconds": 0,
                           "retry_as_market": True}},
        dry_run=False, now_fn=lambda: NOW,
        submission_boundary=runtime.submission_boundary,
        mutation_lease_manager=runtime.mutation_lease_manager,
        cancel_boundary=runtime.cancel_boundary)


def records(tmp_path):
    import json
    out = []
    for line in journal_path(tmp_path).read_bytes().splitlines():
        out.append(json.loads(line)["payload"])
    return out


def record_types(tmp_path):
    return [r["record_type"] for r in records(tmp_path)]


def replay(tmp_path):
    resumed = resume_journal(mode=JournalMode.PAPER, account_id=ACCOUNT,
                             base=str(tmp_path),
                             path=str(journal_path(tmp_path)))
    resumed.writer.close()
    return resumed.result


# ===========================================================================
# Epoch tests (B1-2, B1-4, B3-3, S2-S4, E-2)
# ===========================================================================

class TestProcessEpoch:

    def test_constructor_writes_nothing_and_state_is_not_opened(self,
                                                                tmp_path):
        rt = fresh_runtime(tmp_path)
        try:
            before = journal_path(tmp_path).read_bytes()
            assert rt.epoch_state is EpochState.NOT_OPENED
            assert journal_path(tmp_path).read_bytes() == before
        finally:
            rt.close()

    def test_open_appends_exactly_one_epoch_at_the_expected_seq(self,
                                                                tmp_path):
        rt = fresh_runtime(tmp_path)
        try:
            expected = rt.session.writer.next_seq
            rec = rt.open_process_epoch(expected_next_seq=expected)
            assert type(rec) is ProcessEpochOpenedRecord
            assert rec.seq == expected
            assert rec.process_epoch == rt.epoch_id
            assert rt.epoch_state is EpochState.OPENED
        finally:
            rt.close()
        assert record_types(tmp_path) == ["header", "process_epoch_opened_v1"]
        result = replay(tmp_path)
        assert [e.process_epoch for e in result.process_epochs] == [
            rec.process_epoch]
        assert result.d8_cancel_reconciliation == ()

    def test_second_open_is_refused_and_writes_nothing(self, tmp_path):
        rt = fresh_runtime(tmp_path)
        try:
            open_epoch(rt)
            size = journal_path(tmp_path).stat().st_size
            with pytest.raises(EpochStateError):
                open_epoch(rt)
            assert journal_path(tmp_path).stat().st_size == size
        finally:
            rt.close()

    def test_stale_guard_refuses_before_write_sets_failed_and_revokes(
            self, tmp_path):
        rt = fresh_runtime(tmp_path)
        try:
            size = journal_path(tmp_path).stat().st_size
            with pytest.raises(MutationJournalError):
                rt.open_process_epoch(
                    expected_next_seq=rt.session.writer.next_seq + 1)
            assert journal_path(tmp_path).stat().st_size == size
            assert rt.epoch_state is EpochState.FAILED
            assert rt.mutation_authority.state is \
                MutationAuthorityState.REVOKED
            assert rt.mutation_authority.snapshot().reason == \
                REVOKE_REASON_EPOCH_PROVENANCE_UNAVAILABLE
            with pytest.raises(EpochStateError):
                open_epoch(rt)                  # no FAILED -> OPENING edge
        finally:
            rt.close()

    def test_resumed_writer_has_no_epoch_and_new_process_opens_its_own(
            self, tmp_path):
        rt = fresh_runtime(tmp_path)
        first = open_epoch(rt)
        rt.close()
        rt2 = fresh_runtime(tmp_path)
        try:
            assert rt2.session.writer._epoch is None
            second = open_epoch(rt2)
            assert second.process_epoch != first.process_epoch
        finally:
            rt2.close()
        result = replay(tmp_path)
        assert len(result.process_epochs) == 2

    def test_epochs_never_block_the_gate(self, tmp_path):
        for _ in range(3):
            rt = fresh_runtime(tmp_path)
            open_epoch(rt)
            rt.close()
        rt = fresh_runtime(tmp_path)
        try:
            assert rt.replay_verdict.eligibility is \
                ReplayEligibility.SAFE_TO_MUTATE
            assert rt.replay_verdict.blocking_d8_attempt_ids == ()
        finally:
            rt.close()


class TestRuntimeCapabilityBoundaries:
    """The reviewed runtime restrictions that D8 must preserve (SC-7)."""

    SRC = pathlib.Path("core/mutation_runtime.py")

    def _code(self):
        tree = ast.parse(self.SRC.read_text())
        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef)) \
                    and node.body and isinstance(node.body[0], ast.Expr) \
                    and isinstance(getattr(node.body[0], "value", None),
                                   ast.Constant):
                node.body.pop(0)
                if not node.body:
                    node.body.append(ast.Pass())
        return tree

    def test_the_only_revoke_is_in_open_process_epoch(self):
        owners = set()
        for fn in ast.walk(self._code()):
            if isinstance(fn, ast.FunctionDef):
                for n in ast.walk(fn):
                    if isinstance(n, ast.Call) and getattr(
                            n.func, "attr", None) == "revoke":
                        owners.add(fn.name)
        assert owners == {"open_process_epoch"}

    def test_no_writer_replay_fingerprint_or_mode_access(self):
        src = ast.unparse(self._code())
        for banned in ("account_fingerprint", "JournalMode", ".writer",
                       ".replay", "resolve_paths", "open_journal_session",
                       "dry_run", "reconcil"):
            assert banned not in src, banned


# ===========================================================================
# CORRECTION 2 (discovery-corrections): the writer binds THIS process's epoch
# under its own lock; no caller reads writer epoch state; the writer itself
# raises the private snapshot refusal.
# ===========================================================================

import inspect as _inspect
import uuid as _uuid

import core.mutation_journal as _MJ
from core.d8_shutdown import D8NotRunWrite
from core.mutation_journal_record import D8NotRunReason as _Reason

_PRODUCTION = pathlib.Path(__file__).resolve().parents[1] / "core"


class TestLockedEpochAccess:

    def test_not_run_signature_takes_no_epoch_from_the_caller(self):
        params = _inspect.signature(
            _MJ.MutationJournalWriter.append_d8_pass_not_run_at_next_seq
        ).parameters
        assert list(params) == ["self", "operation_id", "reason",
                                "recorded_at"]
        assert all(params[n].kind is _inspect.Parameter.KEYWORD_ONLY
                   for n in ("operation_id", "reason", "recorded_at"))

    def test_no_epoch_writes_nothing_and_returns_none(self, tmp_path):
        rt = fresh_runtime(tmp_path)
        try:
            w = rt.session.writer
            before, nxt = journal_path(tmp_path).read_bytes(), w.next_seq
            assert w.append_d8_pass_not_run_at_next_seq(
                operation_id=str(_uuid.uuid4()),
                reason=_Reason.DRAIN_INCOMPLETE, recorded_at=NOW) is None
            assert journal_path(tmp_path).read_bytes() == before
            assert w.next_seq == nxt and w.state.value == "ready"
        finally:
            rt.close()

    def test_the_writer_binds_its_own_epoch(self, tmp_path):
        rt = fresh_runtime(tmp_path)
        try:
            epoch = open_epoch(rt)
            rec = rt.session.writer.append_d8_pass_not_run_at_next_seq(
                operation_id=str(_uuid.uuid4()),
                reason=_Reason.DRAIN_INCOMPLETE, recorded_at=NOW)
            assert rec.process_epoch == epoch.process_epoch == rt.epoch_id
            assert records(tmp_path)[-1]["process_epoch"] == rt.epoch_id
        finally:
            rt.close()

    def test_epoch_opened_while_the_draft_is_built_is_read_under_the_lock(
            self, tmp_path, monkeypatch):
        """No check-then-use: the pre-lock draft is held (fired once) while
        another thread opens the epoch; the append then binds the epoch it
        reads UNDER the lock and writes exactly one record for it."""
        rt = fresh_runtime(tmp_path)
        w = rt.session.writer
        real = _MJ._rw1_canonical_record
        hold, entered, fired = threading.Event(), threading.Event(), []

        def gated(record, expected):
            if expected.__name__ == "D8PassNotRunRecord":
                fired.append(1)
                entered.set()
                assert hold.wait(5)
            return real(record, expected)
        monkeypatch.setattr(_MJ, "_rw1_canonical_record", gated)
        box = {}
        t = threading.Thread(target=lambda: box.setdefault(
            "rec", w.append_d8_pass_not_run_at_next_seq(
                operation_id=str(_uuid.uuid4()),
                reason=_Reason.DRAIN_INCOMPLETE, recorded_at=NOW)))
        t.start()
        assert entered.wait(5)
        epoch = open_epoch(rt)                 # opened while draft is held
        hold.set()
        t.join(5)
        assert not t.is_alive() and fired == [1]
        assert box["rec"] is not None
        assert box["rec"].process_epoch == epoch.process_epoch
        assert record_types(tmp_path).count("d8_pass_not_run_v1") == 1
        rt.close()

    def test_coordinator_reads_no_writer_or_lease_private_state(self):
        """Exact AST census of attribute access in d8_shutdown on the
        coordinator's writer / lease-manager handles. No `_epoch`, no
        `_owner_ident`, `_acquired_at`, `_owner_lock`, no other private."""
        tree = ast.parse((_PRODUCTION / "d8_shutdown.py").read_text())
        on_lm, on_writer = set(), set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and \
                    isinstance(node.value, ast.Attribute) and \
                    isinstance(node.value.value, ast.Name) and \
                    node.value.value.id in ("self", "coord"):
                if node.value.attr == "_lease_manager":
                    on_lm.add(node.attr)
                if node.value.attr == "_writer":
                    on_writer.add(node.attr)
            if isinstance(node, ast.Attribute) and \
                    isinstance(node.value, ast.Name) and \
                    node.value.id == "writer":
                on_writer.add(node.attr)
        assert on_lm == {"authority", "lease_matches"}, on_lm
        assert {a for a in on_writer if a.startswith("_")} == set(), on_writer
        attrs = {n.attr for n in ast.walk(tree)
                 if isinstance(n, ast.Attribute)}
        strings = {n.value for n in ast.walk(tree)
                   if isinstance(n, ast.Constant) and isinstance(n.value, str)}
        forbidden = {"_owner_ident", "_acquired_at", "_owner_lock",
                     "_current_lease", "_epoch", "_execution_lock"}
        assert attrs & forbidden == set(), attrs & forbidden
        assert strings & forbidden == set(), strings & forbidden


class TestWriterSnapshotRefusal:

    def test_direct_writer_caller_gets_the_private_refusal(self, tmp_path):
        rt = fresh_runtime(tmp_path)
        try:
            with pytest.raises(_MJ.D8SnapshotRefused) as err:
                rt.session.writer.d8_inventory_snapshot()
            assert type(err.value) is _MJ.D8SnapshotRefused
            assert isinstance(err.value, MutationJournalError)
            assert err.value.epoch_absent is True
            assert err.value.writer_state == "ready"
            assert "D8SnapshotRefused" not in _MJ.__all__
        finally:
            rt.close()

    def test_not_ready_writer_refuses_with_epoch_present(self, tmp_path):
        rt = fresh_runtime(tmp_path)
        open_epoch(rt)
        w = rt.session.writer
        w._poison()
        with pytest.raises(_MJ.D8SnapshotRefused) as err:
            w.d8_inventory_snapshot()
        assert err.value.epoch_absent is False
        assert err.value.writer_state == "poisoned"
        w.close()
        rt._closed = True

    def test_coordinator_propagates_the_same_refusal_unwrapped(self,
                                                               tmp_path):
        rt = fresh_runtime(tmp_path)
        try:
            with pytest.raises(_MJ.D8SnapshotRefused) as err:
                rt.d8_coordinator.selection_snapshot()
            assert type(err.value) is _MJ.D8SnapshotRefused
            assert err.value.__cause__ is None
        finally:
            rt.close()

    def test_record_not_run_without_epoch_is_epoch_absent(self, tmp_path):
        rt = fresh_runtime(tmp_path)
        try:
            size = journal_path(tmp_path).stat().st_size
            assert rt.d8_coordinator.record_not_run(
                _Reason.DRAIN_INCOMPLETE) is D8NotRunWrite.EPOCH_ABSENT
            assert journal_path(tmp_path).stat().st_size == size
        finally:
            rt.close()


class _ParkFirstAcquire:
    """Wraps the writer lock: the FIRST acquisition by `who` parks (after
    every pre-lock step, before the lock) until released. Others pass."""

    def __init__(self, real, who):
        self._real, self._who = real, who
        self.parked, self.go, self.fired = (threading.Event(),
                                             threading.Event(), [])

    def acquire(self, *a, **k):
        if threading.current_thread() is self._who[0] and not self.fired:
            self.fired.append(1)
            self.parked.set()
            assert self.go.wait(5)
        return self._real.acquire(*a, **k)

    def release(self):
        return self._real.release()

    def locked(self):
        return self._real.locked()

    def __enter__(self):
        self.acquire()
        return self

    def __exit__(self, *exc):
        self.release()
        return False


def test_epoch_committed_while_waiting_for_the_writer_lock_is_bound(
        tmp_path):
    """The exact check-then-use window: the not-run caller has done every
    pre-lock step and is waiting for the writer lock when another thread
    commits the epoch. The append must bind THAT epoch (read under the
    lock), never a value read before it. Fired once; one record."""
    rt = fresh_runtime(tmp_path)
    w = rt.session.writer
    who = [None]
    gate = _ParkFirstAcquire(w._lock, who)
    w._lock = gate
    box = {}
    t = threading.Thread(target=lambda: box.setdefault(
        "rec", w.append_d8_pass_not_run_at_next_seq(
            operation_id=str(_uuid.uuid4()), reason=_Reason.DRAIN_INCOMPLETE,
            recorded_at=NOW)))
    who[0] = t
    t.start()
    assert gate.parked.wait(5)
    epoch = open_epoch(rt)            # commits under the (real) lock
    gate.go.set()
    t.join(5)
    assert not t.is_alive() and gate.fired == [1]
    assert box["rec"] is not None, "bound a stale (pre-lock) epoch view"
    assert box["rec"].process_epoch == epoch.process_epoch
    assert record_types(tmp_path).count("d8_pass_not_run_v1") == 1
    w._lock = gate._real
    rt.close()
