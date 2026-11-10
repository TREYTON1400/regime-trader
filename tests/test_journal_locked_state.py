"""
R-W1 (OD-1, C-API): locked state reads and their waiting contract.

`MutationJournalWriter.state` and `durability_unresolved` read UNDER the
writer lock. Because every transition happens under that lock and a
successful append is ARMED only while it holds it, a reader never sees a
transient ARMED; an ARMED it does see is an abandoned append.

THE COST IS A CONTRACT, AND IS TESTED AS ONE. The read waits for any append
in progress, including its durability barrier. That wait is not covered by
any lease or authorisation timeout (`LiquidationAuthorizer.authorize`
documents that its `timeout` bounds only the lease wait).

The storage "hang" here is the REAL barrier held behind an Event. Every
wait in this file is an event; every timeout is only a failure bound.
"""
from __future__ import annotations

import ast
import pathlib
import threading

import pytest

import core.mutation_journal as J
import core.mutation_journal_record as R
import tests.journal_fault_injection as FI
import tests.test_liquidation_boundary as LT
import tests.test_mutation_journal_submission_integrity as SI
from core.mutation_journal import WriterState

BOUND = 10.0          # failure bound for anything that must finish
STILL_BLOCKED = 0.5   # a reader still waiting after this is blocked


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    import socket

    def _boom(*a, **k):
        raise AssertionError("network access attempted")
    monkeypatch.setattr(socket, "create_connection", _boom)
    monkeypatch.setattr(socket.socket, "connect", _boom)


class HeldBarrier:
    """The REAL durability barrier, entered only after `release`."""

    def __init__(self) -> None:
        self.entered, self.release = threading.Event(), threading.Event()
        self.real = J._durability_barrier

    def __enter__(self) -> "HeldBarrier":
        def barrier(fd):
            self.entered.set()
            assert self.release.wait(BOUND), "barrier never released"
            self.real(fd)
        J._durability_barrier = barrier
        return self

    def __exit__(self, *exc) -> bool:
        self.release.set()
        J._durability_barrier = self.real
        return False


def _thread(fn, results, key):
    started = threading.Event()

    def run():
        started.set()
        try:
            results[key] = ("ok", fn())
        except BaseException as exc:                     # noqa: B902
            results[key] = ("raised", type(exc).__name__)
    t = threading.Thread(target=run, daemon=True)
    t.start()
    assert started.wait(BOUND)
    return t


def test_state_readers_wait_for_the_append_and_never_see_armed(tmp_path):
    s = FI.SITES["append_risk_baseline_at_next_seq"](tmp_path)
    try:
        results = {}
        with HeldBarrier() as held:
            appender = _thread(s.op, results, "append")
            assert held.entered.wait(BOUND)
            assert s.writer._state is WriterState.ARMED   # raw, mid-append
            readers = {
                "state": _thread(lambda: s.writer.state, results, "state"),
                "unresolved": _thread(lambda: s.writer.durability_unresolved,
                                      results, "unresolved"),
                "next_seq": _thread(lambda: s.writer.next_seq, results,
                                    "next_seq"),
            }
            readers["next_seq"].join(BOUND)
            assert not readers["next_seq"].is_alive()     # lock-free
            readers["state"].join(STILL_BLOCKED)
            readers["unresolved"].join(STILL_BLOCKED)
            assert readers["state"].is_alive()
            assert readers["unresolved"].is_alive()
            held.release.set()
            for t in (appender, readers["state"], readers["unresolved"]):
                t.join(BOUND)
                assert not t.is_alive()
        assert results["state"] == ("ok", WriterState.READY)
        assert results["unresolved"] == ("ok", False)
        assert results["append"][0] == "ok"
    finally:
        s.close()


def test_an_abandoned_append_is_reported_without_waiting(tmp_path):
    s = FI.SITES["append_prepared_at_next_seq"](tmp_path)
    try:
        with FI.PoisonFault(s.writer), pytest.raises(FI.Inject):
            with FI.BarrierFault():
                s.op()
        results = {}
        t = _thread(lambda: (s.writer.state, s.writer.durability_unresolved),
                    results, "read")
        t.join(BOUND)
        assert not t.is_alive()
        assert results["read"] == ("ok", (WriterState.ARMED, True))
    finally:
        s.close()


def test_a_permit_lock_holder_waits_but_never_blocks_the_writer(tmp_path):
    """No writer-lock -> permit-lock edge: the append completes while a
    reader holds the permit lock and waits on the writer lock."""
    rt, _client = LT.build(pathlib.Path(tmp_path),
                           client=LT.FakeClient(result=()))
    try:
        w, az = rt.session.writer, rt.liquidation_authorizer
        results = {}

        def read_under_permit_lock():
            with az._lock:
                return w.state
        with HeldBarrier() as held:
            appender = _thread(lambda: w.append_risk_baseline_at_next_seq(
                FI.baseline_record(w)), results, "append")
            assert held.entered.wait(BOUND)
            reader = _thread(read_under_permit_lock, results, "reader")
            reader.join(STILL_BLOCKED)
            assert reader.is_alive()
            held.release.set()
            appender.join(BOUND)
            reader.join(BOUND)
            assert not appender.is_alive() and not reader.is_alive()
        assert results["append"][0] == "ok"
        assert results["reader"] == ("ok", WriterState.READY)
    finally:
        rt.close()


def test_authorize_timeout_does_not_bound_storage_waits(tmp_path):
    """Documented scope: `timeout` bounds only the lease wait."""
    rt, client = LT.build(pathlib.Path(tmp_path),
                          client=LT.FakeClient(result=()))
    try:
        w, az = rt.session.writer, rt.liquidation_authorizer
        cap = LT.cap(rt)
        results = {}

        def authorize():
            with az.authorize(capability=cap, timeout=0.05):
                return "permit"
        with HeldBarrier() as held:
            appender = _thread(lambda: w.append_risk_baseline_at_next_seq(
                FI.baseline_record(w)), results, "append")
            assert held.entered.wait(BOUND)
            auth = _thread(authorize, results, "authorize")
            auth.join(STILL_BLOCKED)                  # 10x the timeout
            assert auth.is_alive(), "timeout unexpectedly bounded storage"
            held.release.set()
            appender.join(BOUND)
            auth.join(BOUND)
            assert not auth.is_alive()
        assert results["authorize"] == ("ok", "permit")
        assert client.calls == 0
    finally:
        rt.close()


# ---------------------------------------------------------------------------
# Re-entry: static census and a detector over representative flows
# ---------------------------------------------------------------------------

_LOCKING = {"acquire", "release", "wait", "notify", "notify_all", "join",
            "sleep", "debug", "info", "warning", "error", "exception",
            "critical", "log", "emit", "send"}


def test_no_locked_section_reads_a_locked_property_or_takes_a_lock():
    tree = ast.parse(pathlib.Path(J.__file__).read_text())
    cls = [n for n in tree.body if isinstance(n, ast.ClassDef)
           and n.name == "MutationJournalWriter"][0]
    methods = {f.name: f for f in cls.body if isinstance(f, ast.FunctionDef)}

    def is_lock(w):
        return isinstance(w, ast.With) and any(
            ast.unparse(i.context_expr) == "self._lock" for i in w.items)
    locked_props = {name for name, f in methods.items()
                    if any(isinstance(d, ast.Name) and d.id == "property"
                           for d in f.decorator_list)
                    and any(is_lock(n) for n in ast.walk(f))}
    assert {"state", "durability_unresolved"} <= locked_props

    seen, problems = set(), []

    def visit(nodes, where):
        for node in nodes:
            for sub in ast.walk(node):
                if isinstance(sub, ast.With) and not is_lock(sub):
                    problems.append((where, "nested with"))
                if isinstance(sub, ast.Attribute) \
                        and isinstance(sub.value, ast.Name) \
                        and sub.value.id == "self" \
                        and sub.attr in locked_props:
                    problems.append((where, "reads self.%s" % sub.attr))
                if isinstance(sub, ast.Call):
                    func = sub.func
                    if isinstance(func, ast.Attribute) \
                            and func.attr in _LOCKING:
                        problems.append((where, ast.unparse(func)))
                    if isinstance(func, ast.Attribute) \
                            and isinstance(func.value, ast.Name) \
                            and func.value.id == "self" \
                            and func.attr in methods \
                            and func.attr not in seen:
                        seen.add(func.attr)
                        visit(methods[func.attr].body, func.attr)
    for name, f in methods.items():
        for node in ast.walk(f):
            if is_lock(node):
                visit(node.body, name)
    assert problems == []


class DetectingLock:
    """A plain lock that RECORDS a same-thread re-acquire instead of
    deadlocking on it."""

    def __init__(self) -> None:
        self._lock, self._owner, self.reentries = threading.Lock(), None, 0

    def acquire(self, blocking=True, timeout=-1):
        if self._owner == threading.get_ident():
            self.reentries += 1
            raise RuntimeError("writer lock re-entered by its owner")
        ok = self._lock.acquire(blocking, timeout)
        if ok:
            self._owner = threading.get_ident()
        return ok

    def release(self):
        self._owner = None
        self._lock.release()

    def locked(self):
        return self._lock.locked()

    def __enter__(self):
        self.acquire()
        return True

    def __exit__(self, *exc):
        self.release()
        return False


@pytest.mark.parametrize("site", sorted(FI.SITES))
def test_no_supported_append_re_enters_the_writer_lock(tmp_path, site):
    s = FI.SITES[site](tmp_path)
    try:
        lock = DetectingLock()
        s.writer._lock = lock
        s.op()
        assert s.writer.state is WriterState.READY
        assert s.writer.durability_unresolved is False
        assert lock.reentries == 0
    finally:
        s.close()


def test_a_caller_defined_hash_never_runs_under_the_lock(tmp_path):
    """CE-3 closes the only re-entry route: hostile record values are
    snapshotted before the lock, so their methods never run."""
    s = FI.SITES["append_transition_at_next_seq"](tmp_path)
    try:
        prep = s.writer.append_prepared_at_next_seq(SI._prep(2))
        ran = []

        class Reenter(str):
            def __hash__(self):
                ran.append(1)
                s.writer.state                 # would deadlock under lock
                return str.__hash__(self)
        lock = DetectingLock()
        s.writer._lock = lock
        results = {}
        t = _thread(lambda: s.writer.append_transition_at_next_seq(SI._tr(
            Reenter(prep.client_order_id), R.JournalState.PREPARED,
            R.JournalState.AMBIGUOUS, None)).seq, results, "append")
        t.join(BOUND)
        assert not t.is_alive()
        assert results["append"][0] == "ok"
        assert ran == [] and lock.reentries == 0
    finally:
        s.close()
