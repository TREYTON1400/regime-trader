"""
tests/journal_fault_injection.py -- shared fault-injection support for the
R-W1 journal failure-containment tests. NOT a test module (not collected).

WHAT IT PROVIDES, AND WHY EACH PIECE EXISTS.

  * `Inject` -- a BaseException standing in for an asynchronous interrupt
    (KeyboardInterrupt-shaped: not an `Exception`, so nothing in production
    is allowed to swallow it).
  * `LineFault` -- raises `Inject` when a named code object reaches a named
    source line (a `sys.settrace` line event). It reaches windows that have
    no call boundary: before the first write, a plain publication
    assignment, the READY store inside `_commit_locked`. `fired` is the
    proof the injection happened; a test that does not assert it proves
    nothing.
  * `BarrierFault` -- runs the REAL durability barrier and only then raises
    (`returned` is the proof): the corrected post-barrier window.
  * `PoisonFault` -- interrupts `_poison` before its assignment, so no test
    can pass by relying on the exception handler (repeated interruption).
  * `replay_copy` -- a fresh verified replay of a BYTE COPY of the journal,
    because the live writer keeps its exclusive lock.
  * `SITES` -- one builder per append entry point (all 16), each returning a
    fresh writer, its journal location and the unfaulted operation.

Line numbers are always derived from the live source, never hard-coded.
"""
from __future__ import annotations

import ast
import datetime as dt
import hashlib
import inspect
import os
import pathlib
import shutil
import sys
import tempfile
import uuid
from typing import Callable, NamedTuple

import core.mutation_journal as J
import core.mutation_journal_record as R
from core.mutation_journal_replay import resume_journal

PAPER = J.JournalMode.PAPER
NOW = dt.datetime(2026, 10, 22, 15, 0, tzinfo=dt.timezone.utc)


class Inject(BaseException):
    """Stands in for an asynchronous interrupt. Not an Exception."""


def sha(path) -> str:
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


# ---------------------------------------------------------------------------
# Injection primitives
# ---------------------------------------------------------------------------

class LineFault:
    """Raise `Inject` once when *code* reaches *lineno* (a line event)."""

    def __init__(self, code, lineno: int) -> None:
        self.code, self.lineno, self.fired = code, lineno, False

    def _global(self, frame, event, arg):
        if frame.f_code is self.code:
            return self._local
        return None

    def _local(self, frame, event, arg):
        if event == "line" and frame.f_lineno == self.lineno \
                and not self.fired:
            self.fired = True
            raise Inject("line %d" % self.lineno)
        return self._local

    def __enter__(self) -> "LineFault":
        sys.settrace(self._global)
        return self

    def __exit__(self, *exc) -> bool:
        sys.settrace(None)
        return False


class BarrierFault:
    """The REAL barrier, then `Inject` (the barrier is proven to return)."""

    def __init__(self, on_call: int = 1) -> None:
        self.returned, self.calls, self.on_call = False, 0, on_call
        self.real = J._durability_barrier

    def __enter__(self) -> "BarrierFault":
        def barrier(fd):
            self.calls += 1
            self.real(fd)
            if self.calls == self.on_call:
                self.returned = True
                raise Inject("post-barrier")
        J._durability_barrier = barrier
        return self

    def __exit__(self, *exc) -> bool:
        J._durability_barrier = self.real
        return False


class PoisonFault:
    """Interrupt the writer's `_poison` before its assignment."""

    def __init__(self, writer) -> None:
        self.writer, self.entered = writer, 0

    def __enter__(self) -> "PoisonFault":
        def poison():
            self.entered += 1
            raise Inject("poison interrupted")
        self.writer._poison = poison
        return self

    def __exit__(self, *exc) -> bool:
        self.writer.__dict__.pop("_poison", None)
        return False


def line_of(func, needle: str) -> int:
    """The unique source line of *func* containing *needle*."""
    lines, start = inspect.getsourcelines(func)
    hits = [start + i for i, text in enumerate(lines) if needle in text]
    if len(hits) != 1:
        raise AssertionError("%r found %d times in %s" % (
            needle, len(hits), func.__name__))
    return hits[0]


def _method_body(name: str):
    fn = getattr(J.MutationJournalWriter, name)
    lines, start = inspect.getsourcelines(fn)
    tree = ast.parse("".join(
        text[4:] if text.startswith("    ") else text for text in lines))
    return tree.body[0], start


def _is_call(stmt, name: str) -> bool:
    return isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call) \
        and ast.unparse(stmt.value.func) == name


def publication_line(name: str):
    """
    The first PUBLICATION statement after the helper call in *name*, or
    None. Commit calls are skipped, so a commit moved ahead of publication
    is still faulted at the publication itself.
    """
    fn, start = _method_body(name)
    found = []

    def scan(stmts) -> bool:
        for i, stmt in enumerate(stmts):
            if _is_call(stmt, "self._append_payload_locked"):
                for nxt in stmts[i + 1:]:
                    if isinstance(nxt, ast.Return):
                        break
                    if _is_call(nxt, "self._commit_locked"):
                        continue
                    found.append(start + nxt.lineno - 1)
                    break
                return True
            body = getattr(stmt, "body", None)
            if isinstance(body, list) and scan(body):
                return True
        return False
    scan(fn.body)
    return found[0] if found else None


def write_line() -> int:
    return line_of(J.MutationJournalWriter._append_payload_locked,
                   "self._write_all(fd, line)")


def commit_store_line() -> int:
    return line_of(J.MutationJournalWriter._commit_locked,
                   "self._state = WriterState.READY")


# ---------------------------------------------------------------------------
# Replay of a byte copy
# ---------------------------------------------------------------------------

def replay_copy(path, base, account):
    """(verdict, next_seq) of a fresh verified replay of a byte copy."""
    rel = os.path.relpath(str(path), str(base))
    with tempfile.TemporaryDirectory() as td:
        os.chmod(td, 0o700)
        cur = pathlib.Path(td)
        for part in pathlib.Path(rel).parent.parts:
            cur = cur / part
            cur.mkdir(mode=0o700)
        dst = pathlib.Path(td) / rel
        shutil.copyfile(str(path), str(dst))
        os.chmod(str(dst), 0o600)
        try:
            resumed = resume_journal(mode=PAPER, account_id=account,
                                     base=td, path=str(dst))
        except BaseException as exc:                     # noqa: B902
            return "REFUSED:%s" % type(exc).__name__, None
        try:
            return "OK", resumed.result.next_seq
        finally:
            resumed.writer.close()


# ---------------------------------------------------------------------------
# The 16 entry points
# ---------------------------------------------------------------------------

class Site(NamedTuple):
    writer: object
    path: str
    base: str
    account: str
    op: Callable[[], object]
    snapshot: Callable[[], object]
    close: Callable[[], None]


def _si(base):
    import tests.test_mutation_journal_submission_integrity as SI
    w = SI._writer(base)
    return SI, w, SI._path(base), str(base), SI.ACCOUNT


def _legal_cancel_state():
    return sorted(R.CANCEL_LEGAL_TRANSITIONS[R.CancelJournalState.PREPARED],
                  key=lambda s: s.value)[0]


def site_append_payload(base):
    SI, w, p, b, a = _si(base)
    rec = SI._prep()._replace(seq=w.next_seq)
    payload = R.serialize_prepared(rec)
    return Site(w, p, b, a, lambda: w._append_payload(payload, rec.seq),
                lambda: None, w.close)


def site_append_prepared(base):
    SI, w, p, b, a = _si(base)
    return Site(w, p, b, a,
                lambda: w.append_prepared(SI._prep()._replace(
                    seq=w.next_seq)),
                lambda: dict(w._submission_states), w.close)


def site_append_transition(base):
    SI, w, p, b, a = _si(base)
    prep = w.append_prepared_at_next_seq(SI._prep())
    return Site(w, p, b, a,
                lambda: w.append_transition(SI._tr(
                    prep.client_order_id, R.JournalState.PREPARED,
                    R.JournalState.AMBIGUOUS, None, seq=w.next_seq)),
                lambda: dict(w._submission_states), w.close)


def site_prepared_next(base):
    SI, w, p, b, a = _si(base)
    return Site(w, p, b, a,
                lambda: w.append_prepared_at_next_seq(SI._prep()),
                lambda: dict(w._submission_states), w.close)


def site_transition_next(base):
    SI, w, p, b, a = _si(base)
    prep = w.append_prepared_at_next_seq(SI._prep())
    return Site(w, p, b, a,
                lambda: w.append_transition_at_next_seq(SI._tr(
                    prep.client_order_id, R.JournalState.PREPARED,
                    R.JournalState.AMBIGUOUS, None)),
                lambda: dict(w._submission_states), w.close)


def site_cancel_prepared(base):
    import tests.test_cancel_journal_writer as CW
    _, w, p, b, a = _si(base)
    return Site(w, p, b, a,
                lambda: w.append_cancel_prepared(CW.prepared(w)),
                lambda: dict(w._cancel_states), w.close)


def site_cancel_prepared_next(base):
    import tests.test_cancel_journal_writer as CW
    _, w, p, b, a = _si(base)
    return Site(w, p, b, a,
                lambda: w.append_cancel_prepared_at_next_seq(CW.prepared(w)),
                lambda: dict(w._cancel_states), w.close)


def site_cancel_transition(base):
    import tests.test_cancel_journal_writer as CW
    _, w, p, b, a = _si(base)
    w.append_cancel_prepared_at_next_seq(CW.prepared(w))
    state = _legal_cancel_state()
    return Site(w, p, b, a,
                lambda: w.append_cancel_transition(CW.transition(w, state)),
                lambda: dict(w._cancel_states), w.close)


def site_cancel_transition_next(base):
    import tests.test_cancel_journal_writer as CW
    _, w, p, b, a = _si(base)
    w.append_cancel_prepared_at_next_seq(CW.prepared(w))
    state = _legal_cancel_state()
    return Site(w, p, b, a,
                lambda: w.append_cancel_transition_at_next_seq(
                    CW.transition(w, state)),
                lambda: dict(w._cancel_states), w.close)


def baseline_record(writer, day: int = 22):
    session = dt.date(2026, 10, day)
    return R.RiskBaselineRecord(
        journal_schema=R.JOURNAL_SCHEMA, kind=R.RiskBaselineKind.SESSION_START,
        origin=R.RiskBaselineOrigin.INITIAL, session=session,
        week=R.iso_week_key(session), equity=100.0,
        account_fingerprint=writer.fingerprint, mode=PAPER, observed_at=NOW,
        seq=R.SEQ_UNASSIGNED)


def site_risk_baseline(base):
    _, w, p, b, a = _si(base)
    rec = baseline_record(w)
    return Site(w, p, b, a, lambda: w.append_risk_baseline_at_next_seq(rec),
                lambda: w._risk_baselines, w.close)


def _lj(base):
    import tests.test_liquidation_journal as LJ
    s = LJ.open_session(base)
    return LJ, s, s.writer, LJ._path(base), str(base), LJ.ACCOUNT


def site_risk_trip(base):
    LJ, s, w, p, b, a = _lj(base)
    return Site(w, p, b, a,
                lambda: w.append_risk_trip_accepted_at_next_seq(
                    LJ.trip_record()),
                lambda: w._risk_trip, s.close)


def site_liq_prepared(base):
    LJ, s, w, p, b, a = _lj(base)
    trip = LJ.accept(w)
    return Site(w, p, b, a,
                lambda: w.append_liquidation_prepared_at_next_seq(
                    LJ.prepared_for(trip)),
                lambda: w._liquidation_attempt, s.close)


def site_liq_outcome(base):
    import tests.test_liquidation_outcome as LO
    _, s, w, p, b, a = _lj(base)
    attempt = LO.prepare(w)
    return Site(w, p, b, a,
                lambda: w.append_liquidation_outcome_at_next_seq(
                    LO.outcome_for(attempt)),
                lambda: w._liquidation_outcome, s.close)


def site_liq_recovery(base):
    import tests.test_liquidation_recovery as LR
    _, s, w, p, b, a = _lj(base)
    _trip, attempt, outcome = LR.acknowledged(w)
    return Site(w, p, b, a,
                lambda: w.append_liquidation_recovery_observation_at_next_seq(
                    LR.observation(attempt, outcome)),
                lambda: w._liquidation_recovery, s.close)


def site_observation(base):
    import tests.test_submission_observation_journal as SO
    s, (prep,) = SO.with_prepared(base, SO._prep())
    w = s.writer
    return Site(w, SO._path(base), str(base), SO.ACCOUNT,
                lambda: w.append_submission_observation_at_next_seq(
                    SO.obs(prep)),
                lambda: w._submission_observations, s.close)


def site_determination(base):
    import tests.test_submission_determination_journal as SD
    import tests.test_submission_observation_journal as SO
    s, (prep,) = SO.with_prepared(base, SO._prep())
    w = s.writer
    return Site(w, SO._path(base), str(base), SO.ACCOUNT,
                lambda: w.append_submission_determination_at_next_seq(
                    SD.det(prep)),
                lambda: w._submission_determinations, s.close)


SITES = {
    "_append_payload": site_append_payload,
    "append_prepared": site_append_prepared,
    "append_transition": site_append_transition,
    "append_prepared_at_next_seq": site_prepared_next,
    "append_transition_at_next_seq": site_transition_next,
    "append_cancel_prepared": site_cancel_prepared,
    "append_cancel_prepared_at_next_seq": site_cancel_prepared_next,
    "append_cancel_transition": site_cancel_transition,
    "append_cancel_transition_at_next_seq": site_cancel_transition_next,
    "append_risk_baseline_at_next_seq": site_risk_baseline,
    "append_risk_trip_accepted_at_next_seq": site_risk_trip,
    "append_liquidation_prepared_at_next_seq": site_liq_prepared,
    "append_liquidation_outcome_at_next_seq": site_liq_outcome,
    "append_liquidation_recovery_observation_at_next_seq": site_liq_recovery,
    "append_submission_observation_at_next_seq": site_observation,
    "append_submission_determination_at_next_seq": site_determination,
}


def reuse_probe(writer):
    """A new, valid cancellation PREPARED: the append a stale writer allows."""
    record = R.CancelPreparedRecord(
        journal_schema=1, cancel_id=str(uuid.uuid4()),
        target_broker_order_id=str(uuid.uuid4()),
        account_fingerprint=writer.fingerprint, mode=PAPER, created_at=NOW,
        seq=R.SEQ_UNASSIGNED)
    return writer.append_cancel_prepared_at_next_seq(record)
