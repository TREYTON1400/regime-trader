"""
FULL D8 (scratch discovery): the pre-armed append gate (Gate C §2) and C-5
classification rows, including PA-2 (plain STORE_ATTR, no call) and the
"never reopened from UNCERTAIN/UNAVAILABLE" rule (R-28 / DR-19).
"""
from __future__ import annotations

import dis
import inspect

import pytest

import core.d8_shutdown as D
from core.d8_shutdown import (D8AppendClass, D8AppendGate, D8AppendSuppressed,
                              D8ShutdownCoordinator)
from core.mutation_journal import (JournalDurabilityError, JournalPoisonedError,
                                   MutationJournalError, WriterState)


class _Writer:
    def __init__(self, state=WriterState.READY, read=None):
        self.state_value = state
        self.read = read
        self.reads = 0

    def try_read_state(self, *, timeout):
        self.reads += 1
        if self.read is not None:
            raise self.read
        return self.state_value


def _coord(writer):
    c = object.__new__(D8ShutdownCoordinator)
    c._writer = writer
    c._append_gate = D8AppendGate.OPEN
    c._diag_reads_left = 1
    c._failures = []
    c._last_append_class = None
    return c


def _raise(exc):
    def fn(*a):
        raise exc
    return fn


@pytest.mark.parametrize("exc,state,cls,gate", [
    (JournalPoisonedError("p"), WriterState.READY,
     D8AppendClass.PRIOR_APPEND_UNCERTAIN, D8AppendGate.UNCERTAIN),
    (MutationJournalError("r"), WriterState.READY,
     D8AppendClass.REFUSED_BEFORE_WRITE, D8AppendGate.OPEN),
    (MutationJournalError("r"), WriterState.CLOSED,
     D8AppendClass.REFUSED_CLOSED, D8AppendGate.UNAVAILABLE),
    (MutationJournalError("r"), WriterState.ARMED,
     D8AppendClass.DURABILITY_UNKNOWN, D8AppendGate.UNCERTAIN),
    (MutationJournalError("r"), WriterState.POISONED,
     D8AppendClass.DURABILITY_UNKNOWN, D8AppendGate.UNCERTAIN),
    (MutationJournalError("r"), None,
     D8AppendClass.DURABILITY_UNKNOWN, D8AppendGate.UNCERTAIN),
    (JournalDurabilityError("d"), WriterState.READY,
     D8AppendClass.DURABILITY_UNKNOWN, D8AppendGate.UNCERTAIN),
    (OSError("a"), WriterState.READY,
     D8AppendClass.DURABILITY_UNKNOWN, D8AppendGate.UNCERTAIN),
])
def test_c5_rows(exc, state, cls, gate):
    coord = _coord(_Writer(state))
    with pytest.raises(type(exc)):
        coord._d8_append(_raise(exc))
    assert coord._last_append_class is cls
    assert coord._append_gate is gate


def test_read_raising_is_unknown_never_open():
    coord = _coord(_Writer(read=RuntimeError("lock wrapper failed")))
    with pytest.raises(MutationJournalError):
        coord._d8_append(_raise(MutationJournalError("r")))
    assert coord._append_gate is D8AppendGate.UNCERTAIN


def test_interrupted_read_leaves_in_flight():
    coord = _coord(_Writer(read=KeyboardInterrupt()))
    with pytest.raises(KeyboardInterrupt):
        coord._d8_append(_raise(MutationJournalError("r")))
    assert coord._append_gate is D8AppendGate.IN_FLIGHT
    assert coord._diag_reads_left == 0


@pytest.mark.parametrize("gate", [D8AppendGate.IN_FLIGHT,
                                  D8AppendGate.UNCERTAIN,
                                  D8AppendGate.UNAVAILABLE])
def test_non_open_gate_never_calls_the_writer(gate):
    coord = _coord(_Writer())
    coord._append_gate = gate
    called = []
    with pytest.raises(D8AppendSuppressed):
        coord._d8_append(lambda *a: called.append(1))
    assert called == [] and coord._append_gate is gate


def test_success_reopens_only_after_return():
    coord = _coord(_Writer())
    seen = []
    assert coord._d8_append(lambda: seen.append(coord._append_gate) or 7) == 7
    assert seen == [D8AppendGate.IN_FLIGHT]
    assert coord._append_gate is D8AppendGate.OPEN


def test_pa2_arm_and_clear_are_plain_attribute_stores():
    ins = list(dis.get_instructions(D8ShutdownCoordinator._d8_append))
    stores = [i for i in ins if i.opname == "STORE_ATTR"
              and i.argval == "_append_gate"]
    assert len(stores) == 3                  # A3, A8, A11
    src = inspect.getsource(D8ShutdownCoordinator._d8_append)
    assert src.index("D8AppendGate.IN_FLIGHT") < src.index("fn(*args, **kwargs)")


def test_f1_constant():
    assert D.D8_DIAGNOSTIC_READ_TIMEOUT_SECONDS == 1.0
