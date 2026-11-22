"""
FULL D8 (scratch discovery): lock order over a full pass with wrapped
locks. L5 (coordinator) is never held while L7 (writer) is acquired, and
L7 is never held while L5 is acquired (L5 <-> L7 never nest).
"""
from __future__ import annotations

import threading

from tests.test_d8_epoch import _no_network  # noqa: F401
from tests.test_d8_pass_states import Clock, run, setup

_held = threading.local()


class _Tracked:
    def __init__(self, name, log):
        self._lock = threading.Lock()
        self.name = name
        self.log = log

    def _stack(self):
        if not hasattr(_held, "stack"):
            _held.stack = []
        return _held.stack

    def acquire(self, *a, **k):
        self.log.append((tuple(self._stack()), self.name))
        ok = self._lock.acquire(*a, **k)
        if ok:
            self._stack().append(self.name)
        return ok

    def release(self):
        self._stack().remove(self.name)
        self._lock.release()

    def __enter__(self):
        self.acquire()
        return self

    def __exit__(self, *exc):
        self.release()

    def locked(self):
        return self._lock.locked()


def test_l5_and_l7_never_nest_over_a_full_pass(tmp_path):
    orch, rt, ex, client = setup(tmp_path)
    log = []
    coord = rt.d8_coordinator
    l5 = _Tracked("L5", log)
    coord._lock = l5
    coord._lifecycle._lock = l5
    rt.session.writer._lock = _Tracked("L7", log)
    coord._clock = Clock(0.0)
    run(orch)
    assert client.cancelled
    nested = [(held, name) for held, name in log
              if (name == "L7" and "L5" in held)
              or (name == "L5" and "L7" in held)]
    assert nested == []
    assert any(name == "L5" for _h, name in log)
    assert any(name == "L7" for _h, name in log)
    rt.close()
