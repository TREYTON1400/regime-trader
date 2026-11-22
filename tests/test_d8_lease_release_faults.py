"""
FULL D8 (scratch discovery) lease faults: LW-1/LW-2 (execution lock held)
give the existing not-run mapping; E11 (lease exit raises) gives the R-31
diagnostic; LW-3 (owner lock leaked) is a BOUNDED child-process liveness
test with pre-hang zero-mutation counters. A timeout is liveness evidence
ONLY (RL-4c) -- never a pass of any mutation-safety property.
"""
from __future__ import annotations

import json
import os
import pathlib
import subprocess
import sys
import textwrap

from core.d8_shutdown import D8PassPhase
from tests.test_d8_epoch import _no_network, records  # noqa: F401
from tests.test_d8_pass_states import Clock, run, setup

ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_lw1_execution_lock_held_gives_lease_unavailable(tmp_path):
    orch, rt, ex, client = setup(tmp_path, n=1)
    orch._shutdown_deadline = None
    import time as _t
    orch._shutdown_deadline = _t.monotonic() + 0.2
    rt.mutation_lease_manager._execution_lock.acquire()     # leaked (LW-1)
    try:
        assert run(orch) is D8PassPhase.P5_NOT_RUN
    finally:
        rt.mutation_lease_manager._execution_lock.release()
    rt.close()
    assert [r["reason"] for r in records(tmp_path)
            if r["record_type"] == "d8_pass_not_run_v1"] == [
        "lease_unavailable_before_selection"]
    assert client.looked_up == [] and client.cancelled == []


def test_e11_lease_exit_failure_is_reported_r31(tmp_path, monkeypatch):
    orch, rt, ex, client = setup(tmp_path, n=1)
    rt.d8_coordinator._clock = Clock(0.0)
    lm = rt.mutation_lease_manager
    real_release = lm._execution_lock.release
    calls = {"n": 0}

    class _Lock:
        def acquire(self, *a, **k):
            return lm.__dict__["_real_lock"].acquire(*a, **k)

        def release(self):
            calls["n"] += 1
            lm.__dict__["_real_lock"].release()
            if calls["n"] == 2:          # the attempt lease (site 4)
                raise OSError("injected lease exit failure")
    lm.__dict__["_real_lock"] = lm._execution_lock
    lm._execution_lock = _Lock()
    run(orch)
    assert rt.d8_coordinator.report()["lease_release_failed"] is True
    assert real_release is not None
    lm._execution_lock = lm.__dict__.pop("_real_lock")
    rt.d8_coordinator._send_unresolved = False
    rt.close()


LW3_CHILD = textwrap.dedent('''
    import json, os, socket, sys, threading
    sys.dont_write_bytecode = True
    def _trap(*a, **k):
        raise AssertionError("network attempted")
    socket.socket.connect = _trap
    socket.create_connection = _trap
    socket.getaddrinfo = _trap
    os.chdir(sys.argv[1]); sys.path.insert(0, sys.argv[1])
    import pathlib
    from tests.test_d8_pass_states import setup, Clock
    tmp = pathlib.Path(sys.argv[2])
    orch, rt, ex, client = setup(tmp, n=1)
    rt.d8_coordinator._clock = Clock(0.0)
    rt.mutation_lease_manager._owner_lock.acquire()      # LW-3 leak
    counters = {"lookups": len(client.looked_up),
                "deletes": len(client.cancelled),
                "bytes": (tmp / "mj" / "paper" / "journal.jsonl").stat().st_size}
    pathlib.Path(sys.argv[3]).write_text(json.dumps(counters))
    orch._run_d8_pass_once(True)                         # hangs (untimed step)
    pathlib.Path(sys.argv[3] + ".returned").write_text("returned")
''')


def test_lw3_owner_lock_leak_is_a_bounded_liveness_hang(tmp_path):
    script = tmp_path / "lw3_child.py"
    script.write_text(LW3_CHILD)
    counters = tmp_path / "counters.json"
    work = tmp_path / "work"
    work.mkdir()
    env = {"PATH": "/usr/bin:/bin", "PYTHONDONTWRITEBYTECODE": "1",
           "PYTHONNOUSERSITE": "1", "PYTHON_DOTENV_DISABLED": "1",
           "HOME": str(tmp_path), "TMPDIR": str(tmp_path)}
    try:
        subprocess.run([sys.executable, "-I", "-B", str(script), str(ROOT),
                        str(work), str(counters)], env=env,
                       capture_output=True, timeout=8)
        timed_out = False
    except subprocess.TimeoutExpired:
        timed_out = True
    assert timed_out, "LW-3 did not hang under the external bound"
    pre = json.loads(counters.read_text())
    assert pre["lookups"] == 0 and pre["deletes"] == 0
    after = (work / "mj" / "paper" / "journal.jsonl").stat().st_size
    assert after == pre["bytes"], "a journal append happened while wedged"
    assert not pathlib.Path(str(counters) + ".returned").exists()
