"""
FULL D8 (scratch discovery) OR-*: the REAL `Orchestrator.shutdown()` over a
real runtime/journal. 4c runs after 5a; 5a K-21 not-run then HOLD; 5b maps
D8 refusals to terminal holds (U-1) with R-32; no report claims that
termination cancels anything.
"""
from __future__ import annotations

import logging

import pytest

import core.orchestrator as ORCH
from core.d8_shutdown import D8PassPhase
from core.orchestrator import (D8_SEND_UNRESOLVED_REPORT, Orchestrator,
                               ShutdownState)
from tests.test_d8_epoch import (  # noqa: F401
    D8Client, _no_network, broker, records)
from tests.test_d8_pass_states import Clock, setup


def _shutdown_ready(orch, monkeypatch):
    orch._shutdown_requested = True
    orch.dashboard = None
    orch.market_data = None
    orch.tracker = None
    orch._risk_worker = None
    orch._ordinary_admission_signal = None
    monkeypatch.setattr(Orchestrator, "_save_snapshot", lambda self: None)
    monkeypatch.setattr(Orchestrator, "_print_session_summary",
                        lambda self: None)
    return orch


def test_or_complete_shutdown_runs_one_pass_then_releases(monkeypatch,
                                                          tmp_path):
    orch, rt, ex, client = setup(tmp_path)
    _shutdown_ready(orch, monkeypatch)
    orch._shutdown_deadline = None
    rt.d8_coordinator._clock = Clock(0.0)
    monkeypatch.setattr(ORCH.time, "monotonic", lambda: 0.0)
    assert orch.shutdown() is ShutdownState.COMPLETE
    assert client.cancelled == sorted([broker(1), broker(2)])
    assert orch._d8_pass_state is D8PassPhase.P4_FINISHED
    assert orch._mutation_runtime is None


def test_or_send_unresolved_enters_terminal_hold_with_r32(monkeypatch,
                                                          tmp_path, caplog):
    client = D8Client(cancel={broker(1): RuntimeError("reset")})
    orch, rt, ex, client = setup(tmp_path, client=client)
    _shutdown_ready(orch, monkeypatch)
    orch._shutdown_deadline = None
    rt.d8_coordinator._clock = Clock(0.0)
    monkeypatch.setattr(ORCH.time, "monotonic", lambda: 0.0)
    with caplog.at_level(logging.CRITICAL):
        state = orch.shutdown()
    assert state is ShutdownState.OPERATOR_HOLD
    assert orch.operator_hold_report()["reason"] == "d8_send_unresolved"
    assert orch._mutation_runtime is rt                    # retained
    assert D8_SEND_UNRESOLVED_REPORT in caplog.text
    assert "termination requires operator approval and cancels nothing" \
        in D8_SEND_UNRESOLVED_REPORT
    assert orch.shutdown() is ShutdownState.OPERATOR_HOLD   # never retried
    assert client.cancelled == [broker(1)]
    rt.d8_coordinator._send_unresolved = False
    rt.close()


def test_or_leaked_pass_scope_enters_terminal_hold(monkeypatch, tmp_path):
    orch, rt, ex, client = setup(tmp_path)
    _shutdown_ready(orch, monkeypatch)
    orch._shutdown_deadline = None
    monkeypatch.setattr(ORCH.time, "monotonic", lambda: 0.0)
    orch._d8_pass_started = True                  # pass already "ran"
    orch._d8_pass_state = D8PassPhase.P7_ABORTED
    rt.d8_coordinator._lifecycle._active.add(object())   # leaked scope
    assert orch.shutdown() is ShutdownState.OPERATOR_HOLD
    assert orch.operator_hold_report()["reason"] == "d8_pass_scope_leaked"
    rt.d8_coordinator._lifecycle._active.clear()
    rt.close()


def test_or_drain_budget_hold_writes_drain_incomplete_then_holds(
        monkeypatch, tmp_path):
    orch, rt, ex, client = setup(tmp_path)
    _shutdown_ready(orch, monkeypatch)
    orch._shutdown_deadline = None
    monkeypatch.setattr(ORCH.time, "monotonic", lambda: 0.0)
    monkeypatch.setattr(type(ex), "ordinary_flows_active", lambda self: 1)
    monkeypatch.setattr(type(ex), "wait_ordinary_flows_drained",
                        lambda self, timeout: False)
    assert orch.shutdown() is ShutdownState.OPERATOR_HOLD
    assert orch.operator_hold_report()["reason"] == "drain_budget_expired"
    assert orch._d8_pass_state is D8PassPhase.P5_NOT_RUN
    assert client.looked_up == [] and client.cancelled == []
    nr = [r["reason"] for r in records(tmp_path)
          if r["record_type"] == "d8_pass_not_run_v1"]
    assert nr == ["drain_incomplete"]
    rt.close()


def test_or_d8a_warning_is_kept_for_dry_run_and_non_d8_paths(caplog):
    orch = object.__new__(Orchestrator)
    orch._dry_run = False
    orch._mutation_runtime = None
    orch.order_executor = None
    with caplog.at_level(logging.WARNING):
        orch._warn_no_shutdown_cancellation()
    assert "automatic broker cancellation was NOT performed" in caplog.text


def test_or_no_report_text_claims_termination_or_restart_cancels():
    for text in (D8_SEND_UNRESOLVED_REPORT, ORCH.D8_LEASE_RELEASE_REPORT):
        low = text.lower()
        assert "termination cancels" not in low
        assert "restart cancels" not in low
        assert "no further mutation is possible" not in low


def test_or_epoch_not_opened_is_never_reported_as_journal_uncertainty(
        monkeypatch, tmp_path):
    from tests.test_d8_epoch import executor_for, fresh_runtime
    rt = fresh_runtime(tmp_path)                    # no step-7a epoch
    ex = executor_for(rt, D8Client())
    orch = object.__new__(Orchestrator)
    orch._dry_run = False
    orch._mutation_runtime = rt
    orch.order_executor = ex
    orch.session_id = "d8-no-epoch"
    orch._shutdown_deadline = 1e9
    rt.d8_coordinator._clock = Clock(0.0)
    orch._run_d8_pass_once(True)
    assert orch._d8_pass_state is D8PassPhase.P7_ABORTED
    assert "epoch_not_opened" in orch._d8_pass_detail
    assert "journal uncertain" not in orch._d8_pass_detail
    rt.close()


# ===========================================================================
# Pass-level wording (approved C-5 only): epoch absence, admission refusal
# and not-run use the "D8 not run" family; "journal uncertain; no pass;
# replay decides" ONLY at its exact trigger (snapshot refused). Real
# runtime, real journal, exact mutation counts.
# ===========================================================================

import core.mutation_journal as _MJ
from core.d8_shutdown import D8AppendGate, D8PassAppendFact
from tests.test_d8_epoch import journal_path, open_epoch, write_acknowledged


def _pass(orch, rt):
    rt.d8_coordinator._clock = Clock(0.0)
    orch._run_d8_pass_once(True)
    return orch._d8_pass_state, orch._d8_pass_detail


def _no_broker_contact(client):
    assert client.looked_up == [] and client.cancelled == []


def test_or_admission_refusal_uses_the_not_run_family(tmp_path):
    orch, rt, ex, client = setup(tmp_path)
    size = journal_path(tmp_path).stat().st_size
    rt.d8_coordinator._send_unresolved = True         # E-H style refusal
    state, detail = _pass(orch, rt)
    assert state is D8PassPhase.P7_ABORTED
    assert detail == ("D8 not run: admission refused: SEND_UNRESOLVED "
                      "(in-memory outcome only; not persisted); "
                      "no order examined; broker state not observed")
    assert "journal uncertain" not in detail
    assert journal_path(tmp_path).stat().st_size == size
    _no_broker_contact(client)
    rt.d8_coordinator._send_unresolved = False
    rt.close()


def test_or_foreign_lease_refusal_uses_the_not_run_family(tmp_path,
                                                          monkeypatch):
    orch, rt, ex, client = setup(tmp_path)
    lm = rt.mutation_lease_manager
    fired = []
    monkeypatch.setattr(type(lm), "lease_matches",
                        lambda self, *, lease: fired.append(1) or False)
    state, detail = _pass(orch, rt)
    assert fired == [1]
    assert state is D8PassPhase.P7_ABORTED
    assert detail == ("D8 not run: admission refused: LEASE_FOREIGN "
                      "(in-memory outcome only; not persisted); "
                      "no order examined; broker state not observed")
    _no_broker_contact(client)
    rt.close()


def test_or_snapshot_refusal_is_exactly_r34_journal_uncertain_no_pass(
        tmp_path):
    """R-34 exact trigger: the selection snapshot was refused (writer not
    READY, epoch present). No pass began, so 'no pass' is true."""
    orch, rt, ex, client = setup(tmp_path)
    rt.session.writer._poison()                        # writer not READY
    state, detail = _pass(orch, rt)
    assert state is D8PassPhase.P7_ABORTED
    assert detail == "journal uncertain; no pass; replay decides"
    assert [r for r in records(tmp_path)
            if r["record_type"] == "d8_pass_opened_v1"] == []
    _no_broker_contact(client)
    rt.session.writer.close()
    rt._closed = True


def test_or_opening_failure_never_claims_no_pass(tmp_path, monkeypatch):
    """The pass-opened append fails with unknown durability: the opened
    record MAY be durable, so 'no pass' would be false and is not used."""
    orch, rt, ex, client = setup(tmp_path)
    fired = []

    def bad_barrier(fd):
        fired.append(1)
        raise _MJ.JournalDurabilityError("injected barrier failure")
    monkeypatch.setattr(_MJ, "_durability_barrier", bad_barrier)
    state, detail = _pass(orch, rt)
    assert fired == [1]                                # d8_pass_opened only
    assert rt.d8_coordinator.append_gate is D8AppendGate.UNCERTAIN
    assert rt.d8_coordinator.opening_append is D8PassAppendFact.GATE_NOT_OPEN
    assert state is D8PassPhase.P7_ABORTED              # U-3: P7 in memory
    assert detail == "journal uncertain; replay decides"
    assert "no pass" not in detail and "Error" not in detail
    _no_broker_contact(client)
    monkeypatch.undo()
    rt.session.writer.close()
    rt._closed = True


def test_or_not_run_unrecorded_is_the_exact_family_line(tmp_path,
                                                         monkeypatch):
    orch, rt, ex, client = setup(tmp_path)
    size = journal_path(tmp_path).stat().st_size
    monkeypatch.setattr(type(ex), "ordinary_flows_active", lambda self: 1)
    fired = []
    monkeypatch.setattr(_MJ, "d8_record_error",
                        lambda *a, **k: fired.append(1) or "injected")
    state, detail = _pass(orch, rt)
    assert fired == [1]
    assert state is D8PassPhase.P7_ABORTED              # not recorded -> P7
    assert detail == ("D8 not run: drain_incomplete; no order examined; "
                      "broker state not observed")
    assert rt.d8_coordinator.append_gate is D8AppendGate.OPEN
    assert journal_path(tmp_path).stat().st_size == size
    _no_broker_contact(client)
    rt.close()


# -- REAL epoch-opened startup step 7a on a RESUMED journal, then the REAL
#    `Orchestrator.shutdown()`: an actually entered D8 pass. No MagicMock.

def _resumed_orchestrator(tmp_path, monkeypatch, n=2, *, open_7a=True):
    from tests.test_d8_epoch import fresh_runtime, executor_for
    first = fresh_runtime(tmp_path)            # an earlier process
    for i in range(1, n + 1):
        write_acknowledged(first.session.writer, i)
    first.close()
    rt = fresh_runtime(tmp_path)               # this process: resumed
    assert rt.session.replay is not None
    client = D8Client()
    ex = executor_for(rt, client)
    orch = object.__new__(Orchestrator)
    orch._dry_run = False
    orch._mutation_runtime = rt
    orch.order_executor = ex
    orch.session_id = "d8-resumed"
    if open_7a:
        orch._open_process_epoch()             # REAL startup step 7a
    for i in range(n + 1, 2 * n + 1):          # THIS process's orders
        write_acknowledged(rt.session.writer, i)
    ex.close_ordinary_admission()
    _shutdown_ready(orch, monkeypatch)
    orch._shutdown_deadline = None
    rt.d8_coordinator._clock = Clock(0.0)
    monkeypatch.setattr(ORCH.time, "monotonic", lambda: 0.0)
    return orch, rt, ex, client


def test_or_real_7a_then_real_shutdown_enters_one_pass(tmp_path,
                                                       monkeypatch):
    orch, rt, ex, client = _resumed_orchestrator(tmp_path, monkeypatch)
    replay_next = rt.session.replay.next_seq
    epoch_rec = [r for r in records(tmp_path)
                 if r["record_type"] == "process_epoch_opened_v1"]
    assert len(epoch_rec) == 1 and epoch_rec[0]["seq"] == replay_next
    assert orch.shutdown() is ShutdownState.COMPLETE
    assert orch._d8_pass_state is D8PassPhase.P4_FINISHED
    # prior-epoch orders 1,2 are excluded; this process's 3,4 once each
    assert client.cancelled == sorted([broker(3), broker(4)])
    assert client.looked_up == sorted([broker(3), broker(4)])
    types = [r["record_type"] for r in records(tmp_path)]
    assert types.count("d8_pass_opened_v1") == 1
    assert types.count("d8_cancel_prepared_v1") == 2
    assert types.count("d8_cancel_transition_v1") == 2
    assert all(r["process_epoch"] == epoch_rec[0]["process_epoch"]
               for r in records(tmp_path) if r["record_type"].startswith("d8_"))
    assert orch._mutation_runtime is None


def test_or_same_scenario_without_7a_is_the_negative_control(tmp_path,
                                                             monkeypatch):
    orch, rt, ex, client = _resumed_orchestrator(tmp_path, monkeypatch,
                                                 open_7a=False)
    before = journal_path(tmp_path).read_bytes()
    assert orch.shutdown() is ShutdownState.COMPLETE
    assert orch._d8_pass_state is D8PassPhase.P7_ABORTED
    assert "epoch_not_opened" in orch._d8_pass_detail
    assert "journal uncertain" not in orch._d8_pass_detail
    _no_broker_contact(client)
    assert journal_path(tmp_path).read_bytes() == before


def test_or_epoch_count_line_is_the_approved_r34_text(tmp_path, monkeypatch,
                                                     caplog):
    """Real startup step 7a on a resumed journal holding two earlier epochs
    with no D8 activity: the count line uses the approved R-34 text."""
    from tests.test_d8_epoch import fresh_runtime
    for _ in range(2):
        prior = fresh_runtime(tmp_path)
        open_epoch(prior)
        prior.close()
    rt = fresh_runtime(tmp_path)
    orch = object.__new__(Orchestrator)
    orch._dry_run = False
    orch._mutation_runtime = rt
    with caplog.at_level(logging.WARNING):
        orch._open_process_epoch()
    assert "epoch with no D8 activity: 2 (log only; OD-B3)" in caplog.text
    assert "earlier process epoch" not in caplog.text
    rt.close()


def test_or_real_shutdown_report_carries_per_attempt_r34(tmp_path,
                                                         monkeypatch, caplog):
    """The REAL Orchestrator.shutdown() logs the per-attempt statements in
    its one D8 report line; a completed pass never says 'no pass'."""
    orch, rt, ex, client = setup(tmp_path)
    _shutdown_ready(orch, monkeypatch)
    orch._shutdown_deadline = None
    rt.d8_coordinator._clock = Clock(0.0)
    monkeypatch.setattr(ORCH.time, "monotonic", lambda: 0.0)
    with caplog.at_level(logging.WARNING):
        assert orch.shutdown() is ShutdownState.COMPLETE
    lines = [r.getMessage() for r in caplog.records
             if r.getMessage().startswith("D8 SHUTDOWN REPORT:")]
    assert len(lines) == 1
    assert "closed(complete, all_targets_dispositioned)" in lines[0]
    assert lines[0].count("'statement': 'acknowledged'") == 2
    assert "no pass" not in lines[0]
    assert client.cancelled == sorted([broker(1), broker(2)])


# ===========================================================================
# Durable documentation pins (owner-required): GO-LIVE DRAFT status,
# approved operator text, scope of operational approval, and forced
# termination cancelling/clearing nothing. Section-specific only where the
# contract assigns the text to a section.
# ===========================================================================

import pathlib as _pl
import re as _re

_DOCS = _pl.Path(__file__).resolve().parents[1] / "docs"


def _flat(text):
    """Collapse whitespace and Markdown blockquote markers."""
    return " ".join(_re.sub(r"(?m)^\s*>\s?", "", text).split())


def _doc(name):
    return (_DOCS / name).read_text()


def _section(text, start, end):
    a = text.index(start)
    return text[a:text.index(end, a + len(start))]


def test_docs_golive_status_stays_draft_not_approved():
    lines = _doc("GO-LIVE.md").splitlines()
    assert lines[2] == "Status: DRAFT — NOT APPROVED FOR LIVE TRADING"
    text = _doc("GO-LIVE.md")
    assert "[ ] NOT APPROVED" in text
    assert "[ ] APPROVED FOR A SEPARATE CONTROLLED LIVE-DEPLOYMENT PLAN" in text
    assert not _re.search(r"\[[xX✓]\]", text), "a decision box is checked"
    flat = _flat(text)
    assert "carries no operational approval and does not satisfy this " \
        "checklist item" in flat


def test_docs_required_approved_operator_text_is_present_verbatim():
    rb = _flat(_doc("RUNBOOK.md"))
    for required in (
        # DR-5 (aligned to the logged format; semantics verbatim)
        "**Terminal operator hold.** If shutdown cannot prove that ordinary "
        "admission is closed, or admitted work is still running when the "
        "30 s shutdown budget expires, the process logs",
        "and then holds: it keeps its journal and mutation runtime, admits "
        "no new submit, cancel or liquidation, and never retries or releases."
        " Repeated SIGTERM/Ctrl-C and in-process interruptions are recorded "
        "and do not end the hold. Only forced termination ends it, and that "
        "requires operator approval (P-2, OA-2); it cancels nothing and "
        "clears nothing, and the next start's replay decides.",
        "**Do NOT use `kill -9` except as the approved last step of P-2 "
        "(OA-2).**",
        # AP-4 (§8f)
        "**Status: implemented, not authorised for operational use.** "
        "Operational use requires **both** (1) C22 owner acceptance of this "
        "text and of the refusal vocabulary, **and** (2) a separate, "
        "explicit operational authorisation. Neither has been given.",
        # OA-4 narrow scope
        "OA-4 governs broker reads or broker actions undertaken as part of "
        "P-1 permanent D8 PREPARED-debt handling or P-2 stuck-D8-shutdown "
        "handling.",
    ):
        assert _flat(required) in rb, required[:60]
    # the logged hold format the docs quote matches the build -- pinned
    # SECTION-SPECIFICALLY in the DR-5 terminal-hold paragraph (the contract
    # assigns DR-5 to that paragraph; the P-2 table repeats it separately).
    dr5 = rb[rb.index("**Terminal operator hold.**"):]
    dr5 = dr5[:dr5.index("the next start's replay decides.")]
    assert "the process logs `SHUTDOWN OPERATOR HOLD for session <session>: " \
        "reason=<reason>; closure=<closure> …` (CRITICAL) and then holds" in dr5
    assert "for session … reason=<reason>`" not in rb       # old format gone
    src = (_DOCS.parent / "core" / "orchestrator.py").read_text()
    assert '"SHUTDOWN OPERATOR HOLD for session %s: reason=%s; closure=%s "' \
        in src
    # C-5 R-31/R-32/R-33 and R-34: the docs quote the production constants
    from core.mutation_replay_gate import D8_STARTUP_REFUSAL_TEMPLATE
    from core.d8_shutdown import (R34_DELETE_ENTRY_UNKNOWN,
                                  R34_JOURNAL_UNCERTAIN_NO_PASS,
                                  R34_MAY_HAVE_BEEN_SENT, R34_NO_DELETE_SENT,
                                  R34_SENT_OUTCOME_UNRECORDED)
    for constant in (D8_SEND_UNRESOLVED_REPORT, ORCH.D8_LEASE_RELEASE_REPORT,
                     D8_STARTUP_REFUSAL_TEMPLATE.format(ids="<ids>"),
                     R34_NO_DELETE_SENT, R34_DELETE_ENTRY_UNKNOWN,
                     R34_MAY_HAVE_BEEN_SENT, R34_SENT_OUTCOME_UNRECORDED,
                     R34_JOURNAL_UNCERTAIN_NO_PASS):
        assert _flat(constant) in rb, constant
    from core import d8_shutdown as _D8
    s3a = _flat(_section(_doc("RUNBOOK.md"), "### 3a. The D8 shutdown",
                         "### 3b."))
    for constant in (_D8.U3_JOURNAL_UNCERTAIN,
                     _D8.D8_SELECTION_FAILED_BEFORE_OPENING,
                     _D8.D8_OPENING_REFUSED_BEFORE_WRITE,
                     _D8.D8_PASS_ENDED_BEFORE_CLOSE,
                     _D8.D8_CLOSE_REFUSED_BEFORE_WRITE,
                     _D8.D8_OUTCOME_NOT_CLASSIFIED):
        assert "`%s`" % constant in s3a, constant
    # superseded unapproved lines are gone from the docs and the build
    src = (_DOCS.parent / "core" / "d8_shutdown.py").read_text()
    for gone in ("selection or pass opening failed", "close not recorded",
                 "(append gate %s)"):
        assert gone not in rb and gone not in src, gone
    arch = _flat(_doc("ARCHITECTURE.md"))
    assert "**Shutdown admission is contained, not cancellation.** Step 1 " \
        "closes ordinary admission (from the shutdown request, OD-PS1) and " \
        "liquidation admission" in arch                       # DR-7


def test_docs_operational_approval_scope_is_never_granted():
    text = _doc("RUNBOOK.md")
    s3b = _flat(_section(text, "### 3b. Operator procedures", "\n## 4."))
    assert "No operational action below is authorised." in s3b
    for oa in ("OA-1", "OA-2", "OA-3", "OA-4"):
        assert ("[%s — unavailable]" % oa) in s3b, oa
    tags = _re.findall(r"\[(OA-[1-4])[^\]]*\]", s3b)
    assert tags and all(t for t in tags)
    assert not _re.search(r"\[OA-[1-4](?! — unavailable)\]", s3b)
    s3a = _flat(_section(text, "### 3a. The D8 shutdown", "### 3b."))
    # section-specific: the D8 section itself carries its status
    assert "D8 remains **OPEN** and no operational approval has been given " \
        "(G4 pending)" in s3a
    for name in ("RUNBOOK.md", "FAQ.md", "GO-LIVE.md", "ARCHITECTURE.md"):
        flat = _flat(_doc(name))
        for m in _re.finditer(r"(\w+)\s+(authori[sz]ed|approved) for "
                              r"(operational|live)", flat):
            assert m.group(1).lower() == "not", (name, m.group(0))


_NEGATED = {"no", "nothing", "not"}


def test_docs_forced_termination_cancels_and_clears_nothing():
    rb = _flat(_doc("RUNBOOK.md"))
    assert "Forced termination cancels no order, clears no debt and " \
        "completes no D8 pass." in rb
    assert "It does **not** cancel any order, clear any debt, resolve the " \
        "latch, complete or rerun the pass, confirm a revocation" in rb
    faq = _flat(_doc("FAQ.md"))
    assert "No shutdown, termination or restart proves an order terminal, " \
        "clears D8 debt or restores authority." in faq
    # no affirmative termination/restart claim anywhere in the four docs
    for name in ("RUNBOOK.md", "FAQ.md", "GO-LIVE.md", "ARCHITECTURE.md"):
        flat = _flat(_doc(name))
        for m in _re.finditer(r"\b(termination|restart|kill -9)\s+"
                              r"(cancels|clears|discharges|restores|"
                              r"completes)\s+(\w+)", flat):
            assert m.group(3).lower() in _NEGATED, (name, m.group(0))



# ===========================================================================
# R-34 wording correction (owner-approved): each pass-level line ONLY at
# its complete trigger, proven from explicit facts (stage, this pass's
# opened/closed append facts, the gate). Real runtime, real journal; the
# injected faults are the only doubles. Every outcome here is P7.
# ===========================================================================

import contextlib as _ctx

from core import d8_shutdown as _D8
from core.d8_shutdown import D8PassStage


def _types_of(tmp_path):
    return [r["record_type"] for r in records(tmp_path)]


def _refuse(record_cls_name, fired):
    real = _MJ.d8_record_error

    def refuse(state, record, ctx):
        if type(record).__name__ == record_cls_name:
            fired.append(record_cls_name)
            return "injected refusal"
        return real(state, record, ctx)
    return refuse


def _selection_lease_exit_raises(monkeypatch, lm, before_raise=None):
    """The SELECTION lease (the first acquire) exits by raising after its
    body completed; later acquires are untouched."""
    real = type(lm).acquire
    calls = []

    @_ctx.contextmanager
    def acquire(self, **kw):
        calls.append(1)
        first = len(calls) == 1
        with real(self, **kw) as lease:
            yield lease
        if first:
            if before_raise is not None:
                before_raise()
            raise ValueError("injected selection-lease exit failure")
    monkeypatch.setattr(type(lm), "acquire", acquire)
    return calls


def _abandon(rt):
    rt.d8_coordinator._send_unresolved = False
    rt.session.writer.close()
    rt._closed = True


# -- row 1: selection failed before pass opening -----------------------------

def test_w1_selection_failure_before_opening_is_the_exact_line(
        tmp_path, monkeypatch):
    orch, rt, ex, client = setup(tmp_path)
    coord = rt.d8_coordinator
    size = journal_path(tmp_path).stat().st_size
    fired = []

    def broken_snapshot():
        fired.append(1)
        raise ValueError("injected selection failure")
    monkeypatch.setattr(coord._writer, "d8_inventory_snapshot",
                        broken_snapshot)
    state, detail = _pass(orch, rt)
    assert fired == [1]
    assert state is D8PassPhase.P7_ABORTED
    assert detail == ("D8 not run: selection failed before pass opening "
                      "(in-memory outcome only; not persisted)")
    assert coord.opening_append is None and coord.close_append is None
    assert coord.append_gate is D8AppendGate.OPEN
    assert journal_path(tmp_path).stat().st_size == size   # nothing written
    _no_broker_contact(client)
    rt.close()


def test_w1_unset_handle_alone_never_yields_the_selection_line(
        tmp_path, monkeypatch):
    """open_pass WAS called (handle still unset) but failed before its
    append: not a selection failure -> the residual line, never row 1."""
    orch, rt, ex, client = setup(tmp_path)
    coord = rt.d8_coordinator
    size = journal_path(tmp_path).stat().st_size
    fired = []

    def broken_digest(**kw):
        fired.append(1)
        raise ValueError("injected opening failure before the append")
    monkeypatch.setattr(_D8, "d8_target_set_digest", broken_digest)
    state, detail = _pass(orch, rt)
    assert fired == [1]
    assert coord.opening_append is None                 # append not reached
    assert state is D8PassPhase.P7_ABORTED
    assert detail == "D8 outcome not classified; replay decides"
    assert "selection failed" not in detail
    assert journal_path(tmp_path).stat().st_size == size
    _no_broker_contact(client)
    rt.close()


def test_w1_failure_before_selection_is_not_a_selection_failure(
        tmp_path, monkeypatch):
    """Before the selection lease is requested (the defensive drain
    check): the residual line, never row 1."""
    orch, rt, ex, client = setup(tmp_path)
    size = journal_path(tmp_path).stat().st_size
    acquired = []
    lm = rt.mutation_lease_manager
    real = type(lm).acquire
    monkeypatch.setattr(type(lm), "acquire",
                        lambda self, **k: acquired.append(1) or real(self, **k))

    def broken(self):
        raise ValueError("injected pre-selection failure")
    monkeypatch.setattr(type(ex), "ordinary_flows_active", broken)
    state, detail = _pass(orch, rt)
    assert acquired == []                               # lease never requested
    assert state is D8PassPhase.P7_ABORTED
    assert detail == "D8 outcome not classified; replay decides"
    assert journal_path(tmp_path).stat().st_size == size
    _no_broker_contact(client)
    rt.close()


def test_w1_failure_after_a_recorded_decision_is_not_classified(
        tmp_path, monkeypatch):
    """A durable not-run decision, then the selection lease's exit raises:
    owner choice -> P7 residual; the durable record is not denied."""
    orch, rt, ex, client = setup(tmp_path, n=0)
    _selection_lease_exit_raises(monkeypatch, rt.mutation_lease_manager)
    state, detail = _pass(orch, rt)
    nr = [r["reason"] for r in records(tmp_path)
          if r["record_type"] == "d8_pass_not_run_v1"]
    assert nr == ["no_eligible_targets"]                # durably decided
    assert state is D8PassPhase.P7_ABORTED
    assert detail == "D8 outcome not classified; replay decides"
    _no_broker_contact(client)
    rt.close()


# -- row 2a / 2b: pass opening --------------------------------------------

def test_w2b_opening_refused_before_write_is_the_exact_line(
        tmp_path, monkeypatch):
    orch, rt, ex, client = setup(tmp_path)
    coord = rt.d8_coordinator
    size = journal_path(tmp_path).stat().st_size
    fired = []
    monkeypatch.setattr(_MJ, "d8_record_error",
                        _refuse("D8PassOpenedRecord", fired))
    state, detail = _pass(orch, rt)
    assert fired == ["D8PassOpenedRecord"]
    assert coord.append_gate is D8AppendGate.OPEN       # R-28 proof
    assert coord.opening_append is D8PassAppendFact.REFUSED_BEFORE_WRITE
    assert state is D8PassPhase.P7_ABORTED
    assert detail == ("D8 not run: pass opening refused before write "
                      "(in-memory outcome only; not persisted)")
    assert "d8_pass_opened_v1" not in _types_of(tmp_path)
    assert journal_path(tmp_path).stat().st_size == size
    _no_broker_contact(client)
    rt.close()


# -- row 2c: opened, then ended before close --------------------------------

def test_w2c_opened_then_ended_before_close_gate_open(tmp_path,
                                                       monkeypatch):
    orch, rt, ex, client = setup(tmp_path)
    coord = rt.d8_coordinator
    _selection_lease_exit_raises(monkeypatch, rt.mutation_lease_manager)
    state, detail = _pass(orch, rt)
    types = _types_of(tmp_path)
    assert types.count("d8_pass_opened_v1") == 1         # opened durably
    assert "d8_pass_closed_v1" not in types
    assert coord.opening_append is D8PassAppendFact.WRITTEN
    assert coord.close_append is None
    assert coord.append_gate is D8AppendGate.OPEN
    assert state is D8PassPhase.P7_ABORTED
    assert detail == ("pass ended before close; per-attempt statements "
                      "stand; replay decides")
    assert "no pass" not in detail
    _no_broker_contact(client)
    rt.close()


def test_w2c_opened_then_ended_with_gate_not_open_is_u3(tmp_path,
                                                         monkeypatch):
    orch, rt, ex, client = setup(tmp_path)
    coord = rt.d8_coordinator
    from core.mutation_journal_record import D8SkipDisposition

    def fail_a_skip():
        def bad_barrier(fd):
            raise _MJ.JournalDurabilityError("injected barrier failure")
        monkeypatch.setattr(_MJ, "_durability_barrier", bad_barrier)
        coord.skip_not_admitted(
            coord._handle, coord._handle.targets[:1],
            D8SkipDisposition.NOT_ADMITTED_PASS_TERMINATED)
    _selection_lease_exit_raises(monkeypatch, rt.mutation_lease_manager,
                                 before_raise=fail_a_skip)
    state, detail = _pass(orch, rt)
    assert coord.opening_append is D8PassAppendFact.WRITTEN
    assert coord.append_gate is D8AppendGate.UNCERTAIN
    assert state is D8PassPhase.P7_ABORTED
    assert detail == "journal uncertain; replay decides"
    _no_broker_contact(client)
    monkeypatch.undo()
    _abandon(rt)


# -- rows 3a / 3b and the stop residual: the pass close ---------------------

def test_w3b_close_refused_before_write_is_the_exact_line(tmp_path,
                                                           monkeypatch):
    orch, rt, ex, client = setup(tmp_path, n=1)
    coord = rt.d8_coordinator
    fired = []
    monkeypatch.setattr(_MJ, "d8_record_error",
                        _refuse("D8PassClosedRecord", fired))
    state, detail = _pass(orch, rt)
    assert fired == ["D8PassClosedRecord"]
    assert coord.append_gate is D8AppendGate.OPEN
    assert coord.close_append is D8PassAppendFact.REFUSED_BEFORE_WRITE
    assert "d8_pass_closed_v1" not in _types_of(tmp_path)
    assert state is D8PassPhase.P7_ABORTED
    assert detail == ("pass close refused before write; per-attempt "
                      "statements stand; replay decides")
    attempts = coord.report()["attempts"]               # statements stand
    assert [a["target"] for a in attempts] == [broker(1)]
    assert client.cancelled == [broker(1)]
    rt.close()


def test_w3a_close_with_durability_unknown_is_u3(tmp_path, monkeypatch):
    orch, rt, ex, client = setup(tmp_path, n=1)
    coord = rt.d8_coordinator
    W = type(rt.session.writer)
    real_close = W.append_d8_pass_closed_at_next_seq
    real_barrier = _MJ._durability_barrier
    armed, fired = [], []

    def close(self, *a, **k):
        armed.append(1)
        return real_close(self, *a, **k)

    def barrier(fd):
        if armed:
            fired.append(1)
            raise _MJ.JournalDurabilityError("injected barrier failure")
        return real_barrier(fd)
    monkeypatch.setattr(W, "append_d8_pass_closed_at_next_seq", close)
    monkeypatch.setattr(_MJ, "_durability_barrier", barrier)
    state, detail = _pass(orch, rt)
    assert armed == [1] and fired == [1]                # the close only
    assert coord.append_gate is D8AppendGate.UNCERTAIN
    assert coord.close_append is D8PassAppendFact.GATE_NOT_OPEN
    assert state is D8PassPhase.P7_ABORTED
    assert detail == "journal uncertain; replay decides"
    assert "not recorded" not in detail and "closed(" not in detail
    assert [a["target"] for a in coord.report()["attempts"]] == [broker(1)]
    monkeypatch.undo()
    _abandon(rt)


def test_w3a_close_suppressed_by_a_gate_not_open_is_u3(tmp_path,
                                                        monkeypatch):
    """A skip append fails with durability unknown in the stop, so the stop
    never reaches the close append; the gate is not OPEN -> U-3."""
    from core.mutation_lease import MutationLeaseError
    orch, rt, ex, client = setup(tmp_path)
    coord = rt.d8_coordinator
    monkeypatch.setattr(
        type(ex), "run_d8_attempt",
        lambda self, c, h, t: (_ for _ in ()).throw(
            MutationLeaseError("injected lease unavailable")))
    W = type(rt.session.writer)
    real_skip = W.append_d8_target_skip_at_next_seq

    def skip(self, *a, **k):
        def bad(fd):
            raise _MJ.JournalDurabilityError("injected barrier failure")
        monkeypatch.setattr(_MJ, "_durability_barrier", bad)
        return real_skip(self, *a, **k)
    monkeypatch.setattr(W, "append_d8_target_skip_at_next_seq", skip)
    state, detail = _pass(orch, rt)
    assert coord.append_gate is D8AppendGate.UNCERTAIN
    assert coord.close_append is None        # the stop never reached close
    assert state is D8PassPhase.P7_ABORTED
    assert detail == "journal uncertain; replay decides"
    _no_broker_contact(client)
    monkeypatch.undo()
    _abandon(rt)


def test_w3_skip_refused_before_write_close_never_attempted_is_residual(
        tmp_path, monkeypatch):
    from core.mutation_lease import MutationLeaseError
    orch, rt, ex, client = setup(tmp_path)
    coord = rt.d8_coordinator
    monkeypatch.setattr(
        type(ex), "run_d8_attempt",
        lambda self, c, h, t: (_ for _ in ()).throw(
            MutationLeaseError("injected lease unavailable")))
    fired = []
    monkeypatch.setattr(_MJ, "d8_record_error",
                        _refuse("D8TargetSkipRecord", fired))
    state, detail = _pass(orch, rt)
    assert fired == ["D8TargetSkipRecord"]
    assert coord.append_gate is D8AppendGate.OPEN
    assert coord.close_append is None                   # never attempted
    assert state is D8PassPhase.P7_ABORTED
    assert detail == "D8 outcome not classified; replay decides"
    assert "pass close refused" not in detail
    _no_broker_contact(client)
    rt.close()


def test_w3_stop_with_durable_close_is_unchanged_closed_line(tmp_path,
                                                              monkeypatch):
    """Positive control for the stop path: skips and close durable -> P4."""
    from core.mutation_lease import MutationLeaseError
    orch, rt, ex, client = setup(tmp_path)
    coord = rt.d8_coordinator
    monkeypatch.setattr(
        type(ex), "run_d8_attempt",
        lambda self, c, h, t: (_ for _ in ()).throw(
            MutationLeaseError("injected lease unavailable")))
    state, detail = _pass(orch, rt)
    assert coord.close_append is D8PassAppendFact.WRITTEN
    assert state is D8PassPhase.P4_FINISHED
    assert detail == "closed(incomplete, lease_unavailable)"
    rt.close()


# -- the two disclosed follow-on U-3 cases ---------------------------------

def test_w_u3_selection_time_gate_not_open_abort(tmp_path):
    orch, rt, ex, client = setup(tmp_path)
    coord = rt.d8_coordinator
    size = journal_path(tmp_path).stat().st_size
    coord._append_gate = D8AppendGate.UNCERTAIN          # prior failure
    state, detail = _pass(orch, rt)
    assert state is D8PassPhase.P7_ABORTED
    assert detail == "journal uncertain; replay decides"
    assert "no pass" not in detail and "append gate" not in detail
    assert journal_path(tmp_path).stat().st_size == size
    _no_broker_contact(client)
    coord._append_gate = D8AppendGate.OPEN
    rt.close()


def test_w_u3_not_run_with_durability_unknown(tmp_path, monkeypatch):
    orch, rt, ex, client = setup(tmp_path)
    coord = rt.d8_coordinator
    monkeypatch.setattr(type(ex), "ordinary_flows_active", lambda self: 1)
    fired = []

    def bad_barrier(fd):
        fired.append(1)
        raise _MJ.JournalDurabilityError("injected barrier failure")
    monkeypatch.setattr(_MJ, "_durability_barrier", bad_barrier)
    state, detail = _pass(orch, rt)
    assert fired == [1]
    assert coord.append_gate is D8AppendGate.UNCERTAIN
    assert state is D8PassPhase.P7_ABORTED
    assert detail == "journal uncertain; replay decides"
    _no_broker_contact(client)
    monkeypatch.undo()
    _abandon(rt)


def test_w_u3_not_run_suppressed_on_the_hold_path(tmp_path):
    orch, rt, ex, client = setup(tmp_path)
    coord = rt.d8_coordinator
    size = journal_path(tmp_path).stat().st_size
    coord._append_gate = D8AppendGate.UNAVAILABLE
    orch._d8_record_hold_not_run({"reason": "drain_budget_expired"})
    assert orch._d8_pass_state is D8PassPhase.P7_ABORTED
    assert orch._d8_pass_detail == "journal uncertain; replay decides"
    assert journal_path(tmp_path).stat().st_size == size
    _no_broker_contact(client)
    coord._append_gate = D8AppendGate.OPEN
    rt.close()


# -- the pure decision table: every branch, including unreachable ones ------

_P7 = D8PassPhase.P7_ABORTED
_OPEN, _UNC = D8AppendGate.OPEN, D8AppendGate.UNCERTAIN
_W = D8PassAppendFact.WRITTEN
_RBW = D8PassAppendFact.REFUSED_BEFORE_WRITE
_GNO = D8PassAppendFact.GATE_NOT_OPEN
_S = D8PassStage


@pytest.mark.parametrize("stage,decided,gate,opening,closing,expected", [
    (_S.SELECTION, False, _OPEN, None, None,
     _D8.D8_SELECTION_FAILED_BEFORE_OPENING),
    (_S.BEFORE_SELECTION, False, _OPEN, None, None,
     _D8.D8_OUTCOME_NOT_CLASSIFIED),
    (_S.SELECTION, True, _OPEN, None, None, _D8.D8_OUTCOME_NOT_CLASSIFIED),
    (_S.SELECTION, False, _UNC, None, None, _D8.U3_JOURNAL_UNCERTAIN),
    (_S.OPENING, False, _OPEN, None, None, _D8.D8_OUTCOME_NOT_CLASSIFIED),
    (_S.OPENING, False, _OPEN, _RBW, None,
     _D8.D8_OPENING_REFUSED_BEFORE_WRITE),
    (_S.OPENING, False, _UNC, _GNO, None, _D8.U3_JOURNAL_UNCERTAIN),
    (_S.OPENING, False, _OPEN, _W, None, _D8.D8_OUTCOME_NOT_CLASSIFIED),
    (_S.OPENED, False, _OPEN, _W, None, _D8.D8_PASS_ENDED_BEFORE_CLOSE),
    (_S.OPENED, False, _UNC, _W, None, _D8.U3_JOURNAL_UNCERTAIN),
    (_S.OPENED, False, _OPEN, _W, _RBW, _D8.D8_OUTCOME_NOT_CLASSIFIED),
    (_S.OPENED, False, _OPEN, _W, _W, _D8.D8_OUTCOME_NOT_CLASSIFIED),
    (_S.OPENED, True, _OPEN, _W, _W, _D8.D8_OUTCOME_NOT_CLASSIFIED),
])
def test_w_pass_failure_outcome_table(stage, decided, gate, opening, closing,
                                      expected):
    phase, detail = _D8.pass_failure_outcome(
        ValueError("x"), stage=stage, decided=decided, epoch_opened=True,
        gate=gate, opening=opening, closing=closing)
    assert phase is _P7
    assert detail == expected


def test_w_pass_aborts_keep_their_lines_only_before_opening():
    from core.mutation_journal import D8SnapshotRefused
    snap = D8SnapshotRefused("x", epoch_absent=False, writer_state="poisoned")
    supp = _D8.D8AppendSuppressed("uncertain")
    adm = _D8.D8AdmissionError(_D8.D8AdmissionReason.SEND_UNRESOLVED)
    kw = dict(decided=False, epoch_opened=True, opening=None, closing=None)
    f = _D8.pass_failure_outcome
    assert f(snap, stage=_S.SELECTION, gate=_OPEN, **kw)[1] == \
        "journal uncertain; no pass; replay decides"
    assert f(supp, stage=_S.SELECTION, gate=_UNC, **kw)[1] == \
        _D8.U3_JOURNAL_UNCERTAIN
    assert f(adm, stage=_S.BEFORE_SELECTION, gate=_OPEN, **kw)[1] == (
        "D8 not run: admission refused: SEND_UNRESOLVED (in-memory outcome "
        "only; not persisted); no order examined; broker state not observed")
    assert f(adm, stage=_S.BEFORE_SELECTION, gate=_UNC, **kw)[1] == \
        _D8.U3_JOURNAL_UNCERTAIN
    # after opening was called, a pass-abort type never yields "not run"
    assert f(adm, stage=_S.OPENED, gate=_OPEN, decided=False,
             epoch_opened=True, opening=_W, closing=None)[1] == \
        _D8.D8_PASS_ENDED_BEFORE_CLOSE
    assert f(snap, stage=_S.SELECTION, gate=_OPEN, decided=False,
             epoch_opened=False, opening=None, closing=None)[1].startswith(
        "D8 not run: epoch_not_opened")


@pytest.mark.parametrize("written,gate,closing,phase,expected", [
    (True, _OPEN, _W, D8PassPhase.P4_FINISHED, "closed(incomplete, budget_expired)"),
    (False, _UNC, _GNO, _P7, _D8.U3_JOURNAL_UNCERTAIN),
    (False, _UNC, None, _P7, _D8.U3_JOURNAL_UNCERTAIN),
    (False, _OPEN, _RBW, _P7, _D8.D8_CLOSE_REFUSED_BEFORE_WRITE),
    (False, _OPEN, None, _P7, _D8.D8_OUTCOME_NOT_CLASSIFIED),
])
def test_w_pass_close_outcome_table(written, gate, closing, phase, expected):
    got = _D8.pass_close_outcome(
        _D8.D8CloseResult.INCOMPLETE, _D8.D8CloseReason.BUDGET_EXPIRED,
        written, gate, closing)
    assert got == (phase, expected)


@pytest.mark.parametrize("write,gate,phase,expected", [
    ("WRITTEN", _OPEN, D8PassPhase.P5_NOT_RUN,
     "D8 not run: drain_incomplete; no order examined; broker state not "
     "observed"),
    ("SUPPRESSED", _UNC, _P7, _D8.U3_JOURNAL_UNCERTAIN),
    ("FAILED", _UNC, _P7, _D8.U3_JOURNAL_UNCERTAIN),
    ("FAILED", D8AppendGate.UNAVAILABLE, _P7, _D8.U3_JOURNAL_UNCERTAIN),
    ("FAILED", _OPEN, _P7,
     "D8 not run: drain_incomplete; no order examined; broker state not "
     "observed"),
])
def test_w_not_run_outcome_table(write, gate, phase, expected):
    got = _D8.not_run_outcome(_D8.D8NotRunReason.DRAIN_INCOMPLETE,
                              _D8.D8NotRunWrite[write], gate)
    assert got == (phase, expected)


def test_w_new_lines_add_no_unproven_broker_or_examination_claim():
    for line in (_D8.D8_SELECTION_FAILED_BEFORE_OPENING,
                 _D8.D8_OPENING_REFUSED_BEFORE_WRITE,
                 _D8.D8_PASS_ENDED_BEFORE_CLOSE,
                 _D8.D8_CLOSE_REFUSED_BEFORE_WRITE,
                 _D8.D8_OUTCOME_NOT_CLASSIFIED, _D8.U3_JOURNAL_UNCERTAIN):
        assert "no order examined" not in line
        assert "broker state not observed" not in line
        assert "no pass" not in line and "no DELETE" not in line
        assert "closed(" not in line and "revocation" not in line
