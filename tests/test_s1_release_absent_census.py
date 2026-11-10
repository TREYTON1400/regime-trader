"""
tests/test_s1_release_absent_census.py -- F17 S1 Stage 1, staging option A.

RELEASE IS ABSENT, MECHANICALLY (contract Revision 3 §1 D-ST, §10 item 12):
no release record type, state, constant, API or command exists anywhere in
production, and every attempt to smuggle one in through the journal is
refused. Plus the exact import and capability surfaces of the two new
modules (§7, D-IMP).

  B-A1  no release record-type string, symbol or new JournalState member;
        JournalState, LEGAL_TRANSITIONS, RECONCILIATION_STATES and
        TRANSITION_EVIDENCE unchanged by value
  B-A2  a forged release-shaped line: JournalIntegrityError, no verdict
  B-A3  a determination-only journal stays RECONCILIATION_REQUIRED
  B-A4  no new state reachable through new_transition_record or the writer
  B-A5  the command has no release/force/override option (also in the
        command suite)
  B-A6  a forged `determined_state` is refused by replay
"""
import ast
import pathlib

import pytest

import core.mutation_journal_record as R
from core.mutation_journal_record import JournalState, JournalRecordError
from core.mutation_journal_replay import JournalIntegrityError
from core.mutation_replay_gate import (
    ReplayEligibility,
    classify_replay_eligibility,
)
from tests.test_submission_determination_journal import (
    S,
    T0,
    _open,
    _prep,
    _tr,
    append_raw,
    det,
    payload_of,
    resume,
    with_prepared,
)

REPO = pathlib.Path(__file__).resolve().parent.parent
PRODUCTION = sorted((REPO / "core").glob("*.py")) + [
    REPO / "main.py", REPO / "streamlit_app.py"]
PASS = REPO / "core" / "submission_determination.py"
COMMAND = REPO / "core" / "submission_determination_command.py"


def _code(path):
    """Source with docstrings and comments removed (names and strings in
    code only)."""
    tree = ast.parse(path.read_text())
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.ClassDef,
                             ast.AsyncFunctionDef)) and node.body \
                and isinstance(node.body[0], ast.Expr) \
                and isinstance(getattr(node.body[0], "value", None),
                               ast.Constant) \
                and isinstance(node.body[0].value.value, str):
            node.body = node.body[1:] or [ast.Pass()]
    return ast.unparse(tree)


class TestReleaseAbsent:

    def test_ba1_no_release_symbol_or_record_type_in_production(self):
        for path in PRODUCTION:
            code = _code(path).lower()
            for token in ("submission_resolution", "submission_release",
                          "resolution_release", "broker_reported_terminal",
                          "s1_release", "release_source_states",
                          "submission_determination_release",
                          "admission_hold", "admission_release"):
                assert token not in code, (path.name, token)

    def test_ba1_state_model_unchanged_by_value(self):
        assert [s.value for s in JournalState] == [
            "prepared", "acknowledged", "rejected", "ambiguous",
            "lookup_reported_absent", "unresolved", "closed"]
        S_ = JournalState
        assert {k: frozenset(v) for k, v in R.LEGAL_TRANSITIONS.items()} == {
            S_.PREPARED: frozenset({S_.ACKNOWLEDGED, S_.REJECTED,
                                    S_.AMBIGUOUS, S_.LOOKUP_REPORTED_ABSENT,
                                    S_.UNRESOLVED}),
            S_.AMBIGUOUS: frozenset({S_.ACKNOWLEDGED,
                                     S_.LOOKUP_REPORTED_ABSENT,
                                     S_.UNRESOLVED}),
            S_.UNRESOLVED: frozenset({S_.ACKNOWLEDGED,
                                      S_.LOOKUP_REPORTED_ABSENT}),
            S_.LOOKUP_REPORTED_ABSENT: frozenset({S_.ACKNOWLEDGED}),
            S_.ACKNOWLEDGED: frozenset({S_.CLOSED}),
            S_.REJECTED: frozenset(),
            S_.CLOSED: frozenset(),
        }
        assert R.RECONCILIATION_STATES == frozenset({
            S_.PREPARED, S_.AMBIGUOUS, S_.UNRESOLVED,
            S_.LOOKUP_REPORTED_ABSENT})
        assert set(R.TRANSITION_EVIDENCE) == {
            (a, b) for a, nxt in R.LEGAL_TRANSITIONS.items() for b in nxt}

    def test_ba1_replay_dispatch_knows_no_release_type(self):
        src = (REPO / "core" / "mutation_journal_replay.py").read_text()
        types = {n.comparators[0].value for n in ast.walk(ast.parse(src))
                 if isinstance(n, ast.Compare)
                 and isinstance(n.left, ast.Name)
                 and n.left.id == "record_type"
                 and isinstance(n.comparators[0], ast.Constant)}
        assert types == {
            "header", "prepared", "transition", "cancel_prepared",
            "cancel_transition", "risk_baseline", "risk_trip_accepted",
            "liquidation_prepared", "liquidation_outcome",
            "liquidation_recovery_observation",
            "submission_recovery_observation", "submission_determination"}

    def test_ba2_forged_release_shaped_line_is_refused(self, tmp_path):
        s, (p,) = with_prepared(tmp_path, _prep())
        s.close()
        forged = dict(payload_of(p, seq=3),
                      record_type="submission_determination_release")
        append_raw(tmp_path, forged)
        with pytest.raises(JournalIntegrityError,
                           match="unknown record_type"):
            resume(tmp_path)

    def test_ba3_determination_only_journal_is_not_safe(self, tmp_path):
        s, (p,) = with_prepared(tmp_path, _prep())
        s.writer.append_submission_determination_at_next_seq(det(p))
        s.close()
        session = _open(tmp_path, create=False)
        try:
            assert classify_replay_eligibility(session).eligibility is \
                ReplayEligibility.RECONCILIATION_REQUIRED
            assert session.replay.intents[p.client_order_id].state is \
                S.PREPARED
        finally:
            session.close()

    def test_ba4_no_new_state_is_reachable(self, tmp_path):
        for value in ("broker_reported_terminal_unfilled", "resolved",
                      "released", "discharged"):
            with pytest.raises(ValueError):
                JournalState(value)
        with pytest.raises(JournalRecordError):
            R.new_transition_record(
                client_order_id="x", seq=3, prev_state=S.PREPARED,
                state=S.CLOSED, transition_at=T0)
        s, (p,) = with_prepared(tmp_path, _prep())
        bad = R.serialize_transition(_tr(p.client_order_id, S.PREPARED,
                                         S.AMBIGUOUS)._replace(seq=3))
        bad["state"] = "broker_reported_terminal_unfilled"
        with pytest.raises(JournalRecordError):
            R.deserialize_transition(bad)
        s.close()

    def test_ba5_command_parser_has_no_release_option(self):
        import core.submission_determination_command as CMD
        options = {o for a in CMD._build_parser()._actions
                   for o in a.option_strings}
        assert options == {"-h", "--help", "--expected-account",
                           "--deadline-seconds", "--max-obligations",
                           "--config"}

    def test_ba6_forged_determined_state_is_refused(self, tmp_path):
        s, (p,) = with_prepared(tmp_path, _prep())
        s.close()
        forged = payload_of(p, seq=3)
        forged["determined_state"] = "acknowledged"
        append_raw(tmp_path, forged)
        with pytest.raises(JournalIntegrityError):
            resume(tmp_path)


# ===========================================================================
# §7 import and capability surfaces (D-IMP)
# ===========================================================================

def _imports(path):
    tree = ast.parse(path.read_text())
    top, lazy = {}, {}
    for node in tree.body:
        if isinstance(node, ast.ImportFrom):
            top.setdefault(node.module, set()).update(
                a.name for a in node.names)
        elif isinstance(node, ast.Import):
            for a in node.names:
                top.setdefault(a.name, set())
    for fn in ast.walk(tree):
        if isinstance(fn, ast.FunctionDef):
            for node in ast.walk(fn):
                if isinstance(node, ast.ImportFrom):
                    lazy.setdefault(node.module, set()).update(
                        a.name for a in node.names)
    return top, lazy


def _called_attrs(path):
    return {n.func.attr for n in ast.walk(ast.parse(path.read_text()))
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)}


class TestSurfaces:

    def test_s7_1_pass_imports_exactly_the_reviewed_surface(self):
        top, lazy = _imports(PASS)
        assert set(top) == {"__future__", "datetime", "math", "uuid",
                            "weakref", "enum", "typing", "core.alpaca_client",
                            "core.mutation_journal",
                            "core.mutation_journal_record",
                            "core.mutation_journal_session"}
        assert top["core.alpaca_client"] == {
            "OrderEvidenceResult", "OrderLookupIdentityError",
            "OrderLookupOutcome"}
        # R-W1 OD-3 (D7): `JournalPoisonedError` classifies an entry
        # refusal (THIS append did not start) apart from prior uncertainty.
        assert top["core.mutation_journal"] == {
            "MutationJournalError", "MutationJournalWriter", "WriterState",
            "JournalPoisonedError", "account_fingerprint"}
        assert top["core.mutation_journal_session"] == {
            "JournalOrigin", "JournalSession"}
        assert lazy == {"core.alpaca_client": {"AlpacaClient"}}

    def test_s7_2_command_imports_exactly_the_reviewed_surface(self):
        top, lazy = _imports(COMMAND)
        assert set(top) == {"__future__", "argparse", "logging", "math",
                            "signal", "sys", "time", "datetime", "typing",
                            "core.mutation_journal",
                            "core.mutation_journal_session",
                            "core.submission_determination"}
        assert top["core.mutation_journal"] == {
            "JournalLockError", "JournalMode", "MutationJournalError"}
        assert top["core.mutation_journal_session"] == {
            "JournalOrigin", "open_journal_session"}
        assert lazy == {"core.alpaca_client": {"AlpacaClient"},
                        "main": {"load_config"}}

    @pytest.mark.parametrize("path", [PASS, COMMAND], ids=["pass", "cmd"])
    def test_s7_3_no_forbidden_module_or_call(self, path):
        text = path.read_text()
        for module in ("submission_recovery_observer",
                       "submission_observation_recorder", "order_executor",
                       "cancel_reconciler", "cancel_boundary",
                       "submission_boundary", "liquidation_boundary",
                       "liquidation_recovery", "liquidation_permit",
                       "submission_permit", "cancel_permit", "mutation_lease",
                       "mutation_authority", "mutation_replay_gate",
                       "mutation_runtime", "mutation_bootstrap",
                       "orchestrator", "streamlit_app"):
            assert "core.%s" % module not in text, (path.name, module)
        calls = _called_attrs(path)
        appends = {c for c in calls if c.startswith("append_")}
        if path == PASS:
            assert appends == {"append_submission_determination_at_next_seq"}
            assert "open_journal_session" not in text
            assert "close" not in calls
        else:
            assert appends == set()
            assert "allow_create=True" not in text.replace(" ", "")
        for verb in ("submit_order", "cancel_order", "_mutate_once",
                     "close_position", "close_all_positions",
                     "replace_order_by_id"):
            assert verb not in calls, (path.name, verb)

    def test_s7_4_only_the_command_imports_the_pass_and_nothing_the_command(
            self):
        importers = {"core.submission_determination": set(),
                     "core.submission_determination_command": set()}
        for path in PRODUCTION:
            for node in ast.walk(ast.parse(path.read_text())):
                names = []
                if isinstance(node, ast.ImportFrom) and node.module:
                    names = [node.module] + ["%s.%s" % (node.module, a.name)
                                             for a in node.names]
                elif isinstance(node, ast.Import):
                    names = [a.name for a in node.names]
                for name in names:
                    if name in importers:
                        importers[name].add(path.name)
        assert importers == {
            "core.submission_determination": {
                "submission_determination_command.py"},
            "core.submission_determination_command": set()}
