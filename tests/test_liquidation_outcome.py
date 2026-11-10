"""
tests/test_liquidation_outcome.py -- circuit-breaker L2-D2A.

The liquidation OUTCOME record, its one atomic writer transition and its
replay, against real temporary journals and no network:

  * ACKNOWLEDGED / REJECTED / AMBIGUOUS shape and consistency, per-position
    observations in the bulk parser's own vocabulary (pinned to it), and
    explicit bounds that refuse rather than truncate;
  * PREPARED -> exactly one outcome, bound to the PREPARED's attempt, seq,
    trip, exact HALT, account and mode; duplicates and conflicts refused;
  * writer atomicity: nothing written or published on refusal, POISONED on
    write/barrier failure, and POISONED if interrupted after durability but
    before publication; published-then-interrupted keeps the outcome;
  * replay and resume: the outcome is hydrated beside the attempt and EVERY
    outcome -- including an empty or partial ACKNOWLEDGED -- stays blocking
    liquidation debt; the reservation is never released.

NOTHING HERE CLASSIFIES A BROKER ANSWER OR SENDS ANYTHING. Which outcome a
real response earns is the later boundary's evidence obligation.
"""
import ast
import os
import pathlib
import threading

import pytest

import core.mutation_journal as J
import core.mutation_journal_record as R
import core.mutation_journal_replay as RP
from core.mutation_journal_record import (
    JournalRecordError,
    LiquidationEvidence,
    LiquidationMalformation as Mal,
    LiquidationOutcomeRecord,
    LiquidationOutcomeState as Out,
    LiquidationPositionObservation as Obs,
    LiquidationPositionResult as Res,
    RiskTripStatus,
)
from core.mutation_replay_gate import (
    ReplayEligibility,
    classify_replay_eligibility,
)
from core.mutation_runtime import MutationRuntime
from tests.test_liquidation_journal import (
    LATER,
    NOW,
    OTHER,
    accept,
    build,
    file_bytes,
    fp,
    header,
    open_session,
    prepared_for,
    rows,
    trip_payload,
    trip_record,
)

REPO = pathlib.Path(__file__).resolve().parent.parent
JOIN = 10.0
ORDER_A = "3f2504e0-4f89-11d3-9a0c-0305e82c3301"
ORDER_B = "6fa459ea-ee8a-3ca4-894e-db77e160355e"


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    import socket

    def _boom(*a, **k):
        raise AssertionError("network access attempted")
    monkeypatch.setattr(socket, "create_connection", _boom)


# ---------------------------------------------------------------------------
# Builders
# ---------------------------------------------------------------------------

def succ(symbol="SPY", order_id=ORDER_A, status=200):
    return Obs(Res.SUCCEEDED, symbol, status, order_id=order_id)


def fail(symbol="QQQ", status=403, code=40310000):
    return Obs(Res.FAILED, symbol, status, failure_code=code)


def mal(reason=Mal.ORDER_ID_MISMATCH, symbol=None, status=207):
    return Obs(Res.MALFORMED, symbol, status, reason=reason)


def outcome_for(attempt, outcome=Out.ACKNOWLEDGED, *, observations=(),
                evidence=None, seq=R.SEQ_UNASSIGNED, observed_at=LATER,
                **over):
    fields = dict(
        journal_schema=R.JOURNAL_SCHEMA, attempt_id=attempt.attempt_id,
        prepared_seq=attempt.seq, source_trip_key=attempt.source_trip_key,
        trip_record_seq=attempt.trip_record_seq, status=attempt.status,
        account_fingerprint=attempt.account_fingerprint, mode=attempt.mode,
        outcome=outcome, observations=tuple(observations), evidence=evidence,
        observed_at=observed_at, seq=seq)
    fields.update(over)
    return LiquidationOutcomeRecord(**fields)


REJECTED_EVIDENCE = LiquidationEvidence(http_status=422, broker_code=42210000,
                                        exception_type="APIError")

#: (outcome, observations, evidence) for every kind this slice records.
KINDS = {
    "ack_empty": (Out.ACKNOWLEDGED, (), None),
    "ack_partial": (Out.ACKNOWLEDGED, (succ(), fail(), mal()), None),
    "ack_full": (Out.ACKNOWLEDGED, (succ("SPY", ORDER_A),
                                    succ("QQQ", ORDER_B)), None),
    "rejected": (Out.REJECTED, (), REJECTED_EVIDENCE),
    "ambiguous_bare": (Out.AMBIGUOUS, (), None),
    "ambiguous_evidence": (Out.AMBIGUOUS, (), LiquidationEvidence(
        exception_type="requests.exceptions.ReadTimeout")),
}


def prepare(writer, status=RiskTripStatus.HALTED_DAILY):
    trip = accept(writer, status)
    return writer.append_liquidation_prepared_at_next_seq(
        prepared_for(trip))


def standalone_attempt(status=RiskTripStatus.HALTED_DAILY):
    """A PREPARED shaped as the writer would make it: trip 2, PREPARED 3."""
    return prepared_for(trip_record(status, seq=2), seq=3)


@pytest.fixture
def prepared(tmp_path):
    s = open_session(tmp_path)
    try:
        yield s, prepare(s.writer)
    finally:
        s.close()


# ===========================================================================
# 1. The record
# ===========================================================================

class TestRecord:

    @pytest.mark.parametrize("kind", sorted(KINDS))
    def test_01_every_kind_round_trips(self, kind):
        outcome, obs, ev = KINDS[kind]
        rec = outcome_for(standalone_attempt(), outcome, observations=obs,
                          evidence=ev, seq=4)
        payload = R.serialize_liquidation_outcome(rec)
        assert payload["record_type"] == "liquidation_outcome"
        assert set(payload) == R.LIQUIDATION_OUTCOME_KEYS
        assert R.deserialize_liquidation_outcome(payload) == rec

    @pytest.mark.parametrize("status", list(RiskTripStatus))
    def test_02_the_exact_halt_status_round_trips(self, status):
        rec = outcome_for(standalone_attempt(status), seq=4)
        back = R.deserialize_liquidation_outcome(
            R.serialize_liquidation_outcome(rec))
        assert back.status is status

    def test_03_a_worst_case_record_still_frames(self):
        sym = "X" * R.MAX_LIQUIDATION_SYMBOL_TEXT
        obs = tuple(Obs(Res.MALFORMED, sym, 599,
                        reason=Mal.FAILURE_STATUS_WITHOUT_DETAILS)
                    for _ in range(R.MAX_LIQUIDATION_OBSERVATIONS))
        rec = outcome_for(standalone_attempt(), observations=obs, seq=4)
        line = J.frame_record(R.serialize_liquidation_outcome(rec))
        assert len(line) <= J.MAX_RECORD_BYTES
        succ_obs = tuple(succ(sym, ORDER_A)
                         for _ in range(R.MAX_LIQUIDATION_OBSERVATIONS))
        line = J.frame_record(R.serialize_liquidation_outcome(
            outcome_for(standalone_attempt(), observations=succ_obs, seq=4)))
        assert len(line) <= J.MAX_RECORD_BYTES

    @pytest.mark.parametrize("obs", [
        succ(order_id=None), succ(order_id=ORDER_A.upper()),
        succ(order_id="not-a-uuid"), succ(status=403), succ(status=None),
        succ(symbol=None), succ(symbol=""), succ(symbol=" SPY"),
        succ(symbol="S" * 33), succ()._replace(failure_code=1),
        succ()._replace(reason=Mal.SYMBOL_MISMATCH),
        fail(status=200), fail(status=None), fail()._replace(
            order_id=ORDER_A), fail()._replace(reason=Mal.MISSING_STATUS),
        mal(reason=None), mal()._replace(order_id=ORDER_A),
        mal()._replace(failure_code=1),
        mal(reason=Mal.MISSING_STATUS, status=500),
        Obs("succeeded", "SPY", 200, order_id=ORDER_A),
        mal(reason="order_id_mismatch"), succ(status=True),
        fail(code=True), fail(code="40310000"),
    ])
    def test_04_inconsistent_observations_are_refused(self, obs):
        rec = outcome_for(standalone_attempt(), observations=(obs,), seq=4)
        with pytest.raises(JournalRecordError):
            R.serialize_liquidation_outcome(rec)

    def test_05_valid_observation_edges_are_accepted(self):
        for obs in (fail(symbol=None, code=None), mal(symbol=None,
                                                      status=None),
                    mal(reason=Mal.MISSING_STATUS, status=None),
                    succ(status=299), fail(status=500)):
            R.serialize_liquidation_outcome(
                outcome_for(standalone_attempt(), observations=(obs,), seq=4))

    def test_06_bounds_refuse_rather_than_truncate(self):
        a = standalone_attempt()
        too_many = tuple(succ() for _ in range(
            R.MAX_LIQUIDATION_OBSERVATIONS + 1))
        with pytest.raises(JournalRecordError, match="AMBIGUOUS"):
            R.serialize_liquidation_outcome(
                outcome_for(a, observations=too_many, seq=4))
        with pytest.raises(JournalRecordError, match="tuple"):
            R.serialize_liquidation_outcome(
                outcome_for(a, seq=4)._replace(observations=[succ()]))

    @pytest.mark.parametrize("outcome,obs,ev", [
        (Out.ACKNOWLEDGED, (), REJECTED_EVIDENCE),
        (Out.REJECTED, (), None),
        (Out.REJECTED, (), LiquidationEvidence(http_status=500)),
        (Out.REJECTED, (), LiquidationEvidence(http_status=None,
                                               exception_type="APIError")),
        (Out.REJECTED, (), LiquidationEvidence(http_status=207)),
        (Out.REJECTED, (fail(),), REJECTED_EVIDENCE),
        (Out.AMBIGUOUS, (succ(),), None),
        (Out.AMBIGUOUS, (), LiquidationEvidence(
            exception_type="ReadTimeout: connection reset by peer")),
        (Out.AMBIGUOUS, (), LiquidationEvidence(exception_type="")),
        (Out.AMBIGUOUS, (), LiquidationEvidence(http_status=True)),
        (Out.AMBIGUOUS, (), R.Observation(http_status=500)),
        ("acknowledged", (), None),
    ])
    def test_07_outcome_specific_payload_rules(self, outcome, obs, ev):
        rec = outcome_for(standalone_attempt(), outcome, observations=obs,
                          evidence=ev, seq=4)
        with pytest.raises(JournalRecordError):
            R.serialize_liquidation_outcome(rec)

    @pytest.mark.parametrize("override", [
        dict(seq=3), dict(seq=2), dict(prepared_seq=2, seq=4),
        dict(prepared_seq=0, seq=4), dict(mode=J.JournalMode.LIVE, seq=4),
        dict(attempt_id="A" * 64, seq=4), dict(trip_record_seq=True, seq=4),
        dict(observed_at=NOW.replace(tzinfo=None), seq=4),
        dict(journal_schema=2, seq=4),
    ])
    def test_08_identity_and_ordering_fields_are_validated(self, override):
        rec = outcome_for(standalone_attempt(), **override)
        with pytest.raises(JournalRecordError):
            R.serialize_liquidation_outcome(rec)

    def test_09_stored_form_is_exact_and_vocabulary_closed(self):
        good = R.serialize_liquidation_outcome(outcome_for(
            standalone_attempt(), observations=(succ(), mal()), seq=4))
        mutations = [
            lambda m: m.update(extra=1),
            lambda m: m.pop("evidence"),
            lambda m: m.update(outcome="reconciled"),
            lambda m: m.update(outcome="sent"),
            lambda m: m.update(outcome="unresolved"),
            lambda m: m.update(observations={"0": m["observations"][0]}),
            lambda m: m["observations"][0].update(extra=1),
            lambda m: m["observations"][0].update(result="partial"),
            lambda m: m["observations"][1].update(reason="weird_token"),
            lambda m: m["observations"][1].pop("reason"),
            lambda m: m.update(evidence={"http_status": 500, "note": "x",
                                         "broker_code": None,
                                         "exception_type": None}),
            lambda m: m.update(mode="live"),
        ]
        import copy
        for mutate in mutations:
            bad = copy.deepcopy(good)
            mutate(bad)
            with pytest.raises(JournalRecordError):
                R.deserialize_liquidation_outcome(bad)

    def test_10_the_record_carries_no_resolution_or_resend_field(self):
        for name in ("resolved", "reconciled", "retry", "resend", "rearm",
                     "flat", "filled", "complete", "raw", "message", "body",
                     "note"):
            assert name not in LiquidationOutcomeRecord._fields, name
            assert name not in R.LiquidationEvidence._fields, name
            assert name not in Obs._fields, name
        assert [m.value for m in Out] == ["acknowledged", "rejected",
                                          "ambiguous"]


class TestParserMirror:
    """The record vocabulary is pinned to the bulk parser's actual one."""

    def test_11_results_mirror_close_outcome(self):
        from core.alpaca_client import CloseOutcome
        assert {m.value for m in Res} == {m.value for m in CloseOutcome}

    def test_12_malformation_tokens_mirror_the_parser_literals(self):
        tree = ast.parse((REPO / "core" / "alpaca_client.py").read_text())
        fn = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)
              and n.name == "_parse_close_entry"][0]
        literals = {n.args[0].value for n in ast.walk(fn)
                    if isinstance(n, ast.Call)
                    and getattr(n.func, "id", None) == "malformed"
                    and n.args and isinstance(n.args[0], ast.Constant)}
        assert literals == {m.value for m in Mal}, literals

    def test_13_observation_fields_mirror_the_parser_result(self):
        from core.alpaca_client import ClosePositionResult
        mapping = {"outcome": "result"}
        assert [mapping.get(f, f) for f in ClosePositionResult._fields] == \
            list(Obs._fields)


# ===========================================================================
# 2. The atomic writer transition
# ===========================================================================

class TestWriter:

    @pytest.mark.parametrize("kind", sorted(KINDS))
    def test_20_every_kind_is_appended_durably(self, tmp_path, kind):
        outcome, obs, ev = KINDS[kind]
        s = open_session(tmp_path)
        try:
            attempt = prepare(s.writer)
            seq = s.writer.next_seq
            durable = s.writer.append_liquidation_outcome_at_next_seq(
                outcome_for(attempt, outcome, observations=obs, evidence=ev))
            assert durable.seq == seq and s.writer.next_seq == seq + 1
            assert s.writer.liquidation_outcome is durable
            assert s.writer.liquidation_attempt is attempt, \
                "the reservation is never released"
            assert rows(tmp_path, "liquidation_outcome") == 1
        finally:
            s.close()

    def _refused(self, s, tmp_path, rec, exc=J.MutationJournalError,
                 match=None):
        before, seq = file_bytes(tmp_path), s.writer.next_seq
        published = s.writer.liquidation_outcome
        with pytest.raises(exc, match=match):
            s.writer.append_liquidation_outcome_at_next_seq(rec)
        assert file_bytes(tmp_path) == before
        assert s.writer.next_seq == seq
        assert s.writer.liquidation_outcome is published
        assert s.writer.state is J.WriterState.READY

    def test_21_outcome_without_prepared_is_refused(self, tmp_path):
        s = open_session(tmp_path)
        try:
            accept(s.writer)
            # Internally ordered (1 < 2 < the writer's seq 3), so the only
            # defect left is that no PREPARED exists.
            orphan = outcome_for(standalone_attempt(), prepared_seq=2,
                                 trip_record_seq=1)
            self._refused(s, tmp_path, orphan,
                          match="no durable liquidation PREPARED")
        finally:
            s.close()

    @pytest.mark.parametrize("override,match", [
        (dict(attempt_id="ab" * 32), "different attempt"),
        (dict(prepared_seq=2, trip_record_seq=1), "binds PREPARED seq"),
        (dict(source_trip_key="cd" * 32), "different source trip"),
        (dict(trip_record_seq=1), "different trip sequence"),
        (dict(status=RiskTripStatus.HALTED_PEAK), "HALT status"),
    ])
    def test_22_binding_mismatches_are_refused(self, prepared, tmp_path,
                                               override, match):
        s, attempt = prepared
        self._refused(s, tmp_path, outcome_for(attempt, **override),
                      match=match)

    def test_23_another_account_or_live_mode_is_refused(self, prepared,
                                                        tmp_path):
        s, attempt = prepared
        self._refused(s, tmp_path,
                      outcome_for(attempt, account_fingerprint=fp(OTHER)),
                      match="fingerprint")
        self._refused(s, tmp_path,
                      outcome_for(attempt, mode=J.JournalMode.LIVE),
                      exc=JournalRecordError)

    def test_24_a_malformed_outcome_writes_nothing(self, prepared, tmp_path):
        s, attempt = prepared
        self._refused(s, tmp_path,
                      outcome_for(attempt, Out.REJECTED, evidence=None),
                      exc=JournalRecordError)

    @pytest.mark.parametrize("second", ["identical", "same_state",
                                        "conflicting"])
    def test_25_exactly_one_outcome(self, prepared, tmp_path, second):
        s, attempt = prepared
        first = s.writer.append_liquidation_outcome_at_next_seq(
            outcome_for(attempt, Out.AMBIGUOUS))
        rec = {"identical": outcome_for(attempt, Out.AMBIGUOUS),
               "same_state": outcome_for(
                   attempt, Out.AMBIGUOUS, observed_at=NOW,
                   evidence=LiquidationEvidence(http_status=504)),
               "conflicting": outcome_for(attempt, Out.ACKNOWLEDGED,
                                          observations=(succ(),))}[second]
        match = "conflicting" if second == "conflicting" else "duplicate"
        self._refused(s, tmp_path, rec, match=match)
        assert s.writer.liquidation_outcome is first
        assert rows(tmp_path, "liquidation_outcome") == 1

    def test_26_no_outcome_makes_a_new_prepared_eligible(self, prepared,
                                                         tmp_path):
        s, attempt = prepared
        s.writer.append_liquidation_outcome_at_next_seq(
            outcome_for(attempt, Out.REJECTED, evidence=REJECTED_EVIDENCE))
        before = file_bytes(tmp_path)
        with pytest.raises(J.MutationJournalError, match="already"):
            s.writer.append_liquidation_prepared_at_next_seq(prepared_for(
                s.writer.accepted_risk_trip, prepared_at=LATER))
        assert file_bytes(tmp_path) == before
        assert rows(tmp_path, "liquidation_prepared") == 1

    def test_27_concurrent_outcomes_have_one_durable_winner(self, prepared,
                                                            tmp_path):
        s, attempt = prepared
        barrier = threading.Barrier(2)
        won, lost, lock = [], [], threading.Lock()

        def record(rec):
            barrier.wait(JOIN)
            try:
                out = s.writer.append_liquidation_outcome_at_next_seq(rec)
                with lock:
                    won.append(out)
            except J.MutationJournalError as exc:
                with lock:
                    lost.append(exc)

        threads = [threading.Thread(target=record, args=(r,)) for r in (
            outcome_for(attempt, Out.ACKNOWLEDGED),
            outcome_for(attempt, Out.AMBIGUOUS))]
        for t in threads:
            t.start()
        for t in threads:
            t.join(JOIN)
        assert not any(t.is_alive() for t in threads)
        assert len(won) == 1 and len(lost) == 1, (won, lost)
        assert s.writer.liquidation_outcome is won[0]
        assert rows(tmp_path, "liquidation_outcome") == 1

    def test_28_closed_and_poisoned_writers_refuse(self, tmp_path):
        for how in ("close", "poison"):
            base = tmp_path / how
            s = open_session(base)
            attempt = prepare(s.writer)
            getattr(s.writer, "close" if how == "close" else "_poison")()
            before = file_bytes(base)
            with pytest.raises(J.MutationJournalError):
                s.writer.append_liquidation_outcome_at_next_seq(
                    outcome_for(attempt))
            assert file_bytes(base) == before
            assert s.writer.liquidation_outcome is None
            s.close()


# ===========================================================================
# 3. Durability failures and publication faults
# ===========================================================================

class _Fault(BaseException):
    """Not an Exception: stands in for an asynchronous interrupt."""


def _fault_after_durable_append(writer):
    real = writer._append_payload_locked

    def wrapped(payload, seq):
        real(payload, seq)
        raise _Fault("after durable append, before publication")
    writer._append_payload_locked = wrapped
    return lambda: writer.__dict__.pop("_append_payload_locked", None)


def _fault_on_assignment(writer, name, *, after):
    base = type(writer)

    class _Faulting(base):
        armed = True

        def __setattr__(self, attr, value):
            if attr == name and type(self).armed:
                type(self).armed = False
                if after:
                    base.__setattr__(self, attr, value)
                raise _Fault("fault on %s" % name)
            base.__setattr__(self, attr, value)

    writer.__class__ = _Faulting
    return lambda: setattr(writer, "__class__", base)


class TestFaults:

    def _reopen_and_check(self, tmp_path, expect_outcome=True):
        resumed = open_session(tmp_path, create=False)
        try:
            r = resumed.replay
            assert r.liquidation_attempt is not None
            assert (r.liquidation_outcome is not None) is expect_outcome
            assert r.liquidation_reconciliation == (
                r.liquidation_attempt.attempt_id,)
            assert classify_replay_eligibility(resumed).eligibility \
                is ReplayEligibility.RECONCILIATION_REQUIRED
            assert resumed.writer.liquidation_outcome \
                is r.liquidation_outcome
            if expect_outcome:
                before = file_bytes(tmp_path)
                with pytest.raises(J.MutationJournalError):
                    resumed.writer.append_liquidation_outcome_at_next_seq(
                        outcome_for(r.liquidation_attempt, Out.AMBIGUOUS))
                assert file_bytes(tmp_path) == before
        finally:
            resumed.close()

    def test_30_write_failure_poisons(self, prepared, tmp_path,
                                      monkeypatch):
        s, attempt = prepared

        def fail_write(fd, data):
            raise OSError("injected write failure")
        monkeypatch.setattr(s.writer, "_write_all", fail_write)
        with pytest.raises(OSError):
            s.writer.append_liquidation_outcome_at_next_seq(
                outcome_for(attempt))
        monkeypatch.undo()
        assert s.writer.state is J.WriterState.POISONED
        assert s.writer.liquidation_outcome is None

    def test_31_barrier_failure_poisons_and_replay_keeps_it(
            self, tmp_path, monkeypatch):
        s = open_session(tmp_path)
        attempt = prepare(s.writer)

        def fail_barrier(fd):
            raise OSError("injected barrier failure")
        monkeypatch.setattr(J, "_durability_barrier", fail_barrier)
        with pytest.raises(OSError):
            s.writer.append_liquidation_outcome_at_next_seq(
                outcome_for(attempt, Out.AMBIGUOUS))
        monkeypatch.undo()
        assert s.writer.state is J.WriterState.POISONED
        assert s.writer.liquidation_outcome is None
        s.close()
        self._reopen_and_check(tmp_path)

    def test_32_fault_after_durability_before_publication_poisons(
            self, tmp_path):
        s = open_session(tmp_path)
        writer = s.writer
        attempt = prepare(writer)
        seq = writer.next_seq
        disarm = _fault_after_durable_append(writer)
        with pytest.raises(_Fault):
            writer.append_liquidation_outcome_at_next_seq(
                outcome_for(attempt))
        disarm()
        assert rows(tmp_path, "liquidation_outcome") == 1
        assert writer.next_seq == seq + 1
        assert writer._liquidation_outcome is None
        assert writer.state is J.WriterState.POISONED
        with pytest.raises(J.JournalPoisonedError):
            writer.append_liquidation_outcome_at_next_seq(
                outcome_for(attempt, Out.AMBIGUOUS))
        assert rows(tmp_path, "liquidation_outcome") == 1
        s.close()
        self._reopen_and_check(tmp_path)

    def test_33_fault_before_sequence_advance_poisons(self, tmp_path):
        s = open_session(tmp_path)
        writer = s.writer
        attempt = prepare(writer)
        disarm = _fault_on_assignment(writer, "_next_seq", after=False)
        with pytest.raises(_Fault):
            writer.append_liquidation_outcome_at_next_seq(
                outcome_for(attempt))
        disarm()
        assert writer.state is J.WriterState.POISONED
        assert writer._liquidation_outcome is None
        s.close()
        self._reopen_and_check(tmp_path)

    def test_34_fault_after_publication_keeps_the_outcome(self, tmp_path):
        s = open_session(tmp_path)
        writer = s.writer
        attempt = prepare(writer)
        disarm = _fault_on_assignment(writer, "_liquidation_outcome",
                                      after=True)
        with pytest.raises(_Fault):
            writer.append_liquidation_outcome_at_next_seq(
                outcome_for(attempt))
        disarm()
        # R-W1 OD-2: published but never committed -> ARMED, refusing.
        assert writer.state is J.WriterState.ARMED
        assert writer.durability_unresolved
        published = writer.liquidation_outcome
        assert published is not None
        before = file_bytes(tmp_path)
        with pytest.raises(J.JournalPoisonedError, match="ARMED"):
            writer.append_liquidation_outcome_at_next_seq(
                outcome_for(attempt, Out.AMBIGUOUS))
        assert file_bytes(tmp_path) == before
        assert rows(tmp_path, "liquidation_outcome") == 1
        s.close()
        self._reopen_and_check(tmp_path)
        # The conflicting-outcome rule still holds where it is authoritative:
        # on the writer of a verified reopen.
        resumed = open_session(tmp_path, create=False)
        try:
            with pytest.raises(J.MutationJournalError, match="conflicting"):
                resumed.writer.append_liquidation_outcome_at_next_seq(
                    outcome_for(resumed.replay.liquidation_attempt,
                                Out.AMBIGUOUS))
        finally:
            resumed.close()
        assert rows(tmp_path, "liquidation_outcome") == 1

    def test_35_a_fault_before_any_write_is_not_poisoning(
            self, prepared, tmp_path, monkeypatch):
        s, attempt = prepared
        before, seq = file_bytes(tmp_path), s.writer.next_seq

        def refuse(payload):
            raise _Fault("framing refused")
        monkeypatch.setattr(J, "frame_record", refuse)
        with pytest.raises(_Fault):
            s.writer.append_liquidation_outcome_at_next_seq(
                outcome_for(attempt))
        monkeypatch.undo()
        assert s.writer.state is J.WriterState.READY
        assert s.writer.next_seq == seq
        assert s.writer.liquidation_outcome is None
        assert file_bytes(tmp_path) == before


# ===========================================================================
# 4. Replay, resume and startup debt
# ===========================================================================

class TestReplayAndStartup:

    @pytest.mark.parametrize("kind", sorted(KINDS))
    def test_40_every_outcome_stays_blocking_debt(self, tmp_path, kind):
        outcome, obs, ev = KINDS[kind]
        s = open_session(tmp_path)
        attempt = prepare(s.writer)
        durable = s.writer.append_liquidation_outcome_at_next_seq(
            outcome_for(attempt, outcome, observations=obs, evidence=ev))
        s.close()
        resumed = open_session(tmp_path, create=False)
        r = resumed.replay
        assert r.liquidation_attempt == attempt
        assert r.liquidation_outcome == durable
        assert r.liquidation_reconciliation == (attempt.attempt_id,)
        assert r.mutation_reconciliation_required is True
        assert resumed.writer.liquidation_attempt is r.liquidation_attempt
        assert resumed.writer.liquidation_outcome is r.liquidation_outcome
        verdict = classify_replay_eligibility(resumed)
        assert verdict.eligibility is ReplayEligibility.RECONCILIATION_REQUIRED
        assert verdict.blocking_liquidation_attempt_ids == (
            attempt.attempt_id,)
        rt = MutationRuntime(session=resumed)
        try:
            assert rt.mutation_authority is None
            assert rt.liquidation_authorizer is None
        finally:
            rt.close()

    def test_41_prepared_alone_still_blocks_and_has_no_outcome(self,
                                                               tmp_path):
        s = open_session(tmp_path)
        prepare(s.writer)
        s.close()
        resumed = open_session(tmp_path, create=False)
        try:
            assert resumed.replay.liquidation_outcome is None
            assert classify_replay_eligibility(resumed).eligibility \
                is ReplayEligibility.RECONCILIATION_REQUIRED
        finally:
            resumed.close()

    def test_42_resume_keeps_the_reservation_and_refuses_both(self,
                                                              tmp_path):
        s = open_session(tmp_path)
        attempt = prepare(s.writer)
        s.writer.append_liquidation_outcome_at_next_seq(
            outcome_for(attempt, Out.ACKNOWLEDGED))
        s.close()
        resumed = open_session(tmp_path, create=False)
        try:
            before = file_bytes(tmp_path)
            with pytest.raises(J.MutationJournalError, match="already"):
                resumed.writer.append_liquidation_prepared_at_next_seq(
                    prepared_for(resumed.writer.accepted_risk_trip,
                                 prepared_at=LATER))
            with pytest.raises(J.MutationJournalError, match="conflicting"):
                resumed.writer.append_liquidation_outcome_at_next_seq(
                    outcome_for(attempt, Out.AMBIGUOUS))
            assert file_bytes(tmp_path) == before
        finally:
            resumed.close()

    # -- hand-built histories --------------------------------------------

    def _journal(self, *extra, status=RiskTripStatus.HALTED_DAILY):
        trip = trip_record(status, seq=2)
        attempt = prepared_for(trip, seq=3)
        return [header(), trip_payload(status, seq=2),
                R.serialize_liquidation_prepared(attempt)], attempt

    def _replay(self, payloads):
        resumed = RP.resume_journal(path=build(payloads),
                                    mode=J.JournalMode.PAPER,
                                    account_id="acct-liq-journal-0001")
        try:
            return resumed.result
        finally:
            resumed.writer.close()

    def _refused(self, payloads, match=None):
        with pytest.raises(RP.JournalIntegrityError, match=match):
            self._replay(payloads)

    def test_43_a_valid_history_replays(self):
        base, attempt = self._journal()
        res = self._replay(base + [R.serialize_liquidation_outcome(
            outcome_for(attempt, Out.AMBIGUOUS, seq=4))])
        assert res.liquidation_outcome.outcome is Out.AMBIGUOUS

    def test_44_an_outcome_without_a_prepared_is_refused(self):
        trip = trip_record(seq=2)
        orphan = outcome_for(prepared_for(trip, seq=3), seq=3)
        self._refused([header(), trip_payload(seq=2),
                       dict(R.serialize_liquidation_outcome(
                           orphan._replace(seq=4)), seq=3)])

    def test_45_duplicate_and_conflicting_outcomes_are_refused(self):
        base, attempt = self._journal()
        first = R.serialize_liquidation_outcome(
            outcome_for(attempt, Out.AMBIGUOUS, seq=4))
        self._refused(base + [first, dict(first, seq=5)], match="duplicate")
        self._refused(base + [first, R.serialize_liquidation_outcome(
            outcome_for(attempt, Out.ACKNOWLEDGED, seq=5))],
            match="conflicting")

    @pytest.mark.parametrize("override,match", [
        (dict(attempt_id="ab" * 32), "different attempt"),
        (dict(prepared_seq=2, trip_record_seq=1), "binds PREPARED seq"),
        (dict(source_trip_key="cd" * 32), "different source trip"),
        (dict(status=RiskTripStatus.HALTED_WEEKLY), "HALT status"),
        (dict(account_fingerprint=fp(OTHER)), "fingerprint"),
    ])
    def test_46_wrong_bindings_are_refused(self, override, match):
        base, attempt = self._journal()
        bad = outcome_for(attempt, Out.AMBIGUOUS, seq=4, **override)
        self._refused(base + [R.serialize_liquidation_outcome(bad)],
                      match=match)

    def test_47_live_or_malformed_outcomes_are_refused(self):
        base, attempt = self._journal()
        good = R.serialize_liquidation_outcome(
            outcome_for(attempt, Out.AMBIGUOUS, seq=4))
        for bad in (dict(good, mode="live"), dict(good, outcome="resolved"),
                    dict(good, observations=[{"result": "succeeded"}])):
            self._refused(base + [bad])

    def test_48_no_prepared_or_trip_may_follow_an_outcome(self):
        base, attempt = self._journal()
        out = R.serialize_liquidation_outcome(
            outcome_for(attempt, Out.REJECTED, evidence=REJECTED_EVIDENCE,
                        seq=4))
        self._refused(base + [out, dict(base[2], seq=5)], match="already")
        self._refused(base + [out, trip_payload(RiskTripStatus.HALTED_PEAK,
                                                seq=5)])

    def test_49_future_record_types_still_fail_closed(self):
        base, attempt = self._journal()
        out = R.serialize_liquidation_outcome(
            outcome_for(attempt, Out.AMBIGUOUS, seq=4))
        for future in ("liquidation_reconciled", "liquidation_sent",
                       "risk_rearm"):
            self._refused(base + [out, dict(out, seq=5, record_type=future)],
                          match="unknown record_type")
