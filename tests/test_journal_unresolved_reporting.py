"""
R-W1 candidate tests (scratch prototype only): a pass never reports a clean
"pre-write refusal" or a success-shaped result while an EARLIER append in the
journal is unresolved (ARMED), and the commands map that case to UNCERTAIN.

Every fault here is the corrected post-barrier fault: the REAL durability
barrier returns, then an interrupt; `_poison` is interrupted too, so the
writer is left ARMED by the pre-arm alone. The proof that both injections
fired is asserted, never assumed.
"""
import pytest

import core.mutation_journal as J
import core.mutation_journal_record as R
import core.submission_determination as D
import core.submission_determination_command as DC
import core.submission_observation_command as OC
import core.submission_observation_recorder as REC
from core.mutation_journal import MutationJournalError, WriterState
from tests.test_submission_observation_recorder import (  # noqa: F401
    S,
    Trading,
    _offline_and_no_recorder_close,
    _tr,
    client_for,
    journal,
    run,
    sessions,
)
import tests.test_submission_determination_eligibility as DE

PRIOR = "prior_append_uncertain"


class _Fault(BaseException):
    """Not an Exception: stands in for an asynchronous interrupt."""


def _abandon(writer, do_append):
    real = J._durability_barrier
    fired = {}

    def barrier(fd):
        real(fd)
        fired["barrier_returned"] = True
        raise _Fault("post-barrier")

    def poison():
        fired["poison_entered"] = True
        raise _Fault("poison interrupted")

    J._durability_barrier = barrier
    writer._poison = poison
    try:
        with pytest.raises(_Fault):
            do_append()
    finally:
        J._durability_barrier = real
        writer.__dict__.pop("_poison", None)
    assert fired == {"barrier_returned": True, "poison_entered": True}
    assert writer._state is WriterState.ARMED


def _baseline_record(writer, day):
    import datetime as dt
    session = dt.date(2026, 10, day)
    return R.RiskBaselineRecord(
        journal_schema=R.JOURNAL_SCHEMA, kind=R.RiskBaselineKind.SESSION_START,
        origin=R.RiskBaselineOrigin.INITIAL, session=session,
        week=R.iso_week_key(session), equity=100.0,
        account_fingerprint=writer.fingerprint, mode=J.JournalMode.PAPER,
        observed_at=dt.datetime(2026, 10, day, 15, tzinfo=dt.timezone.utc),
        seq=R.SEQ_UNASSIGNED)


# -- recorder ---------------------------------------------------------------

class TestRecorder:

    def test_r1_armed_before_our_append_is_prior_uncertain(self, tmp_path,
                                                             sessions):
        ids, s = journal(tmp_path, sessions, n=3)
        real = s.writer.append_submission_observation_at_next_seq
        calls = []

        def append(record):
            calls.append(record.client_order_id)
            if len(calls) == 2:
                _abandon(s.writer, lambda: s.writer
                         .append_transition_at_next_seq(
                             _tr(ids[2], S.AMBIGUOUS, S.UNRESOLVED)))
            return real(record)
        s.writer.append_submission_observation_at_next_seq = append
        result = run(s, client_for(Trading()))
        assert result.status is REC.RecordingStatus.STOPPED
        assert result.unrecorded_reason is \
            REC.UnrecordedReason.PRIOR_APPEND_UNCERTAIN
        assert result.recorded == (ids[0],)
        assert result.unrecorded_client_order_id == ids[1]
        assert result.not_attempted == (ids[2],)
        assert result.obligations_remaining_blocking == tuple(ids)
        assert s.writer.state is WriterState.ARMED

    def test_r2_abandoned_after_last_append_is_never_recorded_status(
            self, tmp_path, sessions):
        ids, s = journal(tmp_path, sessions, n=2)
        real = s.writer.append_submission_observation_at_next_seq

        def append(record):
            durable = real(record)
            if record.client_order_id == ids[-1]:
                _abandon(s.writer, lambda: s.writer
                         .append_transition_at_next_seq(
                             _tr(ids[0], S.AMBIGUOUS, S.UNRESOLVED)))
            return durable
        s.writer.append_submission_observation_at_next_seq = append
        result = run(s, client_for(Trading()))
        assert result.status is REC.RecordingStatus.STOPPED
        assert result.status is not REC.RecordingStatus.RECORDED
        assert result.unrecorded_reason is \
            REC.UnrecordedReason.PRIOR_APPEND_UNCERTAIN
        assert result.recorded == tuple(ids)
        assert result.unrecorded_client_order_id is None
        assert result.not_attempted == ()

    def test_r3_validation_refusal_on_healthy_writer_is_unchanged(
            self, tmp_path, sessions):
        ids, s = journal(tmp_path, sessions, n=2)

        def refuse(record):
            raise MutationJournalError("injected pre-write refusal")
        s.writer.append_submission_observation_at_next_seq = refuse
        result = run(s, client_for(Trading()))
        assert result.status is REC.RecordingStatus.STOPPED
        assert result.unrecorded_reason is REC.UnrecordedReason.APPEND_REFUSED
        assert s.writer.state is WriterState.READY

    def test_r4_writer_already_armed_before_append_phase(self, tmp_path,
                                                          sessions):
        ids, s = journal(tmp_path, sessions, n=2)
        real_preflight = REC._preflight

        def preflight(*a, **k):
            _abandon(s.writer, lambda: s.writer.append_transition_at_next_seq(
                _tr(ids[0], S.AMBIGUOUS, S.UNRESOLVED)))
            return real_preflight(*a, **k)
        REC._preflight = preflight
        try:
            result = run(s, client_for(Trading()))
        finally:
            REC._preflight = real_preflight
        assert result.status is REC.RecordingStatus.NOT_RECORDED
        assert result.unrecorded_reason is \
            REC.UnrecordedReason.PRIOR_APPEND_UNCERTAIN
        assert result.recorded == ()


# -- determination ------------------------------------------------------------

class TestDetermination:

    def _seeded(self, tmp_path):
        a, b = sorted(DE.seed(tmp_path, 2))
        return a, b, DE.Trading({b: DE.sdk(b, id=DE.Y)})

    def test_d1_armed_before_our_append_is_prior_uncertain(
            self, tmp_path, monkeypatch):
        a, b, trading = self._seeded(tmp_path)
        W = J.MutationJournalWriter
        orig = W.append_submission_determination_at_next_seq
        calls = []

        def append(self, record):
            calls.append(record.client_order_id)
            if len(calls) == 2:
                _abandon(self, lambda: self.append_risk_baseline_at_next_seq(
                    _baseline_record(self, 22)))
            return orig(self, record)
        monkeypatch.setattr(W, "append_submission_determination_at_next_seq",
                            append)
        result, _ = DE.run_pass(tmp_path, trading)
        assert result.status is D.DeterminationPassStatus.STOPPED
        assert result.pass_reason is \
            D.DeterminationPassReason.PRIOR_APPEND_UNCERTAIN
        got = {i.client_order_id: i.outcome for i in result.intents}
        assert got == {a: D.DeterminationOutcome.RECORDED,
                       b: D.DeterminationOutcome.NOT_ATTEMPTED}

    def test_d2_abandoned_after_last_append_is_not_evaluated(
            self, tmp_path, monkeypatch):
        a, b, trading = self._seeded(tmp_path)
        W = J.MutationJournalWriter
        orig = W.append_submission_determination_at_next_seq

        def append(self, record):
            durable = orig(self, record)
            if record.client_order_id == b:
                _abandon(self, lambda: self.append_risk_baseline_at_next_seq(
                    _baseline_record(self, 23)))
            return durable
        monkeypatch.setattr(W, "append_submission_determination_at_next_seq",
                            append)
        result, _ = DE.run_pass(tmp_path, trading)
        assert result.status is D.DeterminationPassStatus.STOPPED
        assert result.status is not D.DeterminationPassStatus.EVALUATED
        assert result.pass_reason is \
            D.DeterminationPassReason.PRIOR_APPEND_UNCERTAIN
        assert {i.outcome for i in result.intents} == {
            D.DeterminationOutcome.RECORDED}


# -- commands -----------------------------------------------------------------

class TestCommandMapping:

    @pytest.mark.parametrize("status", [REC.RecordingStatus.STOPPED,
                                        REC.RecordingStatus.NOT_RECORDED])
    def test_c1_observation_command_maps_prior_to_uncertain(self, status):
        report = OC._Report()
        OC._report_result(REC.SubmissionObservationRecording(
            status=status, lookups=2, recorded=("a",),
            unrecorded_reason=REC.UnrecordedReason.PRIOR_APPEND_UNCERTAIN,
            unrecorded_client_order_id="b", not_attempted=("c",),
            obligations_remaining_blocking=("a", "b", "c")), report)
        assert report.code == OC.EXIT_UNCERTAIN
        assert report.outcome == PRIOR
        assert any("did not start" in line for line in report.lines)
        assert report.code not in (OC.EXIT_COMPLETE, OC.EXIT_INCOMPLETE)

    def test_c2_observation_command_append_refused_unchanged(self):
        report = OC._Report()
        OC._report_result(REC.SubmissionObservationRecording(
            status=REC.RecordingStatus.STOPPED, lookups=2, recorded=("a",),
            unrecorded_reason=REC.UnrecordedReason.APPEND_REFUSED,
            unrecorded_client_order_id="b", not_attempted=(),
            obligations_remaining_blocking=("a", "b")), report)
        assert report.code == OC.EXIT_INCOMPLETE

    @pytest.mark.parametrize("status", [D.DeterminationPassStatus.STOPPED,
                                        D.DeterminationPassStatus.NOT_RECORDED])
    def test_c3_determination_command_maps_prior_to_uncertain(self, status):
        report = DC._Report()
        DC._report_result(D.SubmissionDeterminationPassResult(
            status=status, lookups=1, intents=(),
            obligations_remaining_blocking=("a",),
            pass_reason=D.DeterminationPassReason.PRIOR_APPEND_UNCERTAIN),
            report)
        assert report.code == DC.EXIT_UNCERTAIN
        assert report.outcome == PRIOR
        assert report.code not in (DC.EXIT_COMPLETE, DC.EXIT_INCOMPLETE)

    def test_c4_determination_command_append_refused_unchanged(self):
        report = DC._Report()
        DC._report_result(D.SubmissionDeterminationPassResult(
            status=D.DeterminationPassStatus.STOPPED, lookups=1, intents=(),
            obligations_remaining_blocking=("a",),
            pass_reason=D.DeterminationPassReason.APPEND_REFUSED), report)
        assert report.code == DC.EXIT_INCOMPLETE
