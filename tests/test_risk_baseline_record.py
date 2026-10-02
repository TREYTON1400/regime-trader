"""
tests/test_risk_baseline_record.py -- durable circuit-breaker risk baselines.

The risk-baseline family (circuit-breaker L0) makes the breaker's three
reference equities -- session start, week start, peak -- durable journal
state. These tests pin, against real journal files and no network:

  * the record's validation and exact-key serialization;
  * the one-way successor rule, shared by the writer and replay;
  * that replay reconstructs the latest baseline of each kind and survives a
    restart, and refuses a regression, a duplicate INITIAL, a foreign account
    or mode, and malformed data;
  * that baselines are NOT mutation debt and never make a journal
    RECONCILIATION_REQUIRED.
"""
import datetime as dt
import math
import os
import tempfile

import pytest

import core.mutation_journal as J
import core.mutation_journal_record as R
import core.mutation_journal_replay as RP
from core.mutation_journal_session import open_journal_session
from core.mutation_replay_gate import (
    ReplayEligibility,
    classify_replay_eligibility,
)

ACCOUNT = "acct-risk-baseline-0001"
NOW = dt.datetime(2026, 9, 23, 14, 0, tzinfo=dt.timezone.utc)
MON = dt.date(2026, 9, 21)
TUE = dt.date(2026, 9, 22)
WED = dt.date(2026, 9, 23)
NEXT_MON = dt.date(2026, 9, 28)

Kind = R.RiskBaselineKind
Origin = R.RiskBaselineOrigin


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    import socket

    def _boom(*a, **k):
        raise AssertionError("network access attempted")
    monkeypatch.setattr(socket, "create_connection", _boom)


def fp(account=ACCOUNT):
    return J.account_fingerprint(J.JournalMode.PAPER, account)


def rec(kind, origin, session, equity, seq=R.SEQ_UNASSIGNED, account=ACCOUNT,
        week=None):
    return R.RiskBaselineRecord(
        journal_schema=R.JOURNAL_SCHEMA, kind=kind, origin=origin,
        session=session,
        week=week if week is not None else R.iso_week_key(session),
        equity=equity, account_fingerprint=fp(account),
        mode=R.JournalMode.PAPER, observed_at=NOW, seq=seq)


def header(account=ACCOUNT):
    return {"journal_schema": 1, "id_schema": R.CLIENT_ORDER_ID_SCHEMA,
            "record_type": "header", "mode": "paper",
            "account_fingerprint": fp(account), "seq": J.HEADER_SEQ}


def payload(kind, origin, session, equity, seq, **kw):
    return R.serialize_risk_baseline(rec(kind, origin, session, equity,
                                         seq=seq, **kw))


def build(records):
    d = tempfile.mkdtemp()
    os.chmod(d, 0o700)
    p = os.path.join(d, "journal.jsonl")
    fd = os.open(p, os.O_WRONLY | os.O_CREAT, 0o600)
    try:
        for r in records:
            os.write(fd, J.frame_record(r))
    finally:
        os.close(fd)
    os.chmod(p, 0o600)
    return p


def replay(records):
    resumed = RP.resume_journal(path=build(records), mode=J.JournalMode.PAPER,
                                account_id=ACCOUNT)
    try:
        return resumed.result
    finally:
        resumed.writer.close()


def _session(tmp_path, create=True):
    return open_journal_session(
        mode=J.JournalMode.PAPER, account_id=ACCOUNT, base=str(tmp_path),
        path=os.path.join(str(tmp_path), "mj", "paper", "journal.jsonl"),
        allow_create=create)


# ---------------------------------------------------------------------------
# Record validation
# ---------------------------------------------------------------------------

class TestRecord:

    def test_round_trip_is_exact(self):
        r = rec(Kind.PEAK, Origin.INITIAL, WED, 100_000.5, seq=7)
        out = R.deserialize_risk_baseline(R.serialize_risk_baseline(r))
        assert out == r

    def test_serialized_keys_are_exact(self):
        p = R.serialize_risk_baseline(rec(Kind.SESSION_START, Origin.INITIAL,
                                          WED, 1.0, seq=2))
        assert set(p) == R.RISK_BASELINE_KEYS
        assert p["record_type"] == "risk_baseline"

    @pytest.mark.parametrize("bad", [0, 0.0, -1.0, math.nan, math.inf,
                                     -math.inf, True, None, "100"])
    def test_equity_must_be_finite_positive_number(self, bad):
        with pytest.raises(R.JournalRecordError):
            R.serialize_risk_baseline(rec(Kind.PEAK, Origin.INITIAL, WED,
                                          bad, seq=2))

    def test_week_must_be_the_iso_week_of_session(self):
        with pytest.raises(R.JournalRecordError, match="ISO week"):
            R.serialize_risk_baseline(rec(Kind.WEEK_START, Origin.INITIAL,
                                          WED, 1.0, seq=2, week="2026-W01"))

    @pytest.mark.parametrize("kind,origin", [
        (Kind.SESSION_START, Origin.ADVANCE),
        (Kind.WEEK_START, Origin.ADVANCE),
        (Kind.PEAK, Origin.ROLLOVER)])
    def test_origin_must_fit_kind(self, kind, origin):
        with pytest.raises(R.JournalRecordError, match="origin"):
            R.serialize_risk_baseline(rec(kind, origin, WED, 1.0, seq=2))

    def test_live_mode_is_refused(self):
        r = rec(Kind.PEAK, Origin.INITIAL, WED, 1.0, seq=2)._replace(
            mode=R.JournalMode.LIVE)
        with pytest.raises(R.JournalRecordError, match="PAPER"):
            R.serialize_risk_baseline(r)

    def test_extra_or_missing_key_fails_closed(self):
        p = payload(Kind.PEAK, Origin.INITIAL, WED, 1.0, 2)
        with pytest.raises(R.JournalRecordError):
            R.deserialize_risk_baseline({**p, "raw": "x"})
        missing = dict(p)
        del missing["equity"]
        with pytest.raises(R.JournalRecordError):
            R.deserialize_risk_baseline(missing)

    def test_non_canonical_session_text_refused(self):
        p = payload(Kind.PEAK, Origin.INITIAL, WED, 1.0, 2)
        with pytest.raises(R.JournalRecordError):
            R.deserialize_risk_baseline({**p, "session": "2026-9-23"})

    def test_iso_week_key_orders_chronologically(self):
        assert R.iso_week_key(WED) == "2026-W39"
        assert R.iso_week_key(dt.date(2026, 1, 5)) == "2026-W02"
        assert R.iso_week_key(TUE) < R.iso_week_key(NEXT_MON)


# ---------------------------------------------------------------------------
# Successor rule (shared by writer and replay)
# ---------------------------------------------------------------------------

class TestSuccessorRule:

    def _state(self, *records):
        s = R.EMPTY_RISK_BASELINES
        for r in records:
            s = R.apply_risk_baseline(s, r)
        return s

    def test_first_of_each_kind_must_be_initial(self):
        for kind, origin in ((Kind.SESSION_START, Origin.ROLLOVER),
                             (Kind.WEEK_START, Origin.ROLLOVER),
                             (Kind.PEAK, Origin.ADVANCE)):
            assert R.risk_baseline_successor_error(
                R.EMPTY_RISK_BASELINES, rec(kind, origin, WED, 1.0))

    def test_second_initial_refused(self):
        s = self._state(rec(Kind.PEAK, Origin.INITIAL, WED, 100.0))
        assert "initial" in R.risk_baseline_successor_error(
            s, rec(Kind.PEAK, Origin.INITIAL, WED, 200.0))

    def test_session_must_move_forward(self):
        s = self._state(rec(Kind.SESSION_START, Origin.INITIAL, WED, 100.0))
        for day in (WED, TUE):
            assert R.risk_baseline_successor_error(
                s, rec(Kind.SESSION_START, Origin.ROLLOVER, day, 90.0))
        assert R.risk_baseline_successor_error(
            s, rec(Kind.SESSION_START, Origin.ROLLOVER,
                   dt.date(2026, 9, 24), 90.0)) is None

    def test_week_must_move_forward(self):
        s = self._state(rec(Kind.WEEK_START, Origin.INITIAL, WED, 100.0))
        assert R.risk_baseline_successor_error(
            s, rec(Kind.WEEK_START, Origin.ROLLOVER, dt.date(2026, 9, 25),
                   90.0))
        assert R.risk_baseline_successor_error(
            s, rec(Kind.WEEK_START, Origin.ROLLOVER, NEXT_MON, 90.0)) is None

    def test_peak_only_rises(self):
        s = self._state(rec(Kind.PEAK, Origin.INITIAL, WED, 100.0))
        assert R.risk_baseline_successor_error(
            s, rec(Kind.PEAK, Origin.ADVANCE, WED, 100.0)), "duplicate peak"
        assert R.risk_baseline_successor_error(
            s, rec(Kind.PEAK, Origin.ADVANCE, WED, 99.0)), "lower peak"
        assert R.risk_baseline_successor_error(
            s, rec(Kind.PEAK, Origin.ADVANCE, WED, 100.01)) is None

    def test_apply_raises_on_refusal(self):
        s = self._state(rec(Kind.PEAK, Origin.INITIAL, WED, 100.0))
        with pytest.raises(R.JournalRecordError):
            R.apply_risk_baseline(s, rec(Kind.PEAK, Origin.ADVANCE, WED, 50.0))


# ---------------------------------------------------------------------------
# Replay
# ---------------------------------------------------------------------------

class TestReplay:

    def test_empty_journal_has_empty_baselines(self):
        res = replay([header()])
        assert res.risk_baselines == R.EMPTY_RISK_BASELINES

    def test_latest_of_each_kind_is_reconstructed(self):
        res = replay([
            header(),
            payload(Kind.SESSION_START, Origin.INITIAL, MON, 100.0, 2),
            payload(Kind.WEEK_START, Origin.INITIAL, MON, 100.0, 3),
            payload(Kind.PEAK, Origin.INITIAL, MON, 100.0, 4),
            payload(Kind.PEAK, Origin.ADVANCE, MON, 105.0, 5),
            payload(Kind.SESSION_START, Origin.ROLLOVER, TUE, 104.0, 6),
            payload(Kind.PEAK, Origin.ADVANCE, TUE, 107.0, 7),
        ])
        b = res.risk_baselines
        assert (b.session_start.session, b.session_start.equity) == (TUE, 104.0)
        assert (b.week_start.week, b.week_start.equity) == ("2026-W39", 100.0)
        assert b.peak.equity == 107.0 and b.peak.seq == 7

    def test_new_week_rolls_week_baseline(self):
        res = replay([
            header(),
            payload(Kind.WEEK_START, Origin.INITIAL, WED, 100.0, 2),
            payload(Kind.WEEK_START, Origin.ROLLOVER, NEXT_MON, 95.0, 3),
        ])
        assert res.risk_baselines.week_start.week == "2026-W40"
        assert res.risk_baselines.week_start.equity == 95.0

    @pytest.mark.parametrize("records", [
        # peak moves down
        [payload(Kind.PEAK, Origin.INITIAL, WED, 100.0, 2),
         payload(Kind.PEAK, Origin.ADVANCE, WED, 90.0, 3)],
        # duplicate identical peak
        [payload(Kind.PEAK, Origin.INITIAL, WED, 100.0, 2),
         payload(Kind.PEAK, Origin.ADVANCE, WED, 100.0, 3)],
        # session does not move forward
        [payload(Kind.SESSION_START, Origin.INITIAL, WED, 100.0, 2),
         payload(Kind.SESSION_START, Origin.ROLLOVER, TUE, 100.0, 3)],
        # week does not move forward
        [payload(Kind.WEEK_START, Origin.INITIAL, WED, 100.0, 2),
         payload(Kind.WEEK_START, Origin.ROLLOVER, dt.date(2026, 9, 24),
                 100.0, 3)],
        # second initial
        [payload(Kind.SESSION_START, Origin.INITIAL, TUE, 100.0, 2),
         payload(Kind.SESSION_START, Origin.INITIAL, WED, 100.0, 3)],
    ])
    def test_impossible_history_fails_replay(self, records):
        with pytest.raises(RP.JournalIntegrityError):
            replay([header()] + records)

    def test_foreign_account_fails_replay(self):
        with pytest.raises(RP.JournalIntegrityError, match="fingerprint"):
            replay([header(),
                    payload(Kind.PEAK, Origin.INITIAL, WED, 100.0, 2,
                            account="acct-someone-else")])

    def test_foreign_mode_fails_replay(self):
        bad = payload(Kind.PEAK, Origin.INITIAL, WED, 100.0, 2)
        bad["mode"] = "live"
        with pytest.raises(RP.JournalIntegrityError):
            replay([header(), bad])

    def test_paper_baseline_in_live_journal_fails_on_mode_provenance(self):
        """
        Review finding B3. Reaches replay's OWN header-vs-record mode check.

        `test_foreign_mode_fails_replay` cannot: a record claiming "live" is
        refused by the record layer's PAPER-only rule before replay compares
        anything. Here the record is a perfectly valid PAPER baseline, and it
        carries the LIVE journal's fingerprint so the fingerprint check
        passes too. The ONLY thing that can refuse it is the explicit mode
        comparison -- delete, invert or skip that comparison and this splice
        is accepted.
        """
        live_fp = J.account_fingerprint(J.JournalMode.LIVE, ACCOUNT)
        live_header = {**header(), "mode": "live",
                       "account_fingerprint": live_fp}
        spliced = R.serialize_risk_baseline(rec(
            Kind.PEAK, Origin.INITIAL, WED, 100.0, seq=2)._replace(
                account_fingerprint=live_fp))
        assert spliced["mode"] == "paper"
        path = build([live_header, spliced])
        with pytest.raises(
                RP.JournalIntegrityError,
                match=r"risk_baseline at offset \d+ claims mode 'paper', "
                      r"but this journal's header is 'live'\."):
            RP.resume_journal(path=path, mode=J.JournalMode.LIVE,
                              account_id=ACCOUNT)

    @pytest.mark.parametrize("field,value", [
        ("equity", -5.0), ("equity", 0), ("kind", "trough"),
        ("session", "not-a-date"), ("week", "2026-W01")])
    def test_malformed_record_fails_replay(self, field, value):
        bad = payload(Kind.PEAK, Origin.INITIAL, WED, 100.0, 2)
        bad[field] = value
        with pytest.raises(RP.JournalIntegrityError):
            replay([header(), bad])

    def test_baselines_are_not_mutation_debt(self):
        res = replay([
            header(),
            payload(Kind.SESSION_START, Origin.INITIAL, WED, 100.0, 2),
            payload(Kind.WEEK_START, Origin.INITIAL, WED, 100.0, 3),
            payload(Kind.PEAK, Origin.INITIAL, WED, 100.0, 4),
        ])
        assert res.reconciliation == () and res.cancel_reconciliation == ()
        assert res.mutation_reconciliation_required is False

    def test_a_baseline_only_journal_is_safe_to_mutate(self):
        path = build([
            header(),
            payload(Kind.SESSION_START, Origin.INITIAL, WED, 100.0, 2),
            payload(Kind.PEAK, Origin.INITIAL, WED, 100.0, 3),
        ])
        s = open_journal_session(
            mode=J.JournalMode.PAPER, account_id=ACCOUNT,
            base=os.path.dirname(path), path=path, allow_create=False)
        try:
            verdict = classify_replay_eligibility(s)
            assert verdict.eligibility is ReplayEligibility.SAFE_TO_MUTATE
            assert verdict.blocking_client_order_ids == ()
            assert verdict.blocking_cancel_ids == ()
        finally:
            s.close()


# ---------------------------------------------------------------------------
# Writer + restart
# ---------------------------------------------------------------------------

class TestWriterAndRestart:

    def test_reopened_writer_is_hydrated_from_replay(self, tmp_path):
        """
        Review finding M38. The writer adopted on reopen must know the
        replayed baselines, through the ordinary session path production
        uses -- no private state is injected here.

        An UNHYDRATED writer would refuse the later-session ROLLOVER and
        the peak ADVANCE below ("the first ... must be 'initial'") and would
        ACCEPT a second INITIAL, so each step fails if hydration is removed
        or is partial (session/week without peak, or peak without session).
        """
        thu = dt.date(2026, 9, 24)
        s = _session(tmp_path)
        try:
            for r in (rec(Kind.SESSION_START, Origin.INITIAL, WED, 100.0),
                      rec(Kind.WEEK_START, Origin.INITIAL, WED, 100.0),
                      rec(Kind.PEAK, Origin.INITIAL, WED, 100.0)):
                s.writer.append_risk_baseline_at_next_seq(r)
        finally:
            s.close()

        s2 = _session(tmp_path, create=False)
        try:
            assert s2.replay.risk_baselines.peak.equity == 100.0
            # Hydrated: a second INITIAL of any kind is refused as a
            # duplicate, not accepted as the first.
            for kind in Kind:
                with pytest.raises(J.MutationJournalError,
                                   match=r"baseline already exists"):
                    s2.writer.append_risk_baseline_at_next_seq(
                        rec(kind, Origin.INITIAL, thu, 150.0))
            rolled = s2.writer.append_risk_baseline_at_next_seq(
                rec(Kind.SESSION_START, Origin.ROLLOVER, thu, 98.0))
            advanced = s2.writer.append_risk_baseline_at_next_seq(
                rec(Kind.PEAK, Origin.ADVANCE, thu, 104.0))
            assert advanced.seq == rolled.seq + 1
        finally:
            s2.close()

        s3 = _session(tmp_path, create=False)
        try:
            b = s3.replay.risk_baselines
            assert (b.session_start.session, b.session_start.equity,
                    b.session_start.origin) == (thu, 98.0, Origin.ROLLOVER)
            assert (b.peak.equity, b.peak.origin) == (104.0, Origin.ADVANCE)
            assert (b.week_start.session, b.week_start.equity) == (WED, 100.0)
            # And the twice-reopened writer is hydrated with the NEW state.
            with pytest.raises(J.MutationJournalError,
                               match=r"does not exceed the current peak "
                                     r"104\.0"):
                s3.writer.append_risk_baseline_at_next_seq(
                    rec(Kind.PEAK, Origin.ADVANCE, thu, 103.0))
        finally:
            s3.close()

    def test_append_then_restart_recovers(self, tmp_path):
        s = _session(tmp_path)
        try:
            w = s.writer
            a = w.append_risk_baseline_at_next_seq(
                rec(Kind.SESSION_START, Origin.INITIAL, WED, 100.0))
            w.append_risk_baseline_at_next_seq(
                rec(Kind.WEEK_START, Origin.INITIAL, WED, 100.0))
            w.append_risk_baseline_at_next_seq(
                rec(Kind.PEAK, Origin.INITIAL, WED, 100.0))
            w.append_risk_baseline_at_next_seq(
                rec(Kind.PEAK, Origin.ADVANCE, WED, 101.0))
            assert a.seq == J.FIRST_RECORD_SEQ
        finally:
            s.close()
        s2 = _session(tmp_path, create=False)
        try:
            b = s2.replay.risk_baselines
            assert b.session_start.equity == 100.0
            assert b.week_start.equity == 100.0
            assert b.peak.equity == 101.0
            # The resumed writer inherited the peak: a lower one is refused.
            # EXACTLY the successor refusal a HYDRATED writer gives. An
            # unhydrated writer would refuse too, but with "the first peak
            # baseline must be 'initial'" -- a different reason, which a bare
            # match on "peak" could not tell apart.
            with pytest.raises(
                    J.MutationJournalError,
                    match=r"peak 100\.5 does not exceed the current peak "
                          r"101\.0; the high-water mark only moves up"):
                s2.writer.append_risk_baseline_at_next_seq(
                    rec(Kind.PEAK, Origin.ADVANCE, WED, 100.5))
            assert classify_replay_eligibility(s2).eligibility \
                is ReplayEligibility.SAFE_TO_MUTATE
        finally:
            s2.close()

    def test_writer_refusal_leaves_journal_untouched(self, tmp_path):
        s = _session(tmp_path)
        try:
            w = s.writer
            w.append_risk_baseline_at_next_seq(
                rec(Kind.PEAK, Origin.INITIAL, WED, 100.0))
            before = w.next_seq
            for bad in (rec(Kind.PEAK, Origin.ADVANCE, WED, 100.0),
                        rec(Kind.PEAK, Origin.INITIAL, WED, 500.0)):
                with pytest.raises(J.MutationJournalError):
                    w.append_risk_baseline_at_next_seq(bad)
            assert w.next_seq == before
            assert w.state is J.WriterState.READY
        finally:
            s.close()

    def test_writer_refuses_foreign_account(self, tmp_path):
        s = _session(tmp_path)
        try:
            with pytest.raises(J.MutationJournalError, match="fingerprint"):
                s.writer.append_risk_baseline_at_next_seq(
                    rec(Kind.PEAK, Origin.INITIAL, WED, 100.0,
                        account="acct-someone-else"))
        finally:
            s.close()
