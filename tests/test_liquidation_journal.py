"""
tests/test_liquidation_journal.py -- circuit-breaker L2-D1.

Durable liquidation INTENT and its replay, against real temporary journal
files and no network:

  * the `liquidation_prepared` record: strict validation, exact keys, PAPER
    provenance, a fixed operation with open orders cancelled, and an attempt
    id that must be the digest of the record's own bound facts;
  * the writer's ONE atomic append: READY, bound to the writer's own durable
    accepted trip (key, journal seq, exact HALT), at most one attempt per
    trip, nothing written or published on refusal, POISONED on uncertainty,
    published only after durability;
  * replay: the trip must precede its PREPARED, a second PREPARED (equal or
    not) is an integrity failure, and every PREPARED is OUTSTANDING intent;
  * the startup gate: a replayed PREPARED blocks mutation, an accepted trip
    alone does not;
  * exclusion across runtimes sharing one writer, and across a resume.

NOTHING HERE IS PERMISSION TO SEND. There is no broker boundary, no outcome
record and no reconciliation in this slice; an attempt id is correlation,
not idempotency.
"""
import datetime as dt
import os
import pathlib
import tempfile
import threading

import pytest

import core.mutation_journal as J
import core.mutation_journal_record as R
import core.mutation_journal_replay as RP
from core.mutation_journal_record import (
    JournalRecordError,
    LiquidationOperation,
    LiquidationPreparedRecord,
    RiskTripStatus,
)
from core.mutation_journal_session import open_journal_session
from core.mutation_replay_gate import (
    ReplayEligibility,
    classify_replay_eligibility,
)
from core.mutation_runtime import MutationRuntime

ACCOUNT = "acct-liq-journal-0001"
OTHER = "acct-liq-journal-9999"
PAPER = J.JournalMode.PAPER
NOW = dt.datetime(2026, 10, 20, 14, 0, tzinfo=dt.timezone.utc)
LATER = NOW + dt.timedelta(seconds=5)
OP = LiquidationOperation.CLOSE_ALL_POSITIONS
JOIN = 10.0

#: (status, daily, weekly, peak) facts for one trip of each HALT status.
TRIP_FACTS = {
    RiskTripStatus.HALTED_DAILY: (-0.04, 0.0, -0.035),
    RiskTripStatus.HALTED_WEEKLY: (-0.01, -0.08, -0.08),
    RiskTripStatus.HALTED_PEAK: (-0.01, -0.02, -0.12),
}


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    import socket

    def _boom(*a, **k):
        raise AssertionError("network access attempted")
    monkeypatch.setattr(socket, "create_connection", _boom)


# ---------------------------------------------------------------------------
# Builders
# ---------------------------------------------------------------------------

def fp(account=ACCOUNT, mode=PAPER):
    return J.account_fingerprint(mode, account)


def trip_record(status=RiskTripStatus.HALTED_DAILY, *, account=ACCOUNT,
                seq=R.SEQ_UNASSIGNED, trip_at=1790000000.25):
    daily, weekly, peak = TRIP_FACTS[status]
    facts = dict(account_fingerprint=fp(account), mode=PAPER, status=status,
                 daily_dd=daily, weekly_dd=weekly, peak_dd=peak,
                 trip_at=trip_at)
    return R.RiskTripAcceptedRecord(
        journal_schema=R.JOURNAL_SCHEMA,
        source_trip_key=J.risk_trip_source_key(**facts),
        status=status, daily_dd=daily, weekly_dd=weekly, peak_dd=peak,
        trip_at=trip_at, trip_seq=1, account_fingerprint=fp(account),
        mode=PAPER, accepted_at=NOW, seq=seq)


def prepared_for(trip, *, seq=R.SEQ_UNASSIGNED, prepared_at=NOW,
                 attempt_id=None, **over):
    """A PREPARED bound to *trip*; any fact may be overridden, and the id is
    recomputed from the (possibly overridden) facts unless given."""
    facts = dict(source_trip_key=trip.source_trip_key,
                 trip_record_seq=trip.seq, status=trip.status,
                 account_fingerprint=trip.account_fingerprint,
                 mode=trip.mode, operation=OP, cancel_open_orders=True)
    facts.update(over)
    if attempt_id is None:
        attempt_id = J.liquidation_attempt_id(**facts)
    return LiquidationPreparedRecord(
        journal_schema=R.JOURNAL_SCHEMA, attempt_id=attempt_id,
        prepared_at=prepared_at, seq=seq, **facts)


def _path(base, account=ACCOUNT):
    return os.path.join(str(base), "mj", account, "paper", "journal.jsonl")


def open_session(base, *, account=ACCOUNT, create=True):
    pathlib.Path(base).mkdir(mode=0o700, parents=True, exist_ok=True)
    return open_journal_session(mode=PAPER, account_id=account,
                                base=str(base), path=_path(base, account),
                                allow_create=create)


def rows(base, record_type, account=ACCOUNT):
    return pathlib.Path(_path(base, account)).read_text().count(
        '"record_type":"%s"' % record_type)


def file_bytes(base, account=ACCOUNT):
    return pathlib.Path(_path(base, account)).read_bytes()


def accept(writer, status=RiskTripStatus.HALTED_DAILY):
    return writer.append_risk_trip_accepted_at_next_seq(trip_record(status))


@pytest.fixture
def session(tmp_path):
    s = open_session(tmp_path)
    try:
        yield s
    finally:
        s.close()


@pytest.fixture
def tripped(session):
    """A READY writer whose journal holds one durably accepted trip."""
    return session, accept(session.writer)


# -- hand-built journals for replay -------------------------------------------

def header(account=ACCOUNT):
    return {"journal_schema": 1, "id_schema": R.CLIENT_ORDER_ID_SCHEMA,
            "record_type": "header", "mode": "paper",
            "account_fingerprint": fp(account), "seq": J.HEADER_SEQ}


def build(payloads):
    d = tempfile.mkdtemp()
    os.chmod(d, 0o700)
    p = os.path.join(d, "journal.jsonl")
    fd = os.open(p, os.O_WRONLY | os.O_CREAT, 0o600)
    try:
        for r in payloads:
            os.write(fd, J.frame_record(r))
    finally:
        os.close(fd)
    os.chmod(p, 0o600)
    return p


def replay(payloads):
    resumed = RP.resume_journal(path=build(payloads), mode=PAPER,
                                account_id=ACCOUNT)
    try:
        return resumed.result
    finally:
        resumed.writer.close()


def trip_payload(status=RiskTripStatus.HALTED_DAILY, seq=1, **kw):
    return R.serialize_risk_trip_accepted(trip_record(status, seq=seq, **kw))


def prep_payload(trip, seq, **kw):
    return R.serialize_liquidation_prepared(prepared_for(trip, seq=seq, **kw))


# ===========================================================================
# 1. The record
# ===========================================================================

class TestRecord:

    @pytest.mark.parametrize("status", list(RiskTripStatus))
    def test_01_round_trip_for_every_halt_status(self, status):
        trip = trip_record(status, seq=4)
        rec = prepared_for(trip, seq=5)
        payload = R.serialize_liquidation_prepared(rec)
        assert payload["record_type"] == "liquidation_prepared"
        assert payload["status"] == status.value
        assert payload["operation"] == "close_all_positions"
        assert payload["cancel_open_orders"] is True
        assert set(payload) == R.LIQUIDATION_PREPARED_KEYS
        back = R.deserialize_liquidation_prepared(payload)
        assert back == rec
        assert back.status is status
        J.require_liquidation_attempt_id_matches(back)

    def test_02_the_attempt_id_is_a_deterministic_digest_of_its_facts(self):
        trip = trip_record(seq=4)
        a, b = prepared_for(trip, seq=5), prepared_for(trip, seq=9,
                                                       prepared_at=LATER)
        assert a.attempt_id == b.attempt_id, \
            "neither prepared_at nor the row seq is identity"
        other = prepared_for(trip_record(RiskTripStatus.HALTED_PEAK, seq=4),
                             seq=5)
        assert other.attempt_id != a.attempt_id
        assert prepared_for(trip, seq=5, trip_record_seq=3).attempt_id \
            != a.attempt_id

    @pytest.mark.parametrize("field,value", [
        ("attempt_id", "A" * 64), ("attempt_id", "a" * 63),
        ("attempt_id", 7), ("source_trip_key", "z" * 64),
        ("trip_record_seq", 0), ("trip_record_seq", True),
        ("trip_record_seq", -1), ("status", "halted_daily"),
        ("account_fingerprint", "nope"), ("mode", J.JournalMode.LIVE),
        ("mode", "paper"), ("operation", "close_all_positions"),
        ("cancel_open_orders", False), ("cancel_open_orders", 1),
        ("cancel_open_orders", "true"), ("cancel_open_orders", None),
        ("prepared_at", NOW.replace(tzinfo=None)), ("prepared_at", "now"),
        ("seq", 0), ("seq", True), ("journal_schema", 2),
    ])
    def test_03_malformed_fields_are_refused(self, field, value):
        rec = prepared_for(trip_record(seq=4), seq=5)._replace(
            **{field: value})
        with pytest.raises(JournalRecordError):
            R.serialize_liquidation_prepared(rec)

    def test_04_the_prepared_must_follow_its_trip(self):
        trip = trip_record(seq=4)
        for bad_seq in (3, 4):
            with pytest.raises(JournalRecordError, match="must follow"):
                R.serialize_liquidation_prepared(
                    prepared_for(trip, seq=bad_seq))

    def test_05_a_subclass_is_not_the_record(self):
        class Sub(LiquidationPreparedRecord):
            pass
        rec = prepared_for(trip_record(seq=4), seq=5)
        with pytest.raises(JournalRecordError):
            R.serialize_liquidation_prepared(Sub(*rec))

    def test_06_stored_form_is_exact_and_vocabulary_is_closed(self):
        good = R.serialize_liquidation_prepared(
            prepared_for(trip_record(seq=4), seq=5))
        for mutate in (
                lambda m: m.update(extra=1),
                lambda m: m.pop("cancel_open_orders"),
                lambda m: m.update(cancel_orders=True),
                lambda m: m.update(operation="close_some_positions"),
                lambda m: m.update(operation="CLOSE_ALL_POSITIONS"),
                lambda m: m.update(status="reduced_daily"),
                lambda m: m.update(mode="live"),
                lambda m: m.update(record_type="liquidation_sent"),
                lambda m: m.update(cancel_open_orders="True")):
            bad = dict(good)
            mutate(bad)
            with pytest.raises(JournalRecordError):
                R.deserialize_liquidation_prepared(bad)

    def test_07_the_operation_has_exactly_one_member(self):
        assert [m.value for m in LiquidationOperation] == [
            "close_all_positions"]

    def test_08_the_record_carries_no_outcome_or_resend_field(self):
        for name in ("broker_order_id", "sent_at", "outcome", "state",
                     "acknowledged", "retry", "resend", "client_order_id",
                     "reconciled", "rearm"):
            assert name not in LiquidationPreparedRecord._fields, name


# ===========================================================================
# 2. The atomic writer operation
# ===========================================================================

class TestWriter:

    @pytest.mark.parametrize("status", list(RiskTripStatus))
    def test_10_a_durable_append_for_every_halt_status(self, tmp_path,
                                                       status):
        s = open_session(tmp_path)
        try:
            trip = accept(s.writer, status)
            seq_before = s.writer.next_seq
            durable = s.writer.append_liquidation_prepared_at_next_seq(
                prepared_for(trip))
            assert durable.seq == seq_before
            assert s.writer.next_seq == seq_before + 1
            assert s.writer.liquidation_attempt is durable
            assert durable.status is status
            assert durable.trip_record_seq == trip.seq
            assert rows(tmp_path, "liquidation_prepared") == 1
            assert rows(tmp_path, "risk_trip_accepted") == 1
        finally:
            s.close()

    def test_11_the_caller_cannot_choose_the_sequence(self, tripped):
        s, trip = tripped
        durable = s.writer.append_liquidation_prepared_at_next_seq(
            prepared_for(trip, seq=999))
        assert durable.seq == trip.seq + 1

    def _refused(self, s, tmp_path, rec, exc=J.MutationJournalError,
                 match=None):
        before, seq = file_bytes(tmp_path), s.writer.next_seq
        with pytest.raises(exc, match=match):
            s.writer.append_liquidation_prepared_at_next_seq(rec)
        assert file_bytes(tmp_path) == before, "no byte may be written"
        assert s.writer.next_seq == seq, "no sequence may be consumed"
        assert s.writer.liquidation_attempt is None, "nothing published"
        assert s.writer.state is J.WriterState.READY

    def test_12_no_accepted_trip_refuses(self, session, tmp_path):
        self._refused(session, tmp_path,
                      prepared_for(trip_record(seq=1)),
                      match="no durably accepted risk trip")

    def test_13_a_reconstructed_lookalike_trip_refuses(self, tripped,
                                                       tmp_path):
        s, trip = tripped
        other = trip_record(trip_at=1790000999.5, seq=trip.seq)
        self._refused(s, tmp_path, prepared_for(other),
                      match="different source trip")

    @pytest.mark.parametrize("override,match", [
        (dict(trip_record_seq=1), "binds trip sequence"),
        (dict(status=RiskTripStatus.HALTED_PEAK), "HALT status"),
    ])
    def test_14_trip_binding_mismatches_refuse(self, tripped, tmp_path,
                                               override, match):
        s, trip = tripped
        self._refused(s, tmp_path, prepared_for(trip, **override),
                      match=match)

    def test_15_a_different_account_refuses(self, tripped, tmp_path):
        s, trip = tripped
        self._refused(s, tmp_path,
                      prepared_for(trip, account_fingerprint=fp(OTHER)),
                      match="fingerprint")

    def test_16_live_mode_refuses_at_the_record_layer(self, tripped,
                                                      tmp_path):
        s, trip = tripped
        self._refused(s, tmp_path,
                      prepared_for(trip)._replace(mode=J.JournalMode.LIVE),
                      exc=JournalRecordError)

    def test_17_an_id_not_derived_from_its_facts_refuses(self, tripped,
                                                         tmp_path):
        s, trip = tripped
        self._refused(s, tmp_path, prepared_for(trip, attempt_id="0" * 64),
                      match="not the digest")

    def test_18_a_malformed_record_refuses_before_any_byte(self, tripped,
                                                           tmp_path):
        s, trip = tripped
        self._refused(s, tmp_path,
                      prepared_for(trip)._replace(cancel_open_orders=False),
                      exc=JournalRecordError)

    def test_19_duplicate_prepared_refused_identical_or_not(self, tripped,
                                                            tmp_path):
        s, trip = tripped
        first = s.writer.append_liquidation_prepared_at_next_seq(
            prepared_for(trip))
        before, seq = file_bytes(tmp_path), s.writer.next_seq
        for again in (prepared_for(trip), prepared_for(trip,
                                                       prepared_at=LATER)):
            with pytest.raises(J.MutationJournalError, match="already"):
                s.writer.append_liquidation_prepared_at_next_seq(again)
        assert file_bytes(tmp_path) == before
        assert s.writer.next_seq == seq
        assert s.writer.liquidation_attempt is first
        assert rows(tmp_path, "liquidation_prepared") == 1

    def test_20_a_closed_writer_refuses(self, tripped, tmp_path):
        s, trip = tripped
        s.writer.close()
        before = file_bytes(tmp_path)
        with pytest.raises(J.MutationJournalError, match="closed"):
            s.writer.append_liquidation_prepared_at_next_seq(
                prepared_for(trip))
        assert file_bytes(tmp_path) == before
        assert s.writer.liquidation_attempt is None

    def test_21_a_poisoned_writer_refuses(self, tripped, tmp_path):
        s, trip = tripped
        s.writer._poison()
        before = file_bytes(tmp_path)
        with pytest.raises(J.JournalPoisonedError):
            s.writer.append_liquidation_prepared_at_next_seq(
                prepared_for(trip))
        assert file_bytes(tmp_path) == before
        assert s.writer.liquidation_attempt is None

    def test_22_a_write_failure_poisons_and_publishes_nothing(
            self, tripped, tmp_path, monkeypatch):
        s, trip = tripped
        seq = s.writer.next_seq

        def fail(fd, data):
            raise OSError("injected write failure")
        monkeypatch.setattr(s.writer, "_write_all", fail)
        with pytest.raises(OSError, match="injected"):
            s.writer.append_liquidation_prepared_at_next_seq(
                prepared_for(trip))
        assert s.writer.state is J.WriterState.POISONED
        assert s.writer.liquidation_attempt is None
        assert s.writer.next_seq == seq
        monkeypatch.undo()
        with pytest.raises(J.JournalPoisonedError):
            s.writer.append_liquidation_prepared_at_next_seq(
                prepared_for(trip))

    def test_23_a_barrier_failure_poisons_and_replay_keeps_the_intent(
            self, tmp_path, monkeypatch):
        """
        UNCERTAINTY IS NEVER RESOLVED TOWARD "NOT WRITTEN". The bytes are on
        disk but the barrier failed: the writer publishes nothing and is
        POISONED, and a verified reopen finds the PREPARED and treats it as
        outstanding -- the safe reading of an uncertain write.
        """
        s = open_session(tmp_path)
        trip = accept(s.writer)

        def fail(fd):
            raise OSError("injected barrier failure")
        monkeypatch.setattr(J, "_durability_barrier", fail)
        with pytest.raises(OSError, match="barrier"):
            s.writer.append_liquidation_prepared_at_next_seq(
                prepared_for(trip))
        monkeypatch.undo()
        assert s.writer.state is J.WriterState.POISONED
        assert s.writer.liquidation_attempt is None
        s.close()
        resumed = open_session(tmp_path, create=False)
        try:
            assert resumed.replay.liquidation_attempt is not None
            assert resumed.replay.liquidation_reconciliation == (
                resumed.replay.liquidation_attempt.attempt_id,)
            assert classify_replay_eligibility(resumed).eligibility \
                is ReplayEligibility.RECONCILIATION_REQUIRED
        finally:
            resumed.close()

    def test_24_publication_happens_only_after_durability(
            self, tripped, monkeypatch):
        s, trip = tripped
        writer = s.writer
        real = J._durability_barrier
        observed = {}
        reader_done = threading.Event()
        reader_result = []

        def read_concurrently():
            reader_result.append(writer.liquidation_attempt)
            reader_done.set()

        def barrier(fd):
            # Inside the append critical section: bytes written, not yet
            # durable. Nothing may be published yet, and a concurrent reader
            # must wait for the lock rather than see a half-done append.
            observed["at_barrier"] = writer._liquidation_attempt
            t = threading.Thread(target=read_concurrently)
            t.start()
            observed["reader_blocked"] = not reader_done.wait(0.2)
            observed["thread"] = t
            real(fd)

        monkeypatch.setattr(J, "_durability_barrier", barrier)
        durable = writer.append_liquidation_prepared_at_next_seq(
            prepared_for(trip))
        observed["thread"].join(JOIN)
        assert observed["at_barrier"] is None
        assert observed["reader_blocked"] is True
        assert reader_result == [durable]
        assert writer.liquidation_attempt is durable


# ===========================================================================
# 3. Concurrency and exclusion
# ===========================================================================

class TestExclusion:

    def test_30_concurrent_same_trip_has_exactly_one_durable_winner(
            self, tripped, tmp_path):
        s, trip = tripped
        barrier = threading.Barrier(2)
        results, errors = [], []
        lock = threading.Lock()

        def prepare(prepared_at):
            barrier.wait(JOIN)
            try:
                out = s.writer.append_liquidation_prepared_at_next_seq(
                    prepared_for(trip, prepared_at=prepared_at))
                with lock:
                    results.append(out)
            except J.MutationJournalError as exc:
                with lock:
                    errors.append(exc)

        threads = [threading.Thread(target=prepare, args=(t,))
                   for t in (NOW, LATER)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(JOIN)
        assert not any(t.is_alive() for t in threads)
        assert len(results) == 1 and len(errors) == 1, (results, errors)
        assert "already" in str(errors[0])
        assert s.writer.liquidation_attempt is results[0]
        assert rows(tmp_path, "liquidation_prepared") == 1

    def test_31_two_runtimes_sharing_one_writer_reserve_one_attempt(
            self, tripped, tmp_path):
        s, trip = tripped
        a, b = MutationRuntime(session=s), MutationRuntime(session=s)
        assert a.session.writer is b.session.writer
        a.session.writer.append_liquidation_prepared_at_next_seq(
            prepared_for(trip))
        with pytest.raises(J.MutationJournalError, match="already"):
            b.session.writer.append_liquidation_prepared_at_next_seq(
                prepared_for(trip, prepared_at=LATER))
        assert rows(tmp_path, "liquidation_prepared") == 1

    def test_32_an_independently_opened_journal_is_locked_out(
            self, tripped, tmp_path):
        with pytest.raises(J.JournalLockError):
            open_session(tmp_path, create=False)

    def test_33_resume_keeps_the_attempt_and_refuses_another(self,
                                                             tmp_path):
        s = open_session(tmp_path)
        trip = accept(s.writer)
        durable = s.writer.append_liquidation_prepared_at_next_seq(
            prepared_for(trip))
        s.close()
        resumed = open_session(tmp_path, create=False)
        try:
            assert resumed.writer.liquidation_attempt == durable
            assert resumed.writer.liquidation_attempt \
                is resumed.replay.liquidation_attempt
            before = file_bytes(tmp_path)
            with pytest.raises(J.MutationJournalError, match="already"):
                resumed.writer.append_liquidation_prepared_at_next_seq(
                    prepared_for(resumed.writer.accepted_risk_trip,
                                 prepared_at=LATER))
            assert file_bytes(tmp_path) == before
        finally:
            resumed.close()


# ===========================================================================
# 4. Replay and the startup gate
# ===========================================================================

class TestReplay:

    @pytest.mark.parametrize("status", list(RiskTripStatus))
    def test_40_a_prepared_is_outstanding_intent(self, status):
        trip = trip_record(status, seq=2)
        res = replay([header(), trip_payload(status, seq=2),
                      prep_payload(trip, 3)])
        assert res.accepted_risk_trip == trip
        assert res.liquidation_attempt.status is status
        assert res.liquidation_reconciliation == (
            res.liquidation_attempt.attempt_id,)
        assert res.mutation_reconciliation_required is True
        assert res.reconciliation == () and res.cancel_reconciliation == ()

    def test_41_an_accepted_trip_alone_is_not_debt(self):
        res = replay([header(), trip_payload(seq=2)])
        assert res.accepted_risk_trip is not None
        assert res.liquidation_attempt is None
        assert res.liquidation_reconciliation == ()
        assert res.mutation_reconciliation_required is False

    def _refused(self, payloads, match=None):
        with pytest.raises(RP.JournalIntegrityError, match=match):
            replay(payloads)

    def test_42_a_prepared_without_a_prior_trip_is_refused(self):
        """Row 1 is an ordinary submission PREPARED; no trip exists."""
        from core.mutation_journal_record import (
            JournalOrderType, JournalSide, JournalTimeInForce,
            new_prepared_record)
        from core.order_intent import IntentKind, new_intent
        filler = R.serialize_prepared(new_prepared_record(
            new_intent("8a4c1f0e-2b7d-4c39-9e51-3f6a2d7b9c10",
                       IntentKind.ENTRY, 1),
            symbol="SPY", side=JournalSide.BUY,
            order_type=JournalOrderType.MARKET,
            time_in_force=JournalTimeInForce.DAY, qty=1.0, seq=2,
            created_at=NOW))
        trip = trip_record(seq=2)
        self._refused([header(), filler, prep_payload(trip, 3)],
                      match="no durably accepted")

    def test_43_a_prepared_before_its_trip_is_refused(self):
        trip = trip_record(seq=3)
        bad = dict(R.serialize_liquidation_prepared(
            prepared_for(trip, seq=4)), seq=2)
        # Row 1 claims to liquidate for a trip that only appears at row 2.
        with pytest.raises((RP.JournalIntegrityError, JournalRecordError)):
            replay([header(), bad, trip_payload(seq=3)])

    @pytest.mark.parametrize("override,match", [
        (dict(trip_record_seq=1), "binds trip sequence"),
        (dict(status=RiskTripStatus.HALTED_WEEKLY), "HALT status"),
    ])
    def test_44_wrong_trip_binding_is_refused(self, override, match):
        trip = trip_record(seq=2)
        rec = prepared_for(trip, seq=3, **override)
        self._refused([header(), trip_payload(seq=2),
                       R.serialize_liquidation_prepared(rec)], match=match)

    def test_45_a_different_trip_key_is_refused(self):
        trip = trip_record(seq=2)
        other = trip_record(trip_at=1790000999.5, seq=2)
        self._refused([header(), trip_payload(seq=2),
                       prep_payload(other, 3)], match="different source")

    def test_46_another_account_is_refused(self):
        trip = trip_record(seq=2)
        rec = prepared_for(trip, seq=3, account_fingerprint=fp(OTHER))
        self._refused([header(), trip_payload(seq=2),
                       R.serialize_liquidation_prepared(rec)],
                      match="fingerprint")

    def test_47_live_mode_is_refused(self):
        trip = trip_record(seq=2)
        bad = dict(prep_payload(trip, 3), mode="live")
        self._refused([header(), trip_payload(seq=2), bad])

    def test_48_duplicate_prepared_is_refused_even_when_identical(self):
        trip = trip_record(seq=2)
        p2 = prep_payload(trip, 3)
        self._refused([header(), trip_payload(seq=2), p2, dict(p2, seq=4)],
                      match="duplicate")
        self._refused([header(), trip_payload(seq=2), p2,
                       prep_payload(trip, 4, prepared_at=LATER)],
                      match="duplicate")

    def test_49_a_forged_attempt_identity_is_refused(self):
        trip = trip_record(seq=2)
        p2 = prep_payload(trip, 3)
        self._refused([header(), trip_payload(seq=2),
                       dict(p2, attempt_id="f" * 64)], match="not the digest")
        self._refused([header(), trip_payload(seq=2), p2,
                       dict(prep_payload(trip, 4), attempt_id="e" * 64)])

    def test_50_a_second_trip_after_a_prepared_is_refused(self):
        trip = trip_record(seq=2)
        self._refused([header(), trip_payload(seq=2), prep_payload(trip, 3),
                       trip_payload(RiskTripStatus.HALTED_PEAK, seq=4)])

    def test_51_unknown_and_future_record_types_fail_closed(self):
        trip = trip_record(seq=2)
        # `liquidation_outcome` became a KNOWN type in L2-D2A and is covered
        # by tests/test_liquidation_outcome.py; these remain unknown.
        for future in ("liquidation_sent", "liquidation_reconciled",
                       "liquidation_unresolved", "risk_rearm"):
            future_row = dict(prep_payload(trip, 4), record_type=future)
            self._refused([header(), trip_payload(seq=2),
                           prep_payload(trip, 3), future_row],
                          match="unknown record_type")


class TestStartupGate:

    def test_60_a_replayed_prepared_blocks_mutation_capable_startup(
            self, tmp_path):
        s = open_session(tmp_path)
        trip = accept(s.writer)
        durable = s.writer.append_liquidation_prepared_at_next_seq(
            prepared_for(trip))
        s.close()
        resumed = open_session(tmp_path, create=False)
        verdict = classify_replay_eligibility(resumed)
        assert verdict.eligibility is ReplayEligibility.RECONCILIATION_REQUIRED
        assert verdict.blocking_liquidation_attempt_ids == (
            durable.attempt_id,)
        assert verdict.blocking_client_order_ids == ()
        assert verdict.blocking_cancel_ids == ()
        rt = MutationRuntime(session=resumed)
        try:
            assert rt.mutation_authority is None
            assert rt.mutation_lease_manager is None
            assert rt.liquidation_authorizer is None
        finally:
            rt.close()

    def test_61_an_accepted_trip_alone_still_allows_startup(self, tmp_path):
        s = open_session(tmp_path)
        accept(s.writer)
        s.close()
        resumed = open_session(tmp_path, create=False)
        verdict = classify_replay_eligibility(resumed)
        assert verdict.eligibility is ReplayEligibility.SAFE_TO_MUTATE
        assert verdict.blocking_liquidation_attempt_ids == ()
        rt = MutationRuntime(session=resumed)
        try:
            assert rt.mutation_authority is not None
            assert rt.liquidation_authorizer is not None
        finally:
            rt.close()

    def test_62_a_crash_right_after_prepared_still_blocks(self, tmp_path):
        """
        No permit was consumed and no broker call was made -- the process
        simply ended after the PREPARED. The intent is still outstanding.
        """
        s = open_session(tmp_path)
        trip = accept(s.writer)
        s.writer.append_liquidation_prepared_at_next_seq(prepared_for(trip))
        s.close()             # stands in for the process ending here
        resumed = open_session(tmp_path, create=False)
        try:
            assert classify_replay_eligibility(resumed).eligibility \
                is ReplayEligibility.RECONCILIATION_REQUIRED
        finally:
            resumed.close()

    def test_63_the_gate_reads_the_family_with_no_silent_default(self):
        from core.mutation_journal_session import JournalOrigin, \
            JournalSession

        class NoLiquidationField:
            reconciliation = ()
            cancel_reconciliation = ()

        with tempfile.TemporaryDirectory() as d:
            s = open_session(pathlib.Path(d))
            try:
                forged = JournalSession(s.writer, JournalOrigin.RESUMED,
                                        NoLiquidationField())
                with pytest.raises(AttributeError):
                    classify_replay_eligibility(forged)
            finally:
                s.close()


# ===========================================================================
# 5. Publication faults: durable reservation must never be re-grantable
# ===========================================================================

class _Fault(BaseException):
    """Not an Exception: stands in for an asynchronous interrupt."""


def _fault_after_durable_append(writer):
    """One-shot: run the REAL append helper (write, barrier, sequence
    advance), then raise -- after durability, before publication."""
    real = writer._append_payload_locked

    def wrapped(payload, seq):
        real(payload, seq)
        raise _Fault("after durable append, before publication")
    writer._append_payload_locked = wrapped
    return lambda: writer.__dict__.pop("_append_payload_locked", None)


def _fault_on_assignment(writer, name, *, after):
    """One-shot: raise on the assignment of *name* -- before it happens, or
    just after it completes -- by swapping the writer's class for the test.
    No production hook is involved; the real control flow runs unchanged."""
    base = type(writer)

    class _Faulting(base):
        armed = True

        def __setattr__(self, attr, value):
            if attr == name and type(self).armed:
                type(self).armed = False
                if after:
                    base.__setattr__(self, attr, value)
                raise _Fault("fault on %s (after=%s)" % (name, after))
            base.__setattr__(self, attr, value)

    writer.__class__ = _Faulting

    def disarm():
        writer.__class__ = base
    return disarm


class TestPublicationFaults:

    def _reopen_and_check(self, tmp_path, *, seam):
        """A verified reopen finds exactly one durable attempt, keeps it as
        outstanding intent, refuses another, and blocks startup."""
        resumed = open_session(tmp_path, create=False)
        try:
            attempt = resumed.replay.liquidation_attempt
            assert attempt is not None, seam
            assert resumed.replay.liquidation_reconciliation == (
                attempt.attempt_id,), seam
            assert rows(tmp_path, "liquidation_prepared") == 1, seam
            assert classify_replay_eligibility(resumed).eligibility \
                is ReplayEligibility.RECONCILIATION_REQUIRED, seam
            before = file_bytes(tmp_path)
            with pytest.raises(J.MutationJournalError, match="already"):
                resumed.writer.append_liquidation_prepared_at_next_seq(
                    prepared_for(resumed.writer.accepted_risk_trip,
                                 prepared_at=LATER))
            assert file_bytes(tmp_path) == before, seam
        finally:
            resumed.close()

    def _second_append_refused(self, s, trip, tmp_path, exc):
        before = file_bytes(tmp_path)
        with pytest.raises(exc):
            s.writer.append_liquidation_prepared_at_next_seq(
                prepared_for(trip, prepared_at=LATER))
        assert file_bytes(tmp_path) == before
        assert rows(tmp_path, "liquidation_prepared") == 1

    def test_70_fault_after_durability_before_publication_poisons(
            self, tmp_path):
        s = open_session(tmp_path)
        writer = s.writer
        trip = accept(writer)
        durable_seq = writer.next_seq
        disarm = _fault_after_durable_append(writer)
        with pytest.raises(_Fault, match="before publication"):
            writer.append_liquidation_prepared_at_next_seq(
                prepared_for(trip))
        disarm()
        # The row IS durable and the sequence advanced past it, but it was
        # never published: the writer must not stay usable.
        assert rows(tmp_path, "liquidation_prepared") == 1
        assert writer.next_seq == durable_seq + 1
        assert writer._liquidation_attempt is None
        assert writer.state is J.WriterState.POISONED
        assert s.writer is writer, "the session keeps the same writer"
        self._second_append_refused(s, trip, tmp_path, J.JournalPoisonedError)
        s.close()
        self._reopen_and_check(tmp_path, seam="post-durable")

    def test_71_fault_after_barrier_before_sequence_advance_poisons(
            self, tmp_path):
        """The SHARED helper's own window: bytes durable, `_next_seq` not
        yet advanced. Left READY, the next append would reuse the seq."""
        s = open_session(tmp_path)
        writer = s.writer
        trip = accept(writer)
        durable_seq = writer.next_seq
        disarm = _fault_on_assignment(writer, "_next_seq", after=False)
        with pytest.raises(_Fault):
            writer.append_liquidation_prepared_at_next_seq(
                prepared_for(trip))
        disarm()
        assert rows(tmp_path, "liquidation_prepared") == 1
        assert writer.next_seq == durable_seq, "never advanced"
        assert writer._liquidation_attempt is None
        assert writer.state is J.WriterState.POISONED
        self._second_append_refused(s, trip, tmp_path, J.JournalPoisonedError)
        s.close()
        self._reopen_and_check(tmp_path, seam="pre-seq-advance")

    def test_72_fault_after_publication_retains_the_attempt(self, tmp_path):
        """Published, then interrupted before return: the writer keeps the
        authoritative attempt (option A) and refuses a duplicate."""
        s = open_session(tmp_path)
        writer = s.writer
        trip = accept(writer)
        disarm = _fault_on_assignment(writer, "_liquidation_attempt",
                                      after=True)
        with pytest.raises(_Fault):
            writer.append_liquidation_prepared_at_next_seq(
                prepared_for(trip))
        disarm()
        # R-W1 OD-2: published but never committed -> ARMED, refusing.
        assert writer.state is J.WriterState.ARMED
        assert writer.durability_unresolved
        published = writer.liquidation_attempt
        assert published is not None and published.seq == trip.seq + 1
        self._second_append_refused(s, trip, tmp_path,
                                    J.JournalPoisonedError)
        assert writer.liquidation_attempt is published
        s.close()
        self._reopen_and_check(tmp_path, seam="post-publication")

    def test_73_a_fault_before_any_write_stays_non_poisoning(
            self, tripped, tmp_path, monkeypatch):
        """Inside the helper but before the first byte: nothing is durable,
        so nothing is poisoned and nothing is published."""
        s, trip = tripped
        seq = s.writer.next_seq
        before = file_bytes(tmp_path)

        def refuse(payload):
            raise _Fault("framing refused before any write")
        monkeypatch.setattr(J, "frame_record", refuse)
        with pytest.raises(_Fault):
            s.writer.append_liquidation_prepared_at_next_seq(
                prepared_for(trip))
        monkeypatch.undo()
        assert s.writer.state is J.WriterState.READY
        assert s.writer.next_seq == seq
        assert s.writer.liquidation_attempt is None
        assert file_bytes(tmp_path) == before
        durable = s.writer.append_liquidation_prepared_at_next_seq(
            prepared_for(trip))
        assert durable.seq == seq and rows(tmp_path,
                                           "liquidation_prepared") == 1

    def test_74_the_helper_guard_covers_every_family(self, tmp_path):
        """The shared helper fix is not liquidation-specific: an accepted
        trip interrupted before the sequence advance also poisons."""
        s = open_session(tmp_path)
        writer = s.writer
        disarm = _fault_on_assignment(writer, "_next_seq", after=False)
        with pytest.raises(_Fault):
            accept(writer)
        disarm()
        assert writer.state is J.WriterState.POISONED
        with pytest.raises(J.JournalPoisonedError):
            accept(writer)
        s.close()
        resumed = open_session(tmp_path, create=False)
        try:
            assert resumed.replay.accepted_risk_trip is not None
            assert rows(tmp_path, "risk_trip_accepted") == 1
        finally:
            resumed.close()
