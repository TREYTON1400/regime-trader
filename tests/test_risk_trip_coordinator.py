"""
tests/test_risk_trip_coordinator.py -- circuit-breaker L2-B.

Durable trip acceptance, pinned against real journal files and no network:

  * the `risk_trip_accepted` record: strict validation, exact keys, PAPER
    provenance, and a source-trip key that must be the digest of the facts;
  * the deterministic source-trip key (never `trip_seq`, never `hash()`);
  * the writer and replay refuse a second accepted trip, duplicate or not,
    and an accepted trip is NOT mutation debt;
  * `CircuitBreaker.restore_halted_from_replay` -- a narrow, halted-only
    restore that creates no pending trip;
  * the coordinator's one rule: append durably, THEN consume -- an append
    failure consumes nothing, a consume mismatch never rolls back, duplicate
    and concurrent notifications produce one row and one consume;
  * replay and crash ordering: an accepted record restores HALTED and is
    never re-accepted;
  * dry-run writes nothing durable; the coordinator holds no broker path.
"""
import ast
import datetime as dt
import math
import os
import pathlib
import subprocess
import sys
import tempfile
import threading
import time

import pytest

import core.mutation_journal as J
import core.mutation_journal_record as R
import core.mutation_journal_replay as RP
from core.mutation_journal_session import open_journal_session
from core.mutation_replay_gate import (
    ReplayEligibility,
    classify_replay_eligibility,
)
from core.risk_manager import (
    CircuitBreaker,
    CircuitBreakerStatus,
    TripEvent,
    _HALTED_STATUSES,
)
from core.risk_trip_coordinator import (
    EphemeralTripStore,
    JournalTripStore,
    RiskTripAcceptanceError,
    RiskTripCoordinator,
    RiskTripIntegrityError,
    trip_store_for,
)

REPO = pathlib.Path(__file__).resolve().parent.parent
ACCOUNT = "acct-risk-trip-0001"
OTHER = "acct-risk-trip-9999"
NOW = dt.datetime(2026, 9, 23, 14, 0, tzinfo=dt.timezone.utc)
RISK_CFG = {"risk": {"daily_dd_reduce": 0.02, "daily_dd_halt": 0.03,
                     "weekly_dd_reduce": 0.05, "weekly_dd_halt": 0.07,
                     "max_dd_from_peak": 0.10}}
PAPER = J.JournalMode.PAPER
Status = R.RiskTripStatus


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    import socket

    def _boom(*a, **k):
        raise AssertionError("network access attempted")
    monkeypatch.setattr(socket, "create_connection", _boom)


def fp(account=ACCOUNT, mode=PAPER):
    return J.account_fingerprint(mode, account)


def facts(**over):
    base = dict(account_fingerprint=fp(), mode=PAPER,
                status=Status.HALTED_DAILY, daily_dd=-0.04, weekly_dd=0.0,
                peak_dd=-0.035, trip_at=1790000000.25)
    base.update(over)
    return base


def trip_record(seq=R.SEQ_UNASSIGNED, trip_seq=1, **over):
    f = facts(**over)
    return R.RiskTripAcceptedRecord(
        journal_schema=R.JOURNAL_SCHEMA,
        source_trip_key=J.risk_trip_source_key(**f),
        status=f["status"], daily_dd=f["daily_dd"],
        weekly_dd=f["weekly_dd"], peak_dd=f["peak_dd"],
        trip_at=f["trip_at"], trip_seq=trip_seq,
        account_fingerprint=f["account_fingerprint"], mode=f["mode"],
        accepted_at=NOW, seq=seq)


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


def journal_path(tmp_path):
    return os.path.join(str(tmp_path), "mj", "paper", "journal.jsonl")


def session(tmp_path, create=True):
    return open_journal_session(
        mode=PAPER, account_id=ACCOUNT, base=str(tmp_path),
        path=journal_path(tmp_path), allow_create=create)


def accepted_rows(tmp_path):
    return pathlib.Path(journal_path(tmp_path)).read_text().count(
        '"record_type":"risk_trip_accepted"')


def breaker(tmp_path):
    return CircuitBreaker(RISK_CFG, lock_file_path=str(tmp_path / "lock"))


def tripped(tmp_path):
    cb = breaker(tmp_path)
    assert cb.evaluate(-0.04, 0.0, -0.035) is CircuitBreakerStatus.HALTED_DAILY
    assert cb.peek_trip() is not None
    return cb


class Events:
    def __init__(self):
        self.log = []


class SpyBreaker(CircuitBreaker):
    """The real breaker, logging consumes into a shared event log."""

    def __init__(self, *a, events=None, consume_returns=None, **k):
        super().__init__(*a, **k)
        self.events = events if events is not None else Events()
        self.consumes = 0
        self._override = consume_returns

    def consume_trip(self):
        self.consumes += 1
        self.events.log.append("consume")
        real = super().consume_trip()
        if self._override is not None:
            return self._override(real)
        return real


class SpyStore:
    """Wraps a real store, logging appends; can be told to fail or stall."""

    def __init__(self, inner, events, *, fail=None, stall=0.0):
        self.inner = inner
        self.events = events
        self.fail = fail
        self.stall = stall
        self.appends = 0

    @property
    def fingerprint(self):
        return self.inner.fingerprint

    @property
    def mode(self):
        return self.inner.mode

    @property
    def accepted(self):
        return self.inner.accepted

    def append(self, record):
        self.events.log.append("append")
        self.appends += 1
        if self.stall:
            time.sleep(self.stall)
        if self.fail is not None:
            raise self.fail
        return self.inner.append(record)


def ephemeral():
    return EphemeralTripStore(fingerprint=fp(), mode=PAPER)


# ---------------------------------------------------------------------------
# The record
# ---------------------------------------------------------------------------

class TestRecord:

    def test_round_trip(self):
        r = trip_record(seq=2)
        assert R.deserialize_risk_trip_accepted(
            R.serialize_risk_trip_accepted(r)) == r

    def test_keys_are_exact(self):
        p = R.serialize_risk_trip_accepted(trip_record(seq=2))
        assert set(p) == R.RISK_TRIP_ACCEPTED_KEYS
        for k in sorted(R.RISK_TRIP_ACCEPTED_KEYS - {"record_type"}):
            missing = dict(p)
            del missing[k]
            with pytest.raises(R.JournalRecordError):
                R.deserialize_risk_trip_accepted(missing)
        with pytest.raises(R.JournalRecordError):
            R.deserialize_risk_trip_accepted({**p, "broker_order_id": "x"})

    def test_no_broker_or_liquidation_field(self):
        for k in R.RISK_TRIP_ACCEPTED_KEYS:
            assert not any(w in k for w in ("order", "broker", "permit",
                                            "liquidat", "response"))

    @pytest.mark.parametrize("bad", ["clear", "reduced_daily",
                                     "reduced_weekly", "halted", "HALTED_DAILY",
                                     "", None, 1])
    def test_only_halted_statuses(self, bad):
        p = R.serialize_risk_trip_accepted(trip_record(seq=2))
        with pytest.raises(R.JournalRecordError):
            R.deserialize_risk_trip_accepted({**p, "status": bad})

    def test_status_values_mirror_the_breaker(self):
        assert {s.value for s in Status} == {
            s.value for s in _HALTED_STATUSES}

    @pytest.mark.parametrize("field", ["daily_dd", "weekly_dd", "peak_dd"])
    @pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf, 0.01,
                                     -1.0, -1.5, True, "0.0", None])
    def test_drawdowns_finite_and_in_domain(self, field, bad):
        p = R.serialize_risk_trip_accepted(trip_record(seq=2))
        with pytest.raises(R.JournalRecordError):
            R.deserialize_risk_trip_accepted({**p, field: bad})

    @pytest.mark.parametrize("bad", ["", "ab" * 31, "AB" * 32, "g" * 64,
                                     "0" * 63, 7, None])
    def test_key_shape(self, bad):
        p = R.serialize_risk_trip_accepted(trip_record(seq=2))
        with pytest.raises(R.JournalRecordError):
            R.deserialize_risk_trip_accepted({**p, "source_trip_key": bad})

    @pytest.mark.parametrize("bad", [0.0, -1.0, math.nan, math.inf, 5, True,
                                     "1.0"])
    def test_trip_time(self, bad):
        p = R.serialize_risk_trip_accepted(trip_record(seq=2))
        with pytest.raises(R.JournalRecordError):
            R.deserialize_risk_trip_accepted({**p, "trip_at": bad})

    @pytest.mark.parametrize("bad", [0, -1, True, 1.5, None])
    def test_trip_seq_shape(self, bad):
        p = R.serialize_risk_trip_accepted(trip_record(seq=2))
        with pytest.raises(R.JournalRecordError):
            R.deserialize_risk_trip_accepted({**p, "trip_seq": bad})

    @pytest.mark.parametrize("bad", ["live", "PAPER", "", None, True])
    def test_paper_only_and_exact_mode(self, bad):
        p = R.serialize_risk_trip_accepted(trip_record(seq=2))
        with pytest.raises(R.JournalRecordError):
            R.deserialize_risk_trip_accepted({**p, "mode": bad})

    def test_live_record_cannot_be_built(self):
        with pytest.raises(R.JournalRecordError):
            R.serialize_risk_trip_accepted(trip_record(
                seq=2, mode=J.JournalMode.LIVE,
                account_fingerprint=fp(mode=J.JournalMode.LIVE)))

    def test_raw_account_id_refused(self):
        p = R.serialize_risk_trip_accepted(trip_record(seq=2))
        with pytest.raises(R.JournalRecordError):
            R.deserialize_risk_trip_accepted(
                {**p, "account_fingerprint": ACCOUNT})

    def test_key_must_be_the_digest_of_the_facts(self):
        good = trip_record(seq=2)
        forged = good._replace(source_trip_key="a" * 64)
        R.serialize_risk_trip_accepted(forged)        # shape alone passes
        with pytest.raises(J.MutationJournalError):
            J.require_risk_trip_key_matches(forged)
        moved = good._replace(daily_dd=-0.05)         # facts edited, key kept
        with pytest.raises(J.MutationJournalError):
            J.require_risk_trip_key_matches(moved)
        J.require_risk_trip_key_matches(good)


# ---------------------------------------------------------------------------
# The source trip key
# ---------------------------------------------------------------------------

class TestSourceTripKey:

    def test_deterministic_and_64_hex(self):
        k = J.risk_trip_source_key(**facts())
        assert k == J.risk_trip_source_key(**facts())
        assert len(k) == 64 and all(c in "0123456789abcdef" for c in k)

    def test_stable_across_processes_and_hash_seeds(self):
        code = ("import core.mutation_journal as J, core.mutation_journal_record "
                "as R; print(J.risk_trip_source_key(account_fingerprint="
                f"{fp()!r}, mode=J.JournalMode.PAPER, "
                "status=R.RiskTripStatus.HALTED_DAILY, daily_dd=-0.04, "
                "weekly_dd=0.0, peak_dd=-0.035, trip_at=1790000000.25))")
        outs = set()
        for seed in ("0", "1", "12345"):
            env = dict(os.environ, PYTHONHASHSEED=seed,
                       PYTHONDONTWRITEBYTECODE="1")
            r = subprocess.run([sys.executable, "-W", "ignore", "-c", code],
                               cwd=str(REPO), env=env, capture_output=True,
                               text=True, check=True)
            outs.add(r.stdout.strip().splitlines()[-1])
        assert outs == {J.risk_trip_source_key(**facts())}

    @pytest.mark.parametrize("change", [
        {"status": Status.HALTED_WEEKLY},
        {"status": Status.HALTED_PEAK},
        {"trip_at": 1790000000.5},
        {"daily_dd": -0.0400000001},
        {"weekly_dd": -0.01},
        {"peak_dd": -0.036},
        {"account_fingerprint": fp(OTHER)},
        {"mode": J.JournalMode.LIVE},
    ])
    def test_every_identity_fact_changes_the_key(self, change):
        assert J.risk_trip_source_key(**facts(**change)) != \
            J.risk_trip_source_key(**facts())

    def test_trip_seq_is_not_identity(self, tmp_path):
        cb = breaker(tmp_path)
        coord = RiskTripCoordinator(circuit_breaker=cb, store=ephemeral(),
                                    clock=lambda: NOW)
        a = TripEvent(trip_seq=1, status=CircuitBreakerStatus.HALTED_DAILY,
                      daily_dd=-0.04, weekly_dd=0.0, peak_dd=-0.035,
                      at=1790000000.25)
        ra = coord._record_for(a)
        rb = coord._record_for(a._replace(trip_seq=7))
        assert ra.source_trip_key == rb.source_trip_key
        assert (ra.trip_seq, rb.trip_seq) == (1, 7)
        assert ra.source_trip_key == J.risk_trip_source_key(**facts())

    def test_no_python_hash_or_randomness_in_the_derivation(self):
        for module in ("mutation_journal.py", "mutation_journal_record.py",
                       "risk_trip_coordinator.py"):
            tree = ast.parse((REPO / "core" / module).read_text())
            names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
            assert "hash" not in names, module
            imports = {a.name for n in ast.walk(tree)
                       if isinstance(n, (ast.Import, ast.ImportFrom))
                       for a in n.names}
            assert not imports & {"random", "secrets", "uuid4"}, module


# ---------------------------------------------------------------------------
# Writer and replay
# ---------------------------------------------------------------------------

class TestWriterAndReplay:

    def test_append_round_trips_through_replay(self, tmp_path):
        s = session(tmp_path)
        try:
            seq = s.writer.next_seq
            durable = s.writer.append_risk_trip_accepted_at_next_seq(
                trip_record())
            assert durable.seq == seq and s.writer.next_seq == seq + 1
        finally:
            s.close()
        s2 = session(tmp_path, create=False)
        try:
            assert s2.replay.accepted_risk_trip == durable
            assert s2.replay.next_seq == seq + 1
        finally:
            s2.close()

    def test_writer_refuses_duplicate_and_conflicting(self, tmp_path):
        s = session(tmp_path)
        try:
            s.writer.append_risk_trip_accepted_at_next_seq(trip_record())
            before = s.writer.next_seq
            with pytest.raises(J.MutationJournalError, match="duplicate"):
                s.writer.append_risk_trip_accepted_at_next_seq(trip_record())
            with pytest.raises(J.MutationJournalError, match="different"):
                s.writer.append_risk_trip_accepted_at_next_seq(
                    trip_record(trip_at=1790000099.0))
            assert s.writer.next_seq == before
            assert s.writer.state is J.WriterState.READY
        finally:
            s.close()
        assert accepted_rows(tmp_path) == 1

    def test_resumed_writer_knows_the_accepted_trip(self, tmp_path):
        s = session(tmp_path)
        s.writer.append_risk_trip_accepted_at_next_seq(trip_record())
        s.close()
        s2 = session(tmp_path, create=False)
        try:
            with pytest.raises(J.MutationJournalError):
                s2.writer.append_risk_trip_accepted_at_next_seq(
                    trip_record(trip_at=1790000099.0))
        finally:
            s2.close()

    def test_writer_refuses_foreign_account_and_forged_key(self, tmp_path):
        s = session(tmp_path)
        try:
            with pytest.raises(J.MutationJournalError):
                s.writer.append_risk_trip_accepted_at_next_seq(
                    trip_record(account_fingerprint=fp(OTHER)))
            with pytest.raises(J.MutationJournalError):
                s.writer.append_risk_trip_accepted_at_next_seq(
                    trip_record()._replace(source_trip_key="b" * 64))
        finally:
            s.close()
        assert accepted_rows(tmp_path) == 0

    def test_replay_refuses_a_second_accepted_trip(self):
        one = R.serialize_risk_trip_accepted(trip_record(seq=2))
        dup = R.serialize_risk_trip_accepted(trip_record(seq=3))
        other = R.serialize_risk_trip_accepted(
            trip_record(seq=3, trip_at=1790000099.0))
        with pytest.raises(RP.JournalIntegrityError, match="duplicate"):
            replay([header(), one, dup])
        with pytest.raises(RP.JournalIntegrityError, match="different"):
            replay([header(), one, other])

    def test_replay_refuses_foreign_account(self):
        foreign = R.serialize_risk_trip_accepted(
            trip_record(seq=2, account_fingerprint=fp(OTHER)))
        with pytest.raises(RP.JournalIntegrityError, match="fingerprint"):
            replay([header(), foreign])

    def test_replay_refuses_a_forged_key(self):
        forged = R.serialize_risk_trip_accepted(
            trip_record(seq=2)._replace(source_trip_key="c" * 64))
        with pytest.raises(RP.JournalIntegrityError, match="digest"):
            replay([header(), forged])

    def test_accepted_trip_is_not_mutation_debt(self, tmp_path):
        res = replay([header(),
                      R.serialize_risk_trip_accepted(trip_record(seq=2))])
        assert res.accepted_risk_trip is not None
        assert res.reconciliation == () and res.cancel_reconciliation == ()
        assert res.mutation_reconciliation_required is False
        s = session(tmp_path)
        s.writer.append_risk_trip_accepted_at_next_seq(trip_record())
        s.close()
        s2 = session(tmp_path, create=False)
        try:
            assert classify_replay_eligibility(s2).eligibility is \
                ReplayEligibility.SAFE_TO_MUTATE
        finally:
            s2.close()

    def test_baselines_and_sequence_unaffected(self, tmp_path):
        s = session(tmp_path)
        try:
            b = s.writer.append_risk_baseline_at_next_seq(R.RiskBaselineRecord(
                journal_schema=R.JOURNAL_SCHEMA,
                kind=R.RiskBaselineKind.SESSION_START,
                origin=R.RiskBaselineOrigin.INITIAL,
                session=dt.date(2026, 9, 23), week="2026-W39", equity=100.0,
                account_fingerprint=fp(), mode=PAPER, observed_at=NOW,
                seq=R.SEQ_UNASSIGNED))
            t = s.writer.append_risk_trip_accepted_at_next_seq(trip_record())
            assert t.seq == b.seq + 1
        finally:
            s.close()
        s2 = session(tmp_path, create=False)
        try:
            assert s2.replay.risk_baselines.session_start == b
            assert s2.replay.accepted_risk_trip == t
            assert s2.replay.intents == {} and s2.replay.cancel_states == {}
        finally:
            s2.close()

    def test_journal_without_trip_replays_none(self):
        assert replay([header()]).accepted_risk_trip is None


# ---------------------------------------------------------------------------
# CircuitBreaker restore
# ---------------------------------------------------------------------------

class TestRestoreHalted:

    @pytest.mark.parametrize("status", sorted(_HALTED_STATUSES,
                                              key=lambda s: s.value))
    def test_halted_statuses_restore_without_a_trip(self, tmp_path, status):
        cb = breaker(tmp_path)
        cb.restore_halted_from_replay(status)
        assert cb.status is status and cb.is_halted()
        assert cb.peek_trip() is None and cb._trip_count == 0
        cb.evaluate(-0.2, -0.2, -0.2)            # further halted evaluation
        assert cb.peek_trip() is None and cb._trip_count == 0
        assert cb.is_halted()

    @pytest.mark.parametrize("bad", [CircuitBreakerStatus.CLEAR,
                                     CircuitBreakerStatus.REDUCED_DAILY,
                                     CircuitBreakerStatus.REDUCED_WEEKLY,
                                     "halted_daily", None, Status.HALTED_DAILY])
    def test_non_halted_refused(self, tmp_path, bad):
        cb = breaker(tmp_path)
        with pytest.raises(ValueError):
            cb.restore_halted_from_replay(bad)
        assert cb.status is CircuitBreakerStatus.CLEAR

    def test_idempotent_and_conflict_fails_closed(self, tmp_path):
        cb = breaker(tmp_path)
        cb.restore_halted_from_replay(CircuitBreakerStatus.HALTED_WEEKLY)
        cb.restore_halted_from_replay(CircuitBreakerStatus.HALTED_WEEKLY)
        with pytest.raises(ValueError):
            cb.restore_halted_from_replay(CircuitBreakerStatus.HALTED_DAILY)
        assert cb.status is CircuitBreakerStatus.HALTED_WEEKLY

    def test_never_over_a_pending_trip(self, tmp_path):
        cb = breaker(tmp_path)
        cb.evaluate(-0.025, 0.0, 0.0)            # REDUCED_DAILY, no trip
        cb._pending_trip = TripEvent(1, CircuitBreakerStatus.HALTED_DAILY,
                                     -0.04, 0.0, 0.0, 1.0)
        with pytest.raises(ValueError):
            cb.restore_halted_from_replay(CircuitBreakerStatus.HALTED_DAILY)

    def test_no_general_setter_and_no_clear(self):
        names = {n for n in dir(CircuitBreaker) if not n.startswith("_")}
        assert "restore_halted_from_replay" in names
        assert not names & {"set_status", "clear_halt", "rearm", "re_arm",
                            "restore", "restore_status"}


# ---------------------------------------------------------------------------
# The coordinator
# ---------------------------------------------------------------------------

class TestCoordinator:

    def _parts(self, tmp_path, *, store=None, **bk):
        ev = Events()
        cb = SpyBreaker(RISK_CFG, lock_file_path=str(tmp_path / "lock"),
                        events=ev, **bk)
        spy = SpyStore(store if store is not None else ephemeral(), ev)
        return cb, spy, ev, RiskTripCoordinator(circuit_breaker=cb,
                                                store=spy, clock=lambda: NOW)

    def test_a_no_pending_trip(self, tmp_path):
        cb, spy, ev, coord = self._parts(tmp_path)
        assert coord.accept_pending_trip() is None          # CLEAR
        cb.evaluate(-0.025, 0.0, 0.0)                         # REDUCED
        assert coord.accept_pending_trip() is None
        assert ev.log == [] and coord.accepted_trip is None

    def test_b_c_append_once_then_consume_once(self, tmp_path):
        cb, spy, ev, coord = self._parts(tmp_path)
        cb.evaluate(-0.04, 0.0, -0.035)
        pending = cb.peek_trip()
        assert coord.accept_pending_trip() is pending
        assert ev.log == ["append", "consume"], "append BEFORE consume"
        assert coord.accepted_trip.source_trip_key == \
            J.risk_trip_source_key(**facts(trip_at=pending.at))
        assert cb.peek_trip() is None and cb.is_halted()

    def test_d_append_failure_consumes_nothing(self, tmp_path):
        cb, spy, ev, coord = self._parts(tmp_path)
        spy.fail = OSError("disk")
        cb.evaluate(-0.04, 0.0, -0.035)
        pending = cb.peek_trip()
        with pytest.raises(RiskTripAcceptanceError) as info:
            coord.accept_pending_trip()
        assert isinstance(info.value.__cause__, OSError)
        assert ev.log == ["append"] and cb.consumes == 0
        assert cb.peek_trip() is pending and cb.is_halted()
        assert coord.accepted_trip is None and spy.inner.accepted is None
        spy.fail = None                                      # recoverable
        assert coord.accept_pending_trip() is pending
        assert ev.log == ["append", "append", "consume"]

    def test_d_real_writer_failure_consumes_nothing(self, tmp_path):
        s = session(tmp_path)
        try:
            cb = tripped(tmp_path)
            pending = cb.peek_trip()
            s.writer.close()                     # every append now refuses
            coord = RiskTripCoordinator(
                circuit_breaker=cb,
                store=JournalTripStore(writer=s.writer, replayed=None))
            with pytest.raises(RiskTripAcceptanceError):
                coord.accept_pending_trip()
            assert cb.peek_trip() is pending and cb.is_halted()
        finally:
            s.close()

    def test_e_duplicate_notification_one_row(self, tmp_path):
        s = session(tmp_path)
        try:
            cb = tripped(tmp_path)
            coord = RiskTripCoordinator(circuit_breaker=cb,
                                        store=trip_store_for(s, dry_run=False))
            first = coord.accept_pending_trip()
            assert first is not None
            for _ in range(5):
                assert coord.accept_pending_trip() is None
        finally:
            s.close()
        assert accepted_rows(tmp_path) == 1

    def test_f_concurrent_notifications_one_row_one_consume(self, tmp_path):
        cb, spy, ev, coord = self._parts(tmp_path)
        spy.stall = 0.05
        cb.evaluate(-0.04, 0.0, -0.035)
        gate = threading.Barrier(8)
        results = []

        def go():
            gate.wait()
            results.append(coord.accept_pending_trip())

        threads = [threading.Thread(target=go) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(10)
        assert spy.appends == 1 and cb.consumes == 1
        assert sum(r is not None for r in results) == 1

    @pytest.mark.parametrize("consume_returns", [
        lambda real: None,
        lambda real: real._replace(trip_seq=real.trip_seq + 1),
    ])
    def test_g_consume_mismatch_keeps_the_durable_record(self, tmp_path,
                                                         consume_returns):
        s = session(tmp_path)
        try:
            ev = Events()
            cb = SpyBreaker(RISK_CFG, lock_file_path=str(tmp_path / "lock"),
                            events=ev, consume_returns=consume_returns)
            cb.evaluate(-0.04, 0.0, -0.035)
            coord = RiskTripCoordinator(circuit_breaker=cb,
                                        store=trip_store_for(s, dry_run=False))
            with pytest.raises(RiskTripIntegrityError):
                coord.accept_pending_trip()
            assert coord.accepted_trip is not None
            assert coord.accept_pending_trip() is None      # never twice
        finally:
            s.close()
        assert accepted_rows(tmp_path) == 1
        s2 = session(tmp_path, create=False)
        try:
            assert s2.replay.accepted_risk_trip is not None
        finally:
            s2.close()

    def test_h_replayed_trip_restores_halt_and_is_never_reaccepted(
            self, tmp_path):
        s = session(tmp_path)
        cb1 = tripped(tmp_path)
        RiskTripCoordinator(circuit_breaker=cb1,
                            store=trip_store_for(s, dry_run=False)
                            ).accept_pending_trip()
        s.close()
        s2 = session(tmp_path, create=False)
        try:
            ev = Events()
            cb2 = SpyBreaker(RISK_CFG, lock_file_path=str(tmp_path / "l2"),
                             events=ev)
            spy = SpyStore(trip_store_for(s2, dry_run=False), ev)
            coord = RiskTripCoordinator(circuit_breaker=cb2, store=spy)
            assert coord.accepted_trip == s2.replay.accepted_risk_trip
            assert coord.restore_durable_halt() is True
            assert cb2.status is CircuitBreakerStatus.HALTED_DAILY
            assert cb2.peek_trip() is None, "no phantom pending trip"
            cb2.evaluate(-0.05, 0.0, -0.05)               # still halted
            assert coord.accept_pending_trip() is None
            assert ev.log == [], "no append, no consume"
        finally:
            s2.close()
        assert accepted_rows(tmp_path) == 1

    def test_existing_acceptance_blocks_a_second_even_with_pending(
            self, tmp_path):
        """
        An existing durable acceptance is authoritative: even if a new trip
        is pending (here the replayed halt was deliberately NOT restored),
        nothing is appended and nothing is consumed.
        """
        ev = Events()
        cb = SpyBreaker(RISK_CFG, lock_file_path=str(tmp_path / "lock"),
                        events=ev)
        seeded = EphemeralTripStore(fingerprint=fp(), mode=PAPER,
                                    seed=trip_record(seq=2))
        spy = SpyStore(seeded, ev)
        coord = RiskTripCoordinator(circuit_breaker=cb, store=spy)
        cb.evaluate(-0.04, 0.0, -0.035)
        pending = cb.peek_trip()
        assert pending is not None
        assert coord.accept_pending_trip() is None
        assert ev.log == [] and cb.peek_trip() is pending

    def test_restore_without_accepted_is_a_noop(self, tmp_path):
        cb = breaker(tmp_path)
        coord = RiskTripCoordinator(circuit_breaker=cb, store=ephemeral())
        assert coord.restore_durable_halt() is False
        assert cb.status is CircuitBreakerStatus.CLEAR

    def test_no_clear_or_rearm_operation(self):
        public = {n for n in dir(RiskTripCoordinator) if not n.startswith("_")}
        assert public == {"accept_pending_trip", "restore_durable_halt",
                          "accepted_trip"}


# ---------------------------------------------------------------------------
# Crash ordering, modelled at state level
# ---------------------------------------------------------------------------

class TestCrashOrdering:

    def _reopen(self, tmp_path):
        s = session(tmp_path, create=False)
        cb = breaker(tmp_path)
        coord = RiskTripCoordinator(circuit_breaker=cb,
                                    store=trip_store_for(s, dry_run=False))
        return s, cb, coord

    def test_a_crash_before_append_leaves_nothing_durable(self, tmp_path):
        s = session(tmp_path)
        cb = tripped(tmp_path)                     # pending, never accepted
        s.close()
        s2, cb2, coord = self._reopen(tmp_path)
        try:
            assert s2.replay.accepted_risk_trip is None
            assert coord.restore_durable_halt() is False
        finally:
            s2.close()

    def test_b_crash_after_append_before_consume(self, tmp_path):
        s = session(tmp_path)
        cb = tripped(tmp_path)
        coord = RiskTripCoordinator(circuit_breaker=cb,
                                    store=trip_store_for(s, dry_run=False))
        coord._store.append(coord._record_for(cb.peek_trip()))   # no consume
        assert cb.peek_trip() is not None
        s.close()
        self._assert_durably_halted(tmp_path)

    def test_c_crash_after_append_and_consume(self, tmp_path):
        s = session(tmp_path)
        cb = tripped(tmp_path)
        RiskTripCoordinator(circuit_breaker=cb,
                            store=trip_store_for(s, dry_run=False)
                            ).accept_pending_trip()
        s.close()
        self._assert_durably_halted(tmp_path)

    def _assert_durably_halted(self, tmp_path):
        s2, cb2, coord = self._reopen(tmp_path)
        try:
            assert s2.replay.accepted_risk_trip is not None
            assert coord.restore_durable_halt() is True
            assert cb2.is_halted() and cb2.peek_trip() is None
            assert coord.accept_pending_trip() is None
        finally:
            s2.close()
        assert accepted_rows(tmp_path) == 1


# ---------------------------------------------------------------------------
# Dry run and provenance
# ---------------------------------------------------------------------------

class TestDryRunAndProvenance:

    def test_dry_run_accepts_in_memory_only(self, tmp_path):
        s = session(tmp_path)
        try:
            seq = s.writer.next_seq
            store = trip_store_for(s, dry_run=True)
            assert isinstance(store, EphemeralTripStore)
            cb = tripped(tmp_path)
            coord = RiskTripCoordinator(circuit_breaker=cb, store=store)
            assert coord.accept_pending_trip() is not None
            assert coord.accepted_trip is not None
            assert s.writer.next_seq == seq, "the writer was never used"
        finally:
            s.close()
        assert accepted_rows(tmp_path) == 0
        s2 = session(tmp_path, create=False)
        try:
            assert s2.replay.accepted_risk_trip is None
        finally:
            s2.close()

    def test_dry_run_honours_a_durable_halt(self, tmp_path):
        s = session(tmp_path)
        s.writer.append_risk_trip_accepted_at_next_seq(trip_record())
        s.close()
        s2 = session(tmp_path, create=False)
        try:
            cb = breaker(tmp_path)
            coord = RiskTripCoordinator(circuit_breaker=cb,
                                        store=trip_store_for(s2, dry_run=True))
            assert coord.restore_durable_halt() is True and cb.is_halted()
        finally:
            s2.close()

    def test_ephemeral_store_enforces_provenance_and_successor(self):
        store = ephemeral()
        with pytest.raises(RiskTripAcceptanceError):
            store.append(trip_record(account_fingerprint=fp(OTHER)))
        store.append(trip_record())
        with pytest.raises(RiskTripAcceptanceError):
            store.append(trip_record(trip_at=1790000099.0))

    def test_journal_store_uses_the_session_writer_identity(self, tmp_path):
        s = session(tmp_path)
        try:
            store = trip_store_for(s, dry_run=False)
            assert isinstance(store, JournalTripStore)
            assert store._writer is s.writer
            assert store.fingerprint == s.writer.fingerprint
            assert store.mode is s.writer.mode is PAPER
        finally:
            s.close()


# ---------------------------------------------------------------------------
# Broker firewall and lease non-use
# ---------------------------------------------------------------------------

FORBIDDEN = {
    "AlpacaClient", "TradingClient", "OrderExecutor", "MutationLeaseManager",
    "MutationAuthority", "LiquidationCapability", "LiquidationPermit",
    "submit_order", "cancel_order", "cancel_order_by_id", "cancel_orders",
    "cancel_all_orders", "close_position", "close_all_positions",
    "liquidate_all", "_mutate_once", "_with_retry", "acquire", "revoke",
    "submit_market_order", "submit_limit_order",
}


class TestFirewall:

    def _tree(self):
        return ast.parse((REPO / "core" / "risk_trip_coordinator.py")
                         .read_text())

    def test_no_broker_lease_or_authority_name(self):
        tree = self._tree()
        names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
        attrs = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
        assert not (names | attrs) & FORBIDDEN, (names | attrs) & FORBIDDEN

    def test_imports_stay_inside_the_journal_and_risk_layers(self):
        mods = set()
        for n in ast.walk(self._tree()):
            if isinstance(n, ast.ImportFrom):
                mods.add(n.module)
            elif isinstance(n, ast.Import):
                mods.update(a.name for a in n.names)
        assert mods == {"__future__", "datetime", "threading", "typing",
                        "core.mutation_journal", "core.mutation_journal_record",
                        "core.risk_manager"}, mods

    def test_instance_state_is_breaker_store_clock_lock_only(self, tmp_path):
        coord = RiskTripCoordinator(circuit_breaker=breaker(tmp_path),
                                    store=ephemeral())
        assert set(vars(coord)) == {"_breaker", "_store", "_clock", "_lock",
                                    "_accepted"}

    def test_positive_control_detects_a_broker_name(self):
        tree = ast.parse("def f(x):\n    x.close_all_positions()\n")
        attrs = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
        assert attrs & FORBIDDEN


# ---------------------------------------------------------------------------
# Provenance and coordinator preconditions (L2-B test hardening)
# ---------------------------------------------------------------------------

LIVE = J.JournalMode.LIVE


def _live_header_journal(record_payload, account=ACCOUNT):
    """A journal whose header is LIVE, holding *record_payload*."""
    live_header = {"journal_schema": 1, "id_schema": R.CLIENT_ORDER_ID_SCHEMA,
                   "record_type": "header", "mode": "live",
                   "account_fingerprint": fp(account, LIVE),
                   "seq": J.HEADER_SEQ}
    return build([live_header, record_payload])


class TestP54ReplayModeProvenance:

    def test_paper_trip_in_a_live_journal_fails_closed(self, tmp_path):
        # Otherwise valid: correct key for its own facts, and the SAME account
        # fingerprint as the LIVE header -- so only the mode disagrees.
        record = trip_record(seq=2, account_fingerprint=fp(mode=LIVE))
        J.require_risk_trip_key_matches(record)
        payload = R.serialize_risk_trip_accepted(record)
        path = _live_header_journal(payload)
        with pytest.raises(RP.JournalIntegrityError) as info:
            RP.resume_journal(path=path, mode=LIVE, account_id=ACCOUNT)
        message = str(info.value)
        assert "claims mode 'paper'" in message and "header is 'live'" in message
        assert "fingerprint" not in message and "digest" not in message
        # No result is produced, so there is nothing to restore a halt from.
        assert not hasattr(info.value, "verified") or \
            getattr(info.value, "verified", None) is None
        cb = breaker(tmp_path)
        assert cb.status is CircuitBreakerStatus.CLEAR

    def test_positive_control_same_record_shape_in_a_paper_journal(self):
        res = replay([header(),
                      R.serialize_risk_trip_accepted(trip_record(seq=2))])
        assert res.accepted_risk_trip is not None


class _SplitProvenanceStore:
    """
    Builds records as PAPER, but appends into an ephemeral store bound to
    LIVE. Models a dry-run store whose journal provenance is not PAPER.
    """

    def __init__(self, inner, events):
        self.inner = inner
        self.events = events
        self.fingerprint = inner.fingerprint
        self.mode = PAPER

    @property
    def accepted(self):
        return self.inner.accepted

    def append(self, record):
        self.events.log.append("append")
        return self.inner.append(record)


class TestP52DryRunStoreModeProvenance:

    def test_live_bound_store_refuses_a_paper_record(self):
        store = EphemeralTripStore(fingerprint=fp(mode=LIVE), mode=LIVE)
        record = trip_record(account_fingerprint=fp(mode=LIVE))
        assert record.mode is PAPER and bool(record.mode) and bool(LIVE)
        with pytest.raises(RiskTripAcceptanceError, match="provenance"):
            store.append(record)
        assert store.accepted is None

    def test_refusal_is_the_exact_mode_not_the_fingerprint(self):
        record = trip_record(account_fingerprint=fp(mode=LIVE))
        same_mode = EphemeralTripStore(fingerprint=fp(mode=LIVE), mode=PAPER)
        assert same_mode.append(record).seq == 1      # only mode differed

    def test_through_the_coordinator_nothing_is_consumed(self, tmp_path):
        ev = Events()
        cb = SpyBreaker(RISK_CFG, lock_file_path=str(tmp_path / "lock"),
                        events=ev)
        inner = EphemeralTripStore(fingerprint=fp(mode=LIVE), mode=LIVE)
        coord = RiskTripCoordinator(circuit_breaker=cb,
                                    store=_SplitProvenanceStore(inner, ev),
                                    clock=lambda: NOW)
        cb.evaluate(-0.04, 0.0, -0.035)
        pending = cb.peek_trip()
        with pytest.raises(RiskTripAcceptanceError):
            coord.accept_pending_trip()
        assert ev.log == ["append"] and cb.consumes == 0
        assert cb.peek_trip() is pending and cb.is_halted()
        assert inner.accepted is None and coord.accepted_trip is None


class TestC34BreakerMustStillBeHalted:

    def test_pending_trip_alone_is_not_enough(self, tmp_path):
        ev = Events()
        cb = SpyBreaker(RISK_CFG, lock_file_path=str(tmp_path / "lock"),
                        events=ev)
        spy = SpyStore(ephemeral(), ev)
        coord = RiskTripCoordinator(circuit_breaker=cb, store=spy)
        cb.evaluate(-0.04, 0.0, -0.035)
        pending = cb.peek_trip()
        assert pending is not None
        cb.reset_daily()                          # existing reset semantics
        assert cb.status is CircuitBreakerStatus.CLEAR and not cb.is_halted()
        assert cb.peek_trip() is pending, "reset leaves the latch alone"
        assert coord.accept_pending_trip() is None
        assert ev.log == [] and spy.appends == 0 and cb.consumes == 0
        assert cb.peek_trip() is pending
        assert coord.accepted_trip is None


class TestC30HaltedWithNoPendingTrip:

    def test_returns_none_without_building_appending_or_consuming(
            self, tmp_path):
        ev = Events()
        cb = SpyBreaker(RISK_CFG, lock_file_path=str(tmp_path / "lock"),
                        events=ev)
        cb.restore_halted_from_replay(CircuitBreakerStatus.HALTED_DAILY)
        assert cb.is_halted() and cb.peek_trip() is None
        spy = SpyStore(ephemeral(), ev)
        coord = RiskTripCoordinator(circuit_breaker=cb, store=spy)
        built = []
        real = coord._record_for
        coord._record_for = lambda trip: (built.append(trip), real(trip))[1]
        assert coord.accept_pending_trip() is None
        assert built == [], "no record is built for a missing trip"
        assert ev.log == [] and spy.appends == 0 and cb.consumes == 0
        assert coord.accepted_trip is None and cb.is_halted()


# ---------------------------------------------------------------------------
# Fresh-review hardening: exact halt status, and accepted-state publication
# ---------------------------------------------------------------------------

_EXACT = [(Status.HALTED_DAILY, CircuitBreakerStatus.HALTED_DAILY),
          (Status.HALTED_WEEKLY, CircuitBreakerStatus.HALTED_WEEKLY),
          (Status.HALTED_PEAK, CircuitBreakerStatus.HALTED_PEAK)]


class TestExactHaltRestore:
    """C07: replay restores the EXACT halted status the record carries."""

    @pytest.mark.parametrize("recorded,expected", _EXACT,
                             ids=[s.value for s, _ in _EXACT])
    def test_replayed_status_is_restored_exactly(self, tmp_path, recorded,
                                                 expected):
        s = session(tmp_path)
        s.writer.append_risk_trip_accepted_at_next_seq(
            trip_record(status=recorded))
        s.close()
        s2 = session(tmp_path, create=False)
        try:
            assert s2.replay.accepted_risk_trip.status is recorded
            cb = breaker(tmp_path)
            coord = RiskTripCoordinator(circuit_breaker=cb,
                                        store=trip_store_for(s2, dry_run=False))
            assert coord.restore_durable_halt() is True
            assert cb.status is expected, "exact status, not merely halted"
            others = set(_HALTED_STATUSES) - {expected}
            assert cb.status not in others
            assert cb.peek_trip() is None and cb._trip_count == 0
            assert cb.get_history() == [], "no new transition event"
        finally:
            s2.close()

    @pytest.mark.parametrize("recorded,expected", _EXACT,
                             ids=[s.value for s, _ in _EXACT])
    def test_dry_run_seed_restores_exactly(self, tmp_path, recorded, expected):
        cb = breaker(tmp_path)
        coord = RiskTripCoordinator(
            circuit_breaker=cb,
            store=EphemeralTripStore(fingerprint=fp(), mode=PAPER,
                                     seed=trip_record(seq=2, status=recorded)))
        coord.restore_durable_halt()
        assert cb.status is expected


class TestAcceptedStatePublication:
    """
    C10: the COORDINATOR publishes the durable record, not its draft.
    C12: the JOURNAL STORE publishes the durable record, not its draft.
    The draft carries the unassigned sequence; only the durable record has
    the sequence the writer actually wrote.
    """

    def _accept(self, tmp_path):
        s = session(tmp_path)
        cb = tripped(tmp_path)
        store = trip_store_for(s, dry_run=False)
        coord = RiskTripCoordinator(circuit_breaker=cb, store=store)
        seq = s.writer.next_seq
        assert seq != R.SEQ_UNASSIGNED
        assert coord.accept_pending_trip() is not None
        return s, cb, store, coord, seq

    def _replayed(self, tmp_path):
        s2 = session(tmp_path, create=False)
        try:
            return s2.replay.accepted_risk_trip
        finally:
            s2.close()

    def test_coordinator_publishes_the_durable_record(self, tmp_path):
        s, cb, store, coord, seq = self._accept(tmp_path)
        try:
            published = coord.accepted_trip
            assert published.seq == seq, "the written sequence, not the draft"
            assert s.writer.next_seq == seq + 1
        finally:
            s.close()
        assert published == self._replayed(tmp_path)

    def test_coordinator_follow_up_sees_the_published_state(self, tmp_path):
        s, cb, store, coord, seq = self._accept(tmp_path)
        try:
            spy_cb_consumes = cb.consume_trip
            calls = []
            cb.consume_trip = lambda: (calls.append(1), spy_cb_consumes())[1]
            before = s.writer.next_seq
            assert coord.accept_pending_trip() is None
            assert s.writer.next_seq == before and calls == []
        finally:
            s.close()
        assert accepted_rows(tmp_path) == 1

    def test_journal_store_publishes_the_durable_record(self, tmp_path):
        s, cb, store, coord, seq = self._accept(tmp_path)
        try:
            assert store.accepted.seq == seq
            assert store.accepted == coord.accepted_trip
        finally:
            s.close()
        assert store.accepted == self._replayed(tmp_path)

    def test_store_handoff_carries_the_durable_record(self, tmp_path):
        """A coordinator built later from the same store inherits it."""
        s, cb, store, coord, seq = self._accept(tmp_path)
        try:
            cb2 = breaker(tmp_path)
            heir = RiskTripCoordinator(circuit_breaker=cb2, store=store)
            assert heir.accepted_trip.seq == seq
            assert heir.accepted_trip == coord.accepted_trip
            assert heir.restore_durable_halt() is True and cb2.is_halted()
        finally:
            s.close()

    def test_writer_state_reflects_the_append(self, tmp_path):
        """
        The WRITER's own hydrated state governs its next decision: after one
        acceptance it refuses both a duplicate and a different trip, before
        writing a byte.
        """
        s = session(tmp_path)
        try:
            durable = s.writer.append_risk_trip_accepted_at_next_seq(
                trip_record())
            before = s.writer.next_seq
            for second in (trip_record(),
                           trip_record(trip_at=1790000099.0,
                                       status=Status.HALTED_PEAK)):
                with pytest.raises(J.MutationJournalError,
                                   match="refused before any byte"):
                    s.writer.append_risk_trip_accepted_at_next_seq(second)
            assert s.writer.next_seq == before
            assert durable.seq == before - 1
        finally:
            s.close()
        assert accepted_rows(tmp_path) == 1
