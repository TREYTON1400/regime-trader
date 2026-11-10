"""
tests/test_liquidation_recovery.py -- circuit-breaker L2-R1.

The liquidation RECOVERY OBSERVATION record, its one atomic writer append
and its replay, against real temporary journals, fake data and no network:

  * shape: the four lookup dispositions (pinned to the client's), a closed
    order-status vocabulary (pinned to this build's recognised statuses,
    with everything else UNRECOGNIZED), bounded evidence with no free text,
    explicit bounds that refuse rather than truncate, Unicode and escaping
    through the real framing;
  * attribution: only an order the authoritative ACKNOWLEDGED outcome holds
    as exactly one SUCCEEDED entry -- never a caller-supplied id, never for
    a PREPARED-only, REJECTED or AMBIGUOUS attempt -- and FOUND must name
    the same symbol;
  * writer atomicity: nothing written or published on refusal, POISONED on
    write/barrier failure and on an interrupt after durability but before
    publication; repeated observations are new evidence;
  * replay and resume: the latest observation per order is hydrated beside
    the attempt, and NOTHING -- not even every order observed terminal --
    clears liquidation debt, grants authority, releases the reservation or
    changes HALT. An older binary refuses the new record type.

NOTHING HERE READS A BROKER. Which disposition a real lookup earns is a
later slice's evidence obligation.
"""
import ast
import copy
import datetime as dt
import pathlib
import threading

import pytest

import core.mutation_journal as J
import core.mutation_journal_record as R
import core.mutation_journal_replay as RP
from core.mutation_journal_record import (
    JournalRecordError,
    LiquidationEvidence,
    LiquidationLookupDisposition as Disp,
    LiquidationMalformation as Mal,
    LiquidationOrderStatus as St,
    LiquidationOutcomeState as Out,
    LiquidationPositionObservation as Obs,
    LiquidationPositionResult as Res,
    LiquidationRecoveryObservationRecord as Rec,
    RiskTripStatus,
)
from core.mutation_replay_gate import (
    ReplayEligibility,
    classify_replay_eligibility,
)
from core.mutation_runtime import MutationRuntime
from tests.test_liquidation_journal import (
    ACCOUNT,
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
from tests.test_liquidation_outcome import (
    ORDER_A,
    ORDER_B,
    REJECTED_EVIDENCE,
    fail,
    mal,
    outcome_for,
    succ,
)

REPO = pathlib.Path(__file__).resolve().parent.parent
JOIN = 10.0
#: A well-formed close-order id the outcome never attributes.
ORDER_C = "9b2d5c1e-0000-4000-8000-00000000c0de"
READ_AT = LATER + dt.timedelta(seconds=30)
ROW = "liquidation_recovery_observation"
NOT_FOUND = LiquidationEvidence(http_status=404, broker_code=40410000)


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    import socket

    def _boom(*a, **k):
        raise AssertionError("network access attempted")
    monkeypatch.setattr(socket, "create_connection", _boom)


# ---------------------------------------------------------------------------
# Builders
# ---------------------------------------------------------------------------

#: The default ACKNOWLEDGED answer: two closes accepted, one refused, one
#: malformed. Only ORDER_A (SPY) and ORDER_B (QQQ) are attributable.
DEFAULT_ACK = (succ("SPY", ORDER_A), succ("QQQ", ORDER_B), fail("IWM"),
               mal())


def observation(attempt, outcome, order_id=ORDER_A, disposition=Disp.FOUND,
                *, symbol="SPY", order_status=St.FILLED, evidence=None,
                observed_at=READ_AT, seq=R.SEQ_UNASSIGNED, **over):
    if disposition is not Disp.FOUND:
        # A non-FOUND read returned no order: no symbol, no status.
        symbol, order_status = None, None
        if disposition is Disp.ABSENT and evidence is None:
            evidence = NOT_FOUND
    fields = dict(
        journal_schema=R.JOURNAL_SCHEMA, attempt_id=attempt.attempt_id,
        prepared_seq=attempt.seq, outcome_seq=outcome.seq,
        source_trip_key=attempt.source_trip_key,
        trip_record_seq=attempt.trip_record_seq, status=attempt.status,
        account_fingerprint=attempt.account_fingerprint, mode=attempt.mode,
        order_id=order_id, disposition=disposition, order_symbol=symbol,
        order_status=order_status, evidence=evidence,
        observed_at=observed_at, seq=seq)
    fields.update(over)
    return Rec(**fields)


def acknowledged(writer, observations=DEFAULT_ACK,
                 status=RiskTripStatus.HALTED_DAILY):
    trip = accept(writer, status)
    attempt = writer.append_liquidation_prepared_at_next_seq(
        prepared_for(trip))
    outcome = writer.append_liquidation_outcome_at_next_seq(
        outcome_for(attempt, Out.ACKNOWLEDGED,
                    observations=observations))
    return trip, attempt, outcome


def standalone(observations=DEFAULT_ACK):
    """Trip 2, PREPARED 3, ACKNOWLEDGED outcome 4 -- as the writer makes."""
    attempt = prepared_for(trip_record(seq=2), seq=3)
    return attempt, outcome_for(attempt, Out.ACKNOWLEDGED,
                                observations=observations, seq=4)


#: (disposition, order_status, evidence) for every shape this slice records.
KINDS = {
    "found_filled": (Disp.FOUND, St.FILLED, None),
    "found_live": (Disp.FOUND, St.PARTIALLY_FILLED, None),
    "found_unrecognized": (Disp.FOUND, St.UNRECOGNIZED, None),
    "absent": (Disp.ABSENT, None, NOT_FOUND),
    "inconclusive_bare": (Disp.INCONCLUSIVE, None, None),
    "inconclusive_evidence": (Disp.INCONCLUSIVE, None, LiquidationEvidence(
        http_status=503, exception_type="requests.exceptions.ReadTimeout")),
    "permanent_failure": (Disp.PERMANENT_FAILURE, None, LiquidationEvidence(
        http_status=403, broker_code=40310000)),
}


def baseline(writer):
    """An unrelated durable row, so a later seq exists without an outcome."""
    return writer.append_risk_baseline_at_next_seq(R.RiskBaselineRecord(
        journal_schema=R.JOURNAL_SCHEMA,
        kind=R.RiskBaselineKind.SESSION_START,
        origin=R.RiskBaselineOrigin.INITIAL,
        session=dt.date(2026, 10, 20), week="2026-W43", equity=100.0,
        account_fingerprint=fp(), mode=J.JournalMode.PAPER, observed_at=NOW,
        seq=R.SEQ_UNASSIGNED))


def kind(attempt, outcome, name, **kw):
    disposition, status, evidence = KINDS[name]
    return observation(attempt, outcome, disposition=disposition,
                       order_status=status if status else St.FILLED,
                       evidence=evidence, **kw)


@pytest.fixture
def acked(tmp_path):
    s = open_session(tmp_path)
    try:
        yield (s,) + acknowledged(s.writer)
    finally:
        s.close()


# ===========================================================================
# 1. The record
# ===========================================================================

class TestRecord:

    @pytest.mark.parametrize("name", sorted(KINDS))
    def test_01_every_kind_round_trips(self, name):
        attempt, outcome = standalone()
        rec = kind(attempt, outcome, name, seq=5)
        payload = R.serialize_liquidation_recovery(rec)
        assert payload["record_type"] == ROW
        assert set(payload) == R.LIQUIDATION_RECOVERY_KEYS
        assert R.deserialize_liquidation_recovery(payload) == rec

    @pytest.mark.parametrize("status", list(St))
    def test_02_every_status_round_trips(self, status):
        attempt, outcome = standalone()
        rec = observation(attempt, outcome, order_status=status, seq=5)
        back = R.deserialize_liquidation_recovery(
            R.serialize_liquidation_recovery(rec))
        assert back.order_status is status

    @pytest.mark.parametrize("override", [
        dict(order_symbol=None), dict(order_symbol=""),
        dict(order_symbol=" SPY"), dict(order_symbol="S" * 33),
        dict(order_symbol="\u2028"), dict(order_symbol="SPY\u2028"),
        dict(order_status=None), dict(order_status="filled"),
        dict(evidence=NOT_FOUND),
        dict(order_id=ORDER_A.upper()), dict(order_id="not-a-uuid"),
        dict(order_id=None), dict(disposition="found"),
        dict(mode=J.JournalMode.LIVE), dict(journal_schema=2),
        dict(attempt_id="A" * 64), dict(outcome_seq=True),
        dict(observed_at=READ_AT.replace(tzinfo=None)),
        dict(evidence=R.Observation(http_status=404)),
    ])
    def test_03_invalid_found_shapes_are_refused(self, override):
        attempt, outcome = standalone()
        rec = observation(attempt, outcome, seq=5)._replace(**override)
        with pytest.raises(JournalRecordError):
            R.serialize_liquidation_recovery(rec)

    @pytest.mark.parametrize("disposition", [Disp.ABSENT, Disp.INCONCLUSIVE,
                                             Disp.PERMANENT_FAILURE])
    @pytest.mark.parametrize("override", [
        dict(order_symbol="SPY"), dict(order_status=St.FILLED),
        dict(order_status=St.UNRECOGNIZED),
        dict(evidence=LiquidationEvidence(
            exception_type="APIError: order 123 not found")),
        dict(evidence=LiquidationEvidence(http_status=True)),
    ])
    def test_04_non_found_carries_no_order(self, disposition, override):
        attempt, outcome = standalone()
        rec = observation(attempt, outcome, disposition=disposition,
                          seq=5)._replace(**override)
        with pytest.raises(JournalRecordError):
            R.serialize_liquidation_recovery(rec)

    @pytest.mark.parametrize("evidence", [
        None, LiquidationEvidence(http_status=404),
        LiquidationEvidence(http_status=404, broker_code=40400000),
        LiquidationEvidence(http_status=500, broker_code=40410000),
        LiquidationEvidence(exception_type="HTTPError"),
    ])
    def test_05_absent_needs_the_not_found_shape(self, evidence):
        attempt, outcome = standalone()
        rec = observation(attempt, outcome, disposition=Disp.ABSENT,
                          seq=5)._replace(evidence=evidence)
        with pytest.raises(JournalRecordError, match="ABSENT"):
            R.serialize_liquidation_recovery(rec)

    @pytest.mark.parametrize("override", [
        dict(seq=4), dict(seq=3), dict(outcome_seq=3, seq=5),
        dict(prepared_seq=4, seq=5), dict(trip_record_seq=3, seq=5),
        dict(outcome_seq=0, seq=5),
    ])
    def test_06_sequence_ordering_is_validated(self, override):
        attempt, outcome = standalone()
        rec = observation(attempt, outcome)._replace(**override)
        with pytest.raises(JournalRecordError):
            R.serialize_liquidation_recovery(rec)

    def test_07_stored_form_is_exact_and_vocabulary_closed(self):
        attempt, outcome = standalone()
        good = R.serialize_liquidation_recovery(
            observation(attempt, outcome, seq=5))
        absent = R.serialize_liquidation_recovery(
            observation(attempt, outcome, disposition=Disp.ABSENT, seq=5))
        mutations = [
            (good, lambda m: m.update(extra=1)),
            (good, lambda m: m.pop("evidence")),
            (good, lambda m: m.update(disposition="resolved")),
            (good, lambda m: m.update(disposition="terminal")),
            (good, lambda m: m.update(order_status="pending_new")),
            (good, lambda m: m.update(order_status="FILLED")),
            (good, lambda m: m.update(order_status="flat")),
            (good, lambda m: m.update(order_symbol=["SPY"])),
            (good, lambda m: m.update(mode="live")),
            (good, lambda m: m.update(order_id=ORDER_A.upper())),
            (good, lambda m: m.update(record_type="liquidation_outcome")),
            (absent, lambda m: m["evidence"].update(note="x")),
            (absent, lambda m: m.update(evidence="404")),
        ]
        for base, mutate in mutations:
            bad = copy.deepcopy(base)
            mutate(bad)
            with pytest.raises(JournalRecordError):
                R.deserialize_liquidation_recovery(bad)

    def test_08_the_record_carries_no_conclusion_or_override(self):
        for name in ("resolved", "reconciled", "terminal", "flat",
                     "complete", "cleared", "override", "operator",
                     "rearm", "retry", "resend", "raw", "message", "body",
                     "note", "positions", "inventory", "filled_qty"):
            assert name not in Rec._fields, name
        assert [m.value for m in Disp] == ["found", "absent", "inconclusive",
                                           "permanent_failure"]
        assert "resolved" not in {m.value for m in St}

    @pytest.mark.parametrize("symbol", [
        "\u00c9TF", 'S"Y', "S\\Y", "S\nY", "A\u2028B", "\U0001F4C8",
        "\u00e9" * R.MAX_LIQUIDATION_SYMBOL_TEXT,
    ])
    def test_09_unicode_and_escaping_round_trip_through_framing(self, symbol):
        attempt, outcome = standalone((succ(symbol, ORDER_A),))
        rec = observation(attempt, outcome, symbol=symbol, seq=5)
        line = J.frame_record(R.serialize_liquidation_recovery(rec))
        assert len(line) <= J.MAX_RECORD_BYTES
        assert line.isascii() and line.count(b"\n") == 1
        back = R.deserialize_liquidation_recovery(
            RP._verify_physical_line(line, 0))
        assert back == rec

    def test_10_worst_case_records_still_frame(self):
        attempt, outcome = standalone()
        widest = "\U0001F4C8" * R.MAX_LIQUIDATION_SYMBOL_TEXT
        attempt, outcome = standalone((succ(widest, ORDER_A),))
        found = observation(attempt, outcome, symbol=widest,
                            order_status=St.PENDING_REPLACE, seq=10 ** 15)
        name = ".".join(["e" * 49] * 4)
        assert len(name) == R.MAX_OBSERVATION_TEXT - 1
        failed = observation(
            attempt, outcome, disposition=Disp.INCONCLUSIVE,
            evidence=LiquidationEvidence(http_status=599,
                                         broker_code=-10 ** 15,
                                         exception_type=name),
            seq=10 ** 15)
        for rec in (found, failed):
            line = J.frame_record(R.serialize_liquidation_recovery(rec))
            assert len(line) <= J.MAX_RECORD_BYTES

    def test_11_over_bound_text_is_refused_not_truncated(self):
        attempt, outcome = standalone()
        too_long = observation(attempt, outcome, disposition=Disp.INCONCLUSIVE,
                               evidence=LiquidationEvidence(
                                   exception_type="E" * (
                                       R.MAX_OBSERVATION_TEXT + 1)), seq=5)
        with pytest.raises(JournalRecordError):
            R.serialize_liquidation_recovery(too_long)


class TestMirror:
    """The record vocabulary is pinned to the code that will produce it."""

    def test_12_dispositions_mirror_the_lookup_outcome(self):
        from core.alpaca_client import OrderLookupOutcome
        assert [m.value for m in Disp] == [m.value for m in
                                           OrderLookupOutcome]

    def test_13_statuses_mirror_this_builds_recognised_set(self):
        from core.cancel_reconciler import _KNOWN_LIVE_STATUSES
        from core.order_executor import (_FILLED_STATUSES,
                                         _TERMINAL_DEAD_STATUSES)
        named = {m.value for m in St} - {St.UNRECOGNIZED.value}
        assert named == (set(_FILLED_STATUSES) | set(_TERMINAL_DEAD_STATUSES)
                         | set(_KNOWN_LIVE_STATUSES))
        assert St.UNRECOGNIZED.value not in named

    def test_14_not_found_code_mirrors_the_client(self):
        from core.alpaca_client import ORDER_NOT_FOUND_BROKER_CODE
        assert R._ORDER_NOT_FOUND_BROKER_CODE == ORDER_NOT_FOUND_BROKER_CODE

    def test_15_the_record_layer_imports_no_broker_or_executor(self):
        tree = ast.parse((REPO / "core" /
                          "mutation_journal_record.py").read_text())
        mods = {n.module for n in ast.walk(tree)
                if isinstance(n, ast.ImportFrom)}
        mods |= {a.name for n in ast.walk(tree) if isinstance(n, ast.Import)
                 for a in n.names}
        for banned in ("core.alpaca_client", "core.order_executor",
                       "core.cancel_reconciler", "alpaca"):
            assert banned not in mods, banned


# ===========================================================================
# 2. Attribution -- the pure rule the writer and replay share
# ===========================================================================

class TestAttribution:

    def _error(self, attempt, outcome, rec):
        return R.liquidation_recovery_error(attempt, outcome, rec)

    @pytest.mark.parametrize("order_id,symbol", [(ORDER_A, "SPY"),
                                                 (ORDER_B, "QQQ")])
    def test_20_known_attributable_orders_are_accepted(self, order_id,
                                                       symbol):
        attempt, outcome = standalone()
        for name in KINDS:
            rec = kind(attempt, outcome, name, order_id=order_id,
                       symbol=symbol, seq=5)
            assert self._error(attempt, outcome, rec) is None, name

    def test_21_no_prepared_or_no_outcome_attributes_nothing(self):
        attempt, outcome = standalone()
        rec = observation(attempt, outcome, seq=5)
        assert "no durable liquidation PREPARED" in self._error(
            None, None, rec)
        assert "PREPARED-only" in self._error(attempt, None, rec)

    @pytest.mark.parametrize("out,evidence", [
        (Out.REJECTED, REJECTED_EVIDENCE), (Out.AMBIGUOUS, None),
        (Out.AMBIGUOUS, LiquidationEvidence(http_status=504))])
    def test_22_rejected_and_ambiguous_attribute_nothing(self, out,
                                                         evidence):
        attempt, _ = standalone()
        outcome = outcome_for(attempt, out, evidence=evidence, seq=4)
        for name in KINDS:
            rec = kind(attempt, outcome, name, seq=5)
            assert "attributes no close order" in self._error(
                attempt, outcome, rec)

    @pytest.mark.parametrize("ack", [
        (), (fail(),), (mal(),), (fail(), mal(Mal.MISSING_ORDER_ID)),
        (succ("SPY", ORDER_B),),
    ])
    def test_23_empty_or_unattributing_acks_attribute_nothing(self, ack):
        attempt, outcome = standalone(ack)
        rec = observation(attempt, outcome, seq=5)
        assert "not a SUCCEEDED close order" in self._error(
            attempt, outcome, rec)

    @pytest.mark.parametrize("name", sorted(KINDS))
    def test_24_unattributed_order_ids_are_refused(self, name):
        attempt, outcome = standalone()
        rec = kind(attempt, outcome, name, order_id=ORDER_C, seq=5)
        assert "cannot attribute" in self._error(attempt, outcome, rec)

    def test_25_an_order_id_in_two_entries_is_ambiguous(self):
        attempt, outcome = standalone((succ("SPY", ORDER_A),
                                       succ("QQQ", ORDER_A)))
        for name in KINDS:
            rec = kind(attempt, outcome, name, seq=5)
            assert "more than one" in self._error(attempt, outcome, rec)

    def test_26_found_identity_mismatch_is_refused(self):
        attempt, outcome = standalone()
        for symbol in ("QQQ", "spy", "IWM"):
            rec = observation(attempt, outcome, symbol=symbol, seq=5)
            assert "symbol does not match" in self._error(
                attempt, outcome, rec)
        # A non-FOUND read returned no order, so there is nothing to match.
        rec = observation(attempt, outcome, disposition=Disp.INCONCLUSIVE,
                          seq=5)
        assert self._error(attempt, outcome, rec) is None

    @pytest.mark.parametrize("override,match", [
        (dict(attempt_id="ab" * 32), "different attempt"),
        (dict(prepared_seq=2, trip_record_seq=1), "binds PREPARED seq"),
        (dict(source_trip_key="cd" * 32), "different source trip"),
        (dict(trip_record_seq=1), "different trip sequence"),
        (dict(status=RiskTripStatus.HALTED_PEAK), "HALT status"),
        (dict(account_fingerprint=fp(OTHER)), "different account"),
        (dict(outcome_seq=4, seq=6), None),
    ])
    def test_27_binding_mismatches_are_refused(self, override, match):
        attempt, outcome = standalone()
        if match is None:
            outcome = outcome._replace(seq=5)
            match = "binds outcome seq"
        rec = observation(attempt, outcome, seq=6)._replace(**override)
        assert match in self._error(attempt, outcome, rec)

    def test_28_an_observation_before_its_outcome_is_refused(self):
        attempt, outcome = standalone()
        rec = observation(attempt, outcome, observed_at=LATER
                          - dt.timedelta(microseconds=1), seq=5)
        assert "before the outcome" in self._error(attempt, outcome, rec)
        same = observation(attempt, outcome, observed_at=LATER, seq=5)
        assert self._error(attempt, outcome, same) is None

    def test_29_latest_per_order_is_by_sequence_not_status(self):
        attempt, outcome = standalone()
        filled = observation(attempt, outcome, seq=5)
        new = observation(attempt, outcome, order_status=St.NEW, seq=6)
        b = observation(attempt, outcome, ORDER_B, Disp.ABSENT, seq=7)
        state = ()
        for rec in (filled, b, new):
            state = R.apply_liquidation_recovery(state, rec)
        assert state == (filled._replace(order_status=St.NEW, seq=6), b)
        assert [o.order_id for o in state] == sorted([ORDER_A, ORDER_B])


# ===========================================================================
# 3. The atomic writer append
# ===========================================================================

class TestWriter:

    @pytest.mark.parametrize("name", sorted(KINDS))
    def test_30_every_kind_is_appended_durably(self, tmp_path, name):
        s = open_session(tmp_path)
        try:
            trip, attempt, outcome = acknowledged(s.writer)
            seq = s.writer.next_seq
            durable = s.writer.append_liquidation_recovery_observation_at_next_seq(
                kind(attempt, outcome, name))
            assert durable.seq == seq and s.writer.next_seq == seq + 1
            assert s.writer.liquidation_recovery_observations == (durable,)
            assert s.writer.liquidation_attempt is attempt
            assert s.writer.liquidation_outcome is outcome
            assert s.writer.accepted_risk_trip is trip
            assert rows(tmp_path, ROW) == 1
        finally:
            s.close()

    def _refused(self, s, tmp_path, rec, exc=J.MutationJournalError,
                 match=None):
        before, seq = file_bytes(tmp_path), s.writer.next_seq
        published = s.writer.liquidation_recovery_observations
        with pytest.raises(exc, match=match):
            s.writer.append_liquidation_recovery_observation_at_next_seq(rec)
        assert file_bytes(tmp_path) == before
        assert s.writer.next_seq == seq
        assert s.writer.liquidation_recovery_observations is published
        assert s.writer.state is J.WriterState.READY

    def test_31_prepared_only_is_refused(self, tmp_path):
        s = open_session(tmp_path)
        try:
            trip = accept(s.writer)
            attempt = s.writer.append_liquidation_prepared_at_next_seq(
                prepared_for(trip))
            _, outcome = standalone()
            # With nothing after the PREPARED, no outcome seq can precede
            # the next seq: the shape rule refuses first.
            self._refused(s, tmp_path, observation(attempt, outcome),
                          exc=JournalRecordError)
            # With an unrelated row in between, the shape is valid and the
            # attribution rule itself refuses.
            baseline(s.writer)
            self._refused(s, tmp_path, observation(attempt, outcome),
                          match="PREPARED-only")
        finally:
            s.close()

    def test_32_no_prepared_is_refused(self, tmp_path):
        s = open_session(tmp_path)
        try:
            accept(s.writer)
            baseline(s.writer)
            attempt, outcome = standalone()
            orphan = observation(attempt, outcome, trip_record_seq=1,
                                 prepared_seq=2, outcome_seq=3)
            self._refused(s, tmp_path, orphan,
                          match="no durable liquidation PREPARED")
        finally:
            s.close()

    @pytest.mark.parametrize("out,evidence", [
        (Out.REJECTED, REJECTED_EVIDENCE), (Out.AMBIGUOUS, None)])
    def test_33_rejected_and_ambiguous_attempts_are_refused(
            self, tmp_path, out, evidence):
        s = open_session(tmp_path)
        try:
            trip = accept(s.writer)
            attempt = s.writer.append_liquidation_prepared_at_next_seq(
                prepared_for(trip))
            outcome = s.writer.append_liquidation_outcome_at_next_seq(
                outcome_for(attempt, out, evidence=evidence))
            for name in KINDS:
                self._refused(s, tmp_path, kind(attempt, outcome, name),
                              match="attributes no close order")
        finally:
            s.close()

    def test_34_unattributed_and_mismatched_orders_are_refused(
            self, acked, tmp_path):
        s, _, attempt, outcome = acked
        self._refused(s, tmp_path, observation(attempt, outcome, ORDER_C),
                      match="cannot attribute")
        self._refused(s, tmp_path, observation(attempt, outcome, ORDER_A,
                                               symbol="QQQ"),
                      match="symbol does not match")
        self._refused(s, tmp_path, observation(
            attempt, outcome, observed_at=NOW), match="before the outcome")

    @pytest.mark.parametrize("override,match", [
        (dict(attempt_id="ab" * 32), "different attempt"),
        (dict(prepared_seq=2, trip_record_seq=1), "binds PREPARED seq"),
        (dict(source_trip_key="cd" * 32), "different source trip"),
        (dict(status=RiskTripStatus.HALTED_WEEKLY), "HALT status"),
        (dict(outcome_seq=3, prepared_seq=2, trip_record_seq=1),
         "binds PREPARED seq"),
    ])
    def test_35_binding_mismatches_are_refused(self, acked, tmp_path,
                                               override, match):
        s, _, attempt, outcome = acked
        self._refused(s, tmp_path,
                      observation(attempt, outcome, **override), match=match)

    def test_36_wrong_account_or_mode_or_shape_is_refused(self, acked,
                                                          tmp_path):
        s, _, attempt, outcome = acked
        self._refused(s, tmp_path, observation(
            attempt, outcome, account_fingerprint=fp(OTHER)),
            match="fingerprint")
        self._refused(s, tmp_path, observation(
            attempt, outcome, mode=J.JournalMode.LIVE),
            exc=JournalRecordError)
        self._refused(s, tmp_path, observation(
            attempt, outcome, order_status="filled"), exc=JournalRecordError)
        self._refused(s, tmp_path, observation(
            attempt, outcome, disposition=Disp.ABSENT, evidence=None
        )._replace(evidence=None), exc=JournalRecordError)

    def test_37_repeated_observations_with_changing_statuses(self, acked,
                                                             tmp_path):
        s, _, attempt, outcome = acked
        w = s.writer
        seen = []
        for disposition, status in [
                (Disp.FOUND, St.NEW), (Disp.FOUND, St.PARTIALLY_FILLED),
                (Disp.INCONCLUSIVE, None), (Disp.FOUND, St.FILLED),
                # Not monotonic, and not inferred to be: a later read that
                # disagrees is recorded as what it is.
                (Disp.FOUND, St.ACCEPTED), (Disp.FOUND, St.UNRECOGNIZED),
                (Disp.ABSENT, None)]:
            seen.append(
                w.append_liquidation_recovery_observation_at_next_seq(
                    observation(attempt, outcome, ORDER_A, disposition,
                                order_status=status or St.FILLED)))
        assert rows(tmp_path, ROW) == len(seen)
        assert [o.seq for o in seen] == list(range(seen[0].seq,
                                                   seen[0].seq + len(seen)))
        assert w.liquidation_recovery_observations == (seen[-1],)
        b = w.append_liquidation_recovery_observation_at_next_seq(
            observation(attempt, outcome, ORDER_B, symbol="QQQ"))
        assert w.liquidation_recovery_observations == (seen[-1], b)

    def test_38_identical_reads_are_new_evidence(self, acked, tmp_path):
        s, _, attempt, outcome = acked
        rec = observation(attempt, outcome)
        one = s.writer.append_liquidation_recovery_observation_at_next_seq(rec)
        two = s.writer.append_liquidation_recovery_observation_at_next_seq(rec)
        assert two.seq == one.seq + 1
        assert one._replace(seq=two.seq) == two
        assert rows(tmp_path, ROW) == 2
        assert s.writer.liquidation_recovery_observations == (two,)

    def test_39_observations_never_make_a_new_attempt_eligible(
            self, acked, tmp_path):
        s, trip, attempt, outcome = acked
        for oid, sym, st in ((ORDER_A, "SPY", St.FILLED),
                             (ORDER_B, "QQQ", St.CANCELED)):
            s.writer.append_liquidation_recovery_observation_at_next_seq(
                observation(attempt, outcome, oid, symbol=sym,
                            order_status=st))
        before = file_bytes(tmp_path)
        with pytest.raises(J.MutationJournalError, match="already"):
            s.writer.append_liquidation_prepared_at_next_seq(
                prepared_for(trip, prepared_at=READ_AT))
        with pytest.raises(J.MutationJournalError):
            s.writer.append_liquidation_outcome_at_next_seq(
                outcome_for(attempt, Out.AMBIGUOUS))
        with pytest.raises(J.MutationJournalError):
            accept(s.writer, RiskTripStatus.HALTED_PEAK)
        assert file_bytes(tmp_path) == before
        assert s.writer.accepted_risk_trip is trip
        assert s.writer.liquidation_attempt is attempt

    def test_40_concurrent_observations_each_get_one_sequence(
            self, acked, tmp_path):
        s, _, attempt, outcome = acked
        barrier = threading.Barrier(2)
        out, lock = [], threading.Lock()

        def record(rec):
            barrier.wait(JOIN)
            got = s.writer.append_liquidation_recovery_observation_at_next_seq(
                rec)
            with lock:
                out.append(got)

        threads = [threading.Thread(target=record, args=(r,)) for r in (
            observation(attempt, outcome, ORDER_A),
            observation(attempt, outcome, ORDER_B, symbol="QQQ"))]
        for t in threads:
            t.start()
        for t in threads:
            t.join(JOIN)
        assert not any(t.is_alive() for t in threads)
        assert sorted(o.seq for o in out) == [outcome.seq + 1,
                                              outcome.seq + 2]
        assert s.writer.liquidation_recovery_observations == tuple(
            sorted(out, key=lambda o: o.order_id))
        assert rows(tmp_path, ROW) == 2

    def test_41_closed_and_poisoned_writers_refuse(self, tmp_path):
        for how in ("close", "poison"):
            base = tmp_path / how
            s = open_session(base)
            _, attempt, outcome = acknowledged(s.writer)
            getattr(s.writer, "close" if how == "close" else "_poison")()
            before = file_bytes(base)
            with pytest.raises(J.MutationJournalError):
                s.writer.append_liquidation_recovery_observation_at_next_seq(
                    observation(attempt, outcome))
            assert file_bytes(base) == before
            assert s.writer.liquidation_recovery_observations == ()
            s.close()


# ===========================================================================
# 4. Durability failures and publication faults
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

    def _reopen_and_check(self, tmp_path, expected_rows):
        resumed = open_session(tmp_path, create=False)
        try:
            r = resumed.replay
            assert len(r.liquidation_recovery_observations) == expected_rows
            assert r.liquidation_reconciliation == (
                r.liquidation_attempt.attempt_id,)
            assert classify_replay_eligibility(resumed).eligibility \
                is ReplayEligibility.RECONCILIATION_REQUIRED
            assert resumed.writer.liquidation_recovery_observations \
                is r.liquidation_recovery_observations
            assert resumed.writer.state is J.WriterState.READY
        finally:
            resumed.close()

    def test_50_write_failure_poisons(self, acked, monkeypatch):
        s, _, attempt, outcome = acked

        def fail_write(fd, data):
            raise OSError("injected write failure")
        monkeypatch.setattr(s.writer, "_write_all", fail_write)
        with pytest.raises(OSError):
            s.writer.append_liquidation_recovery_observation_at_next_seq(
                observation(attempt, outcome))
        monkeypatch.undo()
        assert s.writer.state is J.WriterState.POISONED
        assert s.writer.liquidation_recovery_observations == ()

    def test_51_barrier_failure_poisons_and_replay_keeps_it(
            self, tmp_path, monkeypatch):
        s = open_session(tmp_path)
        _, attempt, outcome = acknowledged(s.writer)

        def fail_barrier(fd):
            raise OSError("injected barrier failure")
        monkeypatch.setattr(J, "_durability_barrier", fail_barrier)
        with pytest.raises(OSError):
            s.writer.append_liquidation_recovery_observation_at_next_seq(
                observation(attempt, outcome))
        monkeypatch.undo()
        assert s.writer.state is J.WriterState.POISONED
        assert s.writer.liquidation_recovery_observations == ()
        s.close()
        self._reopen_and_check(tmp_path, 1)

    def test_52_fault_after_durability_before_publication_poisons(
            self, tmp_path):
        s = open_session(tmp_path)
        writer = s.writer
        _, attempt, outcome = acknowledged(writer)
        seq = writer.next_seq
        disarm = _fault_after_durable_append(writer)
        with pytest.raises(_Fault):
            writer.append_liquidation_recovery_observation_at_next_seq(
                observation(attempt, outcome))
        disarm()
        assert rows(tmp_path, ROW) == 1
        assert writer.next_seq == seq + 1
        assert writer._liquidation_recovery == ()
        assert writer.state is J.WriterState.POISONED
        with pytest.raises(J.JournalPoisonedError):
            writer.append_liquidation_recovery_observation_at_next_seq(
                observation(attempt, outcome))
        assert rows(tmp_path, ROW) == 1
        s.close()
        self._reopen_and_check(tmp_path, 1)

    def test_53_fault_before_sequence_advance_poisons(self, tmp_path):
        s = open_session(tmp_path)
        writer = s.writer
        _, attempt, outcome = acknowledged(writer)
        disarm = _fault_on_assignment(writer, "_next_seq", after=False)
        with pytest.raises(_Fault):
            writer.append_liquidation_recovery_observation_at_next_seq(
                observation(attempt, outcome))
        disarm()
        assert writer.state is J.WriterState.POISONED
        assert writer._liquidation_recovery == ()
        s.close()
        self._reopen_and_check(tmp_path, 1)

    def test_54_fault_after_publication_keeps_the_observation(
            self, tmp_path):
        s = open_session(tmp_path)
        writer = s.writer
        _, attempt, outcome = acknowledged(writer)
        disarm = _fault_on_assignment(writer, "_liquidation_recovery",
                                      after=True)
        with pytest.raises(_Fault):
            writer.append_liquidation_recovery_observation_at_next_seq(
                observation(attempt, outcome))
        disarm()
        # R-W1 OD-2: published but never committed -> ARMED, refusing.
        assert writer.state is J.WriterState.ARMED
        assert writer.durability_unresolved
        assert len(writer.liquidation_recovery_observations) == 1
        before = file_bytes(tmp_path)
        with pytest.raises(J.JournalPoisonedError, match="ARMED"):
            writer.append_liquidation_recovery_observation_at_next_seq(
                observation(attempt, outcome, ORDER_B, symbol="QQQ"))
        assert file_bytes(tmp_path) == before
        assert rows(tmp_path, ROW) == 1
        s.close()
        self._reopen_and_check(tmp_path, 1)
        # Recovery evidence continues after the verified reopen.
        resumed = open_session(tmp_path, create=False)
        try:
            r = resumed.replay
            resumed.writer.append_liquidation_recovery_observation_at_next_seq(
                observation(r.liquidation_attempt, r.liquidation_outcome,
                            ORDER_B, symbol="QQQ"))
        finally:
            resumed.close()
        assert rows(tmp_path, ROW) == 2
        self._reopen_and_check(tmp_path, 2)

    def test_55_a_fault_before_any_write_is_not_poisoning(
            self, acked, tmp_path, monkeypatch):
        s, _, attempt, outcome = acked
        before, seq = file_bytes(tmp_path), s.writer.next_seq

        def refuse(payload):
            raise _Fault("framing refused")
        monkeypatch.setattr(J, "frame_record", refuse)
        with pytest.raises(_Fault):
            s.writer.append_liquidation_recovery_observation_at_next_seq(
                observation(attempt, outcome))
        monkeypatch.undo()
        assert s.writer.state is J.WriterState.READY
        assert s.writer.next_seq == seq
        assert s.writer.liquidation_recovery_observations == ()
        assert file_bytes(tmp_path) == before


# ===========================================================================
# 5. Replay, resume, debt and HALT
# ===========================================================================

def _assert_still_blocked(resumed, trip, attempt):
    r = resumed.replay
    assert r.accepted_risk_trip == trip
    assert r.liquidation_attempt == attempt
    assert r.liquidation_reconciliation == (attempt.attempt_id,)
    assert r.mutation_reconciliation_required is True
    verdict = classify_replay_eligibility(resumed)
    assert verdict.eligibility is ReplayEligibility.RECONCILIATION_REQUIRED
    assert verdict.blocking_liquidation_attempt_ids == (attempt.attempt_id,)
    rt = MutationRuntime(session=resumed)
    try:
        assert rt.mutation_authority is None
        assert rt.liquidation_authorizer is None
    finally:
        rt.close()


class TestReplayAndStartup:

    def test_60_all_terminal_observations_do_not_clear_debt(self, tmp_path):
        s = open_session(tmp_path)
        trip, attempt, outcome = acknowledged(s.writer)
        for oid, sym, st in ((ORDER_A, "SPY", St.FILLED),
                             (ORDER_B, "QQQ", St.CANCELED)):
            s.writer.append_liquidation_recovery_observation_at_next_seq(
                observation(attempt, outcome, oid, symbol=sym,
                            order_status=st))
        written = s.writer.liquidation_recovery_observations
        s.close()
        resumed = open_session(tmp_path, create=False)
        try:
            assert resumed.replay.liquidation_recovery_observations == written
            assert {o.order_status for o in written} == {St.FILLED,
                                                         St.CANCELED}
            before = file_bytes(tmp_path)
            with pytest.raises(J.MutationJournalError, match="already"):
                resumed.writer.append_liquidation_prepared_at_next_seq(
                    prepared_for(resumed.writer.accepted_risk_trip,
                                 prepared_at=READ_AT))
            with pytest.raises(J.MutationJournalError):
                accept(resumed.writer, RiskTripStatus.HALTED_PEAK)
            assert file_bytes(tmp_path) == before
            assert rows(tmp_path, "liquidation_prepared") == 1
            assert rows(tmp_path, "risk_trip_accepted") == 1
            # Last: the runtime takes and closes the session's writer.
            _assert_still_blocked(resumed, trip, attempt)
        finally:
            resumed.close()

    @pytest.mark.parametrize("name", sorted(KINDS))
    def test_61_every_disposition_stays_blocking(self, tmp_path, name):
        s = open_session(tmp_path)
        trip, attempt, outcome = acknowledged(s.writer)
        s.writer.append_liquidation_recovery_observation_at_next_seq(
            kind(attempt, outcome, name))
        s.close()
        resumed = open_session(tmp_path, create=False)
        try:
            _assert_still_blocked(resumed, trip, attempt)
        finally:
            resumed.close()

    @pytest.mark.parametrize("out,evidence", [
        (None, None), (Out.REJECTED, REJECTED_EVIDENCE),
        (Out.AMBIGUOUS, None), (Out.ACKNOWLEDGED, None)])
    def test_62_prepared_and_every_outcome_stay_blocking(self, tmp_path,
                                                         out, evidence):
        s = open_session(tmp_path)
        trip = accept(s.writer)
        attempt = s.writer.append_liquidation_prepared_at_next_seq(
            prepared_for(trip))
        if out is not None:
            obs = DEFAULT_ACK if out is Out.ACKNOWLEDGED else ()
            outcome = s.writer.append_liquidation_outcome_at_next_seq(
                outcome_for(attempt, out, observations=obs,
                            evidence=evidence))
            if out is Out.ACKNOWLEDGED:
                s.writer.append_liquidation_recovery_observation_at_next_seq(
                    observation(attempt, outcome))
        s.close()
        resumed = open_session(tmp_path, create=False)
        try:
            _assert_still_blocked(resumed, trip, attempt)
            assert len(resumed.replay.liquidation_recovery_observations) == (
                1 if out is Out.ACKNOWLEDGED else 0)
        finally:
            resumed.close()

    def test_63_resume_hydrates_and_appends_continue(self, tmp_path):
        s = open_session(tmp_path)
        trip, attempt, outcome = acknowledged(s.writer)
        first = s.writer.append_liquidation_recovery_observation_at_next_seq(
            observation(attempt, outcome, order_status=St.NEW))
        s.close()
        resumed = open_session(tmp_path, create=False)
        try:
            r = resumed.replay
            assert r.liquidation_recovery_observations == (first,)
            assert resumed.writer.liquidation_recovery_observations \
                is r.liquidation_recovery_observations
            later = resumed.writer \
                .append_liquidation_recovery_observation_at_next_seq(
                    observation(attempt, resumed.writer.liquidation_outcome,
                                order_status=St.FILLED))
            assert later.seq == first.seq + 1
            assert resumed.writer.liquidation_recovery_observations == (
                later,)
            with pytest.raises(J.MutationJournalError,
                               match="cannot attribute"):
                resumed.writer \
                    .append_liquidation_recovery_observation_at_next_seq(
                        observation(attempt, outcome, ORDER_C))
        finally:
            resumed.close()
        again = open_session(tmp_path, create=False)
        try:
            assert again.replay.liquidation_recovery_observations == (later,)
            _assert_still_blocked(again, trip, attempt)
        finally:
            again.close()

    # -- hand-built histories --------------------------------------------

    def _base(self, ack=DEFAULT_ACK):
        trip = trip_record(seq=2)
        attempt = prepared_for(trip, seq=3)
        outcome = outcome_for(attempt, Out.ACKNOWLEDGED, observations=ack,
                              seq=4)
        return ([header(), trip_payload(seq=2),
                 R.serialize_liquidation_prepared(attempt),
                 R.serialize_liquidation_outcome(outcome)], attempt, outcome)

    def _replay(self, payloads):
        resumed = RP.resume_journal(path=build(payloads),
                                    mode=J.JournalMode.PAPER,
                                    account_id=ACCOUNT)
        try:
            return resumed.result
        finally:
            resumed.writer.close()

    def _refused(self, payloads, match=None):
        with pytest.raises(RP.JournalIntegrityError, match=match):
            self._replay(payloads)

    def _row(self, attempt, outcome, **kw):
        return R.serialize_liquidation_recovery(
            observation(attempt, outcome, **kw))

    def test_64_a_valid_history_replays_latest_per_order(self):
        base, attempt, outcome = self._base()
        a1 = observation(attempt, outcome, order_status=St.NEW, seq=5)
        b1 = observation(attempt, outcome, ORDER_B, Disp.INCONCLUSIVE, seq=6)
        a2 = observation(attempt, outcome, order_status=St.FILLED, seq=7)
        res = self._replay(base + [R.serialize_liquidation_recovery(r)
                                   for r in (a1, b1, a2)])
        assert res.liquidation_recovery_observations == (a2, b1)
        assert res.liquidation_reconciliation == (attempt.attempt_id,)
        assert res.mutation_reconciliation_required is True

    def test_65_an_observation_before_its_predecessors_is_refused(self):
        base, attempt, outcome = self._base()
        row = self._row(attempt, outcome, seq=5)
        # No outcome yet: the PREPARED alone attributes nothing.
        self._refused(base[:3] + [dict(row, seq=4)])
        # No PREPARED (and no outcome) at all.
        self._refused(base[:2] + [dict(row, seq=3)])
        # Before the trip itself.
        self._refused([header(), dict(row, seq=2)])

    @pytest.mark.parametrize("override,match", [
        (dict(attempt_id="ab" * 32), "different attempt"),
        (dict(source_trip_key="cd" * 32), "different source trip"),
        (dict(status=RiskTripStatus.HALTED_WEEKLY), "HALT status"),
        (dict(prepared_seq=2, trip_record_seq=1), "binds PREPARED seq"),
        (dict(account_fingerprint=fp(OTHER)), "fingerprint"),
        (dict(order_id=ORDER_C), "cannot attribute"),
        (dict(symbol="QQQ"), "symbol does not match"),
        (dict(observed_at=NOW), "before the outcome"),
    ])
    def test_66_wrong_bindings_are_refused(self, override, match):
        base, attempt, outcome = self._base()
        self._refused(base + [self._row(attempt, outcome, seq=5,
                                        **override)], match=match)

    def test_67_wrong_outcome_reference_is_refused(self):
        base, attempt, outcome = self._base()
        row = self._row(attempt, outcome._replace(seq=5), seq=6)
        filler = R.serialize_liquidation_recovery(
            observation(attempt, outcome, seq=5))
        self._refused(base + [filler, row], match="binds outcome seq")

    def test_68_malformed_or_live_rows_are_refused(self):
        base, attempt, outcome = self._base()
        good = self._row(attempt, outcome, seq=5)
        for bad in (dict(good, mode="live"), dict(good, disposition="gone"),
                    dict(good, order_status="pending_new"),
                    dict(good, order_status=None),
                    dict(good, order_symbol=None),
                    dict(good, evidence={"http_status": 404}),
                    dict(good, order_id=ORDER_A.upper())):
            self._refused(base + [bad])
        extra = dict(good)
        extra["raw"] = "{}"
        self._refused(base + [extra])

    def test_69_invalid_sequences_are_refused(self):
        base, attempt, outcome = self._base()
        good = self._row(attempt, outcome, seq=5)
        with pytest.raises(RP.JournalIntegrityError):
            self._replay(base + [dict(good, seq=6)])
        with pytest.raises(RP.JournalIntegrityError):
            self._replay(base + [good, dict(good, seq=5)])
        with pytest.raises(RP.JournalIntegrityError):
            self._replay(base + [dict(good, seq=4)])

    def test_70_rejected_or_ambiguous_attempts_refuse_observations(self):
        trip = trip_record(seq=2)
        attempt = prepared_for(trip, seq=3)
        for out, evidence in ((Out.REJECTED, REJECTED_EVIDENCE),
                              (Out.AMBIGUOUS, None)):
            outcome = outcome_for(attempt, out, evidence=evidence, seq=4)
            rows_ = [header(), trip_payload(seq=2),
                     R.serialize_liquidation_prepared(attempt),
                     R.serialize_liquidation_outcome(outcome)]
            # Built against an ACK of the same seq, so only the outcome
            # state differs.
            ack = outcome._replace(outcome=Out.ACKNOWLEDGED, evidence=None,
                                   observations=DEFAULT_ACK)
            self._refused(rows_ + [self._row(attempt, ack, seq=5)],
                          match="attributes no close order")

    def test_71_observations_cannot_precede_a_second_prepared(self):
        base, attempt, outcome = self._base()
        row = self._row(attempt, outcome, seq=5)
        self._refused(base + [row, dict(base[2], seq=6)], match="already")

    def test_72_the_fold_dispatches_by_exact_name_and_fails_closed(self):
        tree = ast.parse((REPO / "core" /
                          "mutation_journal_replay.py").read_text())
        fold = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)
                and n.name == "_fold_record"][0]
        names = {c.comparators[0].value for c in ast.walk(fold)
                 if isinstance(c, ast.Compare)
                 and isinstance(c.left, ast.Name)
                 and c.left.id == "record_type"
                 and isinstance(c.ops[0], ast.Eq)}
        assert ROW in names
        assert isinstance(fold.body[-1], ast.Raise)
        base, attempt, outcome = self._base()
        row = self._row(attempt, outcome, seq=5)
        for future in ("liquidation_recovery_resolved",
                       "liquidation_reconciled", "operator_override",
                       "risk_rearm"):
            self._refused(base + [dict(row, record_type=future)],
                          match="unknown record_type")
