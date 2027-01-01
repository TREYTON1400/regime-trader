"""
R-W1 (OD-4, B-SNAPSHOT with C-DT): the journal's input boundary.

Before the writer lock is taken, every record is replaced by an exact-typed
SNAPSHOT built only from base-type C slot copies (`str.__str__`,
`int.__int__`, `float.__float__`) and exact NamedTuple rebuilds, so no
caller-defined method ever runs -- not during the snapshot, not under the
lock. A subclass is converted only at the field paths in the explicit,
VERSIONED allowlist; everything else that is not an exact library type is
refused before the lock with `JournalInputTypeError` (pre-write,
non-poisoning). C-DT: datetime/date subclasses and any tzinfo that is not
exactly `datetime.timezone` are refused.

THE ALLOWLIST IS PINNED HERE, ON PURPOSE. Changing any of its sets -- or
adding a record or enum type to the record/intent modules -- fails these
tests until the change is reviewed, `_RW1_ALLOWLIST_VERSION` is bumped and
the expectations below are updated in the same change.
"""
from __future__ import annotations

import datetime as dt
import enum
import os
import pathlib
import tempfile
import threading

import pytest

import core.mutation_journal as J
import core.mutation_journal_record as R
import core.order_intent as O
import tests.journal_fault_injection as FI
import tests.test_cancel_journal_writer as CW
import tests.test_liquidation_journal as LJ
import tests.test_liquidation_outcome as LO
import tests.test_liquidation_recovery as LR
import tests.test_mutation_journal_submission_integrity as SI
import tests.test_submission_determination_journal as SD
import tests.test_submission_observation_journal as SO
from core.mutation_journal import (
    JournalInputTypeError,
    MutationJournalError,
    WriterState,
)
from core.mutation_journal_record import JournalRecordError

UTC = dt.timezone.utc
NOW = dt.datetime(2026, 10, 22, 15, 0, tzinfo=UTC)

#: FULL D8 allowlist v2 (owner-approved): +8 records, +5 enums, +8 field
#: paths (the F-4 observation mirrors); containers unchanged.
EXPECTED_VERSION = 2
EXPECTED_FIELDS = frozenset((
    ('CancelPreparedRecord', 'journal_schema'),
    ('CancelPreparedRecord', 'seq'),
    ('CancelTransitionRecord', 'journal_schema'),
    ('CancelTransitionRecord', 'last_observation.broker_code'),
    ('CancelTransitionRecord', 'last_observation.exception_type'),
    ('CancelTransitionRecord', 'last_observation.http_status'),
    ('CancelTransitionRecord', 'last_observation.note'),
    ('CancelTransitionRecord', 'seq'),
    # FULL D8 v2: the F-4 observation paths, mirrored from the legacy ones.
    ('D8CancelTransitionRecord', 'last_observation.broker_code'),
    ('D8CancelTransitionRecord', 'last_observation.exception_type'),
    ('D8CancelTransitionRecord', 'last_observation.http_status'),
    ('D8CancelTransitionRecord', 'last_observation.note'),
    ('D8TargetSkipRecord', 'last_observation.broker_code'),
    ('D8TargetSkipRecord', 'last_observation.exception_type'),
    ('D8TargetSkipRecord', 'last_observation.http_status'),
    ('D8TargetSkipRecord', 'last_observation.note'),
    ('LiquidationOutcomeRecord', 'journal_schema'),
    ('LiquidationOutcomeRecord', 'observations[*].failure_code'),
    ('LiquidationOutcomeRecord', 'observations[*].http_status'),
    ('LiquidationOutcomeRecord', 'prepared_seq'),
    ('LiquidationOutcomeRecord', 'seq'),
    ('LiquidationOutcomeRecord', 'trip_record_seq'),
    ('LiquidationPreparedRecord', 'journal_schema'),
    ('LiquidationPreparedRecord', 'seq'),
    ('LiquidationPreparedRecord', 'trip_record_seq'),
    ('LiquidationRecoveryObservationRecord', 'evidence.exception_type'),
    ('LiquidationRecoveryObservationRecord', 'evidence.http_status'),
    ('LiquidationRecoveryObservationRecord', 'journal_schema'),
    ('LiquidationRecoveryObservationRecord', 'outcome_seq'),
    ('LiquidationRecoveryObservationRecord', 'prepared_seq'),
    ('LiquidationRecoveryObservationRecord', 'seq'),
    ('LiquidationRecoveryObservationRecord', 'trip_record_seq'),
    ('PreparedRecord', 'client_order_id'),
    ('PreparedRecord', 'id_schema'),
    ('PreparedRecord', 'journal_schema'),
    ('PreparedRecord', 'limit_price'),
    ('PreparedRecord', 'ordinal'),
    ('PreparedRecord', 'qty'),
    ('PreparedRecord', 'seq'),
    ('PreparedRecord', 'symbol'),
    ('PreparedRecord', 'trade_id'),
    ('RiskBaselineRecord', 'equity'),
    ('RiskBaselineRecord', 'journal_schema'),
    ('RiskBaselineRecord', 'seq'),
    ('RiskBaselineRecord', 'week'),
    ('RiskTripAcceptedRecord', 'daily_dd'),
    ('RiskTripAcceptedRecord', 'journal_schema'),
    ('RiskTripAcceptedRecord', 'peak_dd'),
    ('RiskTripAcceptedRecord', 'seq'),
    ('RiskTripAcceptedRecord', 'trip_seq'),
    ('RiskTripAcceptedRecord', 'weekly_dd'),
    ('SubmissionDeterminationRecord', 'journal_schema'),
    ('SubmissionDeterminationRecord', 'seq'),
    ('SubmissionRecoveryObservationRecord', 'journal_schema'),
    ('SubmissionRecoveryObservationRecord', 'seq'),
    ('TransitionRecord', 'client_order_id'),
    ('TransitionRecord', 'journal_schema'),
    ('TransitionRecord', 'last_observation.broker_code'),
    ('TransitionRecord', 'last_observation.exception_type'),
    ('TransitionRecord', 'last_observation.http_status'),
    ('TransitionRecord', 'last_observation.note'),
    ('TransitionRecord', 'seq'),
))
EXPECTED_CONTAINERS = frozenset((
    "CancelPreparedRecord", "CancelTransitionRecord", "PreparedRecord",
    "RiskBaselineRecord", "RiskTripAcceptedRecord", "TransitionRecord",
))
EXPECTED_RECORD_TYPES = (
    "Observation", "PreparedRecord", "TransitionRecord", "JournalHeader",
    "CancelPreparedRecord", "CancelTransitionRecord", "RiskBaselineRecord",
    "RiskBaselineState", "RiskTripAcceptedRecord",
    "LiquidationPreparedRecord", "LiquidationPositionObservation",
    "LiquidationEvidence", "LiquidationOutcomeRecord",
    "LiquidationRecoveryObservationRecord", "SubmissionLookupEvidence",
    "SubmissionRecoveryObservationRecord", "SubmissionObservationState",
    "SubmissionDeterminationRecord", "SubmissionDeterminationState",
    "OrderIntent",
    # FULL D8 v2: exactly the eight D8 record types, in allowlist order.
    "ProcessEpochOpenedRecord", "D8PassOpenedRecord", "D8PassNotRunRecord",
    "D8TargetAdmittedRecord", "D8TargetSkipRecord", "D8CancelPreparedRecord",
    "D8CancelTransitionRecord", "D8PassClosedRecord",
)
EXPECTED_ENUM_TYPES = (
    "JournalState", "JournalSide", "JournalOrderType", "JournalTimeInForce",
    "JournalMode", "CancelJournalState", "RiskBaselineKind",
    "RiskBaselineOrigin", "RiskTripStatus", "LiquidationOperation",
    "LiquidationOutcomeState", "LiquidationPositionResult",
    "LiquidationMalformation", "LiquidationLookupDisposition",
    "LiquidationOrderStatus", "SubmissionObservationKind",
    "SubmissionOrderStatus", "OwnershipSource",
    "SubmissionDeterminationReason", "DeterminationSuitability",
    "DeterminationStaleReason", "IntentKind",
    # FULL D8 v2: exactly the five D8 enums, in allowlist order.
    "D8NotRunReason", "D8SkipDisposition", "D8CancelState", "D8CloseResult",
    "D8CloseReason",
)


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    import socket

    def _boom(*a, **k):
        raise AssertionError("network access attempted")
    monkeypatch.setattr(socket, "create_connection", _boom)
    monkeypatch.setattr(socket.socket, "connect", _boom)


# ---------------------------------------------------------------------------
# 1. The explicit, versioned allowlist
# ---------------------------------------------------------------------------

class TestAllowlistPin:

    def test_version_and_field_paths_are_pinned(self):
        assert J._RW1_ALLOWLIST_VERSION == EXPECTED_VERSION
        assert J._RW1_CANON_FIELDS == EXPECTED_FIELDS
        assert len(EXPECTED_FIELDS) == 62

    def test_containers_are_pinned(self):
        assert J._RW1_CANON_CONTAINERS == EXPECTED_CONTAINERS

    def test_type_tuples_are_explicit_and_pinned(self):
        assert tuple(t.__name__ for t in J._RW1_RECORD_TYPES) == \
            EXPECTED_RECORD_TYPES
        assert tuple(t.__name__ for t in J._RW1_ENUM_TYPES) == \
            EXPECTED_ENUM_TYPES
        assert not hasattr(J, "_rw1_namespace_types")   # no discovery

    def test_drift_detector_every_record_and_enum_type_is_listed(self):
        """A record or enum type added to the record/intent modules fails
        here until it is reviewed into the allowlist (version bump)."""
        records, enums = set(), set()
        # F12 S3 (owner-authorised, D3): `JournalMode` is now DEFINED in the
        # reviewed pure leaf `core.journal_identity` and re-exported by R.
        # The leaf is discovered EXPLICITLY, by name, with the same
        # defined-here filter, so any future enum or record type added to it
        # also fails below until reviewed. No other foreign module is scanned
        # and nothing is exempted by origin.
        import core.journal_identity as JI
        leaf_types = {v for v in vars(JI).values()
                      if isinstance(v, type) and v.__module__ == JI.__name__}
        # F12 S4: the reviewed scalar `JournalProvenanceBinding` joins the
        # leaf; it is neither an enum nor a writer-input record, so it is
        # pinned here by name rather than added to the allowlist.
        assert leaf_types == {JI.JournalMode,
                              JI.JournalProvenanceBinding}, leaf_types
        assert R.JournalMode is JI.JournalMode
        for module in (R, O, JI):
            for value in list(vars(module).values()):
                if not isinstance(value, type) \
                        or value.__module__ != module.__name__:
                    continue
                if issubclass(value, enum.Enum) and len(value.__members__):
                    enums.add(value)
                elif issubclass(value, tuple) and hasattr(value, "_fields"):
                    records.add(value)
        # OWNER-APPROVED EXACT EXEMPTION (FULL D8 row 27): six D8 FOLD-STATE
        # NamedTuples, never writer inputs, excluded from allowlist v2 by
        # the approved contract. By value; any OTHER new NamedTuple still
        # fails until reviewed into the allowlist.
        state_only = {"D8Inventory", "D8JournalState", "D8OperationState",
                      "D8OwnershipContext", "D8Target", "D8TargetState"}
        exempt = {t for t in records if t.__name__ in state_only}
        assert {t.__name__ for t in exempt} == state_only
        assert all(t.__module__ == R.__name__ for t in exempt)
        # exercised: none is allowlisted, serialisable, or named by any
        # writer append signature.
        assert not exempt & set(J._RW1_RECORD_TYPES)
        assert not exempt & set(R.D8_SERIALIZERS)
        import inspect as _inspect
        import re
        for name in dir(J.MutationJournalWriter):
            if name.startswith("append"):
                sig = str(_inspect.signature(
                    getattr(J.MutationJournalWriter, name)))
                for t in state_only:       # identifier-exact match
                    assert not re.search(
                        r"(?<![A-Za-z0-9_])%s(?![A-Za-z0-9_])" % t, sig), \
                        (name, t)
        assert re.search(r"(?<![A-Za-z0-9_])D8Target(?![A-Za-z0-9_])",
                         "(self, x: 'D8Target')")          # control
        assert not re.search(r"(?<![A-Za-z0-9_])D8Target(?![A-Za-z0-9_])",
                             "(self, x: 'D8TargetAdmittedRecord')")
        assert set(J._RW1_RECORD_TYPES) == records - exempt
        assert set(J._RW1_ENUM_TYPES) == enums

    def test_refusal_matches_handlers_of_either_existing_class(self):
        assert issubclass(JournalInputTypeError, MutationJournalError)
        assert issubclass(JournalInputTypeError, JournalRecordError)


# ---------------------------------------------------------------------------
# 2. Accept table: what is converted, what is refused (benign subclasses)
# ---------------------------------------------------------------------------

class BenignTZ(dt.tzinfo):
    def utcoffset(self, d):
        return dt.timedelta(0)

    def dst(self, d):
        return None

    def tzname(self, d):
        return "UTC"


_SUBS = {}


def benign(value):
    base = type(value)
    sub = _SUBS.setdefault(base, type("Benign" + base.__name__, (base,), {}))
    if base is dt.datetime:
        return sub(value.year, value.month, value.day, value.hour,
                   value.minute, value.second, value.microsecond,
                   tzinfo=value.tzinfo)
    if base is dt.date:
        return sub(value.year, value.month, value.day)
    return sub(value)


RECORD_TYPES = tuple(J._RW1_RECORD_TYPES)


def leaves(value, path=()):
    t = type(value)
    if t in (str, int, float, dt.datetime, dt.date):
        yield path, value
        return
    if t in RECORD_TYPES or t is tuple:
        for i, item in enumerate(tuple.__iter__(value)):
            yield from leaves(item, path + (i,))


def replace_at(value, path, new):
    if not path:
        return new
    items = list(tuple.__iter__(value))
    items[path[0]] = replace_at(items[path[0]], path[1:], new)
    return tuple(items) if type(value) is tuple else type(value)._make(items)


def field_path(record, path):
    """'field.sub' with '[*]' for tuple elements, as the allowlist spells it."""
    parts, node = [], record
    for i in path:
        if type(node) is tuple:
            parts.append("[*]")
        else:
            parts.append(("." if parts else "") + type(node)._fields[i])
        node = list(tuple.__iter__(node))[i]
    return "".join(parts)


def _obs():
    return R.Observation(http_status=503, broker_code=40010000,
                         exception_type="HTTPError", note="note")


def _si(base):
    w = SI._writer(base)
    return w, w.close


def e_prepared(base):
    w, c = _si(base)
    return w, c, SI._prep()._replace(seq=w.next_seq), w.append_prepared


def e_prepared_next(base):
    w, c = _si(base)
    return w, c, SI._prep(), w.append_prepared_at_next_seq


def e_transition(base):
    w, c = _si(base)
    p = w.append_prepared_at_next_seq(SI._prep())
    rec = SI._tr(p.client_order_id, R.JournalState.PREPARED,
                 R.JournalState.AMBIGUOUS, None,
                 seq=w.next_seq)._replace(last_observation=_obs())
    return w, c, rec, w.append_transition


def e_transition_next(base):
    w, c = _si(base)
    p = w.append_prepared_at_next_seq(SI._prep())
    rec = SI._tr(p.client_order_id, R.JournalState.PREPARED,
                 R.JournalState.AMBIGUOUS, None)._replace(
                     last_observation=_obs())
    return w, c, rec, w.append_transition_at_next_seq


def e_cancel_prepared(base):
    w, c = _si(base)
    return w, c, CW.prepared(w), w.append_cancel_prepared


def e_cancel_prepared_next(base):
    w, c = _si(base)
    return w, c, CW.prepared(w), w.append_cancel_prepared_at_next_seq


def _legal():
    return sorted(R.CANCEL_LEGAL_TRANSITIONS[R.CancelJournalState.PREPARED],
                  key=lambda s: s.value)[0]


def e_cancel_transition(base):
    w, c = _si(base)
    w.append_cancel_prepared_at_next_seq(CW.prepared(w))
    rec = CW.transition(w, _legal())._replace(last_observation=_obs())
    return w, c, rec, w.append_cancel_transition


def e_cancel_transition_next(base):
    w, c = _si(base)
    w.append_cancel_prepared_at_next_seq(CW.prepared(w))
    rec = CW.transition(w, _legal())._replace(last_observation=_obs())
    return w, c, rec, w.append_cancel_transition_at_next_seq


def e_risk_baseline(base):
    w, c = _si(base)
    return w, c, FI.baseline_record(w), w.append_risk_baseline_at_next_seq


def _lj(base):
    s = LJ.open_session(base)
    return s.writer, s.close


def e_risk_trip(base):
    w, c = _lj(base)
    return w, c, LJ.trip_record(), w.append_risk_trip_accepted_at_next_seq


def e_liq_prepared(base):
    w, c = _lj(base)
    trip = LJ.accept(w)
    return w, c, LJ.prepared_for(trip), \
        w.append_liquidation_prepared_at_next_seq


def e_liq_outcome(base):
    w, c = _lj(base)
    attempt = LO.prepare(w)
    rec = LO.outcome_for(attempt, observations=(LO.succ(), LO.fail()))
    return w, c, rec, w.append_liquidation_outcome_at_next_seq


def e_liq_recovery(base):
    w, c = _lj(base)
    _t, attempt, outcome = LR.acknowledged(w)
    rec = LR.kind(attempt, outcome, "inconclusive_evidence")
    return w, c, rec, w.append_liquidation_recovery_observation_at_next_seq


def e_observation(base):
    s, (p,) = SO.with_prepared(base, SO._prep())
    w = s.writer
    return w, s.close, SO.obs(p, SO.K.ABSENT), \
        w.append_submission_observation_at_next_seq


def e_determination(base):
    s, (p,) = SO.with_prepared(base, SO._prep())
    w = s.writer
    return w, s.close, SD.det(p), w.append_submission_determination_at_next_seq


ENTRIES = {
    "append_prepared": e_prepared,
    "append_prepared_at_next_seq": e_prepared_next,
    "append_transition": e_transition,
    "append_transition_at_next_seq": e_transition_next,
    "append_cancel_prepared": e_cancel_prepared,
    "append_cancel_prepared_at_next_seq": e_cancel_prepared_next,
    "append_cancel_transition": e_cancel_transition,
    "append_cancel_transition_at_next_seq": e_cancel_transition_next,
    "append_risk_baseline_at_next_seq": e_risk_baseline,
    "append_risk_trip_accepted_at_next_seq": e_risk_trip,
    "append_liquidation_prepared_at_next_seq": e_liq_prepared,
    "append_liquidation_outcome_at_next_seq": e_liq_outcome,
    "append_liquidation_recovery_observation_at_next_seq": e_liq_recovery,
    "append_submission_observation_at_next_seq": e_observation,
    "append_submission_determination_at_next_seq": e_determination,
}


def _attempt(setup, transform):
    with tempfile.TemporaryDirectory() as td:
        os.chmod(td, 0o700)
        w, close, rec, append = setup(pathlib.Path(td))
        try:
            before = FI.sha(w.path)
            try:
                append(transform(rec))
                outcome = "ACCEPTED"
            except JournalInputTypeError:
                outcome = "REFUSED"
            unchanged = FI.sha(w.path) == before
            return outcome, w.state, unchanged
        finally:
            close()


def _variants(sample):
    rname = type(sample).__name__
    out = [("container", rname in EXPECTED_CONTAINERS,
            lambda r: type("Benign" + type(r).__name__, (type(r),),
                           {})._make(tuple.__iter__(r)))]
    for path, value in leaves(sample):
        label = field_path(sample, path)
        if type(value) in (str, int, float):
            expect = (rname, label) in EXPECTED_FIELDS
        else:
            expect = False                       # C-DT: never converted
        out.append(("%s-subclass:%s" % (type(value).__name__, label), expect,
                    (lambda p, v: lambda r: replace_at(r, p, benign(v)))(
                        path, value)))
        if type(value) is dt.datetime and value.tzinfo is not None:
            out.append(("foreign-tzinfo:%s" % label, False,
                        (lambda p, v: lambda r: replace_at(
                            r, p, v.replace(tzinfo=BenignTZ())))(path, value)))
    return out


@pytest.mark.parametrize("entry", sorted(ENTRIES))
def test_accept_table(entry):
    setup = ENTRIES[entry]
    assert _attempt(setup, lambda r: r) == ("ACCEPTED", WriterState.READY,
                                            False)
    with tempfile.TemporaryDirectory() as td:
        os.chmod(td, 0o700)
        _w, close, sample, _ = setup(pathlib.Path(td))
        close()
    wrong = []
    for label, expect_accept, fn in _variants(sample):
        outcome, state, unchanged = _attempt(setup, fn)
        if expect_accept:
            ok = outcome == "ACCEPTED" and state is WriterState.READY
        else:
            ok = outcome == "REFUSED" and state is WriterState.READY \
                and unchanged
        if not ok:
            wrong.append((label, outcome, state, unchanged))
    assert wrong == []


def test_accept_table_totals_match_the_v1_census():
    """167 variants: 89 accepted, 78 refused. 31 variants are C-DT shaped
    (datetime/date subclass or foreign tzinfo): 29 of them were accepted
    before R-W1 and are newly refused; 2 were already refused."""
    accepted = refused = cdt = 0
    for entry in sorted(ENTRIES):
        with tempfile.TemporaryDirectory() as td:
            os.chmod(td, 0o700)
            _w, close, sample, _ = ENTRIES[entry](pathlib.Path(td))
            close()
        for label, expect_accept, _ in _variants(sample):
            accepted += expect_accept
            refused += not expect_accept
            cdt += label.startswith(("datetime-subclass", "date-subclass",
                                     "foreign-tzinfo"))
    assert (accepted, refused, cdt) == (89, 78, 31)


# ---------------------------------------------------------------------------
# 3. Purity: hostile subclasses never run, during the snapshot or under lock
# ---------------------------------------------------------------------------

CALLS = []


def note(tag):
    CALLS.append(tag)


class EvilStr(str):
    def __getattribute__(self, name):
        note("str.__getattribute__")
        return str.__getattribute__(self, name)

    def __str__(self):
        note("str.__str__")
        return str.__str__(self)

    def __hash__(self):
        note("str.__hash__")
        return str.__hash__(self)

    def __eq__(self, other):
        note("str.__eq__")
        return str.__eq__(self, other)

    def strip(self, *a):
        note("str.strip")
        return str.strip(self, *a)


class EvilFloat(float):
    def __getattribute__(self, name):
        note("float.__getattribute__")
        return float.__getattribute__(self, name)

    def __float__(self):
        note("float.__float__")
        return float.__float__(self)

    def __repr__(self):
        note("float.__repr__")
        return float.__repr__(self)

    def __eq__(self, other):
        note("float.__eq__")
        return float.__eq__(self, other)

    __hash__ = float.__hash__


class EvilInt(int):
    def __int__(self):
        note("int.__int__")
        return int.__int__(self)

    def __index__(self):
        note("int.__index__")
        return int.__index__(self)

    def __ne__(self, other):
        note("int.__ne__")
        return int.__ne__(self, other)

    def __eq__(self, other):
        note("int.__eq__")
        return int.__eq__(self, other)

    __hash__ = int.__hash__


class EvilDate(dt.datetime):
    def isoformat(self, *a, **k):
        note("datetime.isoformat")
        return dt.datetime.isoformat(self, *a, **k)

    def utcoffset(self):
        note("datetime.utcoffset")
        return dt.datetime.utcoffset(self)


class EvilTZ(dt.tzinfo):
    def utcoffset(self, d):
        note("tzinfo.utcoffset")
        return dt.timedelta(0)

    def dst(self, d):
        return None

    def tzname(self, d):
        return "UTC"


class EvilDay(dt.date):
    def isoformat(self):
        note("date.isoformat")
        return dt.date.isoformat(self)


class EvilPrepared(R.PreparedRecord):
    def __getattribute__(self, name):
        note("record.__getattribute__")
        return R.PreparedRecord.__getattribute__(self, name)

    def __iter__(self):
        note("record.__iter__")
        return R.PreparedRecord.__iter__(self)

    def _replace(self, **kw):
        note("record._replace")
        return R.PreparedRecord._replace(self, **kw)


def _p_transition(w):
    p = w.append_prepared_at_next_seq(SI._prep(2))
    return lambda: w.append_transition_at_next_seq(SI._tr(
        EvilStr(p.client_order_id), R.JournalState.PREPARED,
        R.JournalState.AMBIGUOUS, None))


PROBES = {
    # name: (build(writer) -> append callable, expect "ACCEPTED"/"REFUSED")
    "datetime_subclass_created_at": (lambda w: lambda: w
                                     .append_prepared_at_next_seq(
                                         SI._prep()._replace(created_at=EvilDate(
                                             2026, 10, 22, 14, 30,
                                             tzinfo=UTC))), "REFUSED"),
    "foreign_tzinfo_created_at": (lambda w: lambda: w
                                  .append_prepared_at_next_seq(
                                      SI._prep()._replace(created_at=dt.datetime(
                                          2026, 10, 22, 14, 30,
                                          tzinfo=EvilTZ()))), "REFUSED"),
    "str_subclass_identity_in_transition": (_p_transition, "ACCEPTED"),
    "str_subclass_symbol": (lambda w: lambda: w.append_prepared_at_next_seq(
        SI._prep()._replace(symbol=EvilStr("SPY"))), "ACCEPTED"),
    "record_subclass": (lambda w: lambda: w.append_prepared_at_next_seq(
        EvilPrepared(*SI._prep())), "ACCEPTED"),
    "float_subclass_qty": (lambda w: lambda: w.append_prepared_at_next_seq(
        SI._prep()._replace(qty=EvilFloat(1.0))), "ACCEPTED"),
    "int_subclass_seq_exact_form": (lambda w: lambda: w.append_prepared(
        SI._prep()._replace(seq=EvilInt(w.next_seq))), "ACCEPTED"),
    "cancel_datetime_subclass": (lambda w: lambda: w
                                 .append_cancel_prepared_at_next_seq(
                                     CW.prepared(w)._replace(
                                         created_at=EvilDate(
                                             2026, 10, 22, 14, 30,
                                             tzinfo=UTC))), "REFUSED"),
    "baseline_date_and_float_subclass": (lambda w: lambda: w
                                         .append_risk_baseline_at_next_seq(
                                             FI.baseline_record(w)._replace(
                                                 session=EvilDay(2026, 10, 22),
                                                 equity=EvilFloat(100.0))),
                                         "REFUSED"),
    "str_subclass_cancel_id_not_allowlisted": (
        lambda w: lambda: w.append_cancel_prepared_at_next_seq(
            CW.prepared(w)._replace(cancel_id=EvilStr(CW.CID_A))),
        "REFUSED"),
}


@pytest.mark.parametrize("probe", sorted(PROBES))
def test_hostile_subclasses_never_run(tmp_path, probe):
    build, expect = PROBES[probe]
    w = SI._writer(tmp_path)
    try:
        append = build(w)
        before = FI.sha(w.path)
        CALLS.clear()
        try:
            append()
            outcome = "ACCEPTED"
        except JournalInputTypeError:
            outcome = "REFUSED"
        assert CALLS == []
        assert outcome == expect
        assert w.state is WriterState.READY
        assert (FI.sha(w.path) == before) is (expect == "REFUSED")
    finally:
        w.close()


def test_snapshot_writes_the_same_bytes_as_exact_types(tmp_path):
    files = []
    for name, rec in (("exact", SI._prep()),
                      ("subclass", SI._prep()._replace(
                          qty=type("B", (float,), {})(1.0),
                          symbol=type("S", (str,), {})("SPY")))):
        base = tmp_path / name
        base.mkdir()
        w = SI._writer(base)
        try:
            w.append_prepared_at_next_seq(rec)
            files.append(pathlib.Path(w.path).read_bytes())
        finally:
            w.close()
    assert files[0] == files[1]


def test_all_exact_record_keeps_its_identity():
    rec = SI._prep()._replace(seq=7)
    assert J._rw1_canonical_record(rec, R.PreparedRecord) is rec


def test_converted_record_holds_only_exact_values():
    rec = SI._prep()._replace(seq=7, qty=type("B", (float,), {})(2.0),
                              symbol=type("S", (str,), {})("QQQ"))
    out = J._rw1_canonical_record(rec, R.PreparedRecord)
    assert type(out) is R.PreparedRecord
    assert type(out.qty) is float and out.qty == 2.0
    assert type(out.symbol) is str and out.symbol == "QQQ"


def test_refusal_runs_no_caller_code_under_the_lock(tmp_path):
    """Even the refusal path may touch caller-defined code (here a hostile
    metaclass intercepting attribute reads on the value's class, e.g. the
    `__qualname__` read for the error message). Any such code must run
    BEFORE the writer lock is taken, never under it."""
    w = SI._writer(tmp_path)
    observed = []

    class Meta(type):
        def __getattribute__(cls, name):
            got = w._lock.acquire(blocking=False)
            if got:
                w._lock.release()
            observed.append(not got)            # True => lock was held
            return type.__getattribute__(cls, name)

    class Hostile(float, metaclass=Meta):
        pass
    try:
        before = FI.sha(w.path)
        with pytest.raises(JournalInputTypeError):
            w.append_prepared_at_next_seq(SI._prep()._replace(
                notional=Hostile(1.0)))
        assert observed and not any(observed)
        assert w.state is WriterState.READY and FI.sha(w.path) == before
    finally:
        w.close()


def test_unknown_nested_type_is_refused(tmp_path):
    w = SI._writer(tmp_path)
    try:
        with pytest.raises(JournalInputTypeError):
            w.append_prepared_at_next_seq(SI._prep()._replace(
                symbol=object()))
        assert w.state is WriterState.READY
    finally:
        w.close()


def test_hostile_reentry_cannot_deadlock(tmp_path):
    w = SI._writer(tmp_path)
    try:
        p = w.append_prepared_at_next_seq(SI._prep())
        ran = []

        class Reenter(str):
            def __hash__(self):
                ran.append(1)
                w.state                         # would deadlock under lock
                return str.__hash__(self)
        done = threading.Event()
        box = {}

        def run():
            box["seq"] = w.append_transition_at_next_seq(SI._tr(
                Reenter(p.client_order_id), R.JournalState.PREPARED,
                R.JournalState.AMBIGUOUS, None)).seq
            done.set()
        threading.Thread(target=run, daemon=True).start()
        assert done.wait(10.0), "append did not complete (deadlock)"
        assert ran == []
    finally:
        w.close()


# ---------------------------------------------------------------------------
# 4. `_append_payload`: exact JSON shapes only
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("label,mutate", [
    ("dict-subclass", lambda p: type("D", (dict,), {})(p)),
    ("str-subclass-key", lambda p: {type("K", (str,), {})(k): v
                                    for k, v in p.items()}),
    ("tuple-value", lambda p: dict(p, extra=(1, 2))),
    ("object-value", lambda p: dict(p, extra=object())),
])
def test_append_payload_refuses_non_exact_shapes(tmp_path, label, mutate):
    w = SI._writer(tmp_path)
    try:
        rec = SI._prep()._replace(seq=w.next_seq)
        payload = R.serialize_prepared(rec)
        before = FI.sha(w.path)
        with pytest.raises(JournalInputTypeError):
            w._append_payload(mutate(payload), rec.seq)
        assert w.state is WriterState.READY and FI.sha(w.path) == before
        w._append_payload(payload, rec.seq)              # exact: accepted
        assert w.state is WriterState.READY
    finally:
        w.close()
