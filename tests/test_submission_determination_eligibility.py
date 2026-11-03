"""
tests/test_submission_determination_eligibility.py -- F17 S1 Stage 1.

  * The ADDITIVE client read `lookup_order_evidence_by_client_order_id`:
    exact evidence shape, missing-versus-zero fill, lineage facts, and a
    drift test proving it classifies every failure exactly like the
    UNCHANGED `lookup_order_by_client_order_id` (whose source, and
    `_order_to_dict`'s, are pinned byte-for-byte to the parent commit).
  * The pure eligibility (E1, E5-E8) and its closed reason tokens.
  * The restated consistency rules, pinned equal to the observer's.
  * The pass over real test-local journals with a fake-SDK `AlpacaClient`:
    RECORDED / REFUSED / INSUFFICIENT, aborts, refusals, NOT_RECORDED,
    STOPPED, uncertainty, the guard -- and that every obligation remains
    blocking.

Offline: fake SDK objects, test-local journals, no network.
"""
import ast
import datetime as dt
import hashlib
import pathlib
import types
import uuid

import pytest

import core.mutation_journal_record as R
import core.submission_determination as D
from core.alpaca_client import (
    AlpacaClient,
    OrderEvidenceResult,
    OrderLookupIdentityError,
    OrderLookupOutcome as Out,
)
from core.mutation_journal import MutationJournalError, WriterState
from core.mutation_journal_record import (
    SubmissionDeterminationReason as Reason,
    SubmissionObservationKind as K,
)
from core.mutation_replay_gate import (
    ReplayEligibility,
    classify_replay_eligibility,
)
from tests.test_order_lookup import (
    CID,
    NOT_FOUND_BODY,
    WRONG_CODE_BODY,
    HTML_BODY,
    _FakeOrder,
    _RecordingTrading,
    _client,
    api_error,
)
from tests.test_submission_determination_journal import (
    ACCOUNT,
    C1,
    S,
    T0,
    X,
    Y,
    _open,
    _prep,
    cancel,
    obs,
    resume,
    with_prepared,
)

REPO = pathlib.Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------

def sdk(cid, **over):
    """An SDK-shaped order that meets every S1 condition by default."""
    fields = dict(id=X, client_order_id=cid, symbol="SPY", side="buy",
                  order_type="limit", qty=1.0, filled_qty=0.0,
                  filled_avg_price=None, limit_price=100.0, stop_price=None,
                  status="canceled", time_in_force="day", submitted_at=None,
                  order_class="simple", replaces=None, replaced_by=None,
                  legs=None)
    fields.update(over)
    return types.SimpleNamespace(**fields)


class Trading:
    """`_trading` exposing ONLY `get_order_by_client_id`."""

    def __init__(self, answers=None, default=None):
        self.answers = dict(answers or {})
        self.default = default
        self.calls = []

    def __getattr__(self, name):
        raise AttributeError("_trading.%s is not exposed" % name)

    def get_order_by_client_id(self, client_order_id):
        self.calls.append(client_order_id)
        answer = self.answers.get(client_order_id)
        if answer is None:
            answer = (self.default(client_order_id) if self.default
                      else sdk(client_order_id))
        if isinstance(answer, BaseException):
            raise answer
        return answer


def client_for(trading, *, paper=True, account=ACCOUNT):
    client = AlpacaClient.__new__(AlpacaClient)
    client._paper = paper
    client._account_id = account
    client._trading = trading
    client._with_retry = lambda fn, *a, **k: fn(*a, **k)
    client._rate_limit = lambda: None
    return client


class Clock:
    """Aware-UTC clock advancing one second per read; scriptable."""

    def __init__(self, values=None, raise_after=None):
        self.now = T0 + dt.timedelta(hours=1)
        self.values = list(values or [])
        self.reads = 0
        self.raise_after = raise_after

    def __call__(self):
        self.reads += 1
        if self.raise_after is not None and self.reads > self.raise_after:
            raise TimeoutError("deadline")
        if self.values:
            return self.values.pop(0)
        self.now += dt.timedelta(seconds=1)
        return self.now


def run_pass(base, trading, clock=None, **client_kw):
    s = _open(base, create=False)
    try:
        return D.record_submission_determinations(
            session=s, client=client_for(trading, **client_kw),
            clock=clock or Clock()), s.writer.next_seq
    finally:
        s.close()


def rows(base):
    from tests.test_submission_determination_journal import _path
    return pathlib.Path(_path(base)).read_text().count(
        '"record_type":"submission_determination"')


def seed(base, n=1, states=None):
    s, preps = with_prepared(base, *[_prep(i) for i in range(1, n + 1)],
                             states=states)
    s.close()
    return [p.client_order_id for p in preps]


# ===========================================================================
# 1. The additive client read (U4)
# ===========================================================================

class TestClientEvidenceRead:

    def test_01_found_carries_shaped_order_plus_lineage(self, monkeypatch):
        order = _FakeOrder()
        order.order_class = types.SimpleNamespace(value="simple")
        order.replaces = uuid.UUID(Y)
        order.replaced_by = None
        order.legs = []
        c = _client(monkeypatch, _RecordingTrading(result=order))
        res = c.lookup_order_evidence_by_client_order_id(CID)
        assert type(res) is OrderEvidenceResult
        assert res.outcome is Out.FOUND
        assert res.order == AlpacaClient._order_to_dict(order)
        assert (res.filled_qty_present, res.order_class, res.replaces,
                res.replaced_by, res.legs_present) == (
                    True, "simple", Y, None, False)
        order.legs = [object()]
        assert c.lookup_order_evidence_by_client_order_id(
            CID).legs_present is True

    def test_02_missing_fill_is_distinguishable_from_zero(self, monkeypatch):
        order = _FakeOrder()
        order.filled_qty = None
        c = _client(monkeypatch, _RecordingTrading(result=order))
        res = c.lookup_order_evidence_by_client_order_id(CID)
        # The shaped dict still coerces it to 0.0 (unchanged) ...
        assert res.order["filled_qty"] == 0.0
        # ... but the evidence says it was NOT reported.
        assert res.filled_qty_present is False
        order.filled_qty = 0.0
        assert c.lookup_order_evidence_by_client_order_id(
            CID).filled_qty_present is True

    @pytest.mark.parametrize("raised", [
        api_error(NOT_FOUND_BODY, 404), api_error(WRONG_CODE_BODY, 404),
        api_error(HTML_BODY, 404), api_error(NOT_FOUND_BODY, 403),
        api_error(NOT_FOUND_BODY, 422), api_error(NOT_FOUND_BODY, 400),
        api_error(NOT_FOUND_BODY, 500), api_error(NOT_FOUND_BODY, None),
        TimeoutError("t"), ConnectionResetError("r"), ValueError("v"),
    ], ids=lambda e: "%s-%s" % (type(e).__name__,
                                getattr(e, "status_code", None)))
    def test_03_failure_classification_equals_the_old_lookup(
            self, monkeypatch, raised):
        old = _client(monkeypatch, _RecordingTrading(raises=raised),
                      attempts=1).lookup_order_by_client_order_id(CID)
        new = _client(monkeypatch, _RecordingTrading(raises=raised),
                      attempts=1).lookup_order_evidence_by_client_order_id(
                          CID)
        assert (new.outcome, new.client_order_id, new.order,
                new.http_status, new.broker_code, new.exception_type) == (
                    old.outcome, old.client_order_id, old.order,
                    old.http_status, old.broker_code, old.exception_type)
        assert (new.filled_qty_present, new.order_class, new.replaces,
                new.replaced_by, new.legs_present) == (None,) * 5

    def test_04_identity_mismatch_raises_like_the_old_lookup(
            self, monkeypatch):
        wrong = _FakeOrder(client_order_id="someone-else")
        for name in ("lookup_order_by_client_order_id",
                     "lookup_order_evidence_by_client_order_id"):
            c = _client(monkeypatch, _RecordingTrading(result=wrong))
            with pytest.raises(OrderLookupIdentityError):
                getattr(c, name)(CID)

    def test_05_found_shape_equals_the_old_lookups_order(self, monkeypatch):
        order = _FakeOrder()
        old = _client(monkeypatch, _RecordingTrading(result=order)
                      ).lookup_order_by_client_order_id(CID)
        new = _client(monkeypatch, _RecordingTrading(result=order)
                      ).lookup_order_evidence_by_client_order_id(CID)
        assert new.order == old.order and new.outcome is old.outcome

    def test_06_old_lookup_and_shaping_are_byte_unchanged(self):
        src = (REPO / "core" / "alpaca_client.py").read_text()
        pins = {
            "lookup_order_by_client_order_id":
                "cb5e24b98b8675f3008ef2d3f05a8754331230a2665f24874b0ff9c0ec61f4ff",
            "_order_to_dict":
                "7e0914973571c48b0487f64845b32db2601fe5ac09e2ea052df303f5280b0d87",
        }
        seen = {n.name: hashlib.sha256(
            ast.get_source_segment(src, n).encode()).hexdigest()
            for n in ast.walk(ast.parse(src))
            if isinstance(n, ast.FunctionDef) and n.name in pins}
        assert seen == pins

    def test_07_the_result_ties_lineage_to_found(self):
        with pytest.raises(ValueError):
            OrderEvidenceResult(outcome=Out.ABSENT, client_order_id=CID,
                                order_class="simple")
        with pytest.raises(ValueError):
            OrderEvidenceResult(outcome=Out.FOUND, client_order_id=CID)
        with pytest.raises(Exception):
            OrderEvidenceResult(outcome=Out.ABSENT,
                                client_order_id=CID).outcome = Out.FOUND

    def test_08_the_new_method_is_read_only(self):
        src = (REPO / "core" / "alpaca_client.py").read_text()
        fn = next(n for n in ast.walk(ast.parse(src))
                  if isinstance(n, ast.FunctionDef)
                  and n.name == "lookup_order_evidence_by_client_order_id")
        names = {n.attr for n in ast.walk(fn) if isinstance(n, ast.Attribute)}
        assert "_mutate_once" not in names
        for verb in ("submit_order", "cancel_order", "cancel_order_by_id",
                     "replace_order_by_id", "close_position",
                     "close_all_positions"):
            assert verb not in names, verb


# ===========================================================================
# 2. Pure eligibility (E1, E5-E8)
# ===========================================================================

def _found(cid, **over):
    order = sdk(cid, **over)
    legs = getattr(order, "legs", None)
    return OrderEvidenceResult(
        outcome=Out.FOUND, client_order_id=cid,
        order=AlpacaClient._order_to_dict(order),
        filled_qty_present=getattr(order, "filled_qty", None) is not None,
        order_class=getattr(order, "order_class", None),
        replaces=getattr(order, "replaces", None),
        replaced_by=getattr(order, "replaced_by", None),
        legs_present=bool(legs))


PREP = _prep()._replace(seq=2)
CIDP = PREP.client_order_id

CASES = [
    ({}, None),
    ({"status": "cancelled"}, None), ({"status": "expired"}, None),
    ({"status": "rejected"}, None), ({"status": "CANCELED"}, None),
    ({"status": "new"}, Reason.STATUS_NOT_DEAD),
    ({"status": "partially_filled"}, Reason.STATUS_NOT_DEAD),
    ({"status": "filled"}, Reason.STATUS_NOT_DEAD),
    ({"status": "replaced"}, Reason.STATUS_NOT_DEAD),
    ({"status": "done_for_day"}, Reason.STATUS_NOT_DEAD),
    ({"status": "held"}, Reason.STATUS_NOT_DEAD),
    ({"status": None}, Reason.STATUS_NOT_DEAD),
    ({"filled_qty": None}, Reason.FILL_NOT_REPORTED),
    ({"filled_qty": 0.5}, Reason.FILL_NOT_ZERO),       # dead, partial
    ({"filled_qty": 0.25, "qty": 1.0}, Reason.FILL_NOT_ZERO),
    ({"filled_avg_price": 99.0}, Reason.FILL_NOT_ZERO),
    ({"symbol": "QQQ"}, Reason.FIELD_MISMATCH),
    ({"side": "sell"}, Reason.FIELD_MISMATCH),
    ({"order_type": "market"}, Reason.FIELD_MISMATCH),
    ({"time_in_force": "gtc"}, Reason.FIELD_MISMATCH),
    ({"qty": 2.0}, Reason.FIELD_MISMATCH),
    ({"limit_price": 100.01}, Reason.FIELD_MISMATCH),
    ({"stop_price": 90.0}, Reason.FIELD_MISMATCH),
    ({"id": "not-a-uuid"}, Reason.FIELD_MISMATCH),
    ({"order_class": "bracket"}, Reason.ORDER_CLASS_NOT_SIMPLE),
    ({"order_class": ""}, Reason.ORDER_CLASS_NOT_SIMPLE),
    ({"order_class": None}, Reason.ORDER_CLASS_NOT_SIMPLE),
    ({"replaces": Y}, Reason.REPLACEMENT_PRESENT),
    ({"replaced_by": Y}, Reason.REPLACEMENT_PRESENT),
    ({"legs": [1]}, Reason.LEGS_PRESENT),
    ({"client_order_id": ""}, Reason.IDENTITY_UNATTRIBUTED),
]


class TestEligibility:

    @pytest.mark.parametrize("over,reason", CASES,
                             ids=[repr(o) for o, _ in CASES])
    def test_10_each_condition(self, over, reason):
        got, cand, status = D._classify(CIDP, PREP, _found(CIDP, **over))
        assert got is reason
        if reason is None:
            assert cand == X and status in {s.value
                                            for s in R.S1_DEAD_STATUSES}

    def test_11_partially_filled_then_dead_is_refused(self):
        # A positive fill on a dead order is never eligible (E7).
        got, _, _ = D._classify(CIDP, PREP, _found(
            CIDP, filled_qty=0.4, filled_avg_price=101.0))
        assert got is Reason.FILL_NOT_ZERO
        got, _, _ = D._classify(CIDP, PREP, _found(
            CIDP, filled_qty=-0.0))
        assert got is Reason.FILL_NOT_ZERO

    @pytest.mark.parametrize("outcome,reason", [
        (Out.ABSENT, Reason.LOOKUP_ABSENT),
        (Out.INCONCLUSIVE, Reason.LOOKUP_INCONCLUSIVE),
        (Out.PERMANENT_FAILURE, Reason.LOOKUP_PERMANENT_FAILURE)])
    def test_12_non_found_outcomes(self, outcome, reason):
        res = OrderEvidenceResult(outcome=outcome, client_order_id=CIDP)
        assert D._classify(CIDP, PREP, res) == (reason, None, None)

    @pytest.mark.parametrize("echo", ["other", None])
    def test_13_a_different_echoed_identity_aborts(self, echo):
        # `None` is str-coerced to "None" by the UNCHANGED `_order_to_dict`,
        # a non-empty different identity: it aborts (fail closed).
        with pytest.raises(D.SubmissionDeterminationAborted) as info:
            D._classify(CIDP, PREP, _found(CIDP, client_order_id=echo))
        assert info.value.reason is D.DeterminationAbortReason.\
            IDENTITY_MISMATCH

    def test_14_notional_intent(self):
        notional = _prep(qty=None, notional=5.0)._replace(seq=2)
        cid = notional.client_order_id
        assert D._classify(cid, notional, _found(cid))[0] is \
            Reason.NOTIONAL_INTENT

    def test_15_evidence_shape_is_exact(self):
        good = _found(CIDP)
        assert D._evidence_shape_ok(good, CIDP)
        assert not D._evidence_shape_ok(good, "other")
        assert not D._evidence_shape_ok(object(), CIDP)
        bad = OrderEvidenceResult(
            outcome=Out.FOUND, client_order_id=CIDP,
            order=dict(good.order, qty=1), filled_qty_present=True,
            order_class="simple", legs_present=False)
        assert not D._evidence_shape_ok(bad, CIDP)
        bad = good.__class__(**{**good.__dict__, "filled_qty_present": 1})
        assert not D._evidence_shape_ok(bad, CIDP)


class TestConsistencyDrift:

    CORPUS = [{}, {"symbol": "BTC/USD"}, {"symbol": "BTCUSD"},
              {"side": "sell"}, {"order_type": "market", "limit_price": None},
              {"order_type": "market"}, {"limit_price": None},
              {"limit_price": 100.0000001}, {"qty": 1}, {"qty": None},
              {"qty": float("nan")}, {"stop_price": 1.0},
              {"time_in_force": "gtc"}, {"symbol": None}, {"side": None}]

    @pytest.mark.parametrize("over", CORPUS, ids=[repr(c) for c in CORPUS])
    def test_20_restated_rules_equal_the_observers(self, over):
        from core.submission_recovery_observer import _mismatched_fields
        order = AlpacaClient._order_to_dict(sdk(CIDP, **over))
        order.update({k: v for k, v in over.items()
                      if k in ("qty", "limit_price")})
        for prep in (PREP, _prep(order_type=R.JournalOrderType.MARKET
                                 )._replace(seq=2)):
            assert D._mismatched_fields(prep, order) == \
                _mismatched_fields(prep, order)


# ===========================================================================
# 3. The pass, over real test-local journals
# ===========================================================================

class TestPass:

    def test_30_no_obligations_makes_no_contact(self, tmp_path):
        s, _ = with_prepared(tmp_path, _prep(),
                             states=[((S.PREPARED, S.REJECTED, None),)])
        s.close()
        t = Trading()
        result, _ = run_pass(tmp_path, t)
        assert result.status is D.DeterminationPassStatus.NO_OBLIGATIONS
        assert t.calls == [] and result.intents == ()

    def test_31_eligible_is_recorded_and_still_blocks(self, tmp_path):
        (cid,) = seed(tmp_path)
        result, _ = run_pass(tmp_path, Trading())
        assert result.status is D.DeterminationPassStatus.EVALUATED
        assert result.lookups == 1
        (one,) = result.intents
        assert one.outcome is D.DeterminationOutcome.RECORDED
        assert one.reason is None and one.remains_blocking is True
        assert one.suitability is R.DeterminationSuitability.CURRENT
        assert result.obligations_remaining_blocking == (cid,)
        assert rows(tmp_path) == 1
        session = _open(tmp_path, create=False)
        try:
            assert session.replay.reconciliation == (cid,)
            assert classify_replay_eligibility(session).eligibility is \
                ReplayEligibility.RECONCILIATION_REQUIRED
        finally:
            session.close()

    def test_32_ineligible_is_refused_and_writes_nothing(self, tmp_path):
        (cid,) = seed(tmp_path)
        result, _ = run_pass(tmp_path, Trading(
            {cid: sdk(cid, status="new")}))
        (one,) = result.intents
        assert one.outcome is D.DeterminationOutcome.REFUSED
        assert one.reason is Reason.STATUS_NOT_DEAD
        assert one.suitability is R.DeterminationSuitability.NONE
        assert rows(tmp_path) == 0

    def test_33_shared_candidate_second_is_insufficient(self, tmp_path):
        a, b = sorted(seed(tmp_path, 2))
        result, _ = run_pass(tmp_path, Trading())       # both answer X
        got = {i.client_order_id: (i.outcome, i.reason)
               for i in result.intents}
        assert got[a] == (D.DeterminationOutcome.RECORDED, None)
        assert got[b] == (D.DeterminationOutcome.INSUFFICIENT,
                          Reason.IDENTITY_AMBIGUOUS_AT_VENUE)
        assert rows(tmp_path) == 1

    def test_34_cancel_references_are_disclosed(self, tmp_path):
        s, (p,) = with_prepared(tmp_path, _prep())
        cancel(s.writer, C1, X)
        s.close()
        result, _ = run_pass(tmp_path, Trading())
        (one,) = result.intents
        assert one.outcome is D.DeterminationOutcome.RECORDED
        assert (one.cancel_reference_count,
                one.cancel_reference_unexplained) == (1, True)
        r = resume(tmp_path)
        try:
            (d,) = r.result.submission_determinations.latest
            assert d.referencing_cancel_ids == (C1,)
        finally:
            r.writer.close()

    def test_35_legacy_duplicate_aborts_before_any_lookup(self, tmp_path):
        seed(tmp_path, 3, states=[
            (), ((S.PREPARED, S.ACKNOWLEDGED, Y),),
            ((S.PREPARED, S.ACKNOWLEDGED, Y),)])
        t = Trading()
        with pytest.raises(D.SubmissionDeterminationAborted) as info:
            run_pass(tmp_path, t)
        assert info.value.reason is \
            D.DeterminationAbortReason.BROKER_ID_CONFLICT
        assert t.calls == [] and rows(tmp_path) == 0

    def test_36_provenance_mismatch_aborts_before_any_lookup(self, tmp_path):
        seed(tmp_path)
        for kw in ({"account": "acct-other"}, {"paper": False}):
            t = Trading()
            with pytest.raises(D.SubmissionDeterminationAborted) as info:
                run_pass(tmp_path, t, **kw)
            assert info.value.reason is \
                D.DeterminationAbortReason.PROVENANCE_MISMATCH
            assert t.calls == []

    def test_37_wrong_client_type_is_refused(self, tmp_path):
        seed(tmp_path)
        s = _open(tmp_path, create=False)
        try:
            client = client_for(Trading())
            client.lookup_order_evidence_by_client_order_id = lambda c: None
            with pytest.raises(D.SubmissionDeterminationRefused) as info:
                D.record_submission_determinations(session=s, client=client)
            assert info.value.reason is \
                D.DeterminationRefusal.INVALID_CLIENT
            with pytest.raises(D.SubmissionDeterminationRefused):
                D.record_submission_determinations(
                    session=s, client=types.SimpleNamespace())
        finally:
            s.close()

    def test_38_identity_mismatch_aborts_and_writes_nothing(self, tmp_path):
        (cid,) = seed(tmp_path)
        with pytest.raises(D.SubmissionDeterminationAborted) as info:
            run_pass(tmp_path, Trading(
                {cid: sdk(cid, client_order_id="someone-else")}))
        assert info.value.reason is \
            D.DeterminationAbortReason.IDENTITY_MISMATCH
        assert rows(tmp_path) == 0

    def test_39_deadline_from_the_clock_propagates_before_any_append(
            self, tmp_path):
        seed(tmp_path, 2)
        with pytest.raises(TimeoutError):
            run_pass(tmp_path, Trading(), clock=Clock(raise_after=2))
        assert rows(tmp_path) == 0

    def test_40_clock_regression_mid_pass_records_nothing(self, tmp_path):
        seed(tmp_path, 2)
        late = T0 + dt.timedelta(hours=2)
        result, _ = run_pass(tmp_path, Trading(), clock=Clock(
            values=[late, late + dt.timedelta(seconds=1), late]))
        assert result.status is D.DeterminationPassStatus.NOT_RECORDED
        assert result.pass_reason is \
            D.DeterminationPassReason.CLOCK_REGRESSION
        assert all(i.outcome is D.DeterminationOutcome.NOT_ATTEMPTED
                   and i.remains_blocking for i in result.intents)
        assert rows(tmp_path) == 0

    def test_41_entry_clock_problems_are_refused(self, tmp_path):
        seed(tmp_path)
        with pytest.raises(D.SubmissionDeterminationRefused) as info:
            run_pass(tmp_path, Trading(), clock=Clock(
                values=[dt.datetime(2026, 1, 1)]))
        assert info.value.reason is D.DeterminationRefusal.CLOCK_INVALID
        with pytest.raises(D.SubmissionDeterminationRefused) as info:
            run_pass(tmp_path, Trading(), clock=Clock(
                values=[T0 - dt.timedelta(days=1)]))
        assert info.value.reason is D.DeterminationRefusal.CLOCK_REGRESSION

    def test_42_malformed_lookup_result_records_nothing(self, tmp_path,
                                                        monkeypatch):
        seed(tmp_path)
        monkeypatch.setattr(
            AlpacaClient, "lookup_order_evidence_by_client_order_id",
            lambda self, cid: "not a result")
        result, _ = run_pass(tmp_path, Trading())
        assert result.status is D.DeterminationPassStatus.NOT_RECORDED
        assert result.pass_reason is \
            D.DeterminationPassReason.MALFORMED_LOOKUP_RESULT
        assert rows(tmp_path) == 0

    def test_43_pre_write_refusal_stops_after_a_definite_prefix(
            self, tmp_path, monkeypatch):
        a, b = sorted(seed(tmp_path, 2))
        trading = Trading({b: sdk(b, id=Y)})
        from core.mutation_journal import MutationJournalWriter as W
        orig = W.append_submission_determination_at_next_seq
        calls = []

        def refuse_second(self, record):
            calls.append(record.client_order_id)
            if len(calls) == 2:
                raise MutationJournalError("injected pre-write refusal")
            return orig(self, record)
        monkeypatch.setattr(W, "append_submission_determination_at_next_seq",
                            refuse_second)
        result, _ = run_pass(tmp_path, trading)
        assert result.status is D.DeterminationPassStatus.STOPPED
        assert result.pass_reason is D.DeterminationPassReason.APPEND_REFUSED
        got = {i.client_order_id: i.outcome for i in result.intents}
        assert got == {a: D.DeterminationOutcome.RECORDED,
                       b: D.DeterminationOutcome.NOT_ATTEMPTED}
        assert rows(tmp_path) == 1

    def test_44_poisoned_append_is_uncertain(self, tmp_path, monkeypatch):
        seed(tmp_path)
        import core.mutation_journal as J

        def _fail(fd):
            raise OSError("barrier")
        monkeypatch.setattr(J, "_durability_barrier", _fail)
        with pytest.raises(D.SubmissionDeterminationAppendUncertain) as info:
            run_pass(tmp_path, Trading())
        assert info.value.recorded == ()
        assert info.value.obligations_remaining_blocking

    def test_45_nested_pass_is_refused_busy(self, tmp_path, monkeypatch):
        (cid,) = seed(tmp_path)
        nested = []

        def answer(c):
            s2 = types.SimpleNamespace()
            try:
                D.record_submission_determinations(session=s2, client=None)
            except D.SubmissionDeterminationRefused as exc:
                nested.append(exc.reason)
            return sdk(c)
        run_pass(tmp_path, Trading(default=answer))
        assert nested == [D.DeterminationRefusal.DETERMINER_BUSY]

    def test_46_session_and_writer_preconditions(self, tmp_path):
        seed(tmp_path)
        with pytest.raises(D.SubmissionDeterminationRefused) as info:
            D.record_submission_determinations(session=object(),
                                               client=None)
        assert info.value.reason is D.DeterminationRefusal.INVALID_SESSION
        s = _open(tmp_path, create=False)
        s.writer._poison()
        try:
            with pytest.raises(D.SubmissionDeterminationRefused) as info:
                D.record_submission_determinations(
                    session=s, client=client_for(Trading()))
            assert info.value.reason is \
                D.DeterminationRefusal.WRITER_NOT_READY
            assert s.writer.state is WriterState.POISONED
        finally:
            s.close()

    def test_47_prior_inconsistent_candidate_makes_it_insufficient(
            self, tmp_path):
        s, (p,) = with_prepared(tmp_path, _prep())
        s.writer.append_submission_observation_at_next_seq(
            obs(p, K.INCONSISTENT_FIELDS, candidate_broker_order_id=Y))
        s.close()
        result, _ = run_pass(tmp_path, Trading())
        (one,) = result.intents
        assert (one.outcome, one.reason) == (
            D.DeterminationOutcome.INSUFFICIENT,
            Reason.IDENTITY_UNSTABLE_AT_VENUE)
        assert rows(tmp_path) == 0

    def test_48_the_result_has_no_clearance_or_authority_field(self):
        for cls in (D.DeterminationIntentResult,
                    D.SubmissionDeterminationPassResult):
            for name in cls._fields:
                for word in ("clear", "release", "authorit", "admit",
                             "safe", "eligible_to"):
                    assert word not in name, (cls.__name__, name)
        assert D.DeterminationIntentResult._field_defaults == {
            "remains_blocking": True}
        assert D.SubmissionDeterminationPassResult._field_defaults == {
            "pass_reason": None}
