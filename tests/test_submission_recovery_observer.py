"""
tests/test_submission_recovery_observer.py -- F17 Slice B.

The isolated submission-recovery OBSERVER: one exact client-order-id lookup
per outstanding obligation, classified, reported -- and NOTHING resolved.

Every test builds a real journal under `tmp_path` through the real writer
and the real verified replay, and drives the observer with an injected fake
client. No connected broker client is ever constructed; real broker and
network entry points are trapped and must never be reached.
"""
import ast
import datetime as dt
import math
import pathlib
import socket
import uuid

import pytest

import core.submission_recovery_observer as OBS
from core.alpaca_client import (
    OrderEvidenceResult,
    OrderLookupIdentityError,
    OrderLookupOutcome,
    OrderLookupResult,
)
from core.mutation_journal import MutationJournalWriter, account_fingerprint
from core.mutation_journal_record import (
    RECONCILIATION_STATES,
    SEQ_UNASSIGNED,
    JournalMode,
    JournalOrderType,
    JournalSide,
    JournalState,
    JournalTimeInForce,
    TransitionRecord,
    JOURNAL_SCHEMA,
    new_prepared_record,
)
from core.mutation_journal_replay import resume_journal
from core.mutation_journal_session import open_journal_session
from core.mutation_replay_gate import (
    ReplayEligibility,
    classify_replay_eligibility,
)
from core.order_intent import IntentKind, new_intent
from core.submission_recovery_observer import (
    AbortReason,
    ObservationKind,
    SubmissionObservationAborted,
    SubmissionObservationReport,
    classify_observation,
    observe_submission_debt,
)

ACCOUNT = "7b2f1e04-9a1c-4c1f-8a3e-5d9b2c6f1a77"
OTHER_ACCOUNT = "1c9d3a55-2b6e-4f80-9d11-8e7a4c2b0f31"
TRADE = "81753ae0-5dbc-4db3-97f9-1769a59f0b61"
T0 = dt.datetime(2026, 10, 23, 14, 30, tzinfo=dt.timezone.utc)
S = JournalState
REPO = pathlib.Path(__file__).resolve().parent.parent

LIVE_STATUSES = sorted(OBS._KNOWN_LIVE_STATUSES)
DEAD_STATUSES = sorted(OBS._TERMINAL_DEAD_STATUSES)


# ---------------------------------------------------------------------------
# Traps
# ---------------------------------------------------------------------------

BROKER_CALLS = []


@pytest.fixture(autouse=True)
def _trap_real_broker(monkeypatch):
    import core.alpaca_client as AC
    from alpaca.trading.client import TradingClient

    BROKER_CALLS.clear()

    def bomb(name):
        def _boom(*a, **k):
            BROKER_CALLS.append(name)
            raise AssertionError("real broker access attempted: %s" % name)
        return _boom

    monkeypatch.setattr(socket, "create_connection",
                        bomb("socket.create_connection"))
    monkeypatch.setattr(socket.socket, "connect", bomb("socket.connect"))
    for name in ("cancel_all_orders", "cancel_order", "liquidate_all",
                 "_mutate_once", "_with_retry", "get_position",
                 "get_positions", "lookup_order_by_client_order_id",
                 "lookup_order_evidence_by_client_order_id",
                 "lookup_order_by_broker_order_id"):
        if hasattr(AC.AlpacaClient, name):
            monkeypatch.setattr(AC.AlpacaClient, name, bomb("client." + name))
    for name in ("submit_order", "cancel_order_by_id", "cancel_orders",
                 "replace_order_by_id", "close_all_positions",
                 "close_position", "get_order_by_id",
                 "get_order_by_client_id"):
        if hasattr(TradingClient, name):
            monkeypatch.setattr(TradingClient, name, bomb("sdk." + name))
    yield
    assert BROKER_CALLS == [], BROKER_CALLS


class FakeClient:
    """
    Exposes ONLY the three members the observer may use. Any other attribute
    access is recorded and fails, so a mutation or reroute is visible.
    """

    _ALLOWED = ("is_paper", "account_identity",
                "lookup_order_evidence_by_client_order_id")

    def __init__(self, answers=None, *, is_paper=True, account=ACCOUNT):
        object.__setattr__(self, "_answers", dict(answers or {}))
        object.__setattr__(self, "_is_paper", is_paper)
        object.__setattr__(self, "_account", account)
        object.__setattr__(self, "calls", [])
        object.__setattr__(self, "touched", [])

    def __getattribute__(self, name):
        if name.startswith("_") or name in ("calls", "touched") \
                or name in FakeClient._ALLOWED:
            return object.__getattribute__(self, name)
        object.__getattribute__(self, "touched").append(name)
        raise AssertionError("observer touched client.%s" % name)

    @property
    def is_paper(self):
        return object.__getattribute__(self, "_is_paper")

    def account_identity(self):
        return object.__getattribute__(self, "_account")

    def lookup_order_evidence_by_client_order_id(self, client_order_id):
        self.calls.append(client_order_id)
        answer = object.__getattribute__(self, "_answers").get(client_order_id)
        if isinstance(answer, BaseException):
            raise answer
        if callable(answer):
            return answer(client_order_id)
        if answer is None:
            return OrderEvidenceResult(
                outcome=OrderLookupOutcome.INCONCLUSIVE,
                client_order_id=client_order_id)
        return answer


# ---------------------------------------------------------------------------
# Journal builders (test-local only)
# ---------------------------------------------------------------------------

def _path(tmp_path):
    return str(tmp_path / "mj" / "paper" / "journal.jsonl")


def _prep(ordinal, *, order_type=JournalOrderType.LIMIT, qty=1.0,
          notional=None, limit_price=100.0,
          tif=JournalTimeInForce.DAY, symbol="SPY"):
    return new_prepared_record(
        new_intent(TRADE, IntentKind.ENTRY, ordinal), symbol=symbol,
        side=JournalSide.BUY, order_type=order_type, time_in_force=tif,
        created_at=T0, seq=SEQ_UNASSIGNED, qty=qty, notional=notional,
        limit_price=limit_price)


_PATHS = {
    S.PREPARED: [],
    S.AMBIGUOUS: [(S.PREPARED, S.AMBIGUOUS, None)],
    S.UNRESOLVED: [(S.PREPARED, S.UNRESOLVED, None)],
    S.LOOKUP_REPORTED_ABSENT: [(S.PREPARED, S.LOOKUP_REPORTED_ABSENT, None)],
    S.ACKNOWLEDGED: [(S.PREPARED, S.ACKNOWLEDGED, "ack")],
    S.REJECTED: [(S.PREPARED, S.REJECTED, None)],
}


def _build(tmp_path, specs):
    """
    specs: list of (ordinal, final_state, prepared_kwargs, known_broker_id).
    Returns {ordinal: client_order_id}.
    """
    w = MutationJournalWriter.create(
        mode=JournalMode.PAPER, account_id=ACCOUNT, base=str(tmp_path),
        path=_path(tmp_path))
    ids = {}
    try:
        for ordinal, final, kwargs, known in specs:
            p = w.append_prepared_at_next_seq(_prep(ordinal, **kwargs))
            cid = p.client_order_id
            ids[ordinal] = cid
            for prev, nxt, broker in _PATHS[final]:
                bid = known if broker == "ack" or (
                    known and nxt is S.UNRESOLVED) else None
                w.append_transition_at_next_seq(TransitionRecord(
                    journal_schema=JOURNAL_SCHEMA, client_order_id=cid,
                    seq=SEQ_UNASSIGNED, prev_state=prev, state=nxt,
                    transition_at=T0, broker_order_id=bid,
                    last_observation=None))
    finally:
        w.close()
    return ids


def _replay(tmp_path):
    resumed = resume_journal(mode=JournalMode.PAPER, account_id=ACCOUNT,
                             base=str(tmp_path), path=_path(tmp_path))
    resumed.writer.close()
    return resumed.result


def _order(cid, **over):
    order = {"id": str(uuid.uuid5(uuid.NAMESPACE_URL, cid)),
             "client_order_id": cid, "symbol": "SPY", "side": "buy",
             "type": "limit", "qty": 1.0, "filled_qty": 0.0,
             "filled_avg_price": None, "limit_price": 100.0,
             "stop_price": None, "status": "new", "time_in_force": "day"}
    # VALID FILL EVIDENCE BY DEFAULT. A positive fill carries a finite,
    # positive average price unless the test sets one explicitly -- so a
    # fill-price defect is only ever introduced on purpose.
    if "filled_avg_price" not in over:
        fill = over.get("filled_qty", 0.0)
        if type(fill) in (int, float) and math.isfinite(fill) and fill > 0:
            order["filled_avg_price"] = 100.0
    order.update(over)
    return order


def _found(cid, *, present=None, **over):
    """A FOUND evidence result. `filled_qty_present` follows the order's own
    fill unless the test states it."""
    order = _order(cid, **over)
    return OrderEvidenceResult(
        outcome=OrderLookupOutcome.FOUND, client_order_id=cid, order=order,
        filled_qty_present=(order["filled_qty"] is not None
                            if present is None else present),
        legs_present=False)


def _unreported(cid, **over):
    """What the genuine client returns when the SDK's `filled_qty` is None:
    the shaped order says 0.0 and only the presence fact tells."""
    return _found(cid, present=False, filled_qty=0.0, **over)


def _single(tmp_path, state=S.AMBIGUOUS, **kwargs):
    ids = _build(tmp_path, [(1, state, kwargs, None)])
    return ids[1], _replay(tmp_path)


def _observe_one(tmp_path, answer, state=S.AMBIGUOUS, **kwargs):
    cid, replay = _single(tmp_path, state, **kwargs)
    client = FakeClient({cid: answer(cid) if callable(answer) else answer})
    report = observe_submission_debt(replay=replay, client=client)
    assert client.calls == [cid] and client.touched == []
    assert len(report.observations) == 1
    return cid, report.observations[0]


ELIGIBLE = [S.PREPARED, S.AMBIGUOUS, S.UNRESOLVED, S.LOOKUP_REPORTED_ABSENT]


# ===========================================================================
# 1. Classification, from every eligible starting state
# ===========================================================================

class TestClassification:

    @pytest.mark.parametrize("state", ELIGIBLE, ids=lambda s: s.value)
    @pytest.mark.parametrize("case", [
        ("filled", dict(status="filled", filled_qty=1.0),
         ObservationKind.TERMINAL_FILLED),
        ("working", dict(status="new"), ObservationKind.WORKING),
        ("dead", dict(status="canceled"), ObservationKind.TERMINAL_DEAD),
        ("unknown", dict(status="weird_new_status"),
         ObservationKind.UNKNOWN_STATUS),
        ("inconsistent", dict(symbol="QQQ"),
         ObservationKind.INCONSISTENT_FIELDS),
    ], ids=lambda c: c[0])
    def test_01_found_categories_from_every_state(self, tmp_path, state,
                                                  case):
        _, over, kind = case
        cid, obs = _observe_one(tmp_path, lambda c: _found(c, **over), state)
        assert obs.kind is kind
        assert obs.starting_state is state
        assert obs.remains_blocking is True

    @pytest.mark.parametrize("state", ELIGIBLE, ids=lambda s: s.value)
    @pytest.mark.parametrize("outcome,kind", [
        (OrderLookupOutcome.ABSENT, ObservationKind.ABSENT),
        (OrderLookupOutcome.INCONCLUSIVE,
         ObservationKind.LOOKUP_INCONCLUSIVE),
        (OrderLookupOutcome.PERMANENT_FAILURE,
         ObservationKind.LOOKUP_PERMANENT_FAILURE),
    ], ids=lambda x: getattr(x, "value", x))
    def test_02_non_found_outcomes_from_every_state(self, tmp_path, state,
                                                    outcome, kind):
        cid, obs = _observe_one(tmp_path, lambda c: OrderEvidenceResult(
            outcome=outcome, client_order_id=c, http_status=404,
            broker_code=40410000, exception_type="APIError"), state)
        assert obs.kind is kind and obs.broker_order_id is None
        assert obs.http_status == 404 and obs.broker_code == 40410000
        assert obs.exception_type == "APIError"
        assert obs.remains_blocking is True

    @pytest.mark.parametrize("status", LIVE_STATUSES)
    def test_03_every_live_status_is_working(self, tmp_path, status):
        _, obs = _observe_one(tmp_path, lambda c: _found(c, status=status))
        assert obs.kind is ObservationKind.WORKING and obs.status == status

    @pytest.mark.parametrize("status", DEAD_STATUSES)
    def test_04_every_dead_status_is_terminal_dead_even_partially_filled(
            self, tmp_path, status):
        _, obs = _observe_one(tmp_path, lambda c: _found(
            c, status=status, filled_qty=0.4))
        assert obs.kind is ObservationKind.TERMINAL_DEAD
        assert obs.filled_quantity == 0.4

    @pytest.mark.parametrize("status", [None, "", 7, "FILLED_PLUS",
                                        "pending_new_thing"])
    def test_05_unknown_or_missing_status(self, tmp_path, status):
        _, obs = _observe_one(tmp_path, lambda c: _found(c, status=status))
        assert obs.kind is ObservationKind.UNKNOWN_STATUS
        assert obs.status is None

    def test_06_pending_cancel_is_working_not_dead(self, tmp_path):
        """The wider `_CANCELLED_STATUSES` must not leak in."""
        _, obs = _observe_one(tmp_path, lambda c: _found(
            c, status="pending_cancel"))
        assert obs.kind is ObservationKind.WORKING

    def test_07_found_carries_canonical_broker_id(self, tmp_path):
        cid, obs = _observe_one(tmp_path, lambda c: _found(c))
        assert obs.broker_order_id == str(uuid.uuid5(uuid.NAMESPACE_URL,
                                                     cid))


# ===========================================================================
# 2. Exact field comparison
# ===========================================================================

class TestFieldComparison:

    @pytest.mark.parametrize("field,value", [
        ("symbol", "QQQ"), ("symbol", "spy"), ("symbol", None),
        ("side", "sell"), ("side", "BUY"), ("side", None),
        ("type", "market"), ("type", None),
        ("time_in_force", "gtc"), ("time_in_force", None),
        ("qty", 2.0), ("qty", 1.0000001), ("qty", float("nan")),
        ("qty", float("inf")), ("qty", "1.0"), ("qty", True), ("qty", None),
        ("limit_price", 100.01), ("limit_price", None),
        ("limit_price", float("nan")), ("limit_price", "100.0"),
        ("stop_price", 99.0),
        ("id", "not-a-uuid"), ("id", None),
        ("filled_qty", -1.0), ("filled_qty", 2.0),
        ("filled_qty", float("nan")), ("filled_qty", None),
    ])
    def test_10_any_mismatch_is_inconsistent(self, tmp_path, field, value):
        _, obs = _observe_one(tmp_path, lambda c: _found(c, **{field: value}))
        assert obs.kind is ObservationKind.INCONSISTENT_FIELDS
        assert field in obs.mismatched_fields
        assert obs.broker_order_id is None and obs.status is None

    def test_11_uppercase_uuid_is_not_canonical(self, tmp_path):
        _, obs = _observe_one(tmp_path, lambda c: _found(
            c, id=str(uuid.uuid4()).upper()))
        assert obs.kind is ObservationKind.INCONSISTENT_FIELDS
        assert "id" in obs.mismatched_fields

    def test_12_filled_must_report_full_quantity(self, tmp_path):
        _, obs = _observe_one(tmp_path, lambda c: _found(
            c, status="filled", filled_qty=0.5))
        assert obs.kind is ObservationKind.INCONSISTENT_FIELDS
        assert obs.mismatched_fields == ("filled_qty",)

    def test_13_market_order_requires_absent_limit(self, tmp_path):
        kwargs = dict(order_type=JournalOrderType.MARKET, limit_price=None)
        (tmp_path / "a").mkdir()
        (tmp_path / "b").mkdir()
        _, ok = _observe_one(tmp_path / "a", lambda c: _found(
            c, type="market", limit_price=None), **kwargs)
        assert ok.kind is ObservationKind.WORKING
        _, bad = _observe_one(tmp_path / "b", lambda c: _found(
            c, type="market", limit_price=100.0), **kwargs)
        assert bad.kind is ObservationKind.INCONSISTENT_FIELDS
        assert "limit_price" in bad.mismatched_fields

    def test_14_notional_intent_is_never_comparable(self, tmp_path):
        kwargs = dict(order_type=JournalOrderType.MARKET, qty=None,
                      notional=50.0, limit_price=None)
        _, obs = _observe_one(tmp_path, lambda c: _found(
            c, type="market", limit_price=None, qty=None), **kwargs)
        assert obs.kind is ObservationKind.INCONSISTENT_FIELDS
        assert "qty" in obs.mismatched_fields

    def test_15_no_symbol_normalisation(self, tmp_path):
        """A crypto order shaped as BTCUSD is NOT the recorded BTC/USD."""
        kwargs = dict(symbol="BTC/USD", tif=JournalTimeInForce.GTC)
        _, obs = _observe_one(tmp_path, lambda c: _found(
            c, symbol="BTCUSD", time_in_force="gtc"), **kwargs)
        assert obs.kind is ObservationKind.INCONSISTENT_FIELDS
        assert obs.mismatched_fields == ("symbol",)

    def test_16_found_without_order_body(self, tmp_path):
        _, obs = _observe_one(tmp_path, lambda c: OrderEvidenceResult(
            outcome=OrderLookupOutcome.FOUND, client_order_id=c,
            order=["no body"], filled_qty_present=True))
        assert obs.kind is ObservationKind.INCONSISTENT_FIELDS

    def test_17_found_order_missing_its_own_identity(self, tmp_path):
        _, obs = _observe_one(tmp_path, lambda c: _found(
            c, client_order_id=None))
        assert obs.kind is ObservationKind.INCONSISTENT_FIELDS
        assert obs.mismatched_fields == ("client_order_id",)


# ===========================================================================
# 2b. G1: an unreported fill is not a zero fill
# ===========================================================================

class TestUnreportedFill:

    @pytest.mark.parametrize("state", ELIGIBLE, ids=lambda s: s.value)
    @pytest.mark.parametrize("status", DEAD_STATUSES + ["new", "mystery",
                                                        "filled"])
    def test_g1_unreported_fill_is_inconsistent_for_every_status(
            self, tmp_path, status, state):
        cid, obs = _observe_one(
            tmp_path, lambda c: _unreported(c, status=status), state)
        assert obs.kind is ObservationKind.INCONSISTENT_FIELDS
        assert obs.mismatched_fields == ("filled_qty",)
        assert obs.broker_order_id is None
        assert obs.candidate_broker_order_id == str(
            uuid.uuid5(uuid.NAMESPACE_URL, cid))
        assert obs.status is None and obs.filled_quantity is None
        assert obs.remains_blocking is True

    @pytest.mark.parametrize("status,kind", [
        ("canceled", ObservationKind.TERMINAL_DEAD),
        ("new", ObservationKind.WORKING),
        ("mystery", ObservationKind.UNKNOWN_STATUS)])
    def test_g1_explicit_zero_keeps_its_classification(self, tmp_path,
                                                       status, kind):
        cid, obs = _observe_one(tmp_path, lambda c: _found(
            c, status=status, filled_qty=0.0))
        assert obs.kind is kind and obs.filled_quantity == 0.0
        assert obs.broker_order_id == str(uuid.uuid5(uuid.NAMESPACE_URL, cid))
        assert obs.candidate_broker_order_id is None

    def test_g1_other_mismatches_are_still_reported(self, tmp_path):
        """Validation continues: the fill is one mismatch among others, named
        once, and a price on an unreported fill is still its own mismatch."""
        _, obs = _observe_one(tmp_path, lambda c: _unreported(
            c, symbol="QQQ", status="filled", filled_avg_price=100.0))
        assert obs.mismatched_fields == ("symbol", "filled_qty",
                                         "filled_avg_price")

    def test_g1_no_canonical_id_means_no_candidate(self, tmp_path):
        _, obs = _observe_one(tmp_path, lambda c: _unreported(
            c, id="not-a-uuid"))
        assert obs.mismatched_fields == ("id", "filled_qty")
        assert obs.candidate_broker_order_id is None

    @pytest.mark.parametrize("where", ["result", "order"])
    def test_g1_a_wrong_identity_aborts_before_the_fill_is_read(
            self, tmp_path, where):
        cid, replay = _single(tmp_path)
        if where == "order":
            answer = _unreported(cid, client_order_id=cid + "-other")
        else:
            answer = OrderEvidenceResult(
                outcome=OrderLookupOutcome.FOUND,
                client_order_id=cid + "-other", order=_order(cid),
                filled_qty_present=False)
        with pytest.raises(SubmissionObservationAborted) as info:
            observe_submission_debt(replay=replay,
                                    client=FakeClient({cid: answer}))
        assert info.value.reason is AbortReason.IDENTITY_MISMATCH

    def test_g1_a_missing_identity_is_named_before_the_fill(self, tmp_path):
        _, obs = _observe_one(tmp_path, lambda c: _unreported(
            c, client_order_id=None))
        assert obs.mismatched_fields == ("client_order_id",)

    def test_g1_unreported_fill_never_hides_an_ownership_conflict(
            self, tmp_path):
        own, other = str(uuid.uuid4()), str(uuid.uuid4())
        ids = _build(tmp_path, [(1, S.UNRESOLVED, {}, own),
                                (2, S.ACKNOWLEDGED, {}, other),
                                (3, S.AMBIGUOUS, {}, None),
                                (4, S.AMBIGUOUS, {}, None)])
        replay = _replay(tmp_path)
        good = {ids[1]: _found(ids[1], id=own), ids[3]: _found(ids[3]),
                ids[4]: _found(ids[4])}
        shared = str(uuid.uuid4())
        for answers in (
                {ids[1]: _unreported(ids[1], id=str(uuid.uuid4()))},
                {ids[3]: _unreported(ids[3], id=other)},
                {ids[3]: _unreported(ids[3], id=shared),
                 ids[4]: _unreported(ids[4], id=shared)}):
            with pytest.raises(SubmissionObservationAborted) as info:
                observe_submission_debt(
                    replay=replay, client=FakeClient({**good, **answers}))
            assert info.value.reason is AbortReason.BROKER_ID_CONFLICT

    @pytest.mark.parametrize("present", ["omitted", 1, 0, "True"])
    def test_g1_found_without_a_real_boolean_is_not_classified(
            self, tmp_path, present):
        """Not a shape the client can return, so not evidence of anything."""
        def answer(c):
            kw = {} if present == "omitted" else {"filled_qty_present": present}
            return OrderEvidenceResult(outcome=OrderLookupOutcome.FOUND,
                                       client_order_id=c, order=_order(c),
                                       **kw)
        _, obs = _observe_one(tmp_path, answer)
        assert obs.kind is ObservationKind.LOOKUP_INCONCLUSIVE
        assert obs.candidate_broker_order_id is None

    def test_g1_only_the_exact_evidence_type_is_evidence(self, tmp_path):
        class Sub(OrderEvidenceResult):
            pass
        for n, answer in enumerate((
                lambda c: OrderLookupResult(outcome=OrderLookupOutcome.FOUND,
                                            client_order_id=c,
                                            order=_order(c)),
                lambda c: Sub(outcome=OrderLookupOutcome.FOUND,
                              client_order_id=c, order=_order(c),
                              filled_qty_present=True))):
            (tmp_path / str(n)).mkdir()
            _, obs = _observe_one(tmp_path / str(n), answer)
            assert obs.kind is ObservationKind.LOOKUP_INCONCLUSIVE


# ===========================================================================
# 3. ABSENT vs lookup failure, and bounded diagnostics
# ===========================================================================

class TestAbsentAndFailures:

    def test_20_unrecognised_result_shape_is_inconclusive(self, tmp_path):
        _, obs = _observe_one(tmp_path, lambda c: {"outcome": "absent"})
        assert obs.kind is ObservationKind.LOOKUP_INCONCLUSIVE

    def test_21_unrecognised_outcome_member_is_inconclusive(self, tmp_path):
        obs, found = classify_observation(
            client_order_id="x", starting_state=S.AMBIGUOUS, prepared=None,
            result=OrderEvidenceResult(outcome="absent", client_order_id="x"))
        assert obs.kind is ObservationKind.LOOKUP_INCONCLUSIVE
        assert found is None

    def test_22_unexpected_lookup_exception_propagates_unchanged(
            self, tmp_path):
        ids = _build(tmp_path, [(1, S.AMBIGUOUS, {}, None),
                                (2, S.AMBIGUOUS, {}, None)])
        replay = _replay(tmp_path)
        boom = RuntimeError("transport exploded")
        first = sorted(ids.values())[0]
        client = FakeClient({first: boom})
        with pytest.raises(RuntimeError) as info:
            observe_submission_debt(replay=replay, client=client)
        assert info.value is boom
        assert client.calls == [first]

    def test_23_interrupt_propagates_and_no_report(self, tmp_path):
        ids = _build(tmp_path, [(1, S.AMBIGUOUS, {}, None),
                                (2, S.PREPARED, {}, None),
                                (3, S.UNRESOLVED, {}, None)])
        replay = _replay(tmp_path)
        order = sorted(ids.values())
        client = FakeClient({order[0]: _found(order[0]),
                             order[1]: KeyboardInterrupt()})
        with pytest.raises(KeyboardInterrupt):
            observe_submission_debt(replay=replay, client=client)
        assert client.calls == order[:2]

    @pytest.mark.parametrize("bad", ["Has Space", "x" * 80, "a;rm", 7,
                                     "line\nbreak", "Foo\n",
                                     "X" * 64 + "\n"])
    def test_24_exception_type_is_bounded(self, tmp_path, bad):
        _, obs = _observe_one(tmp_path, lambda c: OrderEvidenceResult(
            outcome=OrderLookupOutcome.INCONCLUSIVE, client_order_id=c,
            http_status="500", broker_code=1.5, exception_type=bad))
        assert obs.exception_type is None
        assert obs.http_status is None and obs.broker_code is None

    def test_25_observation_holds_no_payload(self, tmp_path):
        cid, obs = _observe_one(tmp_path, lambda c: _found(
            c, status="filled", filled_qty=1.0,
            filled_avg_price=123.45, extra_secret="PKSECRET"))
        rendered = repr(obs) + repr(tuple(getattr(obs, s)
                                          for s in obs.__slots__))
        assert "PKSECRET" not in rendered and "123.45" not in rendered
        assert ACCOUNT not in rendered
        assert "candidate_broker_order_id" in obs.__slots__
        assert obs.candidate_broker_order_id is None

    # -- O4: exception-name boundaries and the check-only candidate slot --

    @pytest.mark.parametrize("name,kept", [
        ("X" * 64, True), ("X" * 65, False), ("_", True), ("a.b_C9", True),
        ("9abc", False), ("", False), ("X" * 63 + "\n", False)],
        ids=["64", "65", "underscore", "dotted", "leading-digit", "empty",
             "63+newline"])
    def test_24b_exception_name_length_boundaries(self, tmp_path, name, kept):
        _, obs = _observe_one(tmp_path, lambda c: OrderEvidenceResult(
            outcome=OrderLookupOutcome.INCONCLUSIVE, client_order_id=c,
            exception_type=name))
        assert obs.exception_type == (name if kept else None)

    def test_24c_exception_name_agrees_exactly_with_the_record_domain(self):
        """
        Cross-layer property: the observer keeps a name iff the durable
        record's domain admits it, so the recorder never meets a kept name
        it must refuse for its spelling alone.
        """
        import random
        from core.mutation_journal_record import (
            JournalRecordError, _SUBMISSION_EXCEPTION_NAME_DOMAIN,
            _require_ascii_text)
        alphabet = ("abcXYZ019_." + " \n\t-;é\x00")
        rng = random.Random(20261028)
        samples = ["", "\n", "A\n", "A" * 64, "A" * 65, "A" * 64 + "\n",
                   "é", "a b", "_a", ".a", "1a"]
        samples += ["".join(rng.choice(alphabet)
                            for _ in range(rng.randint(0, 66)))
                    for _ in range(4000)]
        for value in samples:
            try:
                _require_ascii_text(value, "exception_type",
                                    _SUBMISSION_EXCEPTION_NAME_DOMAIN)
                admitted = True
            except JournalRecordError:
                admitted = False
            assert (OBS._bounded_exception_name(value) == value) is admitted, \
                repr(value)

    @pytest.mark.parametrize("over,mismatched", [
        (dict(qty=2.0), ("qty",)),
        (dict(symbol="QQQ", status="filled", filled_qty=1.0),
         ("symbol",)),
        (dict(client_order_id=""), ("client_order_id",)),
    ], ids=["qty", "symbol", "unechoed-identity"])
    def test_25b_inconsistent_carries_a_check_only_candidate(
            self, tmp_path, over, mismatched):
        cid, obs = _observe_one(tmp_path, lambda c: _found(c, **over))
        assert obs.kind is ObservationKind.INCONSISTENT_FIELDS
        assert obs.mismatched_fields == mismatched
        assert obs.broker_order_id is None
        canonical = str(uuid.uuid5(uuid.NAMESPACE_URL, cid))
        assert obs.candidate_broker_order_id == canonical
        assert str(uuid.UUID(obs.candidate_broker_order_id)) == canonical

    @pytest.mark.parametrize("answer", [
        lambda c: _found(c, id="not-a-uuid"),
        lambda c: _found(c, id=str(uuid.uuid4()).upper()),
        lambda c: OrderEvidenceResult(
            outcome=OrderLookupOutcome.FOUND, client_order_id=c,
            order=["no body"], filled_qty_present=True),
    ], ids=["non-uuid", "non-canonical-uuid", "no-body"])
    def test_25c_inconsistent_without_a_canonical_id_has_no_candidate(
            self, tmp_path, answer):
        _, obs = _observe_one(tmp_path, answer)
        assert obs.kind is ObservationKind.INCONSISTENT_FIELDS
        assert obs.broker_order_id is None
        assert obs.candidate_broker_order_id is None

    @pytest.mark.parametrize("answer,kind", [
        (lambda c: _found(c, status="filled", filled_qty=1.0),
         ObservationKind.TERMINAL_FILLED),
        (lambda c: _found(c, status="canceled"), ObservationKind.TERMINAL_DEAD),
        (lambda c: _found(c, status="new"), ObservationKind.WORKING),
        (lambda c: _found(c, status="mystery"), ObservationKind.UNKNOWN_STATUS),
        (lambda c: OrderEvidenceResult(
            outcome=OrderLookupOutcome.ABSENT, client_order_id=c,
            http_status=404, broker_code=40410000),
         ObservationKind.ABSENT),
        (lambda c: OrderEvidenceResult(
            outcome=OrderLookupOutcome.INCONCLUSIVE, client_order_id=c,
            http_status=503), ObservationKind.LOOKUP_INCONCLUSIVE),
        (lambda c: OrderEvidenceResult(
            outcome=OrderLookupOutcome.PERMANENT_FAILURE, client_order_id=c,
            http_status=403), ObservationKind.LOOKUP_PERMANENT_FAILURE),
    ], ids=lambda v: getattr(v, "value", "answer"))
    def test_25d_every_other_kind_has_no_candidate(self, tmp_path, answer,
                                                    kind):
        _, obs = _observe_one(tmp_path, answer)
        assert obs.kind is kind
        assert obs.candidate_broker_order_id is None

    def test_25e_candidate_observation_holds_no_payload(self, tmp_path):
        cid, obs = _observe_one(tmp_path, lambda c: _found(
            c, qty=2.0, filled_avg_price=123.45, extra_secret="PKSECRET"))
        assert obs.kind is ObservationKind.INCONSISTENT_FIELDS
        rendered = repr(obs) + repr(tuple(getattr(obs, s)
                                          for s in obs.__slots__))
        assert "PKSECRET" not in rendered and "123.45" not in rendered
        assert ACCOUNT not in rendered
        assert "candidate" not in repr(obs)


# ===========================================================================
# 4. Provenance and input validation happen before any lookup
# ===========================================================================

class TestProvenanceAndInput:

    @pytest.mark.parametrize("kwargs", [
        dict(is_paper=False), dict(is_paper="yes"), dict(is_paper=None),
        dict(account=OTHER_ACCOUNT), dict(account=""), dict(account=None),
    ], ids=["live", "str", "none", "other-account", "empty", "none-acct"])
    def test_30_provenance_mismatch_before_lookup(self, tmp_path, kwargs):
        cid, replay = _single(tmp_path)
        client = FakeClient({cid: _found(cid)}, **kwargs)
        with pytest.raises(SubmissionObservationAborted) as info:
            observe_submission_debt(replay=replay, client=client)
        assert info.value.reason is AbortReason.PROVENANCE_MISMATCH
        assert client.calls == [] and info.value.lookups_completed == 0
        assert OTHER_ACCOUNT not in str(info.value)

    def test_31_account_identity_failure_propagates_before_lookup(
            self, tmp_path):
        cid, replay = _single(tmp_path)

        class _Broken(FakeClient):
            def account_identity(self):
                raise RuntimeError("identity unavailable")
        client = _Broken({cid: _found(cid)})
        with pytest.raises(RuntimeError):
            observe_submission_debt(replay=replay, client=client)
        assert client.calls == []

    def test_32_replay_fields_are_validated_not_trusted(self, tmp_path):
        """Every journal-wide field the pass reads is checked by exact type."""
        cid, replay = _single(tmp_path)
        client = FakeClient({cid: _found(cid)})
        for fake in (dict(replay._asdict()), None, object(),
                     replay._replace(mode="paper"),
                     replay._replace(account_fingerprint=None),
                     replay._replace(intents=[("x", 1)])):
            with pytest.raises(SubmissionObservationAborted) as info:
                observe_submission_debt(replay=fake, client=client)
            assert info.value.reason is AbortReason.INVALID_INPUT
        assert client.calls == []

    def test_32b_forged_intent_fields_refused_before_lookup(self, tmp_path):
        cid, replay = _single(tmp_path)
        client = FakeClient({cid: _found(cid)})
        intent = replay.intents[cid]
        for forged in (intent._replace(state="ambiguous"),
                       intent._replace(client_order_id="other"),
                       intent._replace(prepared=None),
                       intent._replace(broker_order_id=7)):
            bad = replay._replace(intents={cid: forged})
            with pytest.raises(SubmissionObservationAborted) as info:
                observe_submission_debt(replay=bad, client=client)
            assert info.value.reason is AbortReason.INVALID_OBLIGATION
        assert client.calls == []

    def test_33_invalid_obligations_refused_before_any_lookup(
            self, tmp_path):
        ids = _build(tmp_path, [(1, S.AMBIGUOUS, {}, None),
                                (2, S.ACKNOWLEDGED, {}, str(uuid.uuid4())),
                                (3, S.REJECTED, {}, None)])
        replay = _replay(tmp_path)
        client = FakeClient()
        for tampered in (
                (ids[1], ids[1]),                       # duplicate
                (ids[1], ids[2]),                       # ACKNOWLEDGED
                (ids[1], ids[3]),                       # REJECTED (terminal)
                (ids[1], "rt1-not-in-journal-en-1"),    # unknown
                (ids[1], 5),                            # malformed
                [ids[1]]):                              # wrong container
            bad = replay._replace(reconciliation=tampered)
            with pytest.raises(SubmissionObservationAborted) as info:
                observe_submission_debt(replay=bad, client=client)
            assert info.value.reason is AbortReason.INVALID_OBLIGATION
        assert client.calls == [] and client.touched == []

    def test_34_tampered_prepared_identity_refused(self, tmp_path):
        ids = _build(tmp_path, [(1, S.AMBIGUOUS, {}, None),
                                (2, S.AMBIGUOUS, {}, None)])
        replay = _replay(tmp_path)
        intents = dict(replay.intents)
        # Intent 1's key now carries intent 2's PREPARED record.
        intents[ids[1]] = intents[ids[1]]._replace(
            prepared=intents[ids[2]].prepared)
        bad = replay._replace(intents=intents)
        client = FakeClient()
        with pytest.raises(SubmissionObservationAborted) as info:
            observe_submission_debt(replay=bad, client=client)
        assert info.value.reason is AbortReason.INVALID_OBLIGATION
        assert client.calls == []

    def test_35_clean_journal_makes_no_client_contact(self, tmp_path):
        _build(tmp_path, [(1, S.ACKNOWLEDGED, {}, str(uuid.uuid4())),
                          (2, S.REJECTED, {}, None)])
        replay = _replay(tmp_path)
        client = FakeClient(is_paper="not checked")
        report = observe_submission_debt(replay=replay, client=client)
        assert report.observations == ()
        assert client.calls == [] and client.touched == []


# ===========================================================================
# 5. Identity and broker-id ownership
# ===========================================================================

class TestOwnership:

    def test_40_lookup_identity_error_aborts(self, tmp_path):
        ids = _build(tmp_path, [(1, S.AMBIGUOUS, {}, None),
                                (2, S.AMBIGUOUS, {}, None)])
        replay = _replay(tmp_path)
        order = sorted(ids.values())
        client = FakeClient({order[0]: _found(order[0]),
                             order[1]: OrderLookupIdentityError("x")})
        with pytest.raises(SubmissionObservationAborted) as info:
            observe_submission_debt(replay=replay, client=client)
        assert info.value.reason is AbortReason.IDENTITY_MISMATCH
        assert info.value.lookups_completed == 1
        assert info.value.client_order_id == order[1]

    @pytest.mark.parametrize("where", ["result", "order"])
    def test_41_returned_identity_mismatch_aborts(self, tmp_path, where):
        cid, replay = _single(tmp_path)

        def _answer(c):
            if where == "result":
                return OrderEvidenceResult(
                    outcome=OrderLookupOutcome.FOUND,
                    client_order_id=c + "-other", order=_order(c),
                    filled_qty_present=True)
            return _found(c, client_order_id=c + "-other")
        client = FakeClient({cid: _answer(cid)})
        with pytest.raises(SubmissionObservationAborted) as info:
            observe_submission_debt(replay=replay, client=client)
        assert info.value.reason is AbortReason.IDENTITY_MISMATCH

    def test_42_found_id_conflicts_with_known_id_for_same_intent(
            self, tmp_path):
        known = str(uuid.uuid4())
        ids = _build(tmp_path, [(1, S.UNRESOLVED, {}, known)])
        replay = _replay(tmp_path)
        assert replay.intents[ids[1]].broker_order_id == known
        client = FakeClient({ids[1]: _found(ids[1], id=str(uuid.uuid4()))})
        with pytest.raises(SubmissionObservationAborted) as info:
            observe_submission_debt(replay=replay, client=client)
        assert info.value.reason is AbortReason.BROKER_ID_CONFLICT
        # And the matching known id is accepted.
        client = FakeClient({ids[1]: _found(ids[1], id=known)})
        report = observe_submission_debt(replay=replay, client=client)
        assert report.observations[0].broker_order_id == known

    def test_43_found_id_belongs_to_another_intent(self, tmp_path):
        other = str(uuid.uuid4())
        ids = _build(tmp_path, [(1, S.AMBIGUOUS, {}, None),
                                (2, S.ACKNOWLEDGED, {}, other)])
        replay = _replay(tmp_path)
        client = FakeClient({ids[1]: _found(ids[1], id=other)})
        with pytest.raises(SubmissionObservationAborted) as info:
            observe_submission_debt(replay=replay, client=client)
        assert info.value.reason is AbortReason.BROKER_ID_CONFLICT

    def test_44_two_observed_intents_share_a_broker_id(self, tmp_path):
        ids = _build(tmp_path, [(1, S.AMBIGUOUS, {}, None),
                                (2, S.PREPARED, {}, None)])
        replay = _replay(tmp_path)
        shared = str(uuid.uuid4())
        client = FakeClient({c: _found(c, id=shared) for c in ids.values()})
        with pytest.raises(SubmissionObservationAborted) as info:
            observe_submission_debt(replay=replay, client=client)
        assert info.value.reason is AbortReason.BROKER_ID_CONFLICT
        assert info.value.lookups_completed == 2

    def test_45_journal_already_holding_a_shared_id_aborts_before_reads(
            self, tmp_path):
        ids = _build(tmp_path, [(1, S.AMBIGUOUS, {}, None),
                                (2, S.ACKNOWLEDGED, {}, str(uuid.uuid4())),
                                (3, S.ACKNOWLEDGED, {}, str(uuid.uuid4()))])
        replay = _replay(tmp_path)
        intents = dict(replay.intents)
        intents[ids[3]] = intents[ids[3]]._replace(
            broker_order_id=intents[ids[2]].broker_order_id)
        client = FakeClient()
        with pytest.raises(SubmissionObservationAborted) as info:
            observe_submission_debt(
                replay=replay._replace(intents=intents), client=client)
        assert info.value.reason is AbortReason.BROKER_ID_CONFLICT
        assert client.calls == []

    @pytest.mark.parametrize("first,second", [
        (dict(symbol="QQQ"), dict(symbol="QQQ")),      # both inconsistent
        (dict(symbol="QQQ"), dict()),                  # inconsistent first
        (dict(), dict(qty=7.0)),                       # inconsistent second
        (dict(status="mystery", limit_price=1.0), dict(status="filled",
                                                       filled_qty=1.0,
                                                       filled_avg_price=None)),
    ], ids=["both", "inconsistent-first", "inconsistent-second",
            "unknown-and-bad-fill"])
    def test_46_inconsistent_fields_never_hide_a_shared_broker_id(
            self, tmp_path, first, second):
        """
        CORRECTED (review finding 1). This used to assert that an
        inconsistent observation's broker id was ignored for ownership --
        which let two responses sharing one broker id pass as a normal
        report. Ownership is now checked on every canonical id, consistent
        fields or not, in either observation order.
        """
        ids = _build(tmp_path, [(1, S.AMBIGUOUS, {}, None),
                                (2, S.PREPARED, {}, None)])
        replay = _replay(tmp_path)
        shared = str(uuid.uuid4())
        a, b = sorted(ids.values())
        client = FakeClient({a: _found(a, id=shared, **first),
                             b: _found(b, id=shared, **second)})
        with pytest.raises(SubmissionObservationAborted) as info:
            observe_submission_debt(replay=replay, client=client)
        assert info.value.reason is AbortReason.BROKER_ID_CONFLICT
        assert info.value.client_order_id == b
        assert info.value.lookups_completed == 2
        assert shared not in str(info.value)

    @pytest.mark.parametrize("fields", [dict(symbol="QQQ"), dict(qty=9.0),
                                        dict(limit_price=None),
                                        dict(status=None)])
    def test_46b_inconsistent_found_id_conflicts_with_known_ids(
            self, tmp_path, fields):
        """Known-id conflicts are found even when other fields disagree."""
        own_known, other_known = str(uuid.uuid4()), str(uuid.uuid4())
        ids = _build(tmp_path, [(1, S.UNRESOLVED, {}, own_known),
                                (2, S.ACKNOWLEDGED, {}, other_known),
                                (3, S.AMBIGUOUS, {}, None)])
        replay = _replay(tmp_path)
        for cid, found in ((ids[1], str(uuid.uuid4())),   # != own known id
                           (ids[3], other_known)):        # another's id
            # Bystanders answer consistently, with their own known id.
            others = {c: _found(c) for c in replay.reconciliation}
            others[ids[1]] = _found(ids[1], id=own_known)
            others[cid] = _found(cid, id=found, **fields)
            with pytest.raises(SubmissionObservationAborted) as info:
                observe_submission_debt(replay=replay,
                                        client=FakeClient(others))
            assert info.value.reason is AbortReason.BROKER_ID_CONFLICT
            assert info.value.client_order_id == cid

    def test_46d_missing_echoed_identity_does_not_hide_a_shared_id(
            self, tmp_path):
        """The early return for a missing echoed client_order_id too."""
        ids = _build(tmp_path, [(1, S.AMBIGUOUS, {}, None),
                                (2, S.AMBIGUOUS, {}, None)])
        replay = _replay(tmp_path)
        shared = str(uuid.uuid4())
        a, b = sorted(ids.values())
        client = FakeClient({a: _found(a, id=shared, client_order_id=None),
                             b: _found(b, id=shared)})
        with pytest.raises(SubmissionObservationAborted) as info:
            observe_submission_debt(replay=replay, client=client)
        assert info.value.reason is AbortReason.BROKER_ID_CONFLICT

    def test_46c_inconsistent_observation_still_records_no_broker_id(
            self, tmp_path):
        """Checked for ownership, but never attributed."""
        _, obs = _observe_one(tmp_path, lambda c: _found(c, symbol="QQQ"))
        assert obs.kind is ObservationKind.INCONSISTENT_FIELDS
        assert obs.broker_order_id is None


# ===========================================================================
# 5b. Replay completeness (review finding 2)
# ===========================================================================

class TestReplayCompleteness:
    """
    The supplied obligations must be EXACTLY the intents in
    RECONCILIATION_STATES -- refused before any client contact, including
    on the empty fast path. Nothing is manufactured to fill a gap.
    """

    def _mixed(self, tmp_path):
        ids = _build(tmp_path, [
            (1, S.AMBIGUOUS, {}, None), (2, S.PREPARED, {}, None),
            (3, S.UNRESOLVED, {}, None), (4, S.LOOKUP_REPORTED_ABSENT, {},
                                          None),
            (5, S.ACKNOWLEDGED, {}, str(uuid.uuid4())),
            (6, S.REJECTED, {}, None)])
        return ids, _replay(tmp_path)

    def test_80_reviewer_probe_empty_tuple_with_outstanding_debt(
            self, tmp_path):
        cid, replay = _single(tmp_path, S.AMBIGUOUS)
        client = FakeClient(is_paper="never consulted")
        with pytest.raises(SubmissionObservationAborted) as info:
            observe_submission_debt(
                replay=replay._replace(reconciliation=()), client=client)
        assert info.value.reason is AbortReason.INVALID_INPUT
        assert info.value.client_order_id == cid
        assert client.calls == [] and client.touched == []

    @pytest.mark.parametrize("drop", [1, 2, 3, 4])
    def test_81_one_omitted_obligation(self, tmp_path, drop):
        ids, replay = self._mixed(tmp_path)
        kept = tuple(c for c in replay.reconciliation if c != ids[drop])
        client = FakeClient({c: _found(c) for c in kept})
        with pytest.raises(SubmissionObservationAborted) as info:
            observe_submission_debt(
                replay=replay._replace(reconciliation=kept), client=client)
        assert info.value.reason is AbortReason.INVALID_INPUT
        assert info.value.client_order_id == ids[drop]
        assert client.calls == []

    def test_82_extra_duplicate_unknown_and_ineligible_ids(self, tmp_path):
        ids, replay = self._mixed(tmp_path)
        full = replay.reconciliation
        client = FakeClient()
        for tampered in (full + (full[0],),           # duplicate
                         full + (ids[5],),            # ACKNOWLEDGED extra
                         full + (ids[6],),            # REJECTED extra
                         full + ("rt1-unknown-en-1",)):  # unknown
            with pytest.raises(SubmissionObservationAborted) as info:
                observe_submission_debt(
                    replay=replay._replace(reconciliation=tampered),
                    client=client)
            assert info.value.reason is AbortReason.INVALID_OBLIGATION
        assert client.calls == []

    @pytest.mark.parametrize("forge", ["state_str", "state_none", "wrong_key",
                                       "no_prepared", "foreign_prepared",
                                       "non_str_key"])
    def test_83_malformed_nonobligation_intent_refused_before_contact(
            self, tmp_path, forge):
        """A malformed intent anywhere makes the debt set underivable."""
        ids, replay = self._mixed(tmp_path)
        intents = dict(replay.intents)
        target = ids[5]                         # a nonblocking intent
        intent = intents[target]
        if forge == "state_str":
            intents[target] = intent._replace(state="acknowledged")
        elif forge == "state_none":
            intents[target] = intent._replace(state=None)
        elif forge == "wrong_key":
            intents[target] = intent._replace(client_order_id=ids[6])
        elif forge == "no_prepared":
            intents[target] = intent._replace(prepared=None)
        elif forge == "foreign_prepared":
            intents[target] = intent._replace(
                prepared=intents[ids[6]].prepared)
        else:
            intents[7] = intents.pop(target)
        client = FakeClient({c: _found(c) for c in replay.reconciliation})
        with pytest.raises(SubmissionObservationAborted) as info:
            observe_submission_debt(replay=replay._replace(intents=intents),
                                    client=client)
        assert info.value.reason is AbortReason.INVALID_INPUT
        assert client.calls == []

    def test_84_hidden_debt_in_an_unlisted_intent_refused(self, tmp_path):
        """An intent silently promoted to debt state must be listed."""
        ids, replay = self._mixed(tmp_path)
        intents = dict(replay.intents)
        intents[ids[6]] = intents[ids[6]]._replace(state=S.UNRESOLVED)
        with pytest.raises(SubmissionObservationAborted) as info:
            observe_submission_debt(replay=replay._replace(intents=intents),
                                    client=FakeClient())
        assert info.value.reason is AbortReason.INVALID_INPUT
        assert info.value.client_order_id == ids[6]

    def test_85_valid_mixed_journal_observes_exactly_the_debt(
            self, tmp_path):
        ids, replay = self._mixed(tmp_path)
        client = FakeClient({c: _found(c) for c in replay.reconciliation})
        report = observe_submission_debt(replay=replay, client=client)
        assert set(client.calls) == {ids[1], ids[2], ids[3], ids[4]}
        assert report.obligations_remaining_blocking == tuple(
            sorted(client.calls))

    def test_86_valid_empty_replay_still_returns_empty(self, tmp_path):
        w = MutationJournalWriter.create(
            mode=JournalMode.PAPER, account_id=ACCOUNT, base=str(tmp_path),
            path=_path(tmp_path))
        w.close()
        client = FakeClient(is_paper="never consulted")
        report = observe_submission_debt(replay=_replay(tmp_path),
                                         client=client)
        assert report.observations == () and client.calls == []
        assert client.touched == []


# ===========================================================================
# 5c. Applicable fill price (review finding 3)
# ===========================================================================

class TestFillPrice:

    def test_90_reviewer_probe_nan_price_on_filled(self, tmp_path):
        _, obs = _observe_one(tmp_path, lambda c: _found(
            c, status="filled", filled_qty=1.0,
            filled_avg_price=float("nan")))
        assert obs.kind is ObservationKind.INCONSISTENT_FIELDS
        assert "filled_avg_price" in obs.mismatched_fields

    @pytest.mark.parametrize("status,fill", [
        ("filled", 1.0), ("partially_filled", 0.4), ("canceled", 0.4),
        ("expired", 0.25), ("rejected", 0.1), ("pending_cancel", 0.5)])
    @pytest.mark.parametrize("price", [None, float("nan"), float("inf"),
                                       float("-inf"), 0.0, -1.0, True,
                                       "100.0", "missing"],
                             ids=lambda p: repr(p))
    def test_91_positive_fill_requires_finite_positive_average(
            self, tmp_path, status, fill, price):
        over = dict(status=status, filled_qty=fill)
        if price != "missing":
            over["filled_avg_price"] = price

        def _answer(c):
            result = _found(c, **over)
            if price == "missing":
                del result.order["filled_avg_price"]
            return result
        _, obs = _observe_one(tmp_path, _answer)
        assert obs.kind is ObservationKind.INCONSISTENT_FIELDS
        assert "filled_avg_price" in obs.mismatched_fields
        assert obs.status is None and obs.filled_quantity is None

    @pytest.mark.parametrize("status,fill,kind", [
        ("filled", 1.0, ObservationKind.TERMINAL_FILLED),
        ("partially_filled", 0.4, ObservationKind.WORKING),
        ("canceled", 0.4, ObservationKind.TERMINAL_DEAD)])
    def test_92_valid_positive_average_is_accepted(self, tmp_path, status,
                                                   fill, kind):
        _, obs = _observe_one(tmp_path, lambda c: _found(
            c, status=status, filled_qty=fill, filled_avg_price=99.97))
        assert obs.kind is kind and obs.remains_blocking

    @pytest.mark.parametrize("price", [None, 0.0, 0])
    @pytest.mark.parametrize("status", ["new", "canceled", "expired"])
    def test_93_zero_fill_permits_absent_or_zero_average(self, tmp_path,
                                                         price, status):
        _, obs = _observe_one(tmp_path, lambda c: _found(
            c, status=status, filled_qty=0.0, filled_avg_price=price))
        assert obs.kind in (ObservationKind.WORKING,
                            ObservationKind.TERMINAL_DEAD)

    @pytest.mark.parametrize("price", [100.0, -1.0, float("nan"), True,
                                       "0", "missing"], ids=lambda p: repr(p))
    def test_94_zero_fill_with_price_or_unknown_shape_is_inconsistent(
            self, tmp_path, price):
        def _answer(c):
            result = _found(c, status="canceled", filled_qty=0.0,
                            filled_avg_price=None if price == "missing"
                            else price)
            if price == "missing":
                del result.order["filled_avg_price"]
            return result
        _, obs = _observe_one(tmp_path, _answer)
        assert obs.kind is ObservationKind.INCONSISTENT_FIELDS
        assert obs.mismatched_fields == ("filled_avg_price",)


# ===========================================================================
# 6. Ordering, invocation bound, verbatim identity, partial progress
# ===========================================================================

class TestPassShape:

    def test_50_deterministic_order_one_lookup_each(self, tmp_path):
        ids = _build(tmp_path, [(n, ELIGIBLE[n % 4], {}, None)
                                for n in range(1, 9)])
        replay = _replay(tmp_path)
        client = FakeClient({c: _found(c) for c in ids.values()})
        report = observe_submission_debt(replay=replay, client=client)
        assert client.calls == sorted(ids.values())
        assert [o.client_order_id for o in report.observations] == \
            sorted(ids.values())
        # Reversing the replay's tuple does not change the order.
        client2 = FakeClient({c: _found(c) for c in ids.values()})
        observe_submission_debt(replay=replay._replace(
            reconciliation=tuple(reversed(replay.reconciliation))),
            client=client2)
        assert client2.calls == client.calls

    def test_51_identity_passed_verbatim(self, tmp_path):
        cid, replay = _single(tmp_path)
        seen = []

        def _answer(c):
            seen.append((type(c), c))
            return _found(c)
        observe_submission_debt(replay=replay,
                                client=FakeClient({cid: _answer}))
        assert seen == [(str, cid)]

    def test_52_mixed_pass_reports_every_obligation_and_all_block(
            self, tmp_path):
        ids = _build(tmp_path, [(n, S.AMBIGUOUS, {}, None)
                                for n in range(1, 8)])
        replay = _replay(tmp_path)
        c = sorted(ids.values())
        answers = {
            c[0]: _found(c[0], status="filled", filled_qty=1.0),
            c[1]: _found(c[1], status="expired"),
            c[2]: _found(c[2], status="partially_filled", filled_qty=0.3),
            c[3]: _found(c[3], status="mystery"),
            c[4]: _found(c[4], side="sell"),
            c[5]: OrderEvidenceResult(
                outcome=OrderLookupOutcome.ABSENT, client_order_id=c[5],
                http_status=404, broker_code=40410000),
            c[6]: OrderEvidenceResult(
                outcome=OrderLookupOutcome.PERMANENT_FAILURE,
                client_order_id=c[6], http_status=403),
        }
        report = observe_submission_debt(replay=replay,
                                         client=FakeClient(answers))
        assert [o.kind for o in report.observations] == [
            ObservationKind.TERMINAL_FILLED, ObservationKind.TERMINAL_DEAD,
            ObservationKind.WORKING, ObservationKind.UNKNOWN_STATUS,
            ObservationKind.INCONSISTENT_FIELDS, ObservationKind.ABSENT,
            ObservationKind.LOOKUP_PERMANENT_FAILURE]
        assert report.obligations_remaining_blocking == tuple(c)
        assert all(o.remains_blocking for o in report.observations)

    def test_53_report_and_observations_are_immutable_and_grant_nothing(
            self, tmp_path):
        cid, obs = _observe_one(tmp_path, lambda c: _found(
            c, status="filled", filled_qty=1.0))
        with pytest.raises(AttributeError):
            obs.kind = ObservationKind.ABSENT
        report = SubmissionObservationReport((obs,))
        with pytest.raises(AttributeError):
            report.observations = ()
        names = set(dir(report)) | set(dir(obs))
        for word in ("safe", "admit", "authority", "clear", "token",
                     "permit", "resolved", "discharg"):
            assert not any(word in n.lower() for n in names), word


# ===========================================================================
# 7. Nothing is written, nothing is mutated, admission is unchanged
# ===========================================================================

class TestNoEffect:

    def test_60_journal_bytes_and_replay_object_unchanged(self, tmp_path):
        ids = _build(tmp_path, [(1, S.AMBIGUOUS, {}, None),
                                (2, S.LOOKUP_REPORTED_ABSENT, {}, None),
                                (3, S.ACKNOWLEDGED, {}, str(uuid.uuid4()))])
        replay = _replay(tmp_path)
        before_bytes = pathlib.Path(_path(tmp_path)).read_bytes()
        before = (replay.reconciliation, dict(replay.intents),
                  replay.next_seq, replay.acknowledged)
        client = FakeClient({ids[1]: _found(ids[1], status="filled",
                                            filled_qty=1.0),
                             ids[2]: _found(ids[2], status="canceled")})
        observe_submission_debt(replay=replay, client=client)
        assert pathlib.Path(_path(tmp_path)).read_bytes() == before_bytes
        assert (replay.reconciliation, dict(replay.intents),
                replay.next_seq, replay.acknowledged) == before
        assert client.touched == []

    def test_61_fresh_gate_still_refuses_after_terminal_observations(
            self, tmp_path):
        """Observer output is not authority: the gate's answer is unchanged."""
        ids = _build(tmp_path, [(1, S.AMBIGUOUS, {}, None),
                                (2, S.PREPARED, {}, None)])
        replay = _replay(tmp_path)
        report = observe_submission_debt(replay=replay, client=FakeClient({
            ids[1]: _found(ids[1], status="filled", filled_qty=1.0),
            ids[2]: _found(ids[2], status="canceled")}))
        assert {o.kind for o in report.observations} == {
            ObservationKind.TERMINAL_FILLED, ObservationKind.TERMINAL_DEAD}
        session = open_journal_session(
            mode=JournalMode.PAPER, account_id=ACCOUNT, base=str(tmp_path),
            path=_path(tmp_path), allow_create=False)
        try:
            verdict = classify_replay_eligibility(session)
        finally:
            session.writer.close()
        assert verdict.eligibility is ReplayEligibility.RECONCILIATION_REQUIRED
        assert set(verdict.blocking_client_order_ids) == set(ids.values())

    def test_62_reconciliation_states_unchanged(self):
        assert RECONCILIATION_STATES == frozenset({
            S.PREPARED, S.AMBIGUOUS, S.UNRESOLVED,
            S.LOOKUP_REPORTED_ABSENT})


# ===========================================================================
# 8. Structure: no wiring, no write or mutation capability
# ===========================================================================

def _production_files():
    return sorted((REPO / "core").glob("*.py")) + [
        REPO / "main.py", REPO / "streamlit_app.py"]


class TestCensus:

    def test_70_only_the_recorder_integrates_the_observer(self):
        """
        The observer has exactly one production consumer: the unwired
        submission-observation recorder. Its hits are exactly one import of
        this module and references to `observe_submission_debt` -- never
        `classify_observation`. Every other production file has none.
        """
        hits = []
        for f in _production_files():
            if not f.exists() or f.name == "submission_recovery_observer.py":
                continue
            tree = ast.parse(f.read_text())
            for n in ast.walk(tree):
                if isinstance(n, ast.ImportFrom) and n.module and \
                        "submission_recovery_observer" in n.module:
                    hits.append((f.name, n.lineno))
                if isinstance(n, ast.Import) and any(
                        "submission_recovery_observer" in a.name
                        for a in n.names):
                    hits.append((f.name, n.lineno))
                if isinstance(n, (ast.Name, ast.Attribute)) and getattr(
                        n, "id", getattr(n, "attr", "")) in (
                        "observe_submission_debt", "classify_observation"):
                    hits.append((f.name, n.lineno))
                if isinstance(n, ast.Constant) and n.value in (
                        "core.submission_recovery_observer",
                        "submission_recovery_observer"):
                    hits.append((f.name, n.lineno))
        recorder = "submission_observation_recorder.py"
        # F17 OBSERVATION COMMAND (invocation contract REVISION 1, C9a): the
        # command's ONLY observer reference is one import of exactly the
        # abort exception type it reports. It names neither entry point.
        command = "submission_observation_command.py"
        assert {name for name, _ in hits} == {recorder, command}, hits
        ctree = ast.parse((REPO / "core" / command).read_text())
        cimports = [n for n in ast.walk(ctree)
                    if isinstance(n, (ast.Import, ast.ImportFrom))
                    and ("submission_recovery_observer" in
                         (getattr(n, "module", None) or "")
                         or any("submission_recovery_observer" in a.name
                                for a in n.names))]
        assert len(cimports) == 1, cimports
        assert isinstance(cimports[0], ast.ImportFrom)
        assert cimports[0].module == "core.submission_recovery_observer"
        assert [(a.name, a.asname) for a in cimports[0].names] == [
            ("SubmissionObservationAborted", None)]
        assert [line for name, line in hits if name == command] == [
            cimports[0].lineno], hits
        tree = ast.parse((REPO / "core" / recorder).read_text())
        imports = [n for n in ast.walk(tree)
                   if isinstance(n, ast.ImportFrom) and n.module
                   and "submission_recovery_observer" in n.module]
        assert len(imports) == 1, imports
        assert imports[0].module == "core.submission_recovery_observer"
        assert not any(isinstance(n, ast.Import) and any(
            "submission_recovery_observer" in a.name for a in n.names)
            for n in ast.walk(tree))
        named = {getattr(n, "id", getattr(n, "attr", None))
                 for n in ast.walk(tree)
                 if isinstance(n, (ast.Name, ast.Attribute))}
        assert "observe_submission_debt" in named
        assert "classify_observation" not in named
        assert not any(isinstance(n, ast.Constant) and n.value in (
            "core.submission_recovery_observer",
            "submission_recovery_observer") for n in ast.walk(tree))

    def test_71_transitive_production_import_closure_excludes_observer(self):
        """No production module reaches the observer, even indirectly."""
        graph = {}
        for f in _production_files():
            if not f.exists():
                continue
            mod = ("core." + f.stem) if f.parent.name == "core" else f.stem
            deps = set()
            for n in ast.walk(ast.parse(f.read_text())):
                if isinstance(n, ast.ImportFrom) and n.module:
                    deps.add(n.module)
                elif isinstance(n, ast.Import):
                    deps.update(a.name for a in n.names)
            graph[mod] = deps
        target = "core.submission_recovery_observer"
        recorder = "core.submission_observation_recorder"
        # F17 OBSERVATION COMMAND (invocation contract REVISION 1, C9b): the
        # explicitly invoked PAPER command reaches the recorder (its one
        # caller) and imports the observer's abort type. It is skipped as a
        # START only; it must itself be unreachable from every other start,
        # so nothing else reaches the observer or the recorder through it.
        command = "core.submission_observation_command"
        assert command in graph, sorted(graph)
        for start in graph:
            if start in (target, recorder, command):
                continue
            seen, stack = set(), [start]
            while stack:
                cur = stack.pop()
                if cur in seen:
                    continue
                seen.add(cur)
                stack.extend(d for d in graph.get(cur, ()) if d in graph)
            assert target not in seen, start
            # The recorder itself is unreachable from the rest of
            # production, so the observer stays unreachable through it.
            assert recorder not in seen, start
            assert command not in seen, start

    def test_72_module_names_no_write_or_mutation_capability(self):
        tree = ast.parse((REPO / "core" /
                          "submission_recovery_observer.py").read_text())
        imported = set()
        for n in ast.walk(tree):
            if isinstance(n, ast.ImportFrom):
                imported.update(a.name for a in n.names)
                assert n.module not in (
                    "core.mutation_journal_session", "core.mutation_runtime",
                    "core.submission_boundary", "core.cancel_boundary",
                    "core.liquidation_boundary", "core.mutation_lease",
                    "core.mutation_authority", "core.submission_permit",
                    "core.cancel_permit", "core.liquidation_permit"), n.module
        for banned in ("MutationJournalWriter", "TransitionRecord",
                       "new_transition_record", "OrderExecutor"):
            assert banned not in imported, banned
        attrs = {n.attr for n in ast.walk(tree)
                 if isinstance(n, ast.Attribute)}
        for banned in ("append_transition", "append_transition_at_next_seq",
                       "append_prepared", "submit_order", "cancel_order",
                       "cancel_orders", "_mutate_once", "liquidate_all",
                       "replace_order_by_id", "revoke", "grant", "_trading"):
            assert banned not in attrs, banned

    def test_73_client_members_used_are_exactly_three(self):
        tree = ast.parse((REPO / "core" /
                          "submission_recovery_observer.py").read_text())
        used = {n.attr for n in ast.walk(tree)
                if isinstance(n, ast.Attribute)
                and isinstance(n.value, ast.Name) and n.value.id == "client"}
        assert used == {"is_paper", "account_identity",
                        "lookup_order_evidence_by_client_order_id"}, used
