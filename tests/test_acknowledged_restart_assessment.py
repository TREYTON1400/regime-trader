"""
tests/test_acknowledged_restart_assessment.py

F17 K1 -- the read-only startup assessment of journal-ACKNOWLEDGED orders
(`core/acknowledged_restart_assessment.py`).

WHAT IS PINNED. The closed admission contract (K1-CONTRACT §2.4): the
pre-read checks P1-P6 with ZERO broker reads, the per-read stop/deadline
boundaries, every lookup outcome, identity, field, lineage, status and
fill-presence class, and the owner's choices -- terminal zero fill is the
ONLY admit class (KD-3 (b): filled and dead-partial refuse), exact
per-intent reads, cap 100, a cooperative 300 s deadline, first-refusal
stop. Plus the settings rule (a MISSING key is the owner value, an
explicitly INVALID one refuses), the zero-write / zero-mutation surface and
the refusal vocabulary.

NO NETWORK. Every client here is a strict in-process double, or a genuine
`AlpacaClient` whose SDK trading client is a local fake. Real journals are
temporary.

Startup wiring (ordering, cleanup, the lock, dry run, the cancel pass) is
pinned against real journals in
`tests/test_orchestrator_mutation_bootstrap.py::TestAcknowledgedAssessmentAtStartup`.
"""
from __future__ import annotations

import ast
import datetime as dt
import math
import pathlib
import socket
from types import MappingProxyType, SimpleNamespace

import pytest
import yaml

import core.acknowledged_restart_assessment as K
from core.acknowledged_restart_assessment import (
    ADMIT_DEAD_ZERO_FILL,
    AcknowledgedAssessmentReport,
    AcknowledgedOrderAssessmentRefused,
    assess_acknowledged_orders,
    assessment_limits_from_settings,
    classify,
    validate_assessment_limits,
)
from core.alpaca_client import (
    AlpacaClient,
    OrderEvidenceResult,
    OrderLookupIdentityError,
    OrderLookupOutcome,
)
from core.mutation_journal import JournalMode
from core.mutation_journal_record import (
    JournalOrderType,
    JournalSide,
    JournalState,
    JournalTimeInForce,
    new_prepared_record,
    new_transition_record,
)
from core.mutation_journal_replay import IntentReplayState
from core.mutation_journal_session import open_journal_session
from core.order_intent import IntentKind, new_intent

MODULE_REL = "core/acknowledged_restart_assessment.py"
NOW = dt.datetime(2026, 11, 4, 15, 0, tzinfo=dt.timezone.utc)
ACCOUNT = "4c0b6a52-8d0e-4e8a-9d5c-2f1f8e6b7a10"


def _trade(i: int) -> str:
    return "a1b2c3d4-0000-4000-8000-%012d" % i


def _broker(i: int) -> str:
    return "b0000000-1111-4222-8333-%012d" % i


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    def _boom(*a, **k):
        raise AssertionError("K1 tests must not reach the network")
    monkeypatch.setattr(socket.socket, "connect", _boom, raising=False)
    monkeypatch.setattr(socket, "create_connection", _boom, raising=False)


# ---------------------------------------------------------------------------
# Builders: REAL PreparedRecord / IntentReplayState; a replay of the same
# three fields a verified ReplayResult exposes to K1.
# ---------------------------------------------------------------------------

def _prepared(i, *, order_type=JournalOrderType.LIMIT, qty=10.0,
              notional=None, limit_price=100.05, symbol="SPY",
              side=JournalSide.BUY, tif=JournalTimeInForce.DAY):
    if order_type is JournalOrderType.MARKET:
        limit_price = None
    return new_prepared_record(
        new_intent(_trade(i), IntentKind.ENTRY, 1),
        symbol=symbol, side=side, order_type=order_type, time_in_force=tif,
        created_at=NOW, seq=2 * i + 1, qty=qty, notional=notional,
        limit_price=limit_price)


def _intent(i, *, broker_order_id="default", state=JournalState.ACKNOWLEDGED,
            **prep):
    prepared = _prepared(i, **prep)
    return IntentReplayState(
        client_order_id=prepared.client_order_id, prepared=prepared,
        state=state,
        broker_order_id=_broker(i) if broker_order_id == "default"
        else broker_order_id,
        last_seq=2 * i + 2, transition_count=1)


def _replay(*intents, extra=(), mode=JournalMode.PAPER):
    table = {s.client_order_id: s for s in tuple(intents) + tuple(extra)}
    return SimpleNamespace(
        acknowledged=tuple(sorted(s.client_order_id for s in intents)),
        intents=MappingProxyType(table), mode=mode)


def _order(state, **over):
    """A shaped order exactly as `AlpacaClient._order_to_dict` produces."""
    p = state.prepared
    order = {
        "id": state.broker_order_id,
        "client_order_id": state.client_order_id,
        "symbol": p.symbol,
        "side": p.side.value,
        "type": p.order_type.value,
        "qty": p.qty,
        "filled_qty": 0.0,
        "filled_avg_price": None,
        "limit_price": p.limit_price,
        "stop_price": None,
        "status": "canceled",
        "time_in_force": p.time_in_force.value,
        "submitted_at": None, "filled_at": None,
        "created_at": None, "updated_at": None,
    }
    order.update(over)
    return order


def _found(state, *, filled_qty_present=True, order_class="simple",
           replaces=None, replaced_by=None, legs_present=False, **over):
    return OrderEvidenceResult(
        outcome=OrderLookupOutcome.FOUND,
        client_order_id=state.client_order_id,
        order=_order(state, **over),
        filled_qty_present=filled_qty_present, order_class=order_class,
        replaces=replaces, replaced_by=replaced_by,
        legs_present=legs_present)


class StrictClient:
    """
    PAPER client double exposing EXACTLY `is_paper` and the evidence
    lookup. Any other attribute -- a submit, cancel, listing, liquidation --
    fails the test loudly.
    """

    _ALLOWED = frozenset({"is_paper", "lookup_order_evidence_by_client_order_id",
                          "calls", "_answers", "_paper", "_on_call"})

    def __init__(self, answers=None, *, paper=True, on_call=None):
        object.__setattr__(self, "calls", [])
        object.__setattr__(self, "_answers", dict(answers or {}))
        object.__setattr__(self, "_paper", paper)
        object.__setattr__(self, "_on_call", on_call)

    def __getattribute__(self, name):
        if name.startswith("__") or name in StrictClient._ALLOWED:
            return object.__getattribute__(self, name)
        raise AssertionError("K1 touched forbidden client attribute %r" % name)

    @property
    def is_paper(self):
        return self._paper

    def lookup_order_evidence_by_client_order_id(self, client_order_id):
        self.calls.append(client_order_id)
        if self._on_call is not None:
            self._on_call(client_order_id)
        answer = self._answers[client_order_id]
        if isinstance(answer, BaseException):
            raise answer
        return answer


class FakeClock:
    def __init__(self, start=1000.0):
        self.now = start

    def __call__(self):
        return self.now


def _run(replay, client, *, cap=100, deadline=300.0, clock=None,
         stop=lambda: False):
    return assess_acknowledged_orders(
        replay=replay, client=client, cap=cap, deadline_seconds=deadline,
        monotonic=clock or FakeClock(), stop_requested=stop)


def _refusal(replay, client, **kw) -> AcknowledgedAssessmentReport:
    with pytest.raises(AcknowledgedOrderAssessmentRefused) as info:
        _run(replay, client, **kw)
    report = info.value.report
    assert report.admitted is False
    assert K.is_known_token(report.token), report.token
    return report


def _admissible(*intents):
    return {s.client_order_id: _found(s) for s in intents}


# ===========================================================================
# P1-P6  PRE-READ CHECKS -- every one with ZERO broker reads
# ===========================================================================

class TestPreReadChecks:

    def _zero_read_refusal(self, replay, client=None, **kw):
        client = client or StrictClient()
        report = _refusal(replay, client, **kw)
        assert client.calls == [], "a pre-read refusal must make no read"
        assert report.admitted_count == 0
        return report

    # --- P1 malformed replay: never inferred to be "no history" ----------

    @pytest.mark.parametrize("replay", [
        None,
        object(),
        SimpleNamespace(acknowledged=(), mode=JournalMode.PAPER),
        SimpleNamespace(intents={}, mode=JournalMode.PAPER),
        SimpleNamespace(acknowledged=(), intents={}),
    ], ids=["none", "object", "no-intents", "no-acknowledged", "no-mode"])
    def test_p1_absent_or_attribute_less_replay_refuses(self, replay):
        assert self._zero_read_refusal(replay).token == "k1_replay_malformed"

    def test_p1_a_mock_replay_is_refused_not_tolerated(self):
        from unittest.mock import MagicMock
        report = self._zero_read_refusal(MagicMock())
        assert report.token == "k1_replay_malformed"

    def test_p1_acknowledged_must_be_a_tuple(self):
        a = _intent(1)
        r = _replay(a)
        r.acknowledged = list(r.acknowledged)
        assert self._zero_read_refusal(r).token == "k1_replay_malformed"

    def test_p1_intents_must_be_a_mapping(self):
        a = _intent(1)
        r = _replay(a)
        r.intents = [a]
        assert self._zero_read_refusal(r).token == "k1_replay_malformed"

    @pytest.mark.parametrize("acknowledged", [
        "unsorted", "duplicate", "non-str", "empty-str"])
    def test_p1_acknowledged_must_be_sorted_unique_strings(self, acknowledged):
        a, b = _intent(1), _intent(2)
        r = _replay(a, b)
        x, y = r.acknowledged
        r.acknowledged = {"unsorted": (y, x), "duplicate": (x, x),
                          "non-str": (x, 7), "empty-str": ("", x)}[acknowledged]
        assert self._zero_read_refusal(r).token == "k1_replay_malformed"

    def test_p1_an_acknowledged_id_missing_from_intents_refuses(self):
        a, b = _intent(1), _intent(2)
        r = _replay(a)
        r.acknowledged = tuple(sorted((a.client_order_id, b.client_order_id)))
        report = self._zero_read_refusal(r)
        assert report.token == "k1_replay_malformed"

    @pytest.mark.parametrize("state", [
        JournalState.CLOSED, JournalState.PREPARED, JournalState.REJECTED])
    def test_p1_an_entry_not_in_acknowledged_state_refuses(self, state):
        a = _intent(1)._replace(state=state)
        r = _replay(a)
        assert self._zero_read_refusal(r).token == "k1_replay_malformed"

    def test_p1_an_entry_keyed_under_another_id_refuses(self):
        a, b = _intent(1), _intent(2)
        r = _replay(a)
        r.intents = MappingProxyType({a.client_order_id: b})
        assert self._zero_read_refusal(r).token == "k1_replay_malformed"

    @pytest.mark.parametrize("field,value", [
        ("qty", float("nan")), ("qty", float("inf")), ("qty", -1.0),
        ("qty", 0.0), ("qty", True), ("qty", "10"),
        ("limit_price", float("nan")), ("limit_price", float("-inf")),
        ("limit_price", None), ("limit_price", 0.0),
        ("notional", float("inf")),
    ])
    def test_p1_nonfinite_or_malformed_prepared_numbers_refuse(self, field,
                                                               value):
        a = _intent(1)
        a = a._replace(prepared=a.prepared._replace(**{field: value}))
        report = self._zero_read_refusal(_replay(a))
        assert report.token == "k1_replay_malformed"
        assert report.client_order_id == a.client_order_id

    def test_p1_a_market_intent_carrying_a_limit_price_refuses(self):
        a = _intent(1, order_type=JournalOrderType.MARKET)
        a = a._replace(prepared=a.prepared._replace(limit_price=10.0))
        assert self._zero_read_refusal(_replay(a)).token == "k1_replay_malformed"

    def test_p1_an_unknown_prepared_enum_refuses(self):
        a = _intent(1)
        a = a._replace(prepared=a.prepared._replace(
            side=SimpleNamespace(value="short")))
        assert self._zero_read_refusal(_replay(a)).token == "k1_replay_malformed"

    # --- P2 PAPER only -----------------------------------------------------

    @pytest.mark.parametrize("paper", [False, None, 1, "true"])
    def test_p2_a_client_not_exactly_paper_refuses(self, paper):
        report = self._zero_read_refusal(_replay(_intent(1)),
                                         StrictClient(paper=paper))
        assert report.token == "k1_mode_mismatch"

    def test_p2_a_client_without_is_paper_refuses(self):
        class NoMode:
            calls = []

        report = _refusal(_replay(), NoMode())
        assert report.token == "k1_mode_mismatch"

    def test_p2_a_client_whose_mode_is_unresolved_refuses(self):
        genuine = AlpacaClient.__new__(AlpacaClient)   # `_paper` never set
        report = _refusal(_replay(), genuine)
        assert report.token == "k1_mode_mismatch"

    def test_p2_a_live_journal_refuses_even_for_a_paper_client(self):
        report = self._zero_read_refusal(_replay(_intent(1),
                                                 mode=JournalMode.LIVE))
        assert report.token == "k1_mode_mismatch"

    def test_p2_is_checked_for_an_empty_history_too(self):
        report = self._zero_read_refusal(_replay(), StrictClient(paper=False))
        assert report.token == "k1_mode_mismatch"

    def test_p1_wins_over_p2(self):
        report = self._zero_read_refusal(None, StrictClient(paper=False))
        assert report.token == "k1_replay_malformed"

    # --- P3 cap ------------------------------------------------------------

    def test_p3_over_the_cap_refuses_before_any_read(self):
        intents = [_intent(i) for i in range(1, 4)]
        client = StrictClient(_admissible(*intents))
        report = self._zero_read_refusal(_replay(*intents), client, cap=2)
        assert report.token == "k1_over_cap"
        assert report.total == 3 and report.not_assessed_count == 3

    def test_p3_exactly_the_cap_is_assessed(self):
        intents = [_intent(i) for i in range(1, 4)]
        client = StrictClient(_admissible(*intents))
        assert _run(_replay(*intents), client, cap=3).admitted is True
        assert len(client.calls) == 3

    def test_p3_the_owner_cap_is_100(self):
        intents = [_intent(i) for i in range(1, 102)]
        client = StrictClient(_admissible(*intents))
        report = self._zero_read_refusal(_replay(*intents), client,
                                         cap=K.DEFAULT_ACKNOWLEDGED_CAP)
        assert report.token == "k1_over_cap"
        client = StrictClient(_admissible(*intents[:100]))
        assert _run(_replay(*intents[:100]), client,
                    cap=K.DEFAULT_ACKNOWLEDGED_CAP).admitted is True
        assert len(client.calls) == 100

    # --- P4 duplicate broker ids -------------------------------------------

    def test_p4_two_intents_naming_one_broker_order_refuse(self):
        a = _intent(1, broker_order_id=_broker(9))
        b = _intent(2, broker_order_id=_broker(9))
        client = StrictClient(_admissible(a, b))
        report = self._zero_read_refusal(_replay(a, b), client)
        assert report.token == "k1_duplicate_broker_order_id"

    def test_p4_duplicates_are_compared_canonically(self):
        a = _intent(1, broker_order_id=_broker(9))
        b = _intent(2, broker_order_id=_broker(9).upper())
        report = self._zero_read_refusal(_replay(a, b))
        assert report.token == "k1_duplicate_broker_order_id"

    # --- P5 broker id shape --------------------------------------------------

    @pytest.mark.parametrize("bad", [None, "", "broker-2", 7, "not-a-uuid"])
    def test_p5_a_missing_or_non_uuid_broker_id_refuses(self, bad):
        a = _intent(1, broker_order_id=bad)
        report = self._zero_read_refusal(_replay(a))
        assert report.token == "k1_broker_order_id_malformed"
        assert report.client_order_id == a.client_order_id

    # --- P6 unsupported PREPARED ---------------------------------------------

    def test_p6_a_notional_intent_refuses(self):
        a = _intent(1, order_type=JournalOrderType.MARKET, qty=None,
                    notional=500.0)
        report = self._zero_read_refusal(_replay(a))
        assert report.token == "k1_prepared_unsupported"


class TestEmptyValidReplay:

    def test_an_empty_paper_replay_admits_with_zero_reads(self):
        client = StrictClient()
        report = _run(_replay(), client)
        assert report == AcknowledgedAssessmentReport(
            admitted=True, token=None, client_order_id=None,
            admitted_count=0, not_assessed_count=0, total=0)
        assert client.calls == []

    def test_a_real_resumed_empty_journal_admits(self, tmp_path):
        path = str(tmp_path / "j.jsonl")
        open_journal_session(mode=JournalMode.PAPER, account_id=ACCOUNT,
                             base=str(tmp_path), path=path,
                             allow_create=True).close()
        session = open_journal_session(mode=JournalMode.PAPER,
                                       account_id=ACCOUNT, base=str(tmp_path),
                                       path=path)
        try:
            assert _run(session.replay, StrictClient()).admitted is True
        finally:
            session.close()


# ===========================================================================
# L1-L10, S1-S8  CLASSIFICATION
# ===========================================================================

class TestClassification:

    A = _intent(1)
    M = _intent(2, order_type=JournalOrderType.MARKET)

    def _token(self, evidence_or_exc, state=None):
        state = state or self.A
        client = StrictClient({state.client_order_id: evidence_or_exc})
        try:
            _run(_replay(state), client)
        except AcknowledgedOrderAssessmentRefused as exc:
            assert client.calls == [state.client_order_id]
            return exc.report.token
        return ADMIT_DEAD_ZERO_FILL

    # --- lookup raised -----------------------------------------------------

    def test_l1_a_cid_echo_mismatch_refuses(self):
        assert self._token(OrderLookupIdentityError("x")) == \
            "k1_lookup_identity_mismatch"

    def test_l2_an_argument_error_refuses(self):
        assert self._token(ValueError("x")) == "k1_lookup_argument_invalid"

    @pytest.mark.parametrize("exc", [RuntimeError("x"), OSError("x"),
                                     TimeoutError("x"), KeyError("x")])
    def test_l3_any_other_exception_refuses_by_class_name(self, exc):
        assert self._token(exc) == "k1_lookup_exception:" + type(exc).__name__

    # --- outcomes ----------------------------------------------------------

    @pytest.mark.parametrize("outcome,token", [
        (OrderLookupOutcome.ABSENT, "k1_absent"),
        (OrderLookupOutcome.INCONCLUSIVE, "k1_inconclusive"),
        (OrderLookupOutcome.PERMANENT_FAILURE, "k1_permanent_failure"),
    ])
    def test_l4_l6_non_found_outcomes_refuse(self, outcome, token):
        ev = OrderEvidenceResult(outcome=outcome,
                                 client_order_id=self.A.client_order_id)
        assert self._token(ev) == token

    @pytest.mark.parametrize("outcome", [None, "found", object()])
    def test_l7_an_unrecognised_outcome_refuses(self, outcome):
        ev = SimpleNamespace(outcome=outcome,
                             client_order_id=self.A.client_order_id,
                             order=_order(self.A))
        assert self._token(ev) == "k1_unrecognised_outcome"

    # --- identity ------------------------------------------------------------

    def test_a_returned_cid_that_differs_refuses(self):
        ev = _found(self.A, client_order_id="someone-else")
        assert self._token(ev) == "k1_lookup_identity_mismatch"

    def test_an_evidence_cid_that_differs_refuses(self):
        ev = _found(self.A)
        ev = SimpleNamespace(**{**ev.__dict__, "client_order_id": "other"})
        assert self._token(ev) == "k1_lookup_identity_mismatch"

    @pytest.mark.parametrize("bad", [_broker(77), None, "", "broker-1", 5])
    def test_l8_a_different_or_unreadable_broker_id_refuses(self, bad):
        assert self._token(_found(self.A, id=bad)) == "k1_broker_id_mismatch"

    def test_l8_canonical_uuid_case_equality_admits(self):
        ev = _found(self.A, id=self.A.broker_order_id.upper())
        assert self._token(ev) == ADMIT_DEAD_ZERO_FILL

    def test_a_non_mapping_order_refuses(self):
        ev = SimpleNamespace(outcome=OrderLookupOutcome.FOUND,
                             client_order_id=self.A.client_order_id,
                             order=["not", "a", "dict"])
        assert self._token(ev) == "k1_lookup_identity_mismatch"

    # --- L9 fields -------------------------------------------------------------

    @pytest.mark.parametrize("field,value", [
        ("symbol", "QQQ"), ("symbol", None), ("symbol", "spy"),
        ("side", "sell"), ("side", None),
        ("type", "market"), ("type", "stop_limit"),
        ("time_in_force", "gtc"), ("time_in_force", None),
        ("qty", 11.0), ("qty", None), ("qty", float("nan")),
        ("qty", float("inf")), ("qty", "10"), ("qty", True),
        ("limit_price", 100.06), ("limit_price", None),
        ("limit_price", float("nan")), ("limit_price", "100.05"),
    ])
    def test_l9_each_field_conflict_refuses(self, field, value):
        assert self._token(_found(self.A, **{field: value})) == \
            "k1_field_conflict:" + field

    def test_l9_case_insensitive_side_type_tif_admit(self):
        ev = _found(self.A, side="BUY", type="Limit", time_in_force="DAY")
        assert self._token(ev) == ADMIT_DEAD_ZERO_FILL

    def test_l9_crypto_symbol_form_mismatch_refuses(self):
        c = _intent(3, symbol="BTC/USD", tif=JournalTimeInForce.GTC)
        assert self._token(_found(c, symbol="BTCUSD"), c) == \
            "k1_field_conflict:symbol"

    def test_l9_market_order_must_carry_no_limit_price(self):
        assert self._token(_found(self.M), self.M) == ADMIT_DEAD_ZERO_FILL
        assert self._token(_found(self.M, limit_price=1.0), self.M) == \
            "k1_field_conflict:limit_price"

    # --- L10 lineage -------------------------------------------------------

    @pytest.mark.parametrize("over", [
        {"order_class": "bracket"}, {"order_class": "oco"},
        {"order_class": "oto"}, {"replaces": _broker(5)},
        {"replaced_by": _broker(6)}, {"legs_present": True},
        {"legs_present": None},
    ])
    def test_l10_any_lineage_refuses(self, over):
        assert self._token(_found(self.A, **over)) == "k1_lineage_present"

    @pytest.mark.parametrize("cls", [None, "", "simple"])
    def test_l10_simple_order_classes_admit(self, cls):
        assert self._token(_found(self.A, order_class=cls)) == \
            ADMIT_DEAD_ZERO_FILL

    # --- S1 / S2 status -------------------------------------------------------

    @pytest.mark.parametrize("status", ["weird", None, 3, "CANCELED", ""])
    def test_s1_an_unknown_status_refuses(self, status):
        assert self._token(_found(self.A, status=status)) == "k1_unknown_status"

    @pytest.mark.parametrize("status", sorted(K.WORKING_STATUSES - {"replaced"}))
    def test_s2_every_working_status_refuses(self, status):
        assert self._token(_found(self.A, status=status)) == \
            "k1_working:" + status

    def test_s2_replaced_refuses_as_replaced(self):
        assert self._token(_found(self.A, status="replaced")) == "k1_replaced"

    def test_s2_pending_cancel_with_zero_fill_still_refuses(self):
        assert self._token(_found(self.A, status="pending_cancel",
                                  filled_qty=0.0)) == "k1_working:pending_cancel"

    # --- S3-S8 fill ----------------------------------------------------------------

    @pytest.mark.parametrize("present", [False, None, 1])
    @pytest.mark.parametrize("status", ["canceled", "filled"])
    def test_s3_an_unreported_fill_is_not_zero(self, present, status):
        ev = _found(self.A, status=status, filled_qty=0.0,
                    filled_qty_present=present)
        assert self._token(ev) == "k1_fill_not_reported"

    @pytest.mark.parametrize("fq", [float("nan"), float("inf"), -1.0, None,
                                    "0", True])
    def test_s4_an_unparseable_fill_refuses(self, fq):
        assert self._token(_found(self.A, filled_qty=fq)) == \
            "k1_fill_unparseable"

    @pytest.mark.parametrize("status,fq", [
        ("filled", 9.0), ("filled", 11.0), ("filled", 0.0),
        ("canceled", 10.0), ("expired", 12.0),
    ])
    def test_s5_contradictory_fill_refuses(self, status, fq):
        assert self._token(_found(self.A, status=status, filled_qty=fq)) == \
            "k1_fill_inconsistent"

    @pytest.mark.parametrize("status", sorted(K.DEAD_STATUSES))
    def test_s6_dead_with_reported_zero_fill_is_the_only_admit(self, status):
        assert self._token(_found(self.A, status=status, filled_qty=0.0)) == \
            ADMIT_DEAD_ZERO_FILL

    def test_s7_a_fully_filled_order_refuses(self):
        assert self._token(_found(self.A, status="filled",
                                  filled_qty=10.0)) == "k1_filled"

    @pytest.mark.parametrize("status", sorted(K.DEAD_STATUSES))
    def test_s8_a_dead_partial_fill_refuses(self, status):
        assert self._token(_found(self.A, status=status, filled_qty=4.0)) == \
            "k1_dead_partial"


class TestFilledPolicy:
    """KD-3 (b) is fixed in code: there is no switch that admits fills."""

    def test_no_policy_parameter_exists(self):
        import inspect
        for fn in (assess_acknowledged_orders, classify):
            assert not any("polic" in p for p in
                           inspect.signature(fn).parameters), fn
        assert "filled_policy" not in _source(MODULE_REL)

    def test_only_one_admit_class_exists(self):
        tree = ast.parse(_source(MODULE_REL))
        fn = next(n for n in ast.walk(tree)
                  if isinstance(n, ast.FunctionDef) and n.name == "classify")
        admits = [n for n in ast.walk(fn) if isinstance(n, ast.Return)
                  and ast.unparse(n.value) == "ADMIT_DEAD_ZERO_FILL"]
        assert len(admits) == 1


# ===========================================================================
# COMPLETE COVERAGE AND FIRST-REFUSAL STOP
# ===========================================================================

class TestCompleteCoverage:

    def test_every_acknowledged_id_is_read_exactly_once_in_sorted_order(self):
        intents = [_intent(i) for i in (5, 3, 9, 1, 7)]
        others = [_intent(20, state=JournalState.CLOSED),
                  _intent(21, state=JournalState.REJECTED)]
        replay = _replay(*intents, extra=others)
        client = StrictClient(_admissible(*intents))
        report = _run(replay, client)
        assert client.calls == sorted(s.client_order_id for s in intents)
        assert report.admitted is True
        assert report.admitted_count == report.total == 5
        for other in others:
            assert other.client_order_id not in client.calls

    def test_the_first_refusal_ends_the_pass(self):
        intents = [_intent(i) for i in range(1, 6)]
        answers = _admissible(*intents)
        third = sorted(answers)[2]
        state = next(s for s in intents if s.client_order_id == third)
        answers[third] = _found(state, status="new")
        client = StrictClient(answers)
        report = _refusal(_replay(*intents), client)
        assert client.calls == sorted(answers)[:3]
        assert report.token == "k1_working:new"
        assert report.client_order_id == third
        assert (report.admitted_count, report.not_assessed_count,
                report.total) == (2, 3, 5)

    def test_a_missing_answer_is_never_admission(self):
        a, b = _intent(1), _intent(2)
        client = StrictClient({a.client_order_id: _found(a)})
        report = _refusal(_replay(a, b), client)
        assert report.token == "k1_lookup_exception:KeyError"


# ===========================================================================
# CAP / DEADLINE / STOP / INTERRUPT
# ===========================================================================

class TestCapDeadlineInterrupt:

    def test_the_deadline_before_read_k_refuses_with_k_minus_1_reads(self):
        intents = [_intent(i) for i in range(1, 5)]
        clock = FakeClock()
        client = StrictClient(_admissible(*intents),
                              on_call=lambda cid: setattr(
                                  clock, "now", clock.now + 100.0))
        report = _refusal(_replay(*intents), client, clock=clock,
                          deadline=300.0)
        assert len(client.calls) == 3
        assert report.token == "k1_deadline"
        assert report.admitted_count == 3 and report.not_assessed_count == 1

    def test_the_deadline_is_inclusive(self):
        a, b = _intent(1), _intent(2)
        clock = FakeClock()
        client = StrictClient(_admissible(a, b),
                              on_call=lambda cid: setattr(
                                  clock, "now", clock.now + 5.0))
        report = _refusal(_replay(a, b), client, clock=clock, deadline=5.0)
        assert report.token == "k1_deadline" and len(client.calls) == 1

    def test_an_overrunning_lookup_is_not_interrupted(self):
        """The deadline is cooperative: the one in flight completes, and
        only the NEXT boundary refuses."""
        a, b = _intent(1), _intent(2)
        clock = FakeClock()
        client = StrictClient(_admissible(a, b),
                              on_call=lambda cid: setattr(
                                  clock, "now", clock.now + 3600.0))
        report = _refusal(_replay(a, b), client, clock=clock, deadline=300.0)
        assert len(client.calls) == 1
        assert report.admitted_count == 1 and report.token == "k1_deadline"

    def test_a_single_overrunning_lookup_still_admits(self):
        """No hard bound is claimed: a lone slow read completes."""
        a = _intent(1)
        clock = FakeClock()
        client = StrictClient(_admissible(a), on_call=lambda cid: setattr(
            clock, "now", clock.now + 3600.0))
        assert _run(_replay(a), client, clock=clock).admitted is True

    def test_the_stop_flag_before_read_k_refuses(self):
        intents = [_intent(i) for i in range(1, 4)]
        flag = {"stop": False}

        def _on_call(cid):
            flag["stop"] = True

        client = StrictClient(_admissible(*intents), on_call=_on_call)
        report = _refusal(_replay(*intents), client,
                          stop=lambda: flag["stop"])
        assert len(client.calls) == 1
        assert report.token == "k1_shutdown_requested"

    def test_the_stop_flag_wins_over_the_deadline(self):
        a = _intent(1)
        clock = FakeClock()
        client = StrictClient(_admissible(a))
        clock_calls = []

        def _clock():
            clock_calls.append(1)
            return 0.0 if len(clock_calls) == 1 else 10_000.0

        report = _refusal(_replay(a), client, clock=_clock, stop=lambda: True)
        assert report.token == "k1_shutdown_requested" and client.calls == []

    @pytest.mark.parametrize("exc_type", [KeyboardInterrupt, SystemExit])
    def test_a_base_exception_from_the_lookup_propagates_unchanged(self,
                                                                   exc_type):
        a = _intent(1)
        raised = exc_type()
        with pytest.raises(exc_type) as info:
            _run(_replay(a), StrictClient({a.client_order_id: raised}))
        assert info.value is raised

    @pytest.mark.parametrize("cap", [0, -1, True, 1.5, None, "100"])
    def test_an_invalid_cap_refuses_before_any_read(self, cap):
        client = StrictClient(_admissible(_intent(1)))
        with pytest.raises(ValueError):
            _run(_replay(_intent(1)), client, cap=cap)
        assert client.calls == []

    @pytest.mark.parametrize("deadline", [0, -1.0, float("nan"), float("inf"),
                                          True, None, "300"])
    def test_an_invalid_deadline_refuses_before_any_read(self, deadline):
        client = StrictClient(_admissible(_intent(1)))
        with pytest.raises(ValueError):
            _run(_replay(_intent(1)), client, deadline=deadline)
        assert client.calls == []


# ===========================================================================
# SETTINGS: missing means the owner value; invalid never becomes it
# ===========================================================================

class TestSettings:

    def test_the_owner_values(self):
        assert K.DEFAULT_ACKNOWLEDGED_CAP == 100
        assert K.DEFAULT_ASSESSMENT_DEADLINE_SECONDS == 300.0

    @pytest.mark.parametrize("settings", [{}, {"symbols": ["SPY"]},
                                          MappingProxyType({})])
    def test_missing_keys_use_the_owner_values(self, settings):
        assert assessment_limits_from_settings(settings) == (100, 300.0)

    def test_one_missing_key_defaults_only_that_key(self):
        assert assessment_limits_from_settings(
            {K.CAP_SETTING_KEY: 7}) == (7, 300.0)
        assert assessment_limits_from_settings(
            {K.DEADLINE_SETTING_KEY: 12.5}) == (100, 12.5)

    @pytest.mark.parametrize("value", [None, True, False, 0, -5, 2.0, "100",
                                       float("nan")])
    def test_an_explicit_invalid_cap_is_not_defaulted(self, value):
        with pytest.raises(ValueError):
            assessment_limits_from_settings({K.CAP_SETTING_KEY: value})

    @pytest.mark.parametrize("value", [None, True, False, 0, -1, "300",
                                       float("nan"), float("inf"),
                                       float("-inf"), [300]])
    def test_an_explicit_invalid_deadline_is_not_defaulted(self, value):
        with pytest.raises(ValueError):
            assessment_limits_from_settings({K.DEADLINE_SETTING_KEY: value})

    @pytest.mark.parametrize("settings", [None, [], "broker", 3])
    def test_non_mapping_broker_settings_refuse(self, settings):
        with pytest.raises(ValueError):
            assessment_limits_from_settings(settings)

    def test_validate_returns_typed_values(self):
        assert validate_assessment_limits(3, 5) == (3, 5.0)
        assert type(validate_assessment_limits(3, 5)[1]) is float

    def test_the_repository_settings_restate_the_owner_values(self):
        cfg = yaml.safe_load((_root() / "config" / "settings.yaml").read_text())
        broker = cfg["broker"]
        assert broker[K.CAP_SETTING_KEY] == 100
        assert broker[K.DEADLINE_SETTING_KEY] == 300
        assert assessment_limits_from_settings(broker) == (100, 300.0)

    def test_no_setting_name_suggests_disabling(self):
        text = (_root() / "config" / "settings.yaml").read_text()
        for word in ("k1_enabled", "skip_acknowledged", "disable_k1",
                     "acknowledged_assessment_enabled"):
            assert word not in text


# ===========================================================================
# NO WRITES, NO MUTATIONS, NARROW SURFACE
# ===========================================================================

def _root():
    return pathlib.Path(__file__).resolve().parent.parent


def _source(rel):
    return (_root() / rel).read_text()


def _code_only(rel):
    tree = ast.parse(_source(rel))
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef)) \
                and node.body and isinstance(node.body[0], ast.Expr) \
                and isinstance(getattr(node.body[0], "value", None),
                               ast.Constant) \
                and isinstance(node.body[0].value.value, str):
            node.body.pop(0)
            if not node.body:
                node.body.append(ast.Pass())
    return tree


class TestNoWritesNoMutations:

    def _write_acknowledged(self, tmp_path, n=2):
        path = str(tmp_path / "j.jsonl")
        session = open_journal_session(mode=JournalMode.PAPER,
                                       account_id=ACCOUNT, base=str(tmp_path),
                                       path=path, allow_create=True)
        try:
            w = session.writer
            for i in range(1, n + 1):
                rec = new_prepared_record(
                    new_intent(_trade(i), IntentKind.ENTRY, 1), symbol="SPY",
                    side=JournalSide.BUY, order_type=JournalOrderType.LIMIT,
                    time_in_force=JournalTimeInForce.DAY, created_at=NOW,
                    seq=w.next_seq, qty=10.0, limit_price=100.05)
                w.append_prepared(rec)
                w.append_transition(new_transition_record(
                    client_order_id=rec.client_order_id, seq=w.next_seq,
                    prev_state=JournalState.PREPARED,
                    state=JournalState.ACKNOWLEDGED, transition_at=NOW,
                    broker_order_id=_broker(i)))
        finally:
            session.close()
        return path

    @pytest.mark.parametrize("admit", [True, False])
    def test_a_real_journal_is_byte_identical_after_the_pass(self, tmp_path,
                                                             admit):
        path = self._write_acknowledged(tmp_path)
        before = pathlib.Path(path).read_bytes()
        tree_before = sorted(p.name for p in tmp_path.rglob("*"))
        session = open_journal_session(mode=JournalMode.PAPER,
                                       account_id=ACCOUNT, base=str(tmp_path),
                                       path=path)
        try:
            replay = session.replay
            assert len(replay.acknowledged) == 2
            answers = {cid: _found(replay.intents[cid])
                       for cid in replay.acknowledged}
            if not admit:
                last = replay.acknowledged[-1]
                answers[last] = _found(replay.intents[last], status="filled",
                                       filled_qty=10.0)
            client = StrictClient(answers)
            if admit:
                assert _run(replay, client).admitted is True
            else:
                assert _refusal(replay, client).token == "k1_filled"
            assert client.calls == list(replay.acknowledged)
            assert session.writer.next_seq == replay.next_seq
        finally:
            session.close()
        assert pathlib.Path(path).read_bytes() == before
        assert sorted(p.name for p in tmp_path.rglob("*")) == tree_before

    def test_the_module_imports_only_alpaca_client_from_core(self):
        tree = ast.parse(_source(MODULE_REL))
        core_imports, std = set(), set()
        for n in ast.walk(tree):
            if isinstance(n, ast.ImportFrom):
                (core_imports if n.module.startswith("core") else std).add(
                    n.module)
            elif isinstance(n, ast.Import):
                for a in n.names:
                    (core_imports if a.name.startswith("core") else std).add(
                        a.name)
        assert core_imports == {"core.alpaca_client"}
        assert std <= {"__future__", "math", "uuid", "collections.abc",
                       "typing"}, std
        names = [a.name for n in ast.walk(tree)
                 if isinstance(n, ast.ImportFrom)
                 and n.module == "core.alpaca_client" for a in n.names]
        assert sorted(names) == ["OrderLookupIdentityError",
                                 "OrderLookupOutcome"]

    def test_no_writer_journal_authority_lease_or_executor_names(self):
        code = ast.unparse(_code_only(MODULE_REL)).lower()
        for word in ("writer", "append_", "session", "authority", "lease",
                     "executor", "submit", "cancel_order", "liquidat",
                     "mutation_journal", "get_open_orders", "close_position",
                     "revoke", "permit"):
            assert word not in code, word

    def test_the_only_client_calls_are_the_evidence_lookup(self):
        tree = _code_only(MODULE_REL)
        called = {n.func.attr for n in ast.walk(tree)
                  if isinstance(n, ast.Call)
                  and isinstance(n.func, ast.Attribute)
                  and isinstance(n.func.value, ast.Name)
                  and n.func.value.id == "client"}
        assert called == {"lookup_order_evidence_by_client_order_id"}
        attrs = [n for n in ast.walk(tree) if isinstance(n, ast.Attribute)
                 and isinstance(n.value, ast.Name) and n.value.id == "client"]
        assert {a.attr for a in attrs} == {
            "lookup_order_evidence_by_client_order_id"}

    def test_the_strict_double_traps_anything_else(self):
        client = StrictClient()
        with pytest.raises(AssertionError):
            client.submit_order  # noqa: B018


# ===========================================================================
# GENUINE CLIENT: the additive read's real shaping, with a local SDK fake
# ===========================================================================

class _SdkOrder(SimpleNamespace):
    pass


class TestGenuineEvidenceRead:
    """
    The real `lookup_order_evidence_by_client_order_id` and `_order_to_dict`
    run; only the SDK trading client, the rate limiter and the retry wrapper
    are local. Pins that K1's checks work on the ACTUAL evidence shape --
    including that a missing SDK `filled_qty` becomes `0.0` in the shaped
    order and is still refused, because `filled_qty_present` is False.
    """

    A = _intent(1)

    def _client(self, sdk_order):
        genuine = AlpacaClient.__new__(AlpacaClient)
        genuine._paper = True
        genuine._rate_limit = lambda: None
        genuine._with_retry = lambda fn, *a, **k: fn(*a, **k)
        genuine._trading = SimpleNamespace(
            get_order_by_client_id=lambda cid: sdk_order)
        return genuine

    def _sdk(self, **over):
        fields = dict(
            id=self.A.broker_order_id, client_order_id=self.A.client_order_id,
            symbol="SPY", side=SimpleNamespace(value="buy"),
            order_type=SimpleNamespace(value="limit"), qty="10",
            filled_qty="0", filled_avg_price=None, limit_price="100.05",
            stop_price=None, status=SimpleNamespace(value="canceled"),
            time_in_force=SimpleNamespace(value="day"), submitted_at=None,
            order_class=SimpleNamespace(value="simple"), replaces=None,
            replaced_by=None, legs=None)
        fields.update(over)
        return _SdkOrder(**fields)

    def _assess(self, sdk_order):
        return _run(_replay(self.A), self._client(sdk_order))

    def test_dead_reported_zero_fill_admits(self):
        assert self._assess(self._sdk()).admitted is True

    def test_a_missing_sdk_fill_is_refused_despite_shaped_zero(self):
        with pytest.raises(AcknowledgedOrderAssessmentRefused) as info:
            self._assess(self._sdk(filled_qty=None))
        assert info.value.report.token == "k1_fill_not_reported"

    def test_legs_are_refused(self):
        with pytest.raises(AcknowledgedOrderAssessmentRefused) as info:
            self._assess(self._sdk(legs=[object()]))
        assert info.value.report.token == "k1_lineage_present"

    def test_a_partially_filled_cancel_is_refused(self):
        with pytest.raises(AcknowledgedOrderAssessmentRefused) as info:
            self._assess(self._sdk(filled_qty="3"))
        assert info.value.report.token == "k1_dead_partial"

    def test_a_filled_order_is_refused(self):
        with pytest.raises(AcknowledgedOrderAssessmentRefused) as info:
            self._assess(self._sdk(filled_qty="10",
                                   status=SimpleNamespace(value="filled")))
        assert info.value.report.token == "k1_filled"

    def test_an_echoed_foreign_cid_is_refused(self):
        with pytest.raises(AcknowledgedOrderAssessmentRefused) as info:
            self._assess(self._sdk(client_order_id="someone-else"))
        assert info.value.report.token == "k1_lookup_identity_mismatch"


# ===========================================================================
# REPORT VOCABULARY (C22-forward)
# ===========================================================================

class TestReportVocabulary:

    def test_the_fixed_token_set_is_pinned_by_value(self):
        assert K.FIXED_REFUSAL_TOKENS == frozenset({
            "k1_replay_malformed", "k1_mode_mismatch", "k1_over_cap",
            "k1_duplicate_broker_order_id", "k1_broker_order_id_malformed",
            "k1_prepared_unsupported", "k1_shutdown_requested", "k1_deadline",
            "k1_lookup_identity_mismatch", "k1_lookup_argument_invalid",
            "k1_absent", "k1_inconclusive", "k1_permanent_failure",
            "k1_unrecognised_outcome", "k1_broker_id_mismatch",
            "k1_lineage_present", "k1_unknown_status", "k1_replaced",
            "k1_fill_not_reported", "k1_fill_unparseable",
            "k1_fill_inconsistent", "k1_filled", "k1_dead_partial"})
        assert K.COMPARED_FIELDS == ("symbol", "side", "type",
                                     "time_in_force", "qty", "limit_price")
        assert K.ADMIT_DEAD_ZERO_FILL == "dead_zero_fill"

    def test_the_status_literal_is_pinned_by_value(self):
        assert K.WORKING_STATUSES == frozenset({
            "new", "accepted", "pending_new", "accepted_for_bidding", "held",
            "partially_filled", "pending_cancel", "pending_replace",
            "done_for_day", "stopped", "suspended", "calculated", "replaced"})
        assert K.FILLED_STATUSES == frozenset({"filled"})
        assert K.DEAD_STATUSES == frozenset({"canceled", "cancelled",
                                             "expired", "rejected"})

    def test_the_status_literal_is_not_derived_from_the_executor(self):
        assert "order_executor" not in ast.unparse(_code_only(MODULE_REL))
        assert "_TERMINAL_DEAD_STATUSES" not in ast.unparse(
            _code_only(MODULE_REL))

    @pytest.mark.parametrize("token,known", [
        ("k1_field_conflict:qty", True), ("k1_field_conflict:stop", False),
        ("k1_working:new", True), ("k1_working:replaced", False),
        ("k1_working:filled", False), ("k1_lookup_exception:OSError", True),
        ("k1_lookup_exception:", False), ("k1_lookup_exception:a b", False),
        ("dead_zero_fill", False), ("k1_other", False), (None, False),
    ])
    def test_is_known_token(self, token, known):
        assert K.is_known_token(token) is known

    def test_no_broker_or_exception_text_reaches_the_refusal(self):
        a = _intent(1)
        secret = "BROKER-BODY account=PA123 do-not-log"
        client = StrictClient({a.client_order_id: RuntimeError(secret)})
        with pytest.raises(AcknowledgedOrderAssessmentRefused) as info:
            _run(_replay(a), client)
        exc = info.value
        assert secret not in str(exc)
        assert secret not in repr(exc.report)
        assert exc.__cause__ is None and exc.__suppress_context__ is True
        assert exc.report.token == "k1_lookup_exception:RuntimeError"

    def test_the_identity_error_text_is_not_carried(self):
        a = _intent(1)
        err = OrderLookupIdentityError("returned someone-else's order XYZ")
        with pytest.raises(AcknowledgedOrderAssessmentRefused) as info:
            _run(_replay(a), StrictClient({a.client_order_id: err}))
        assert "XYZ" not in str(info.value)
        assert info.value.__suppress_context__ is True

    def test_the_refusal_states_what_was_and_was_not_done(self):
        a = _intent(1)
        client = StrictClient({a.client_order_id: _found(a, status="new")})
        with pytest.raises(AcknowledgedOrderAssessmentRefused) as info:
            _run(_replay(a), client)
        text = str(info.value)
        assert isinstance(info.value, RuntimeError)
        for needle in ("k1_working:new", a.client_order_id,
                       "Nothing was cancelled, closed, adopted, cleared or "
                       "written", "may still be working or filling",
                       "No supported procedure ends or adopts it",
                       "escalate", "A restart repeats the same broker reads",
                       "0 of 1", "1 not assessed"):
            assert needle in text, needle
        for banned in ("resolve manually", "reconciled", "safe to"):
            assert banned not in text.lower(), banned

    def test_the_admission_text_claims_containment_only(self):
        text = _run(_replay(), StrictClient()).describe()
        assert "containment only" in text
        assert "no order was adopted, attributed or reconciled" in text


# ===========================================================================
# SOURCE PINS: one production caller, the reviewed placement
# ===========================================================================

class TestSourcePins:

    def _production_files(self):
        root = _root()
        return sorted(
            f for f in root.rglob("*.py")
            if not any(part.startswith(".") or part in (
                "tests", "venv", "node_modules", "__pycache__")
                for part in f.relative_to(root).parts))

    def test_only_the_orchestrator_imports_the_module(self):
        importers = []
        for f in self._production_files():
            tree = ast.parse(f.read_text())
            for n in ast.walk(tree):
                mods = ([n.module] if isinstance(n, ast.ImportFrom)
                        else [a.name for a in n.names]
                        if isinstance(n, ast.Import) else [])
                if any(m and m.endswith("acknowledged_restart_assessment")
                       for m in mods):
                    importers.append(f.relative_to(_root()).as_posix())
        assert importers == ["core/orchestrator.py"]

    def test_exactly_one_production_call_of_the_pass(self):
        sites = []
        for f in self._production_files():
            for n in ast.walk(ast.parse(f.read_text())):
                if isinstance(n, ast.Call) and getattr(
                        n.func, "id", getattr(n.func, "attr", None)) == \
                        "assess_acknowledged_orders":
                    sites.append(f.relative_to(_root()).as_posix())
        assert sites == ["core/orchestrator.py"]
        tree = ast.parse(_source("core/orchestrator.py"))
        method = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)
                  and n.name == "_assess_acknowledged_orders"]
        assert len(method) == 1
        inner = [n for n in ast.walk(method[0]) if isinstance(n, ast.Call)
                 and getattr(n.func, "id", None) == "assess_acknowledged_orders"]
        assert len(inner) == 1
        kwargs = {k.arg: ast.unparse(k.value) for k in inner[0].keywords}
        assert kwargs["replay"] == "self._mutation_runtime.session.replay"
        assert kwargs["client"] == "self.client"
        assert kwargs["monotonic"] == "time.monotonic"
        assert set(kwargs) == {"replay", "client", "cap", "deadline_seconds",
                               "monotonic", "stop_requested"}

    def test_the_call_is_the_first_statement_of_the_guarded_try(self):
        tree = ast.parse(_source("core/orchestrator.py"))
        startup = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)
                   and n.name == "_startup"]
        assert len(startup) == 1
        guarded = [t for t in ast.walk(startup[0]) if isinstance(t, ast.Try)
                   and any("_startup_components" in ast.unparse(s)
                           for s in t.body)]
        assert len(guarded) == 1
        assert ast.unparse(guarded[0].body[0]) == \
            "self._assess_acknowledged_orders()"
        handler = guarded[0].handlers[0]
        assert ast.unparse(handler.type) == "BaseException"
        callers = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
                   and getattr(n.func, "attr", None) ==
                   "_assess_acknowledged_orders"]
        assert len(callers) == 1

    def test_the_call_follows_the_final_safe_verdict_loop(self):
        tree = ast.parse(_source("core/orchestrator.py"))
        startup = next(n for n in ast.walk(tree)
                       if isinstance(n, ast.FunctionDef)
                       and n.name == "_startup")
        kinds = [type(s).__name__ for s in startup.body]
        loop = max(i for i, k in enumerate(kinds) if k == "While")
        guard = max(i for i, k in enumerate(kinds) if k == "Try")
        assert loop < guard == len(kinds) - 1
