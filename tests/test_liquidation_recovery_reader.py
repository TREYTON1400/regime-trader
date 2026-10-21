"""
tests/test_liquidation_recovery_reader.py -- circuit-breaker L2-R2.

The bounded, read-only liquidation recovery pass, exercised ONLY with strict
fake order reads over real temporary PAPER journals. Every real broker and
SDK mutator, the real read path and the network are trapped.

  * provenance: exact writer and client types, PAPER, the client's OWN
    account bound to the journal's -- refused before any lookup;
  * eligibility from durable state only: PREPARED + ACKNOWLEDGED outcome +
    exactly one SUCCEEDED entry per order; nothing for PREPARED-only,
    REJECTED, AMBIGUOUS, empty or duplicate cases;
  * bounds: one lookup per attributable order, at most sixteen, no retry;
  * strict mapping of every lookup disposition, unknown statuses to
    UNRECOGNIZED, and unrepresentable reads reported, never invented;
  * clocks, read errors, BaseException, and journal close/poison/refusal,
    which stop further reads;
  * non-resolution: all-terminal evidence leaves the attempt blocking;
  * no production caller.
"""
import ast
import datetime as dt
import pathlib
import types
import uuid

import pytest

import core.liquidation_recovery as LR
import core.mutation_journal as J
import core.mutation_journal_record as R
from core.alpaca_client import (
    AlpacaClient,
    BrokerOrderLookupResult as Result,
    OrderLookupOutcome as LO,
)
from core.liquidation_recovery import (
    LiquidationRecoveryProvenanceError as ProvenanceError,
    RecoveryPassStatus as PS,
    UnrecordableReason as UR,
    read_liquidation_recovery,
)
from core.mutation_journal_record import (
    LiquidationEvidence,
    LiquidationLookupDisposition as Disp,
    LiquidationOrderStatus as St,
    LiquidationOutcomeState as Out,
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
    OTHER,
    accept,
    file_bytes,
    open_session,
    prepared_for,
    rows,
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
from tests.test_liquidation_recovery import (
    DEFAULT_ACK,
    ORDER_C,
    READ_AT,
    ROW,
    acknowledged,
)

REPO = pathlib.Path(__file__).resolve().parent.parent
BROKER_CALLS = []


@pytest.fixture(autouse=True)
def _trap_real_broker(monkeypatch):
    import socket

    import core.alpaca_client as AC
    import core.order_executor as OE

    BROKER_CALLS.clear()

    def bomb(name):
        def _boom(*a, **k):
            BROKER_CALLS.append(name)
            raise AssertionError("real broker access attempted: %s" % name)
        return _boom

    monkeypatch.setattr(socket, "create_connection",
                        bomb("socket.create_connection"))
    # The REAL read path is trapped too: every test reads through an
    # instance-level strict fake, except the one that installs its own
    # instance-level `_with_retry` over a fake SDK client.
    for name in ("cancel_all_orders", "cancel_order", "liquidate_all",
                 "submit_bracket_order", "submit_order", "_mutate_once",
                 "_with_retry", "lookup_order_by_client_order_id"):
        if hasattr(AC.AlpacaClient, name):
            monkeypatch.setattr(AC.AlpacaClient, name,
                                bomb("client." + name))
    for name in ("submit_order", "close_position"):
        monkeypatch.setattr(OE.OrderExecutor, name, bomb("executor." + name))
    from alpaca.trading.client import TradingClient
    for name in ("submit_order", "cancel_order_by_id", "cancel_orders",
                 "replace_order_by_id", "close_all_positions",
                 "close_position", "get_order_by_id"):
        if hasattr(TradingClient, name):
            monkeypatch.setattr(TradingClient, name, bomb("sdk." + name))
    yield
    assert BROKER_CALLS == [], BROKER_CALLS


# ---------------------------------------------------------------------------
# Strict fakes and builders
# ---------------------------------------------------------------------------

class FakeReader:
    """
    The ONLY broker surface a test client has: one exact lookup. Answers
    come from a per-order script; an unscripted id fails the test.
    """

    def __init__(self, script=None):
        self.script = dict(script or {})
        self.calls = []

    def lookup(self, order_id):
        self.calls.append(order_id)
        if order_id not in self.script:
            raise AssertionError("unscripted lookup: %s" % order_id)
        answer = self.script[order_id]
        if callable(answer) and not isinstance(answer, Result):
            answer = answer()
        if isinstance(answer, BaseException):
            raise answer
        return answer


def genuine_client(reader, *, account=ACCOUNT, paper=True):
    """
    TEST-ONLY: a GENUINE `AlpacaClient` (exact type) built without
    `__init__` or network -- the project's convention. Its instance-level
    lookup is the strict fake; every other broker path stays trapped.
    """
    client = AlpacaClient.__new__(AlpacaClient)
    client._paper = paper
    client._account_id = account
    client.lookup_order_by_broker_order_id = reader.lookup
    return client


def found(oid, symbol, status="filled", **order):
    body = {"id": oid, "symbol": symbol, "status": status}
    body.update(order)
    return Result(outcome=LO.FOUND, broker_order_id=oid, order=body)


def absent(oid, **kw):
    fields = dict(http_status=404, broker_code=40410000,
                  exception_type="APIError")
    fields.update(kw)
    return Result(outcome=LO.ABSENT, broker_order_id=oid, **fields)


def inconclusive(oid, **kw):
    return Result(outcome=LO.INCONCLUSIVE, broker_order_id=oid, **kw)


def permanent(oid, **kw):
    fields = dict(http_status=403, broker_code=40310000,
                  exception_type="APIError")
    fields.update(kw)
    return Result(outcome=LO.PERMANENT_FAILURE, broker_order_id=oid,
                  **fields)


def both_found(status_a="filled", status_b="canceled"):
    return {ORDER_A: found(ORDER_A, "SPY", status_a),
            ORDER_B: found(ORDER_B, "QQQ", status_b)}


def clock_at(*times):
    seq = list(times)

    def now():
        return seq.pop(0) if len(seq) > 1 else seq[0]
    return now


def run(session, reader, *, clock=None, account=ACCOUNT, paper=True):
    return read_liquidation_recovery(
        writer=session.writer,
        client=genuine_client(reader, account=account, paper=paper),
        clock=clock or clock_at(READ_AT))


@pytest.fixture
def acked(tmp_path):
    s = open_session(tmp_path)
    try:
        yield (s,) + acknowledged(s.writer)
    finally:
        s.close()


def _assert_still_blocked(base, trip, attempt):
    resumed = open_session(base, create=False)
    try:
        r = resumed.replay
        assert r.accepted_risk_trip == trip
        assert r.liquidation_attempt == attempt
        assert r.liquidation_reconciliation == (attempt.attempt_id,)
        assert r.mutation_reconciliation_required is True
        verdict = classify_replay_eligibility(resumed)
        assert verdict.eligibility is ReplayEligibility.RECONCILIATION_REQUIRED
        assert verdict.blocking_liquidation_attempt_ids == (
            attempt.attempt_id,)
        before = file_bytes(base)
        with pytest.raises(J.MutationJournalError, match="already"):
            resumed.writer.append_liquidation_prepared_at_next_seq(
                prepared_for(trip, prepared_at=READ_AT))
        with pytest.raises(J.MutationJournalError):
            accept(resumed.writer, RiskTripStatus.HALTED_PEAK)
        assert file_bytes(base) == before
        rt = MutationRuntime(session=resumed)
        try:
            assert rt.mutation_authority is None
            assert rt.liquidation_authorizer is None
        finally:
            rt.close()
    finally:
        resumed.close()
    return r


# ===========================================================================
# 1. Provenance -- refused before any lookup
# ===========================================================================

class TestProvenance:

    def test_01_the_genuine_paper_pair_reads_and_records(self, acked,
                                                         tmp_path):
        s, _, attempt, outcome = acked
        reader = FakeReader(both_found())
        res = run(s, reader)
        assert res.status is PS.COMPLETED
        assert res.attempt_id == attempt.attempt_id
        assert reader.calls == [ORDER_A, ORDER_B]
        assert res.lookups == 2 and len(res.recorded) == 2
        assert [r.order_id for r in res.recorded] == [ORDER_A, ORDER_B]
        assert all(r.account_fingerprint == s.writer.fingerprint
                   and r.mode is J.JournalMode.PAPER and r.outcome_seq
                   == outcome.seq for r in res.recorded)
        assert rows(tmp_path, ROW) == 2

    def _refused(self, s, tmp_path, client, exc=ProvenanceError, writer=None,
                 match=None):
        reader_calls = getattr(client, "_reader_calls", None)
        before = file_bytes(tmp_path)
        with pytest.raises(exc, match=match):
            read_liquidation_recovery(writer=writer or s.writer,
                                      client=client, clock=clock_at(READ_AT))
        assert file_bytes(tmp_path) == before
        if reader_calls is not None:
            assert reader_calls == []

    def _client(self, reader, **kw):
        client = genuine_client(reader, **kw)
        client._reader_calls = reader.calls
        return client

    def test_02_another_accounts_client_is_refused(self, acked, tmp_path):
        s = acked[0]
        reader = FakeReader(both_found())
        self._refused(s, tmp_path, self._client(reader, account=OTHER),
                      match="not this journal's account")
        assert reader.calls == []

    def test_03_a_live_client_is_refused(self, acked, tmp_path):
        s = acked[0]
        reader = FakeReader(both_found())
        self._refused(s, tmp_path, self._client(reader, paper=False),
                      match="PAPER")
        assert reader.calls == []

    def test_04_a_client_that_never_resolved_a_mode_is_refused(
            self, acked, tmp_path):
        s = acked[0]
        reader = FakeReader(both_found())
        client = self._client(reader)
        del client._paper
        self._refused(s, tmp_path, client, exc=RuntimeError)
        client = self._client(reader)
        del client._account_id
        self._refused(s, tmp_path, client, exc=RuntimeError,
                      match="account identity")
        assert reader.calls == []

    def test_05_duck_typed_and_subclassed_clients_are_refused(
            self, acked, tmp_path):
        s = acked[0]
        reader = FakeReader(both_found())
        duck = types.SimpleNamespace(
            is_paper=True, account_identity=lambda: ACCOUNT,
            lookup_order_by_broker_order_id=reader.lookup)
        self._refused(s, tmp_path, duck, match="exactly an AlpacaClient")

        class Sub(AlpacaClient):
            pass
        sub = Sub.__new__(Sub)
        sub._paper, sub._account_id = True, ACCOUNT
        sub.lookup_order_by_broker_order_id = reader.lookup
        self._refused(s, tmp_path, sub, match="exactly an AlpacaClient")
        assert reader.calls == []

    def test_06_the_writer_must_be_the_genuine_ready_paper_writer(
            self, acked, tmp_path, monkeypatch):
        s = acked[0]
        reader = FakeReader(both_found())
        self._refused(s, tmp_path, self._client(reader), writer=s,
                      match="exactly a MutationJournalWriter")
        monkeypatch.setattr(s.writer, "_mode", J.JournalMode.LIVE)
        self._refused(s, tmp_path, self._client(reader),
                      match="not PAPER")
        monkeypatch.undo()
        s.writer._poison()
        self._refused(s, tmp_path, self._client(reader), match="poisoned")
        assert reader.calls == []

    def test_07_a_closed_writer_reads_nothing(self, tmp_path):
        s = open_session(tmp_path)
        acknowledged(s.writer)
        s.close()
        reader = FakeReader(both_found())
        with pytest.raises(ProvenanceError, match="closed"):
            run(s, reader)
        assert reader.calls == []

    def test_08_no_account_or_mode_argument_exists(self):
        import inspect
        params = set(inspect.signature(read_liquidation_recovery).parameters)
        assert params == {"writer", "client", "clock"}


# ===========================================================================
# 2. Authoritative eligibility and pass bounds
# ===========================================================================

class TestEligibility:

    def test_10_no_trip_or_no_attempt_reads_nothing(self, tmp_path):
        s = open_session(tmp_path)
        try:
            reader = FakeReader()
            res = run(s, reader)
            assert res == LR.LiquidationRecoveryPass(
                PS.NO_LIQUIDATION_ATTEMPT, None, 0)
            accept(s.writer)
            assert run(s, reader).status is PS.NO_LIQUIDATION_ATTEMPT
            assert reader.calls == []
        finally:
            s.close()

    def test_11_prepared_only_reads_nothing(self, tmp_path):
        s = open_session(tmp_path)
        try:
            trip = accept(s.writer)
            attempt = s.writer.append_liquidation_prepared_at_next_seq(
                prepared_for(trip))
            before = file_bytes(tmp_path)
            reader = FakeReader()
            res = run(s, reader)
            assert res.status is PS.PREPARED_WITHOUT_OUTCOME
            assert res.attempt_id == attempt.attempt_id
            assert res.lookups == 0 and reader.calls == []
            assert file_bytes(tmp_path) == before
        finally:
            s.close()

    @pytest.mark.parametrize("out,evidence", [
        (Out.REJECTED, REJECTED_EVIDENCE), (Out.AMBIGUOUS, None),
        (Out.AMBIGUOUS, LiquidationEvidence(http_status=504))])
    def test_12_rejected_and_ambiguous_read_nothing(self, tmp_path, out,
                                                    evidence):
        s = open_session(tmp_path)
        try:
            trip = accept(s.writer)
            attempt = s.writer.append_liquidation_prepared_at_next_seq(
                prepared_for(trip))
            s.writer.append_liquidation_outcome_at_next_seq(
                outcome_for(attempt, out, evidence=evidence))
            reader = FakeReader()
            res = run(s, reader)
            assert res.status is PS.NO_ATTRIBUTABLE_ORDERS
            assert reader.calls == [] and res.recorded == ()
        finally:
            s.close()

    @pytest.mark.parametrize("ack", [(), (fail(),), (mal(),),
                                     (fail(), mal(), fail("DIA"))])
    def test_13_empty_or_unattributing_acks_read_nothing(self, tmp_path,
                                                         ack):
        s = open_session(tmp_path)
        try:
            acknowledged(s.writer, ack)
            reader = FakeReader()
            res = run(s, reader)
            assert res.status is PS.NO_ATTRIBUTABLE_ORDERS
            assert res.ambiguous_order_ids == () and reader.calls == []
        finally:
            s.close()

    def test_14_duplicate_ids_are_ambiguous_and_never_read(self, tmp_path):
        s = open_session(tmp_path)
        try:
            acknowledged(s.writer, (succ("SPY", ORDER_A),
                                    succ("QQQ", ORDER_A),
                                    succ("IWM", ORDER_B)))
            reader = FakeReader({ORDER_B: found(ORDER_B, "IWM")})
            res = run(s, reader)
            assert res.status is PS.COMPLETED
            assert reader.calls == [ORDER_B]
            assert res.ambiguous_order_ids == (ORDER_A,)
            assert [r.order_id for r in res.recorded] == [ORDER_B]
        finally:
            s.close()

    def test_15_only_duplicates_means_nothing_attributable(self, tmp_path):
        s = open_session(tmp_path)
        try:
            acknowledged(s.writer, (succ("SPY", ORDER_A),
                                    succ("SPY", ORDER_A)))
            reader = FakeReader()
            res = run(s, reader)
            assert res.status is PS.NO_ATTRIBUTABLE_ORDERS
            assert res.ambiguous_order_ids == (ORDER_A,)
            assert reader.calls == []
        finally:
            s.close()

    def test_16_the_maximum_pass_reads_each_order_exactly_once(
            self, tmp_path):
        ids = [str(uuid.UUID(int=i + 1)) for i in
               range(R.MAX_LIQUIDATION_OBSERVATIONS)]
        syms = ["S%02d" % i for i in range(len(ids))]
        s = open_session(tmp_path)
        try:
            acknowledged(s.writer, tuple(succ(sym, oid)
                                         for oid, sym in zip(ids, syms)))
            reader = FakeReader({oid: found(oid, sym, "new")
                                 for oid, sym in zip(ids, syms)})
            res = run(s, reader)
            assert res.status is PS.COMPLETED
            assert reader.calls == ids
            assert res.lookups == len(ids) == R.MAX_LIQUIDATION_OBSERVATIONS
            assert len(res.recorded) == len(ids)
            assert rows(tmp_path, ROW) == len(ids)
        finally:
            s.close()

    def test_17_attribution_comes_only_from_the_writer(self, acked,
                                                       tmp_path):
        s = acked[0]
        reader = FakeReader(dict(both_found(),
                                 **{ORDER_C: found(ORDER_C, "SPY")}))
        run(s, reader)
        assert ORDER_C not in reader.calls


# ===========================================================================
# 3. Lookup mapping and unrecordable evidence
# ===========================================================================

class TestMapping:

    @pytest.mark.parametrize("raw,expected", [
        ("filled", St.FILLED), ("canceled", St.CANCELED),
        ("cancelled", St.CANCELLED), ("expired", St.EXPIRED),
        ("rejected", St.REJECTED), ("new", St.NEW),
        ("partially_filled", St.PARTIALLY_FILLED),
        ("pending_cancel", St.PENDING_CANCEL), ("done_for_day",
                                                St.DONE_FOR_DAY),
        ("FILLED", St.FILLED),
        (types.SimpleNamespace(value="filled"), St.FILLED),
        ("pending_new", St.UNRECOGNIZED), ("held", St.UNRECOGNIZED),
        ("unrecognized", St.UNRECOGNIZED), ("", St.UNRECOGNIZED),
        (None, St.UNRECOGNIZED), (7, St.UNRECOGNIZED),
        ("filled ", St.UNRECOGNIZED), ("x" * 5000, St.UNRECOGNIZED),
    ])
    def test_20_found_statuses_map_to_the_closed_vocabulary(
            self, acked, tmp_path, raw, expected):
        s = acked[0]
        res = run(s, FakeReader({ORDER_A: found(ORDER_A, "SPY", raw),
                                 ORDER_B: found(ORDER_B, "QQQ")}))
        rec = res.recorded[0]
        assert rec.disposition is Disp.FOUND
        assert rec.order_id == ORDER_A and rec.order_symbol == "SPY"
        assert rec.order_status is expected
        assert rec.evidence is None

    def test_21_missing_status_is_unrecognized(self, acked):
        s = acked[0]
        body = found(ORDER_A, "SPY")
        del body.order["status"]
        res = run(s, FakeReader({ORDER_A: body,
                                 ORDER_B: found(ORDER_B, "QQQ")}))
        assert res.recorded[0].order_status is St.UNRECOGNIZED

    def test_22_absent_inconclusive_and_permanent_failure(self, acked):
        s = acked[0]
        res = run(s, FakeReader({
            ORDER_A: absent(ORDER_A),
            ORDER_B: inconclusive(ORDER_B, http_status=503,
                                  exception_type="ReadTimeout",
                                  detail="returned order carried no "
                                         "readable id")}))
        a, b = res.recorded
        assert a.disposition is Disp.ABSENT
        assert a.evidence == LiquidationEvidence(404, 40410000, "APIError")
        assert a.order_symbol is None and a.order_status is None
        assert b.disposition is Disp.INCONCLUSIVE
        assert b.evidence == LiquidationEvidence(503, None, "ReadTimeout")
        res = run(s, FakeReader({ORDER_A: permanent(ORDER_A),
                                 ORDER_B: inconclusive(ORDER_B)}))
        a, b = res.recorded
        assert a.disposition is Disp.PERMANENT_FAILURE
        assert a.evidence == LiquidationEvidence(403, 40310000, "APIError")
        assert b.evidence is None

    def _unrecordable(self, s, tmp_path, answer, reason):
        before = rows(tmp_path, ROW)
        reader = FakeReader({ORDER_A: answer,
                             ORDER_B: found(ORDER_B, "QQQ")})
        res = run(s, reader)
        assert res.status is PS.COMPLETED
        assert res.unrecordable == ((ORDER_A, reason),)
        # The pass continues past an unrepresentable read.
        assert reader.calls == [ORDER_A, ORDER_B]
        assert [r.order_id for r in res.recorded] == [ORDER_B]
        assert rows(tmp_path, ROW) == before + 1
        return res

    @pytest.mark.parametrize("answer", [
        None, {"outcome": "found"}, "found",
        types.SimpleNamespace(outcome=LO.FOUND, broker_order_id=ORDER_A,
                              order={"id": ORDER_A, "symbol": "SPY",
                                     "status": "filled"},
                              http_status=None, broker_code=None,
                              exception_type=None, detail=None),
    ])
    def test_23_unsupported_result_shapes(self, acked, tmp_path, answer):
        self._unrecordable(acked[0], tmp_path, answer,
                           UR.UNSUPPORTED_RESULT)

    def test_24_unsupported_outcome(self, acked, tmp_path):
        weird = inconclusive(ORDER_A)
        object.__setattr__(weird, "outcome", "found")
        self._unrecordable(acked[0], tmp_path, weird,
                           UR.UNSUPPORTED_OUTCOME)

    @pytest.mark.parametrize("answer", [
        found(ORDER_C, "SPY"),
        Result(outcome=LO.FOUND, broker_order_id=ORDER_A,
               order={"id": ORDER_C, "symbol": "SPY", "status": "filled"}),
        Result(outcome=LO.FOUND, broker_order_id=ORDER_A,
               order={"symbol": "SPY", "status": "filled"}),
        Result(outcome=LO.FOUND, broker_order_id=ORDER_A,
               order={"id": uuid.UUID(ORDER_A), "symbol": "SPY"}),
        Result(outcome=LO.FOUND, broker_order_id=ORDER_A,
               order={"id": ORDER_A.upper(), "symbol": "SPY"}),
        absent(ORDER_C), inconclusive(ORDER_B),
    ])
    def test_25_identity_mismatch_is_never_recorded(self, acked, tmp_path,
                                                    answer):
        self._unrecordable(acked[0], tmp_path, answer,
                           UR.IDENTITY_MISMATCH)

    @pytest.mark.parametrize("symbol", ["QQQ", "spy", "SPY ", None, 5,
                                        "S" * 40])
    def test_26_symbol_mismatch_is_never_recorded(self, acked, tmp_path,
                                                  symbol):
        self._unrecordable(acked[0], tmp_path,
                           found(ORDER_A, symbol), UR.SYMBOL_MISMATCH)

    @pytest.mark.parametrize("answer", [
        Result(outcome=LO.FOUND, broker_order_id=ORDER_A,
               order=types.MappingProxyType({"id": ORDER_A,
                                              "symbol": "SPY"})),
        Result(outcome=LO.FOUND, broker_order_id=ORDER_A,
               order={"id": ORDER_A, "symbol": "SPY"}, http_status=200),
        Result(outcome=LO.FOUND, broker_order_id=ORDER_A,
               order={"id": ORDER_A, "symbol": "SPY"},
               exception_type="APIError"),
        Result(outcome=LO.FOUND, broker_order_id=ORDER_A,
               order={"id": ORDER_A, "symbol": "SPY"}, detail="x"),
    ])
    def test_27_malformed_found(self, acked, tmp_path, answer):
        self._unrecordable(acked[0], tmp_path, answer, UR.MALFORMED_FOUND)

    @pytest.mark.parametrize("answer", [
        absent(ORDER_A, http_status=None, broker_code=None,
               exception_type=None),
        absent(ORDER_A, broker_code=40400000),
        absent(ORDER_A, broker_code=None),
        absent(ORDER_A, http_status=410),
        absent(ORDER_A, http_status=True),
        absent(ORDER_A, broker_code="40410000"),
    ])
    def test_28_absent_needs_validated_not_found_evidence(
            self, acked, tmp_path, answer):
        self._unrecordable(acked[0], tmp_path, answer,
                           UR.ABSENT_WITHOUT_NOT_FOUND)

    @pytest.mark.parametrize("answer", [
        inconclusive(ORDER_A, exception_type="APIError: account 123 body"),
        inconclusive(ORDER_A, exception_type="E" * 201),
        inconclusive(ORDER_A, exception_type=""),
        inconclusive(ORDER_A, http_status="503"),
        inconclusive(ORDER_A, http_status=True),
        inconclusive(ORDER_A, broker_code=1.5),
        permanent(ORDER_A, exception_type="bad name"),
        absent(ORDER_A, exception_type="not found: secret"),
    ])
    def test_29_unrepresentable_evidence_is_refused_not_truncated(
            self, acked, tmp_path, answer):
        self._unrecordable(acked[0], tmp_path, answer,
                           UR.EVIDENCE_UNREPRESENTABLE)

    def test_30_a_read_exception_is_inconclusive_with_its_class_only(
            self, acked, tmp_path):
        s = acked[0]

        class ReadTimeout(Exception):
            pass
        reader = FakeReader({
            ORDER_A: ReadTimeout("GET /orders/... account 123 secret"),
            ORDER_B: found(ORDER_B, "QQQ")})
        res = run(s, reader)
        assert res.status is PS.COMPLETED and reader.calls == [ORDER_A,
                                                              ORDER_B]
        a = res.recorded[0]
        assert a.disposition is Disp.INCONCLUSIVE
        assert a.evidence == LiquidationEvidence(exception_type="ReadTimeout")
        text = pathlib.Path(s.writer.path).read_text()
        assert "secret" not in text and "account 123" not in text

    def test_31_an_unstorable_exception_class_name_is_unrecordable(
            self, acked, tmp_path):
        bad = type("Bad Name", (Exception,), {})
        self._unrecordable(acked[0], tmp_path, bad("x"),
                           UR.EVIDENCE_UNREPRESENTABLE)

    def test_32_results_are_bounded_and_carry_no_payload(self, acked):
        s = acked[0]
        res = run(s, FakeReader({
            ORDER_A: found(ORDER_A, "SPY", qty=1.0, raw="x" * 5000),
            ORDER_B: inconclusive(ORDER_B, detail="returned order id did "
                                                  "not match the id "
                                                  "requested")}))
        assert "x" * 100 not in repr(res)
        assert "did not match" not in repr(res)
        assert set(LR.LiquidationRecoveryPass._fields) == {
            "status", "attempt_id", "lookups", "recorded", "unrecordable",
            "ambiguous_order_ids", "not_read"}


# ===========================================================================
# 4. Timestamps, read errors and journal failures
# ===========================================================================

class _Interrupt(BaseException):
    pass


class TestFailures:

    def test_40_observation_time_is_taken_after_the_read(self, acked):
        s = acked[0]
        times = [READ_AT, READ_AT + dt.timedelta(seconds=1),
                 READ_AT + dt.timedelta(seconds=2)]
        res = run(s, FakeReader(both_found()), clock=clock_at(*times))
        assert [r.observed_at for r in res.recorded] == times[1:]

    def test_41_clock_before_the_outcome_reads_nothing(self, acked,
                                                       tmp_path):
        s = acked[0]
        before = file_bytes(tmp_path)
        reader = FakeReader(both_found())
        res = run(s, reader, clock=clock_at(LATER - dt.timedelta(seconds=1)))
        assert res.status is PS.CLOCK_REGRESSION
        assert res.lookups == 0 and reader.calls == []
        assert res.not_read == (ORDER_A, ORDER_B)
        assert file_bytes(tmp_path) == before

    def test_42_clock_regression_mid_pass_stops_without_falsifying(
            self, acked, tmp_path):
        s = acked[0]
        regressed = LATER - dt.timedelta(microseconds=1)
        reader = FakeReader(both_found())
        res = run(s, reader, clock=clock_at(READ_AT, regressed, READ_AT))
        assert res.status is PS.STOPPED
        assert res.unrecordable == ((ORDER_A, UR.CLOCK_REGRESSION),)
        assert res.not_read == (ORDER_B,)
        assert reader.calls == [ORDER_A] and res.recorded == ()
        assert rows(tmp_path, ROW) == 0

    @pytest.mark.parametrize("bad", [
        READ_AT.replace(tzinfo=None), "2026-10-20T14:00:00Z",
        READ_AT.astimezone(dt.timezone(dt.timedelta(hours=2)))])
    def test_43_a_non_utc_clock_is_a_programming_error(self, acked, bad):
        s = acked[0]
        reader = FakeReader(both_found())
        with pytest.raises(TypeError, match="aware UTC"):
            run(s, reader, clock=clock_at(bad))
        assert reader.calls == []

    def test_44_base_exception_propagates_and_stops(self, acked, tmp_path):
        s = acked[0]
        reader = FakeReader({ORDER_A: found(ORDER_A, "SPY"),
                             ORDER_B: _Interrupt()})
        with pytest.raises(_Interrupt):
            run(s, reader)
        assert reader.calls == [ORDER_A, ORDER_B]
        assert rows(tmp_path, ROW) == 1
        assert s.writer.state is J.WriterState.READY

    def test_45_base_exception_on_the_first_read_records_nothing(
            self, acked, tmp_path):
        s = acked[0]
        reader = FakeReader({ORDER_A: KeyboardInterrupt()})
        with pytest.raises(KeyboardInterrupt):
            run(s, reader)
        assert reader.calls == [ORDER_A] and rows(tmp_path, ROW) == 0

    def test_46_a_writer_closed_during_a_read_propagates(self, acked,
                                                        tmp_path):
        s = acked[0]

        def close_then_answer():
            s.writer.close()
            return found(ORDER_A, "SPY")
        reader = FakeReader({ORDER_A: close_then_answer,
                             ORDER_B: found(ORDER_B, "QQQ")})
        with pytest.raises(J.MutationJournalError, match="closed"):
            run(s, reader)
        assert reader.calls == [ORDER_A]
        assert rows(tmp_path, ROW) == 0

    def test_47_a_writer_closed_after_an_append_stops_further_reads(
            self, acked, tmp_path, monkeypatch):
        s = acked[0]
        real = s.writer.append_liquidation_recovery_observation_at_next_seq

        def append_then_close(record):
            out = real(record)
            s.writer.close()
            return out
        monkeypatch.setattr(
            s.writer, "append_liquidation_recovery_observation_at_next_seq",
            append_then_close)
        reader = FakeReader(both_found())
        with pytest.raises(J.MutationJournalError, match="closed"):
            run(s, reader)
        assert reader.calls == [ORDER_A]
        assert rows(tmp_path, ROW) == 1

    def test_48_a_poisoning_write_failure_propagates_and_stops(
            self, acked, tmp_path, monkeypatch):
        s = acked[0]

        def fail_write(fd, data):
            raise OSError("injected write failure")
        monkeypatch.setattr(s.writer, "_write_all", fail_write)
        reader = FakeReader(both_found())
        with pytest.raises(OSError, match="injected"):
            run(s, reader)
        assert s.writer.state is J.WriterState.POISONED
        assert reader.calls == [ORDER_A]

    def test_49_a_barrier_failure_is_never_retried(self, acked, tmp_path,
                                                   monkeypatch):
        s = acked[0]
        calls = []

        def fail_barrier(fd):
            calls.append(fd)
            raise OSError("injected barrier failure")
        monkeypatch.setattr(J, "_durability_barrier", fail_barrier)
        reader = FakeReader(both_found())
        with pytest.raises(OSError):
            run(s, reader)
        monkeypatch.undo()
        assert len(calls) == 1 and reader.calls == [ORDER_A]
        assert s.writer.state is J.WriterState.POISONED
        assert rows(tmp_path, ROW) == 1     # possibly durable; not resent

    def test_50_a_pre_write_refusal_stops_the_pass(self, acked, tmp_path,
                                                   monkeypatch):
        s = acked[0]

        def refuse(record):
            raise J.MutationJournalError("refused before any byte")
        monkeypatch.setattr(
            s.writer, "append_liquidation_recovery_observation_at_next_seq",
            refuse)
        reader = FakeReader(both_found())
        res = run(s, reader)
        assert res.status is PS.STOPPED
        assert res.unrecordable == ((ORDER_A, UR.APPEND_REFUSED),)
        assert res.not_read == (ORDER_B,) and reader.calls == [ORDER_A]
        assert s.writer.state is J.WriterState.READY
        assert rows(tmp_path, ROW) == 0

    def test_51_an_interrupted_append_propagates(self, acked, tmp_path,
                                                 monkeypatch):
        s = acked[0]
        real = s.writer.append_liquidation_recovery_observation_at_next_seq

        def append_then_interrupt(record):
            real(record)
            raise _Interrupt()
        monkeypatch.setattr(
            s.writer, "append_liquidation_recovery_observation_at_next_seq",
            append_then_interrupt)
        reader = FakeReader(both_found())
        with pytest.raises(_Interrupt):
            run(s, reader)
        assert reader.calls == [ORDER_A] and rows(tmp_path, ROW) == 1


# ===========================================================================
# 5. Non-resolution and repeated passes
# ===========================================================================

class TestNonResolution:

    def test_60_all_terminal_evidence_leaves_the_attempt_blocking(
            self, tmp_path):
        s = open_session(tmp_path)
        trip, attempt, _ = acknowledged(s.writer)
        res = run(s, FakeReader(both_found("filled", "canceled")))
        assert {r.order_status for r in res.recorded} == {St.FILLED,
                                                          St.CANCELED}
        s.close()
        r = _assert_still_blocked(tmp_path, trip, attempt)
        assert {o.order_status for o in r.liquidation_recovery_observations
                } == {St.FILLED, St.CANCELED}
        assert rows(tmp_path, "liquidation_prepared") == 1
        assert rows(tmp_path, "liquidation_outcome") == 1

    @pytest.mark.parametrize("script", [
        lambda: {ORDER_A: absent(ORDER_A), ORDER_B: absent(ORDER_B)},
        lambda: {ORDER_A: inconclusive(ORDER_A),
                 ORDER_B: permanent(ORDER_B)},
        lambda: {ORDER_A: None, ORDER_B: found(ORDER_C, "QQQ")},
    ])
    def test_61_every_other_result_leaves_it_blocking(self, tmp_path,
                                                      script):
        s = open_session(tmp_path)
        trip, attempt, _ = acknowledged(s.writer)
        run(s, FakeReader(script()))
        s.close()
        _assert_still_blocked(tmp_path, trip, attempt)

    def test_62_repeated_passes_reread_and_record_changes(self, tmp_path):
        s = open_session(tmp_path)
        trip, attempt, _ = acknowledged(s.writer)
        statuses = [("new", "accepted"), ("filled", "canceled"),
                    # A terminal status read earlier is NOT a reason to skip:
                    # every pass re-reads every attributable order.
                    ("partially_filled", None)]
        for i, (a, b) in enumerate(statuses):
            reader = FakeReader({
                ORDER_A: found(ORDER_A, "SPY", a),
                ORDER_B: absent(ORDER_B) if b is None
                else found(ORDER_B, "QQQ", b)})
            res = run(s, reader, clock=clock_at(
                READ_AT + dt.timedelta(minutes=i)))
            assert res.status is PS.COMPLETED
            assert reader.calls == [ORDER_A, ORDER_B]
        latest = s.writer.liquidation_recovery_observations
        assert [(o.order_id, o.disposition, o.order_status)
                for o in latest] == [
            (ORDER_A, Disp.FOUND, St.PARTIALLY_FILLED),
            (ORDER_B, Disp.ABSENT, None)]
        assert rows(tmp_path, ROW) == 6
        s.close()
        r = _assert_still_blocked(tmp_path, trip, attempt)
        assert r.liquidation_recovery_observations == latest

    def test_63_the_pass_invokes_no_boundary_or_permit(self, acked,
                                                       monkeypatch):
        import core.liquidation_boundary as LB
        import core.liquidation_permit as LP
        touched = []
        for mod, cls in ((LB, "LiquidationBoundary"),
                         (LP, "LiquidationAuthorizer")):
            for name in dir(getattr(mod, cls)):
                if not name.startswith("__"):
                    monkeypatch.setattr(
                        getattr(mod, cls), name,
                        lambda *a, _n=name, **k: touched.append(_n),
                        raising=False)
        run(acked[0], FakeReader(both_found()))
        assert touched == []

    def test_64_the_real_read_path_maps_through_unchanged(self, acked,
                                                          monkeypatch):
        """
        The genuine `lookup_order_by_broker_order_id` over a fake SDK
        client: one GET per order, through the client's own identity
        check and shaping, then recorded. Its retry layer is replaced by a
        single pass-through here; the real one is disclosed, not exercised.
        """
        s = acked[0]
        gets = []

        def get_order_by_id(oid):
            gets.append(oid)
            return types.SimpleNamespace(
                id=uuid.UUID(oid), client_order_id="c", symbol={
                    ORDER_A: "SPY", ORDER_B: "QQQ"}[oid],
                side="sell", order_type="market", qty=1, filled_qty=1,
                filled_avg_price=None, limit_price=None, stop_price=None,
                status=types.SimpleNamespace(value="filled"),
                time_in_force="day", submitted_at=None)
        client = AlpacaClient.__new__(AlpacaClient)
        client._paper, client._account_id = True, ACCOUNT
        client._trading = types.SimpleNamespace(
            get_order_by_id=get_order_by_id)
        client._with_retry = lambda fn, *a, **k: fn(*a, **k)
        client._rate_limit = lambda: None
        res = read_liquidation_recovery(writer=s.writer, client=client,
                                        clock=clock_at(READ_AT))
        assert gets == [ORDER_A, ORDER_B]
        assert [(r.order_symbol, r.order_status) for r in res.recorded] == [
            ("SPY", St.FILLED), ("QQQ", St.FILLED)]


# ===========================================================================
# 6. Structure: unwired, read-only toward the broker
# ===========================================================================

class TestStructure:

    def _tree(self):
        return ast.parse((REPO / "core" / "liquidation_recovery.py")
                         .read_text())

    def test_70_no_production_caller(self):
        users = []
        for f in sorted((REPO / "core").glob("*.py")) + [
                REPO / "main.py", REPO / "streamlit_app.py"]:
            if f.name == "liquidation_recovery.py" or not f.exists():
                continue
            tree = ast.parse(f.read_text())
            for n in ast.walk(tree):
                imported = (
                    isinstance(n, ast.ImportFrom)
                    and n.module == "core.liquidation_recovery") or (
                    isinstance(n, ast.Import) and any(
                        a.name == "core.liquidation_recovery"
                        for a in n.names))
                named = (isinstance(n, ast.Name)
                         and n.id == "read_liquidation_recovery") or (
                    isinstance(n, ast.Attribute)
                    and n.attr == "read_liquidation_recovery")
                if imported or named:
                    users.append(f.name)
        assert users == [], users

    def test_71_the_client_is_only_read(self):
        attrs = {n.attr for n in ast.walk(self._tree())
                 if isinstance(n, ast.Attribute)
                 and isinstance(n.value, ast.Name) and n.value.id == "client"}
        assert attrs == {"is_paper", "account_identity",
                         "lookup_order_by_broker_order_id"}, attrs

    def test_72_the_writer_is_only_read_and_appended_to(self):
        attrs = {n.attr for n in ast.walk(self._tree())
                 if isinstance(n, ast.Attribute)
                 and isinstance(n.value, ast.Name) and n.value.id == "writer"}
        assert attrs == {"state", "mode", "fingerprint",
                         "liquidation_attempt", "liquidation_outcome",
                         "append_liquidation_recovery_observation_at_next_seq"
                         }, attrs

    def test_73_no_authority_lease_permit_boundary_or_thread(self):
        tree = self._tree()
        mods = {n.module for n in ast.walk(tree)
                if isinstance(n, ast.ImportFrom)}
        mods |= {a.name for n in ast.walk(tree) if isinstance(n, ast.Import)
                 for a in n.names}
        assert mods == {"__future__", "datetime", "logging", "enum",
                        "typing", "core.alpaca_client",
                        "core.mutation_journal",
                        "core.mutation_journal_record"}, mods
        names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
        names |= {n.attr for n in ast.walk(tree)
                  if isinstance(n, ast.Attribute)}
        for banned in ("MutationAuthority", "MutationLeaseManager",
                       "MutationRuntime", "LiquidationAuthorizer",
                       "LiquidationBoundary", "liquidate_all", "cancel_order",
                       "submit_order", "Thread", "sleep", "next_seq",
                       "close", "revoke", "rearm", "re_arm"):
            assert banned not in names, banned

    def test_74_no_loop_beyond_the_attributable_orders(self):
        loops = [n for n in ast.walk(self._tree())
                 if isinstance(n, (ast.For, ast.While))]
        assert not any(isinstance(n, ast.While) for n in loops)
        fn = [n for n in ast.walk(self._tree())
              if isinstance(n, ast.FunctionDef)
              and n.name == "read_liquidation_recovery"][0]
        fors = [n for n in ast.walk(fn) if isinstance(n, ast.For)]
        assert len(fors) == 1
        assert ast.unparse(fors[0].iter) == "enumerate(eligible)" \
            if hasattr(ast, "unparse") else True
