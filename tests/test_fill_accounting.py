"""
F17 RC-2 -- fill accounting on FILLED paths (`_finalize_fill`).

Contract: RC2-CONTRACT-R4 (sha256 800dbd6d...7915f13), review R4
(3167d7c8...0c39), owner brief (485763ba...de3e). Owner selections: FD-P =
P-1, G-1 = (a), R4-NB5 (a), R4-NB6 (b).

Sections
  R1  fault probe (one read, Unproven outcomes, revocation, logging)
  R2  acceptance (exact binding, T-2/T-1 pricing, publication, duplicates)
  R3  concurrency (retained claims, simultaneous entry, exact binding)
  F   R4 finalization lifecycle (failure in every phase is terminal)
  D   attribute-independent publication-failure reproduction
  E   end-to-end F-1...F-4, E-A, exponent form, reporting phase
  H3  strict reconciliation price capture (G-1(a))
  N   Decimal contexts (NB-5), rounding oracle (NB-6), record identity (NB-2)
  S   structural invariants

Fake data only. No broker, network, journal or credentials.
"""
import ast
import inspect
import logging
import math
import random
import re
import textwrap
import threading
import uuid
from decimal import Decimal
from fractions import Fraction
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

import core.order_executor as oe
from core.mutation_authority import MutationAuthorityState
from core.order_executor import (
    OrderRecord, OrderStatus, ProtectedSubmissionError,
    REVOKE_REASON_RETRY_UNPROVEN, REVOKE_REASON_SUBMISSION_UNPROVEN,
)
from tests.test_retry_reconciliation import (
    FakePosition, FakeTrading, _dummy_record, decision, entry_intent,
    executor, signal,
)

ALLOWED, REVOKED = (MutationAuthorityState.ALLOWED,
                    MutationAuthorityState.REVOKED)
HANG = 10.0
OID = str(uuid.uuid4())


class Boom(KeyboardInterrupt):
    """A distinguishable asynchronous-style interrupt."""


class _Log:
    """Trade-logger fake: records (args, kwargs); optional hooks/raise."""

    def __init__(self, raises=None):
        self.calls, self.raises = [], raises
        self.hook = self.bool_hook = None

    def __bool__(self):
        if self.bool_hook is not None:
            self.bool_hook()
        return True

    def log_trade(self, *a, **k):
        self.calls.append((a, k))
        if self.hook is not None:
            self.hook()
        if self.raises is not None:
            raise self.raises

    def __getattr__(self, name):
        return lambda *a, **k: None


def _order(oid=OID, **kw):
    base = dict(id=oid, status="filled", qty="10", filled_qty="10",
                filled_avg_price="101.5", client_order_id="cid-1")
    base.update(kw)
    return SimpleNamespace(**base)


def _state(ex):
    return ex._mutation_lease_manager.authority.state


def _claim(ex, rec):
    return ex._finalize_claims.get(id(rec))


def _setup_read(read, *, logger=None, record=None):
    """Executor whose finalize read is `read(oid)`; returns (ex, rec, reads)."""
    ex, _ = executor(FakeTrading(reads=[("filled", "10", "10")]))
    reads = []

    def _get(oid):
        reads.append(oid)
        return read(oid)
    ex._client._trading.get_order_by_id = _get
    ex._logger = logger if logger is not None else _Log()
    rec = record if record is not None else _dummy_record()
    rec.alpaca_order_id = OID
    return ex, rec, reads


def _spy_revoke(ex, rec=None):
    seen = []
    real = ex._mutation_lease_manager.authority.revoke

    def spy(**kw):
        seen.append(dict(kw, record_status=getattr(rec, "status", None),
                         record_qty=getattr(rec, "filled_qty", None)))
        return real(**kw)
    ex._mutation_lease_manager.authority.revoke = spy
    return seen


def _raise(oid):
    raise RuntimeError("boom")


# ===========================================================================
# R1  fault probe
# ===========================================================================

def test_r1_valid_snapshot_publishes_once_and_keeps_authority():
    ex, rec, _ = _setup_read(lambda oid: _order())
    res = ex._finalize_fill(rec, OID, success=True, message="m",
                            client_order_id="cid-1")
    assert res.success is True and rec.status is OrderStatus.FILLED
    assert rec.filled_qty == 10.0 and rec.filled_avg_price == 101.5
    assert rec.filled_at is not None
    assert len(ex._logger.calls) == 1
    assert _state(ex) is ALLOWED


def test_r1_prior_partial_aggregated_exactly_once():
    ex, rec, _ = _setup_read(lambda oid: _order(qty="6", filled_qty="6"))
    rec.filled_qty = 4.0
    ex._finalize_fill(rec, OID, success=True, message="m", prior_filled=4.0)
    assert rec.filled_qty == 10.0


BAD = {
    "read_raises": _raise,
    "read_none": lambda oid: None,
    "id_mismatch": lambda oid: _order(id=str(uuid.uuid4())),
    "id_magicmock": lambda oid: _order(id=object()),
    "status_partial": lambda oid: _order(status="partially_filled"),
    "status_canceled": lambda oid: _order(status="canceled"),
    "status_nonstr": lambda oid: _order(status=None),
    "fq_none": lambda oid: _order(filled_qty=None),
    "fq_nan": lambda oid: _order(filled_qty="nan"),
    "fq_inf": lambda oid: _order(filled_qty=math.inf),
    "fq_neg": lambda oid: _order(filled_qty="-1"),
    "fq_bool": lambda oid: _order(filled_qty=True),
    "fq_obj": lambda oid: _order(filled_qty=object()),
    "fq_ne_qty": lambda oid: _order(filled_qty="9"),
    "qty_zero": lambda oid: _order(qty="0", filled_qty="0"),
    "px_none": lambda oid: _order(filled_avg_price=None),
    "px_zero": lambda oid: _order(filled_avg_price="0"),
    "px_nan": lambda oid: _order(filled_avg_price="nan"),
}


@pytest.mark.parametrize("case", sorted(BAD))
def test_r1_unproven_evidence_revokes_preserves_and_never_logs(case):
    ex, rec, _ = _setup_read(BAD[case])
    rec.filled_qty = 4.0          # an established quantity
    rec.filled_avg_price = 0.0
    seen = []
    real = ex._mutation_lease_manager.authority.revoke

    def spy(**kw):
        seen.append(kw)
        return real(**kw)
    ex._mutation_lease_manager.authority.revoke = spy
    res = ex._finalize_fill(rec, OID, success=True, message="m",
                            prior_filled=4.0, client_order_id="cid-1",
                            revoke_reason=REVOKE_REASON_RETRY_UNPROVEN)
    assert res.success is False
    assert rec.status is OrderStatus.PENDING
    assert rec.filled_qty == 4.0, "established quantity must not be erased"
    assert rec.filled_at is None
    assert ex._logger.calls == []
    assert _state(ex) is REVOKED
    assert seen == [dict(reason=REVOKE_REASON_RETRY_UNPROVEN,
                         client_order_id="cid-1")]
    assert "fill_unaccounted:" in rec.error


def test_r1_default_reason_is_submission_unproven():
    ex, rec, _ = _setup_read(_raise)
    seen = []
    real = ex._mutation_lease_manager.authority.revoke
    ex._mutation_lease_manager.authority.revoke = (
        lambda **kw: (seen.append(kw), real(**kw)))
    ex._finalize_fill(rec, OID, success=True, message="m")
    assert seen[0]["reason"] == REVOKE_REASON_SUBMISSION_UNPROVEN


def test_r1_interrupt_during_read_propagates_without_publication():
    def _intr(oid):
        raise KeyboardInterrupt
    ex, rec, _ = _setup_read(_intr)
    with pytest.raises(KeyboardInterrupt):
        ex._finalize_fill(rec, OID, success=True, message="m")
    assert rec.status is OrderStatus.SUBMITTED and rec.filled_qty == 0.0


def test_r1_trade_log_failure_after_publication_keeps_fill_and_authority():
    ex, rec, _ = _setup_read(lambda oid: _order(),
                             logger=_Log(RuntimeError("x")))
    res = ex._finalize_fill(rec, OID, success=True, message="m")
    assert res.success is True and rec.status is OrderStatus.FILLED
    assert _state(ex) is ALLOWED


def test_r1_no_lease_manager_fails_closed_loudly():
    ex, rec, _ = _setup_read(_raise)
    ex._mutation_lease_manager = None
    with pytest.raises(ProtectedSubmissionError):
        ex._finalize_fill(rec, OID, success=True, message="m")


def test_r1_diagnostics_failure_after_revocation_is_absorbed():
    ex, rec, _ = _setup_read(_raise)

    def _boom(*a, **k):
        raise RuntimeError("alert down")
    ex._log_execution_incident = _boom
    res = ex._finalize_fill(rec, OID, success=True, message="m")
    assert res.success is False and rec.status is OrderStatus.PENDING
    assert _state(ex) is REVOKED
    assert "diagnostics" in rec.error.lower()


def test_r1_exactly_one_broker_read_per_finalize():
    ex, rec, reads = _setup_read(lambda oid: _order())
    ex._finalize_fill(rec, OID, success=True, message="m")
    assert reads == [OID]


# ===========================================================================
# R2  acceptance
# ===========================================================================

def test_r2_a01_excess_revokes_first_then_publishes_truthfully():
    ex, rec, _ = _setup_read(lambda oid: _order(qty="12", filled_qty="12"))
    seen = _spy_revoke(ex, rec)
    res = ex._finalize_fill(rec, OID, success=True, message="m",
                            client_order_id="cid-1", submitted_qty=10.0)
    assert len(seen) == 1
    assert seen[0]["record_status"] is OrderStatus.SUBMITTED, "revoke first"
    assert seen[0]["record_qty"] == 0.0, "revoke before publication"
    assert res.success is False and _state(ex) is REVOKED
    assert rec.status is OrderStatus.FILLED and rec.filled_qty == 12.0
    assert rec.filled_avg_price == 101.5
    assert rec.error.startswith("fill_qty_mismatch")
    assert [c[0][3:5] for c in ex._logger.calls] == [(12.0, 101.5)]


def test_r2_a02_under_fill_revokes_first_and_publishes():
    ex, rec, _ = _setup_read(lambda oid: _order(qty="8", filled_qty="8"))
    seen = _spy_revoke(ex, rec)
    res = ex._finalize_fill(rec, OID, success=True, message="m",
                            client_order_id="cid-1", submitted_qty=10.0)
    assert len(seen) == 1 and seen[0]["record_status"] is OrderStatus.SUBMITTED
    assert res.success is False and _state(ex) is REVOKED
    assert rec.filled_qty == 8.0 and rec.status is OrderStatus.FILLED
    assert rec.error.startswith("fill_qty_mismatch")


def test_r2_a03_equal_request_is_ordinary():
    ex, rec, _ = _setup_read(lambda oid: _order())
    res = ex._finalize_fill(rec, OID, success=True, message="m",
                            submitted_qty=10.0)
    assert res.success is True and _state(ex) is ALLOWED and not rec.error


def test_r2_a04_t2_blend_is_quantity_weighted():
    ex, rec, _ = _setup_read(lambda oid: _order(qty="6", filled_qty="6",
                                                filled_avg_price="110"))
    rec.filled_qty = 4.0
    res = ex._finalize_fill(rec, OID, success=True, message="m",
                            prior_filled=4.0, prior_avg_price=100.0,
                            submitted_qty=6.0)
    assert rec.filled_qty == 10.0
    assert rec.filled_avg_price == 106.0
    ((a, k),) = ex._logger.calls
    assert a[3] == 10.0 and a[4] == 106.0
    assert k == dict(price_basis="aggregate", aggregate_qty=10.0,
                     prior_qty=4.0)
    assert res.success is True and res.message == "m"


@pytest.mark.parametrize("prior_px", [0.0, float("nan"), -1.0, math.inf,
                                      True, None, object()])
def test_r2_a05_t1_fallback_when_original_price_unproven(prior_px):
    ex, rec, _ = _setup_read(lambda oid: _order(qty="6", filled_qty="6",
                                                filled_avg_price="110"))
    rec.filled_qty = 4.0
    res = ex._finalize_fill(rec, OID, success=True, message="m",
                            prior_filled=4.0, prior_avg_price=prior_px)
    assert rec.filled_qty == 10.0 and rec.filled_avg_price == 0.0
    assert rec.status is OrderStatus.FILLED and _state(ex) is ALLOWED
    ((a, k),) = ex._logger.calls
    assert (a[3], a[4]) == (6.0, 110.0), "the line describes ONLY the leg"
    assert k == dict(price_basis="retry_leg", aggregate_qty=10.0,
                     prior_qty=4.0)
    assert res.success is True
    assert res.message.endswith("aggregate price not proven")


def test_r2_a06_single_order_has_no_extras_and_its_own_price():
    ex, rec, _ = _setup_read(lambda oid: _order())
    ex._finalize_fill(rec, OID, success=True, message="m")
    ((a, k),) = ex._logger.calls
    assert (a[3], a[4], k) == (10.0, 101.5, {})
    assert rec.filled_avg_price == 101.5


def test_r2_a07_invalid_prior_quantity_is_unproven():
    ex, rec, _ = _setup_read(lambda oid: _order())
    rec.filled_qty = 4.0
    res = ex._finalize_fill(rec, OID, success=True, message="m",
                            prior_filled=float("nan"),
                            revoke_reason=REVOKE_REASON_RETRY_UNPROVEN)
    assert res.success is False and _state(ex) is REVOKED
    assert rec.status is OrderStatus.PENDING and rec.filled_qty == 4.0
    assert "prior_qty_invalid" in rec.error and ex._logger.calls == []


def test_r2_a08_unproven_retry_price_is_still_unproven_with_prior():
    ex, rec, _ = _setup_read(lambda oid: _order(qty="6", filled_qty="6",
                                                filled_avg_price="0"))
    rec.filled_qty = 4.0
    res = ex._finalize_fill(rec, OID, success=True, message="m",
                            prior_filled=4.0, prior_avg_price=100.0)
    assert res.success is False and rec.status is OrderStatus.PENDING
    assert rec.filled_qty == 4.0 and ex._logger.calls == []


def _bounded_retry_run(monkeypatch, *, original_avg, retry_avg,
                       retry_qty_override=None,
                       reads=(("partially_filled", "10", "4"),
                              ("canceled", "10", "4")),
                       finalize_read_fault=None):
    """F-3 end to end: original partially fills, bounded BUY retry fills."""
    class _T(FakeTrading):
        def submit_order(self, order_data=None):
            o = super().submit_order(order_data)
            if self._retry_state is not None and len(self.submitted) == 2:
                self._retry_state.filled_avg_price = retry_avg
                if retry_qty_override is not None:
                    self._retry_state.qty = retry_qty_override
                    self._retry_state.filled_qty = retry_qty_override
            return o

        def get_order_by_id(self, oid):
            if finalize_read_fault is not None and any(
                    c.phase == "reading"
                    for c in ex._finalize_claims.values()):
                raise finalize_read_fault
            o = super().get_order_by_id(oid)
            if self._retry_state is None or oid != self._retry_state.id:
                o.filled_avg_price = original_avg
            return o

    t = _T(reads=list(reads))
    ex, _ = executor(t)
    ex._logger = _Log()
    calls = {"n": 0}

    def _poll(alpaca_id, timeout_seconds):
        calls["n"] += 1
        return OrderStatus.PENDING if calls["n"] == 1 else OrderStatus.FILLED
    monkeypatch.setattr(ex, "_poll_for_fill", _poll)
    t.retry_status = "filled"
    seen = _spy_revoke(ex)
    if finalize_read_fault is not None:
        with pytest.raises(type(finalize_read_fault)):
            ex.submit_order(signal(), decision(10.0), intent=entry_intent())
        return None, t, ex, seen
    res = ex.submit_order(signal(), decision(10.0), intent=entry_intent())
    return res, t, ex, seen


def test_r2_a09_end_to_end_bounded_retry_blends_proven_legs(monkeypatch):
    res, t, ex, _ = _bounded_retry_run(monkeypatch, original_avg="100",
                                       retry_avg="110")
    rec = res.order_record
    assert len(t.submitted) == 2 and float(t.submitted[1].qty) == 6.0
    assert rec.filled_qty == 10.0 and rec.status is OrderStatus.FILLED
    assert rec.filled_avg_price == 106.0
    ((a, k),) = ex._logger.calls
    assert a[3] == 10.0 and a[4] == 106.0
    assert k["price_basis"] == "aggregate" and _state(ex) is ALLOWED


def test_r2_a10_end_to_end_unproven_original_price_falls_back(monkeypatch):
    res, t, ex, _ = _bounded_retry_run(monkeypatch, original_avg=None,
                                       retry_avg="110")
    rec = res.order_record
    assert rec.filled_qty == 10.0 and rec.filled_avg_price == 0.0
    ((a, k),) = ex._logger.calls
    assert (a[3], a[4]) == (6.0, 110.0) and k["price_basis"] == "retry_leg"
    assert _state(ex) is ALLOWED and res.success is True


def test_r2_a11_end_to_end_retry_excess_revokes(monkeypatch):
    res, t, ex, seen = _bounded_retry_run(monkeypatch, original_avg="100",
                                          retry_avg="110",
                                          retry_qty_override=7.0)
    rec = res.order_record
    assert res.success is False and _state(ex) is REVOKED
    assert rec.filled_qty == 11.0 and rec.status is OrderStatus.FILLED
    assert rec.error.startswith("fill_qty_mismatch")
    assert [s["reason"] for s in seen] == [REVOKE_REASON_RETRY_UNPROVEN]
    assert len(t.submitted) == 2, "no further retry after a mismatch"


def _market_retry_run(monkeypatch, *, retry_qty_override=None,
                      finalize_read_fault=None):
    """F-4 end to end: SELL original partially fills; clamped market retry."""
    class _T(FakeTrading):
        def submit_order(self, order_data=None):
            o = super().submit_order(order_data)
            if (retry_qty_override is not None
                    and self._retry_state is not None
                    and len(self.submitted) == 2):
                self._retry_state.qty = retry_qty_override
                self._retry_state.filled_qty = retry_qty_override
            return o

        def get_order_by_id(self, oid):
            if finalize_read_fault is not None and any(
                    c.phase == "reading"
                    for c in ex._finalize_claims.values()):
                raise finalize_read_fault
            return super().get_order_by_id(oid)

    t = _T(reads=[("partially_filled", "10", "4"), ("canceled", "10", "4")])
    ex, _ = executor(t, position=FakePosition(3.0), retry_as_market=True)
    ex._logger = _Log()
    seen_kw = {}
    real = ex._finalize_fill

    def _spy(*a, **k):
        seen_kw.update(k, record=a[0])
        return real(*a, **k)
    monkeypatch.setattr(ex, "_finalize_fill", _spy)
    calls = {"n": 0}

    def _poll(alpaca_id, timeout_seconds):
        calls["n"] += 1
        return OrderStatus.PENDING if calls["n"] == 1 else OrderStatus.FILLED
    monkeypatch.setattr(ex, "_poll_for_fill", _poll)
    t.retry_status = "filled"
    seen = _spy_revoke(ex)
    if finalize_read_fault is not None:
        with pytest.raises(type(finalize_read_fault)):
            ex.submit_order(signal(side="sell"), decision(10.0),
                            intent=entry_intent())
        return None, t, ex, seen, seen_kw
    res = ex.submit_order(signal(side="sell"), decision(10.0),
                          intent=entry_intent())
    return res, t, ex, seen, seen_kw


def test_r2_a12_market_retry_binds_the_clamped_sent_quantity(monkeypatch):
    res, t, ex, _, seen_kw = _market_retry_run(monkeypatch)
    sent = float(t.submitted[-1].qty)
    assert seen_kw.get("submitted_qty") == sent
    assert res.order_record.filled_qty == 4.0 + sent


class _InterruptingClock:
    @staticmethod
    def utcnow():
        raise KeyboardInterrupt


def test_r2_a13_interrupt_while_computing_publishes_nothing(monkeypatch):
    ex, rec, _ = _setup_read(lambda oid: _order())
    monkeypatch.setattr(oe, "datetime", _InterruptingClock)
    with pytest.raises(KeyboardInterrupt):
        ex._finalize_fill(rec, OID, success=True, message="m")
    assert (rec.filled_qty, rec.filled_avg_price, rec.filled_at,
            rec.status) == (0.0, 0.0, None, OrderStatus.SUBMITTED)


class _SetattrOrderRecord(OrderRecord):
    """Records every attribute write after `_watch` is set."""

    def __setattr__(self, key, value):
        watch = self.__dict__.get("_watch")
        if watch is not None:
            watch.append(key)
        super().__setattr__(key, value)


def _watched_record():
    base = _dummy_record()
    return _SetattrOrderRecord(**{f: getattr(base, f)
                                  for f in base.__dataclass_fields__})


def test_r2_a14_p1_publication_is_per_field_with_status_last():
    """FD-P = P-1 (supersedes the R2 P-2 node): plain per-field assignment,
    in a fixed order, `status` last."""
    rec = _watched_record()
    ex, rec, _ = _setup_read(lambda oid: _order(), record=rec)
    ex._order_log[rec.trade_id] = rec
    rec.__dict__["_watch"] = writes = []
    ex._finalize_fill(rec, OID, success=True, message="m")
    assert writes == ["filled_qty", "filled_avg_price", "filled_at", "status"]
    assert rec.status is OrderStatus.FILLED and rec.filled_at is not None


def test_r2_a15_second_finalize_is_refused_without_read_or_log():
    ex, rec, reads = _setup_read(lambda oid: _order())
    ex._finalize_fill(rec, OID, success=True, message="m")
    snap = dict(rec.__dict__)
    res = ex._finalize_fill(rec, OID, success=True, message="m")
    assert len(reads) == 1 and len(ex._logger.calls) == 1
    assert res.success is False and "duplicate" in res.message
    assert rec.__dict__ == snap and _state(ex) is ALLOWED


def test_r2_a16_second_finalize_after_unproven_is_refused():
    ex, rec, reads = _setup_read(_raise)
    seen = _spy_revoke(ex, rec)
    ex._finalize_fill(rec, OID, success=True, message="m")
    res = ex._finalize_fill(rec, OID, success=True, message="m")
    assert len(reads) == 1 and len(seen) == 1 and res.success is False


def test_r2_a17_ordinary_log_failure_warns_and_keeps_success(caplog):
    ex, rec, _ = _setup_read(lambda oid: _order(),
                             logger=_Log(raises=RuntimeError("disk")))
    with caplog.at_level(logging.WARNING):
        res = ex._finalize_fill(rec, OID, success=True, message="m")
    assert res.success is True and _state(ex) is ALLOWED
    assert "trade log write raised (RuntimeError)" in caplog.text


def test_r2_a18_log_interrupt_propagates_after_publication():
    ex, rec, _ = _setup_read(lambda oid: _order(),
                             logger=_Log(raises=KeyboardInterrupt()))
    with pytest.raises(KeyboardInterrupt):
        ex._finalize_fill(rec, OID, success=True, message="m")
    assert rec.status is OrderStatus.FILLED and _state(ex) is ALLOWED


def test_r2_a19_real_trade_logger_swallows_ordinary_failures():
    """Documents today's logger: an ordinary failure inside log_trade never
    reaches the caller (FD-11: trade-log success stays unobservable)."""
    from core import logger as lg
    cls = next(c for c in vars(lg).values() if isinstance(c, type)
               and "log_trade" in vars(c))
    obj = cls.__new__(cls)          # no handlers, no files
    obj._log = lambda *a, **k: (_ for _ in ()).throw(OSError("disk"))
    obj._extra = lambda **k: k
    obj._console = SimpleNamespace(print=lambda *a, **k: None)
    assert obj.log_trade("t", "SPY", "buy", 1.0, 1.0, "limit", None, None,
                         "", 0.0, "t") is None


def test_r2_a20_structural_call_sites():
    src = inspect.getsource(oe.OrderExecutor)
    sites = re.findall(r"self\._finalize_fill\((.*?)\)\n", src, re.S)
    # SIX SINCE F12 S4 (owner-authorised census correction): the two
    # completion branches of the inactive reduction route's ORIGINAL `rb/1`
    # LIMIT. Their owning method and branches are pinned exactly in
    # `test_r2_a20b_finalize_fill_ownership_is_exact`.
    assert len(sites) == 6
    for s in sites:
        assert "client_order_id=outcome.client_order_id" in s
        assert "submitted_qty=" in s
    retry = [s for s in sites if "prior_filled=prior_filled" in s]
    assert len(retry) == 2
    for s in retry:
        assert "REVOKE_REASON_RETRY_UNPROVEN" in s
        assert "prior_avg_price=prior_avg_price" in s
    initial = [s for s in sites if "prior_filled" not in s]
    assert len(initial) == 4
    # The two ENTRY initial sites are unchanged ...
    entry_initial = [s for s in initial if "submitted_qty=order_req.qty" in s]
    assert len(entry_initial) == 2
    # ... and the two reduction sites report the clamped quantity that was
    # put on the wire (`LimitOrderRequest(qty=float(send))`), never a
    # prior fill and never a retry revoke reason.
    reduction_initial = [s for s in initial
                         if "submitted_qty=float(sent_qty)" in s]
    assert len(reduction_initial) == 2
    for s in reduction_initial:
        assert "reduction limit order filled" in s
        assert "revoke_reason" not in s
        assert "prior_avg_price" not in s
    assert sum("submitted_qty=order_req.qty" in s for s in sites) == 3
    assert sum("submitted_qty=sent_qty[0]" in s for s in sites) == 1
    assert sum("submitted_qty=float(sent_qty)" in s for s in sites) == 2
    assert "sent_qty[0] = _sent.qty" in src


#: F12 S4: every `self._finalize_fill(` call site, by owning method.
EXPECTED_FINALIZE_OWNERS = {
    "submit_order": 2,
    "submit_reduction": 2,
    "_submit_bounded_retry": 1,
    "_submit_market_retry": 1,
}


def _finalize_calls(fn):
    return [n for n in ast.walk(fn) if isinstance(n, ast.Call)
            and isinstance(n.func, ast.Attribute)
            and n.func.attr == "_finalize_fill"]


def _executor_methods():
    tree = ast.parse(textwrap.dedent(inspect.getsource(oe.OrderExecutor)))
    cls = tree.body[0]
    return {f.name: f for f in cls.body if isinstance(f, ast.FunctionDef)}


def test_r2_a20b_finalize_fill_ownership_is_exact():
    """
    F12 S4. The six sites are owned exactly as below, and the two new ones
    cannot finalize the same fill twice or finalize a refusal:

      * `submit_reduction` finalizes only its ORIGINAL LIMIT, once per
        completion branch -- `final_status == OrderStatus.FILLED` and
        `plan.already_filled` -- and each branch returns its result on the
        very next statement, so at most one of them runs and neither can be
        followed by the retry;
      * both precede the one `_submit_market_retry` call, and nothing in
        `submit_reduction` finalizes after it: the retry's fill is finalized
        only by `_submit_market_retry`'s existing site, which carries the
        original's fill as `prior_filled` instead of re-finalizing it;
      * no branch of `_submit_market_retry` that reports a reduction
        NO-SEND contains a finalization.
    """
    methods = _executor_methods()
    owners = {name: len(_finalize_calls(fn)) for name, fn in methods.items()
              if _finalize_calls(fn)}
    assert owners == EXPECTED_FINALIZE_OWNERS, owners

    red = methods["submit_reduction"]
    retry_calls = [n for n in ast.walk(red) if isinstance(n, ast.Call)
                   and isinstance(n.func, ast.Attribute)
                   and n.func.attr == "_submit_market_retry"]
    assert len(retry_calls) == 1
    parents = {}
    for node in ast.walk(red):
        for child in ast.iter_child_nodes(node):
            parents[child] = node
    guards = []
    for call in _finalize_calls(red):
        kws = {k.arg: ast.unparse(k.value) for k in call.keywords}
        assert kws["success"] == "True"
        assert kws["client_order_id"] == "outcome.client_order_id"
        assert kws["submitted_qty"] == "float(sent_qty)"
        assert not {"prior_filled", "prior_avg_price",
                    "revoke_reason"} & set(kws), kws
        assert call.lineno < retry_calls[0].lineno
        # `fill = self._finalize_fill(...)`, then `return ...` next.
        assign = parents[call]
        assert isinstance(assign, ast.Assign)
        branch = parents[assign]
        assert isinstance(branch, ast.If)
        body = branch.body
        idx = body.index(assign)
        assert isinstance(body[idx + 1], ast.Return)
        guards.append(ast.unparse(branch.test))
    assert guards == ["final_status == OrderStatus.FILLED",
                      "plan.already_filled"], guards

    mr = methods["_submit_market_retry"]
    no_send_branches = 0
    for node in ast.walk(mr):
        if isinstance(node, (ast.If, ast.ExceptHandler)):
            no_send = [n for n in ast.walk(node) if isinstance(n, ast.Call)
                       and isinstance(n.func, ast.Attribute)
                       and n.func.attr == "no_send"]
            if no_send and isinstance(node, ast.If) and \
                    ast.unparse(node.test) == "reduction is not None":
                continue
            if no_send:
                no_send_branches += 1
                assert not _finalize_calls(node), ast.unparse(node)[:200]
    # Exactly the four reduction NO-SEND reports (two pre-submit refusals,
    # closed admission, factory refusal) were inspected: not vacuous.
    assert no_send_branches == 4, no_send_branches


def test_r2_a20c_ownership_census_is_not_vacuous():
    """Moving a reduction finalization after the retry, or adding one to a
    no-send branch, is detected."""
    src = textwrap.dedent(inspect.getsource(oe.OrderExecutor))
    tree = ast.parse(src)
    cls = tree.body[0]
    methods = {f.name: f for f in cls.body if isinstance(f, ast.FunctionDef)}
    owners = {n: len(_finalize_calls(f)) for n, f in methods.items()
              if _finalize_calls(f)}
    assert owners == EXPECTED_FINALIZE_OWNERS
    anchor = ("            retry = self._reduction_retry_attempt("
              "retry_intent, hook, fill)\n")
    assert src.count(anchor) == 1
    mutated = src.replace(anchor, anchor + (
        "            fill = self._finalize_fill(record, alpaca_id, "
        "success=True, message='x', client_order_id=outcome."
        "client_order_id, submitted_qty=float(sent_qty))\n"))
    cls2 = ast.parse(mutated).body[0]
    red2 = next(f for f in cls2.body if isinstance(f, ast.FunctionDef)
                and f.name == "submit_reduction")
    assert len(_finalize_calls(red2)) == 3


# ===========================================================================
# R3  concurrency (claims RETAINED since R4)
# ===========================================================================

class Rendezvous:
    """Shared state for two finalizers; every wait is a predicate."""

    def __init__(self):
        self.cv = threading.Condition()
        self.reads = 0
        self.returned = 0
        self.timed_out = []

    def hold_until_second_entry_or_return(self, where):
        with self.cv:
            self.cv.notify_all()
            ok = self.cv.wait_for(
                lambda: self.reads >= 2 or self.returned >= 1, HANG)
            if not ok:
                self.timed_out.append(where)

    def note_read(self):
        with self.cv:
            self.reads += 1
            self.cv.notify_all()

    def note_return(self):
        with self.cv:
            self.returned += 1
            self.cv.notify_all()


def _conc_setup(order_kw=None, *, block_in="read"):
    ex, _ = executor(FakeTrading(reads=[("filled", "10", "10")]))
    oid = str(uuid.uuid4())
    rv = Rendezvous()

    def _get(o):
        rv.note_read()
        if block_in == "read":
            rv.hold_until_second_entry_or_return("read")
        return _order(o, **(order_kw or {}))
    ex._client._trading.get_order_by_id = _get
    ex._logger = _Log()
    if block_in == "log":
        ex._logger.hook = lambda: rv.hold_until_second_entry_or_return("log")
    rec = _dummy_record()
    rec.alpaca_order_id = oid
    return ex, rec, oid, rv


def _run_two(ex, rec, oid, rv, **kw):
    start = threading.Barrier(2, timeout=HANG)
    results, errors = [None, None], [None, None]

    def worker(i):
        try:
            start.wait()
            results[i] = ex._finalize_fill(rec, oid, success=True,
                                           message="m", **kw)
        except BaseException as e:  # noqa: B902 -- recorded, asserted
            errors[i] = e
        finally:
            rv.note_return()
    ts = [threading.Thread(target=worker, args=(i,)) for i in (0, 1)]
    for t in ts:
        t.start()
    for t in ts:
        t.join(HANG * 2)
    assert not any(t.is_alive() for t in ts), "a finalizer hung"
    return results, errors


KW = dict(client_order_id="cid-1", submitted_qty=10.0)


def _retained(ex, rec, phase, failed):
    c = _claim(ex, rec)
    assert c is not None, "claim removed"
    assert (c.phase, c.failed, c.record is rec) == (phase, failed, True)


def test_r3_c01_simultaneous_entry_reads_once_and_logs_once():
    ex, rec, oid, rv = _conc_setup(block_in="read")
    results, errors = _run_two(ex, rec, oid, rv, **KW)
    assert errors == [None, None], errors
    assert rv.timed_out == [], rv.timed_out
    n_logs = len(ex._logger.calls)
    assert (rv.reads, n_logs) == (1, 1), (rv.reads, n_logs)
    assert sorted(r.success for r in results) == [False, True]
    loser = [r for r in results if not r.success][0]
    assert "duplicate finalization refused (reading)" in loser.message
    assert rec.status is OrderStatus.FILLED and rec.filled_qty == 10.0
    assert _state(ex) is ALLOWED
    assert len(ex._finalize_claims) == 1
    _retained(ex, rec, "done", False)


def test_r3_c02_duplicate_during_log_is_refused_without_a_read():
    ex, rec, oid, rv = _conc_setup(block_in="log")
    started_log = threading.Event()
    real_hook = ex._logger.hook

    def hook():
        started_log.set()
        real_hook()
    ex._logger.hook = hook
    results, errors = [None, None], [None, None]

    def owner():
        try:
            results[0] = ex._finalize_fill(rec, oid, success=True,
                                           message="m", **KW)
        except BaseException as e:  # noqa: B902
            errors[0] = e
        finally:
            rv.note_return()

    def dup():
        try:
            assert started_log.wait(HANG)
            results[1] = ex._finalize_fill(rec, oid, success=True,
                                           message="m", **KW)
        except BaseException as e:  # noqa: B902
            errors[1] = e
        finally:
            rv.note_return()
    ts = [threading.Thread(target=owner), threading.Thread(target=dup)]
    for t in ts:
        t.start()
    for t in ts:
        t.join(HANG * 2)
    assert errors == [None, None], errors
    assert rv.timed_out == []
    assert (rv.reads, len(ex._logger.calls)) == (1, 1)
    assert results[0].success is True and results[1].success is False
    assert "(logging)" in results[1].message
    _retained(ex, rec, "done", False)


def test_r3_c03_duplicate_during_unproven_revoke_does_not_read_or_revoke():
    ex, rec, oid, rv = _conc_setup({"status": "canceled"}, block_in="none")
    seen = []
    real = ex._mutation_lease_manager.authority.revoke

    def spy(**kw):
        seen.append(kw)
        rv.hold_until_second_entry_or_return("revoke")
        return real(**kw)
    ex._mutation_lease_manager.authority.revoke = spy
    results, errors = _run_two(ex, rec, oid, rv, **KW)
    assert errors == [None, None], errors
    assert rv.timed_out == [], rv.timed_out
    assert rv.reads == 1 and len(seen) == 1
    assert ex._logger.calls == []
    assert rec.status is OrderStatus.PENDING
    assert rec.error.startswith("fill_unaccounted:fill_status_not_filled")
    assert _state(ex) is REVOKED
    _retained(ex, rec, "done", False)


def test_r3_c04_interrupt_in_read_retains_failed_claim_publishes_nothing():
    ex, rec, oid, _ = _conc_setup(block_in="none")

    def _get(o):
        raise KeyboardInterrupt
    ex._client._trading.get_order_by_id = _get
    with pytest.raises(KeyboardInterrupt):
        ex._finalize_fill(rec, oid, success=True, message="m", **KW)
    _retained(ex, rec, "reading", True)
    assert rec.status is OrderStatus.SUBMITTED and rec.filled_qty == 0.0
    assert ex._logger.calls == []


def test_r3_c05_interrupt_in_log_retains_claim_and_later_call_is_refused():
    ex, rec, oid, rv = _conc_setup(block_in="none")

    def boom():
        raise KeyboardInterrupt
    ex._logger.hook = boom
    with pytest.raises(KeyboardInterrupt):
        ex._finalize_fill(rec, oid, success=True, message="m", **KW)
    _retained(ex, rec, "logging", True)
    assert rec.status is OrderStatus.FILLED
    reads_before = rv.reads
    ex._logger.hook = None
    res = ex._finalize_fill(rec, oid, success=True, message="m", **KW)
    assert res.success is False
    assert "(logging after failure)" in res.message
    assert rv.reads == reads_before, "a claimed record was re-read"
    assert len(ex._logger.calls) == 1


def test_r3_c06_ordinary_read_error_is_unproven_and_claim_retained():
    ex, rec, oid, _ = _conc_setup(block_in="none")

    def _get(o):
        raise RuntimeError("down")
    ex._client._trading.get_order_by_id = _get
    res = ex._finalize_fill(rec, oid, success=True, message="m", **KW)
    assert res.success is False and rec.status is OrderStatus.PENDING
    assert rec.error.startswith("fill_unaccounted:finalize_read_unreadable")
    _retained(ex, rec, "done", False)


def test_r3_c07_claim_lock_is_not_held_during_the_broker_read():
    """A different record finalizes while the first is blocked in its read."""
    ex, _ = executor(FakeTrading(reads=[("filled", "10", "10")]))
    ex._logger = _Log()
    oid_a, oid_b = str(uuid.uuid4()), str(uuid.uuid4())
    in_read_a, release_a = threading.Event(), threading.Event()
    lock_held_in_read = []

    def _get(o):
        lock_held_in_read.append(ex._finalize_claim_lock.locked())
        if o == oid_a:
            in_read_a.set()
            assert release_a.wait(HANG)
        return _order(o)
    ex._client._trading.get_order_by_id = _get
    rec_a, rec_b = _dummy_record(), _dummy_record()
    out = {}
    ta = threading.Thread(target=lambda: out.setdefault(
        "a", ex._finalize_fill(rec_a, oid_a, success=True, message="m",
                               **KW)))
    ta.start()
    assert in_read_a.wait(HANG)
    out["b"] = ex._finalize_fill(rec_b, oid_b, success=True, message="m",
                                 **KW)
    assert out["b"].success is True, "record B was blocked behind record A"
    release_a.set()
    ta.join(HANG)
    assert out["a"].success is True
    assert lock_held_in_read == [False, False]
    _retained(ex, rec_a, "done", False)
    _retained(ex, rec_b, "done", False)


def test_r3_c08_finalize_never_acquires_the_mutation_lease():
    ex, rec, oid, _ = _conc_setup(block_in="none")
    lm = ex._mutation_lease_manager
    acquired = []
    real = lm.acquire

    def spy(*a, **k):
        acquired.append(1)
        return real(*a, **k)
    lm.acquire = spy
    ex._finalize_fill(rec, oid, success=True, message="m", **KW)
    assert acquired == []


def test_r3_c09_duplicate_warning_is_emitted_outside_the_claim_lock(
        monkeypatch):
    ex, rec, oid, _ = _conc_setup(block_in="none")
    ex._finalize_fill(rec, oid, success=True, message="m", **KW)
    held = []
    real = oe._warn_best_effort

    def spy(*a):
        held.append(ex._finalize_claim_lock.locked())
        return real(*a)
    monkeypatch.setattr(oe, "_warn_best_effort", spy)
    res = ex._finalize_fill(rec, oid, success=True, message="m", **KW)
    assert res.success is False and held == [False]


@pytest.mark.parametrize("returned", ["8", "12", "9.999999999",
                                      "10.000000001"])
def test_r3_c10_any_quantity_mismatch_revokes_first_and_publishes(returned):
    ex, rec, oid, _ = _conc_setup({"qty": returned, "filled_qty": returned},
                                  block_in="none")
    order_seen = []
    real = ex._mutation_lease_manager.authority.revoke

    def spy(**kw):
        order_seen.append((rec.status, rec.filled_qty))
        return real(**kw)
    ex._mutation_lease_manager.authority.revoke = spy
    res = ex._finalize_fill(rec, oid, success=True, message="m", **KW)
    assert order_seen == [(OrderStatus.SUBMITTED, 0.0)], "revoke first"
    assert res.success is False and _state(ex) is REVOKED
    assert rec.status is OrderStatus.FILLED
    assert rec.filled_qty == float(returned), "broker exposure suppressed"
    assert rec.error.startswith("fill_qty_mismatch")
    assert len(ex._logger.calls) == 1


@pytest.mark.parametrize("returned", ["10", "10.0", "10.000000000", 10, 10.0])
def test_r3_c11_exact_decimal_equality_is_accepted(returned):
    ex, rec, oid, _ = _conc_setup({"qty": returned, "filled_qty": returned},
                                  block_in="none")
    res = ex._finalize_fill(rec, oid, success=True, message="m", **KW)
    assert res.success is True and not rec.error
    assert _state(ex) is ALLOWED


def test_r3_c12_float_collision_is_a_mismatch_not_a_match():
    ex, rec, oid, _ = _conc_setup({"qty": "0.1000000000000000001",
                                   "filled_qty": "0.1000000000000000001"},
                                  block_in="none")
    res = ex._finalize_fill(rec, oid, success=True, message="m",
                            client_order_id="cid-1", submitted_qty=0.1)
    assert float("0.1000000000000000001") == 0.1  # the hidden collision
    assert res.success is False and rec.error.startswith("fill_qty_mismatch")


# ===========================================================================
# F  R4 finalization lifecycle
# ===========================================================================

class Gate:
    """Owner's fault window waits until the other caller returned."""

    def __init__(self):
        self.cv = threading.Condition()
        self.reads = 0
        self.returned = 0
        self.timed_out = False
        self.read_hook = None
        self.entered = threading.Event()

    def note_read(self):
        with self.cv:
            self.reads += 1
            self.cv.notify_all()

    def note_return(self):
        with self.cv:
            self.returned += 1
            self.cv.notify_all()

    def hold(self):
        with self.cv:
            if not self.cv.wait_for(
                    lambda: self.reads >= 2 or self.returned >= 1, HANG):
                self.timed_out = True


def _life_setup(order_kw=None):
    ex, _ = executor(FakeTrading(reads=[("filled", "10", "10")]))
    oid = str(uuid.uuid4())
    g = Gate()

    def _get(o):
        g.note_read()
        if g.read_hook is not None:
            g.read_hook()
        return _order(o, **(order_kw or {}))
    ex._client._trading.get_order_by_id = _get
    ex._logger = _Log()
    incidents = []
    real_inc = ex._log_execution_incident
    ex._inc_hook = None

    def inc(symbol, detail, *, alert):
        incidents.append((detail, alert))
        if ex._inc_hook is not None:
            ex._inc_hook(detail)
        return real_inc(symbol, detail, alert=alert)
    ex._log_execution_incident = inc
    rec = _dummy_record()
    rec.alpaca_order_id = oid
    return ex, rec, oid, g, incidents


def _partial_publisher(k, exc, hold=None):
    """Apply the first k items of the publication, then fail."""
    def pub(record, values):
        for i, (name, v) in enumerate(values.items()):
            if i == k:
                if hold is not None:
                    hold()
                raise exc
            record.__dict__[name] = v
    return pub


def _finalize(ex, rec, oid, **extra):
    return ex._finalize_fill(rec, oid, success=True, message="m",
                             **dict(KW, **extra))


def _assert_refused_without_side_effects(ex, rec, oid, g, reads, logs):
    res = _finalize(ex, rec, oid)
    assert res.success is False and "refused" in res.message
    assert g.reads == reads, "a second caller re-read the broker"
    assert len(ex._logger.calls) == logs, "a second caller logged"


def _raiser(exc):
    def hook(*_a):
        raise exc
    return hook


def test_f01_interrupt_in_read_retains_claim_and_refuses_later_calls():
    ex, rec, oid, g, inc = _life_setup()
    g.read_hook = _raiser(Boom)
    with pytest.raises(Boom):
        _finalize(ex, rec, oid)
    _retained(ex, rec, "reading", True)
    assert rec.status is OrderStatus.SUBMITTED and rec.filled_qty == 0.0
    assert rec.filled_at is None and ex._logger.calls == []
    assert _state(ex) is ALLOWED      # finalize itself did not revoke
    g.read_hook = None
    _assert_refused_without_side_effects(ex, rec, oid, g, reads=1, logs=0)
    assert any(a and "second finalization refused (reading after failure)"
               in d for d, a in inc), "refusal after failure must alert"


def test_f02_revocation_failure_publishes_nothing_and_retains_claim():
    ex, rec, oid, g, _ = _life_setup({"status": "canceled"})
    ex._mutation_lease_manager = None
    with pytest.raises(ProtectedSubmissionError):
        _finalize(ex, rec, oid)
    _retained(ex, rec, "revoking", True)
    assert rec.status is OrderStatus.SUBMITTED and rec.error is None
    _assert_refused_without_side_effects(ex, rec, oid, g, reads=1, logs=0)


def test_f03_revoke_interrupted_before_first_instruction_is_u1_residual():
    """AUTH-1 U1: an interrupt at the call boundary leaves ALLOWED."""
    ex, rec, oid, g, _ = _life_setup({"qty": "12", "filled_qty": "12"})

    def spy(**kw):
        raise Boom          # never reaches revoke's first instruction
    ex._mutation_lease_manager.authority.revoke = spy
    with pytest.raises(Boom):
        _finalize(ex, rec, oid)
    assert _state(ex) is ALLOWED          # the accepted U1 residual
    _retained(ex, rec, "revoking", True)
    assert rec.status is OrderStatus.SUBMITTED and rec.filled_qty == 0.0
    _assert_refused_without_side_effects(ex, rec, oid, g, reads=1, logs=0)


def test_f04_diagnostics_interrupt_after_revoke_publishes_nothing():
    ex, rec, oid, g, _ = _life_setup({"status": "canceled"})
    ex._inc_hook = _raiser(Boom)
    with pytest.raises(Boom):
        _finalize(ex, rec, oid)
    assert _state(ex) is REVOKED
    _retained(ex, rec, "diagnosing", True)
    assert rec.status is OrderStatus.SUBMITTED and rec.error is None
    ex._inc_hook = None
    _assert_refused_without_side_effects(ex, rec, oid, g, reads=1, logs=0)


def test_f05_diagnostics_error_is_recorded_in_the_single_publication(
        monkeypatch):
    ex, rec, oid, g, _ = _life_setup({"status": "canceled"})
    pubs = []
    real = oe._publish_record
    monkeypatch.setattr(oe, "_publish_record",
                        lambda r, v: (pubs.append(dict(v)), real(r, v)))
    ex._inc_hook = _raiser(RuntimeError("alerts down"))
    res = _finalize(ex, rec, oid)
    assert res.success is False and _state(ex) is REVOKED
    assert len(pubs) == 1 and list(pubs[0]) == ["error", "status"]
    assert rec.status is OrderStatus.PENDING
    assert rec.error.endswith(oe._DIAGNOSTICS_INCOMPLETE)
    _retained(ex, rec, "done", False)


@pytest.mark.parametrize("k", [0, 1, 2, 3])
@pytest.mark.parametrize("exc", [MemoryError, Boom], ids=["memerr", "intr"])
def test_f06_partial_publication_is_terminal(monkeypatch, k, exc):
    ex, rec, oid, g, inc = _life_setup()
    monkeypatch.setattr(oe, "_publish_record", _partial_publisher(k, exc))
    with pytest.raises(exc):
        _finalize(ex, rec, oid)
    _retained(ex, rec, "publishing", True)
    assert rec.status is OrderStatus.SUBMITTED, "status is published last"
    assert ex._logger.calls == []
    monkeypatch.setattr(oe, "_publish_record", lambda r, v: 1 / 0)
    _assert_refused_without_side_effects(ex, rec, oid, g, reads=1, logs=0)
    # reader-visible tear, documented: k >= 3 sets filled_at on SUBMITTED
    assert (rec.filled_at is not None) == (k >= 3)


def test_f07_partial_publication_on_mismatch_keeps_revocation(monkeypatch):
    ex, rec, oid, g, _ = _life_setup({"qty": "8", "filled_qty": "8"})
    monkeypatch.setattr(oe, "_publish_record",
                        _partial_publisher(2, MemoryError()))
    with pytest.raises(MemoryError):
        _finalize(ex, rec, oid)
    assert _state(ex) is REVOKED, "revoke precedes publication"
    _retained(ex, rec, "publishing", True)
    _assert_refused_without_side_effects(ex, rec, oid, g, reads=1, logs=0)


def test_f08_interrupt_between_publication_and_log():
    ex, rec, oid, g, _ = _life_setup()
    ex._logger.bool_hook = _raiser(Boom)
    with pytest.raises(Boom):
        _finalize(ex, rec, oid)
    _retained(ex, rec, "published", True)
    assert rec.status is OrderStatus.FILLED and rec.filled_qty == 10.0
    assert ex._logger.calls == []
    ex._logger.bool_hook = None
    _assert_refused_without_side_effects(ex, rec, oid, g, reads=1, logs=0)


def test_f09_interrupt_inside_log_trade_is_never_relogged():
    ex, rec, oid, g, _ = _life_setup()
    ex._logger.hook = _raiser(Boom)
    with pytest.raises(Boom):
        _finalize(ex, rec, oid)
    _retained(ex, rec, "logging", True)
    assert rec.status is OrderStatus.FILLED
    ex._logger.hook = None
    _assert_refused_without_side_effects(ex, rec, oid, g, reads=1, logs=1)


def test_f10_ordinary_log_error_completes_and_is_not_retried():
    ex, rec, oid, g, _ = _life_setup()
    ex._logger.hook = _raiser(OSError("disk"))
    res = _finalize(ex, rec, oid)
    assert res.success is True
    _retained(ex, rec, "done", False)
    ex._logger.hook = None
    _assert_refused_without_side_effects(ex, rec, oid, g, reads=1, logs=1)


def _owner_and_dup(ex, rec, oid, g):
    out, err = {}, {}

    def owner():
        try:
            out["o"] = _finalize(ex, rec, oid)
        except BaseException as e:  # noqa: B902
            err["o"] = e

    def dup():
        try:
            out["d"] = _finalize(ex, rec, oid)
        except BaseException as e:  # noqa: B902
            err["d"] = e
        finally:
            g.note_return()
    t = threading.Thread(target=owner)
    t.start()
    assert g.entered.wait(HANG)          # owner is inside the fault window
    d = threading.Thread(target=dup)
    d.start()
    d.join(HANG)
    t.join(HANG)
    assert not t.is_alive() and not d.is_alive()
    return out, err


@pytest.mark.parametrize("window", ["read", "partial_publication",
                                    "after_publication", "log"])
def test_f11_concurrent_second_caller_during_each_failure(monkeypatch,
                                                          window):
    ex, rec, oid, g, inc = _life_setup()

    def fault(*_a):
        g.entered.set()
        g.hold()
        raise Boom
    if window == "read":
        g.read_hook = fault
    elif window == "partial_publication":
        monkeypatch.setattr(oe, "_publish_record",
                            _partial_publisher(2, Boom(),
                                               hold=lambda: (g.entered.set(),
                                                             g.hold())))
    elif window == "after_publication":
        ex._logger.bool_hook = fault
    else:
        ex._logger.hook = fault
    out, err = _owner_and_dup(ex, rec, oid, g)
    assert not g.timed_out
    assert isinstance(err.get("o"), Boom) and "d" not in err
    assert out["d"].success is False and "refused" in out["d"].message
    assert g.reads == 1, f"reads={g.reads}"
    want_logs = 1 if window == "log" else 0
    assert len(ex._logger.calls) == want_logs
    c = _claim(ex, rec)
    assert c is not None and c.failed
    assert any(a and "second finalization refused" in d for d, a in inc)
    g.read_hook = None
    ex._logger.hook = ex._logger.bool_hook = None
    _assert_refused_without_side_effects(ex, rec, oid, g, reads=1,
                                         logs=want_logs)


def test_f12_simultaneous_entry_one_read_one_log():
    ex, rec, oid, g, _ = _life_setup()
    g.read_hook = g.hold
    start = threading.Barrier(2, timeout=HANG)
    res = []

    def w():
        try:
            start.wait()
            res.append(_finalize(ex, rec, oid))
        finally:
            g.note_return()
    ts = [threading.Thread(target=w) for _ in range(2)]
    for t in ts:
        t.start()
    for t in ts:
        t.join(HANG * 2)
    assert not g.timed_out
    assert (g.reads, len(ex._logger.calls)) == (1, 1), (g.reads,)
    assert sorted(r.success for r in res) == [False, True]
    _retained(ex, rec, "done", False)


@pytest.mark.parametrize("returned", ["8", "12", "10.000000001"])
def test_f13_mismatch_extras_message_and_exact_incident(returned):
    ex, rec, oid, g, inc = _life_setup({"qty": returned,
                                        "filled_qty": returned})
    res = _finalize(ex, rec, oid)
    assert res.success is False and _state(ex) is REVOKED
    assert res.message == ("fill quantity does not match the submitted "
                           "quantity; authority revoked; broker-reported "
                           "fill published")
    (a, k), = ex._logger.calls
    assert k == {"qty_basis": "broker_reported_mismatch",
                 "submitted_qty": 10.0}
    detail = [d for d, al in inc if al and "fill_qty_mismatch" in d]
    assert len(detail) == 1 and f"returned {returned}" in detail[0]
    assert "submitted 10.0" in detail[0]


@pytest.mark.parametrize("bad", [10, "10", float("nan"), -1.0, 0.0, None])
def test_f14_submitted_qty_invalid_is_a_mismatch_outcome(bad):
    ex, rec, oid, g, _ = _life_setup()
    if bad is None:
        res = ex._finalize_fill(rec, oid, success=True, message="m",
                                client_order_id="cid-1")
        assert res.success is True     # test-only direct call, no binding
        return
    res = ex._finalize_fill(rec, oid, success=True, message="m",
                            client_order_id="cid-1", submitted_qty=bad)
    assert res.success is False and _state(ex) is REVOKED
    assert rec.error.startswith("submitted_qty_invalid")
    assert rec.status is OrderStatus.FILLED and rec.filled_qty == 10.0


def test_f15_exact_decimal_aggregate_and_vwap():
    ex, rec, oid, g, _ = _life_setup({"qty": "0.2", "filled_qty": "0.2",
                                      "filled_avg_price": "110"})
    rec.filled_avg_price = 100.0
    res = ex._finalize_fill(rec, oid, success=True, message="m",
                            prior_filled=0.1, client_order_id="cid-1",
                            submitted_qty=0.2, prior_avg_price=100.0)
    assert res.success is True
    assert rec.filled_qty == 0.3, rec.filled_qty      # not 0.30000000000000004
    assert rec.filled_avg_price == float(
        "106.6666666666666666666666666666666666666666666667")
    (a, k), = ex._logger.calls
    assert a[3:5] == (0.3, rec.filled_avg_price)
    assert k["price_basis"] == "aggregate"


@pytest.mark.parametrize("text", [" 10", "1e1", "1_0", "+10", "10\n",
                                  "١٠", "10.", ".5", "-0", "NaN",
                                  "Infinity"])
def test_f16_strict_grammar_on_broker_numbers(text):
    ex, rec, oid, g, _ = _life_setup({"qty": text, "filled_qty": text})
    res = _finalize(ex, rec, oid)
    assert res.success is False and rec.status is OrderStatus.PENDING
    assert rec.error.startswith("fill_unaccounted:fill_qty_invalid")


@pytest.mark.parametrize("fault", ["read", "partial_publication", "log"])
def test_f17_end_to_end_f1_fault_revokes_and_never_resends(monkeypatch,
                                                           fault):
    t = FakeTrading(reads=[("filled", "10", "10")])
    ex, _ = executor(t)
    ex._logger = _Log()
    real_get = t.get_order_by_id

    def get(o):
        in_finalize = any(c.phase == "reading"
                          for c in ex._finalize_claims.values())
        if fault == "read" and in_finalize:
            raise Boom
        return real_get(o)
    t.get_order_by_id = get
    if fault == "partial_publication":
        monkeypatch.setattr(oe, "_publish_record",
                            _partial_publisher(2, Boom()))
    if fault == "log":
        ex._logger.hook = _raiser(Boom)
    with pytest.raises(Boom):
        ex.submit_order(signal(), decision(10.0), intent=entry_intent())
    assert _state(ex) is REVOKED, "the RC-1 region must revoke"
    assert len(t.submitted) == 1, "resend after a finalize failure"
    assert t.cancels == [], "cancel after a finalize failure"
    (c,) = ex._finalize_claims.values()
    assert c.failed
    assert len(ex._logger.calls) == (1 if fault == "log" else 0)


@pytest.mark.parametrize("outcome,order_kw,keys", [
    ("proven", {}, ["filled_qty", "filled_avg_price", "filled_at",
                    "status"]),
    ("mismatch", {"qty": "8", "filled_qty": "8"},
     ["filled_qty", "filled_avg_price", "filled_at", "error", "status"]),
    ("unproven", {"status": "canceled"}, ["error", "status"]),
])
def test_f18_every_publication_is_one_call_with_status_last(
        monkeypatch, outcome, order_kw, keys):
    ex, rec, oid, g, _ = _life_setup(order_kw)
    pubs = []
    real = oe._publish_record
    monkeypatch.setattr(oe, "_publish_record",
                        lambda r, v: (pubs.append(list(v)), real(r, v)))
    _finalize(ex, rec, oid)
    assert pubs == [keys]


@pytest.mark.parametrize("outcome,order_kw,n", [
    ("mismatch", {"qty": "8", "filled_qty": "8"}, 5),
    ("unproven", {"status": "canceled"}, 2),
])
def test_f19_tear_at_every_key_leaves_previous_status(monkeypatch, outcome,
                                                      order_kw, n):
    for k in range(n):
        ex, rec, oid, g, _ = _life_setup(order_kw)
        monkeypatch.setattr(oe, "_publish_record",
                            _partial_publisher(k, MemoryError()))
        with pytest.raises(MemoryError):
            _finalize(ex, rec, oid)
        assert rec.status is OrderStatus.SUBMITTED, (outcome, k)
        assert _state(ex) is REVOKED, (outcome, k)
        _retained(ex, rec, "publishing", True)


def test_f20_mismatch_reporting_interrupt_is_terminal():
    ex, rec, oid, g, inc = _life_setup({"qty": "8", "filled_qty": "8"})

    def hook(detail):
        if "fill_qty_mismatch" in detail:
            raise Boom
    ex._inc_hook = hook
    with pytest.raises(Boom):
        _finalize(ex, rec, oid)
    _retained(ex, rec, "reporting", True)
    assert _state(ex) is REVOKED and rec.status is OrderStatus.FILLED
    assert len(ex._logger.calls) == 1
    ex._inc_hook = None
    _assert_refused_without_side_effects(ex, rec, oid, g, reads=1, logs=1)


def test_f21_mismatch_reporting_error_warns_and_completes(caplog):
    ex, rec, oid, g, _ = _life_setup({"qty": "8", "filled_qty": "8"})

    def hook(detail):
        if "fill_qty_mismatch" in detail:
            raise RuntimeError("alerts down")
    ex._inc_hook = hook
    with caplog.at_level(logging.WARNING):
        res = _finalize(ex, rec, oid)
    assert res.success is False and _state(ex) is REVOKED
    assert "mismatch incident failed (RuntimeError)" in caplog.text
    _retained(ex, rec, "done", False)


def test_f22_refusal_of_a_done_or_decided_record_does_not_alert():
    ex, rec, oid, g, inc = _life_setup()
    _finalize(ex, rec, oid)
    n = len(inc)
    res = _finalize(ex, rec, oid)
    assert "refused (done)" in res.message and len(inc) == n
    rec2 = _dummy_record()
    rec2.status = OrderStatus.FILLED
    res2 = _finalize(ex, rec2, oid)
    assert "refused (decided)" in res2.message and len(inc) == n
    assert _claim(ex, rec2) is None and g.reads == 1


# ===========================================================================
# D  publication-failure reproduction (attribute-independent; P-1 shape)
# ===========================================================================

class _FaultingRecord(OrderRecord):
    """Raises on the (k+1)-th attribute write once armed -- reached by any
    per-field publication, whatever helper performs it."""

    def __setattr__(self, key, value):
        arm = self.__dict__.get("_arm")
        if arm is not None:
            if arm["n"] == arm["k"]:
                self.__dict__["_arm"] = None
                raise arm["exc"]
            arm["n"] += 1
        super().__setattr__(key, value)


def _repro_setup():
    reads = []
    hook = {"read": None}

    def read(o):
        if hook["read"]:
            h, hook["read"] = hook["read"], None
            h()
        return _order(o)
    base = _dummy_record()
    rec = _FaultingRecord(**{f: getattr(base, f)
                             for f in base.__dataclass_fields__})
    ex, rec, reads = _setup_read(read, record=rec)
    return ex, rec, reads, hook


def _fin(ex, rec):
    return ex._finalize_fill(rec, OID, success=True, message="m", **KW)


def test_d01_failure_before_publication_then_second_caller():
    ex, rec, reads, hook = _repro_setup()
    hook["read"] = _raiser(Boom)
    with pytest.raises(Boom):
        _fin(ex, rec)
    _fin(ex, rec)
    assert (len(reads), len(ex._logger.calls)) == (1, 0)


@pytest.mark.parametrize("k", [1, 2, 3])
@pytest.mark.parametrize("exc", [MemoryError, Boom], ids=["memerr", "intr"])
def test_d02_partial_publication_then_second_caller(k, exc):
    ex, rec, reads, _ = _repro_setup()
    rec.__dict__["_arm"] = {"n": 0, "k": k, "exc": exc}
    with pytest.raises(exc):
        _fin(ex, rec)
    assert rec.status is OrderStatus.SUBMITTED
    _fin(ex, rec)
    assert (len(reads), len(ex._logger.calls)) == (1, 0), (
        f"after partial publication k={k}: status={rec.status}")


def test_d03_interrupt_in_log_then_second_caller():
    ex, rec, reads, _ = _repro_setup()

    def boom():
        ex._logger.hook = None
        raise Boom
    ex._logger.hook = boom
    with pytest.raises(Boom):
        _fin(ex, rec)
    _fin(ex, rec)
    assert (len(reads), len(ex._logger.calls)) == (1, 1)


# ===========================================================================
# E  end to end (F-1...F-4), E-A, exponent form
# ===========================================================================

def _f12_run(monkeypatch, *, path, finalize_read):
    """F-1 (poll FILLED) or F-2 (reconcile post-read FILLED); the finalize
    read -- identified by the claim's `reading` phase -- returns
    `finalize_read`."""
    t = FakeTrading(reads=[("filled", "10", "10")])
    ex, _ = executor(t)
    ex._logger = _Log()
    real_get = t.get_order_by_id

    def get(o):
        if any(c.phase == "reading" for c in ex._finalize_claims.values()):
            return finalize_read(o)
        return real_get(o)
    t.get_order_by_id = get
    if path == "F-2":
        monkeypatch.setattr(ex, "_poll_for_fill",
                            lambda alpaca_id, timeout_seconds:
                            OrderStatus.PENDING)
    seen = _spy_revoke(ex)
    res = ex.submit_order(signal(), decision(10.0), intent=entry_intent())
    return res, t, ex, seen


@pytest.mark.parametrize("path", ["F-1", "F-2"])
def test_e01_contradicting_finalize_read_revokes_and_never_retries(
        monkeypatch, path):
    res, t, ex, seen = _f12_run(
        monkeypatch, path=path,
        finalize_read=lambda o: _order(o, status="canceled", qty="10",
                                       filled_qty="0"))
    assert res.success is False
    assert res.order_record.status is OrderStatus.PENDING
    assert res.order_record.error.startswith(
        "fill_unaccounted:fill_status_not_filled")
    assert _state(ex) is REVOKED
    assert seen[0]["reason"] == REVOKE_REASON_SUBMISSION_UNPROVEN
    assert len(t.submitted) == 1, "no retry after an unproven fill"
    assert ex._logger.calls == []


@pytest.mark.parametrize("path", ["F-1", "F-2"])
def test_e02_proven_finalize_binds_the_sent_quantity(monkeypatch, path):
    res, t, ex, seen = _f12_run(monkeypatch, path=path,
                                finalize_read=lambda o: _order(o))
    assert res.success is True and _state(ex) is ALLOWED and seen == []
    assert res.order_record.filled_qty == float(t.submitted[0].qty) == 10.0


def test_e03_f3_finalize_fault_region_revokes_without_second_retry(
        monkeypatch):
    _, t, ex, seen = _bounded_retry_run(monkeypatch, original_avg="100",
                                        retry_avg="110",
                                        finalize_read_fault=Boom())
    assert _state(ex) is REVOKED
    assert [s["reason"] for s in seen] == [REVOKE_REASON_RETRY_UNPROVEN]
    assert len(t.submitted) == 2, "a second retry was sent"
    (c,) = ex._finalize_claims.values()
    assert (c.phase, c.failed) == ("reading", True)


def test_e04_f4_finalize_fault_region_revokes_without_second_retry(
        monkeypatch):
    _, t, ex, seen, _ = _market_retry_run(monkeypatch,
                                          finalize_read_fault=Boom())
    assert _state(ex) is REVOKED
    assert [s["reason"] for s in seen] == [REVOKE_REASON_RETRY_UNPROVEN]
    assert len(t.submitted) == 2, "a second retry was sent"


def test_e05_f4_mismatch_against_the_clamped_sent_quantity(monkeypatch):
    res, t, ex, seen, seen_kw = _market_retry_run(monkeypatch,
                                                  retry_qty_override=2.0)
    sent = float(t.submitted[-1].qty)
    assert sent == 3.0 and seen_kw["submitted_qty"] == sent
    rec = res.order_record
    assert res.success is False and _state(ex) is REVOKED
    assert rec.error.startswith("fill_qty_mismatch")
    assert rec.filled_qty == 6.0 and rec.status is OrderStatus.FILLED
    assert [s["reason"] for s in seen] == [REVOKE_REASON_RETRY_UNPROVEN]
    assert len(t.submitted) == 2


def test_e06_exponent_form_submission_matches_plain_text():
    assert repr(1e-09) == "1e-09"
    ex, rec, _ = _setup_read(lambda oid: _order(qty="0.000000001",
                                                filled_qty="0.000000001"))
    res = ex._finalize_fill(rec, OID, success=True, message="m",
                            client_order_id="cid-1", submitted_qty=1e-09)
    assert res.success is True and rec.filled_qty == 1e-09
    assert _state(ex) is ALLOWED


def test_e07_inexact_aggregate_is_unproven():
    text = "1." + "1" * 90
    ex, rec, _ = _setup_read(lambda oid: _order(qty=text, filled_qty=text))
    rec.filled_qty = 1e22
    res = ex._finalize_fill(rec, OID, success=True, message="m",
                            prior_filled=1e22,
                            revoke_reason=REVOKE_REASON_RETRY_UNPROVEN)
    assert res.success is False and _state(ex) is REVOKED
    assert rec.error.startswith(
        "fill_unaccounted:aggregate_qty_unrepresentable")
    assert rec.status is OrderStatus.PENDING and ex._logger.calls == []


# ===========================================================================
# H3  strict reconciliation price capture (G-1(a))
# ===========================================================================

class _MockPrice(MagicMock):
    pass


H3_BAD_PRICES = [" 10", "1e1", "1_0", "+10", "10\n", "١٠", "10.", ".5", "-0",
                 "NaN", "Infinity", "0", True, Decimal("100"), None,
                 "numpy", "mock"]


@pytest.mark.parametrize("bad", H3_BAD_PRICES,
                         ids=[repr(b) for b in H3_BAD_PRICES])
def test_h3_non_strict_original_price_is_not_captured(monkeypatch, bad):
    if bad == "numpy":
        np = pytest.importorskip("numpy")
        bad = np.float64(100.0)
    elif bad == "mock":
        bad = _MockPrice()
    res, t, ex, _ = _bounded_retry_run(monkeypatch, original_avg=bad,
                                       retry_avg="110")
    rec = res.order_record
    assert rec.filled_qty == 10.0 and rec.filled_avg_price == 0.0
    ((a, k),) = ex._logger.calls
    assert (a[3], a[4]) == (6.0, 110.0) and k["price_basis"] == "retry_leg"
    assert res.success is True and _state(ex) is ALLOWED


@pytest.mark.parametrize("price,vwap", [("100.25", 106.1), (100.0, 106.0),
                                        (100, 106.0)])
def test_h3_strict_original_price_is_captured_and_blended(monkeypatch, price,
                                                          vwap):
    res, t, ex, _ = _bounded_retry_run(monkeypatch, original_avg=price,
                                       retry_avg="110")
    rec = res.order_record
    assert rec.filled_avg_price == vwap
    ((a, k),) = ex._logger.calls
    assert k["price_basis"] == "aggregate"


@pytest.mark.parametrize("filled_text,captured", [
    (" 4", False),                       # loose: _safe_qty accepts, H3 not
    ("4e0", False),
    ("4.0000000000000000001", False),    # G-1(a): beyond double -> no capture
    ("4.0", True),
    ("4.00", True),
    ("4", True),
])
def test_h3_g1a_filled_qty_must_be_strict_and_decimal_equal(
        monkeypatch, filled_text, captured):
    res, t, ex, _ = _bounded_retry_run(
        monkeypatch, original_avg="100", retry_avg="110",
        reads=(("partially_filled", "10", filled_text),
               ("canceled", "10", filled_text)))
    rec = res.order_record
    assert float(t.submitted[1].qty) == 6.0
    ((a, k),) = ex._logger.calls
    if captured:
        assert k["price_basis"] == "aggregate"
        assert rec.filled_avg_price == 106.0
    else:
        assert k["price_basis"] == "retry_leg"
        assert rec.filled_avg_price == 0.0


def test_h3_uses_no_loose_helper():
    for name in ("_exact_fill_number", "_fill_evidence", "_weighted_price",
                 "_submitted_matches"):
        assert not hasattr(oe, name), name
    src = inspect.getsource(oe.OrderExecutor._reconcile_for_retry)
    block = src[src.index("# Whatever happens next"):]
    block = block[:block.index("return _RetryPlan(")]
    assert "_exact_quantity(" in block
    assert "Decimal(float.__repr__(filled))" in block
    assert "float(" not in block.replace("float.__repr__(", "")


# ===========================================================================
# N  Decimal contexts (NB-5), rounding oracle (NB-6), identity (NB-2)
# ===========================================================================

def _templates_clean():
    return (not any(oe._EXACT_CTX.flags.values())
            and not any(oe._QUOT_CTX.flags.values()))


def test_n01_templates_are_never_used_and_stay_clean():
    assert _templates_clean()
    assert oe._exact_sum(Decimal("1"), Decimal("1." + "1" * 120)) is None
    assert oe._decimal_vwap(Decimal(1), Decimal(1), Decimal(3),
                            Decimal(2)) is not None
    assert _templates_clean(), "a template context was used for an operation"
    assert oe._EXACT_CTX.prec == 100 and oe._QUOT_CTX.prec == 50
    assert oe._EXACT_CTX.traps[__import__("decimal").Inexact]


def test_n02_concurrent_exact_and_inexact_arithmetic_is_deterministic():
    inexact = (Decimal("1E+22"), Decimal("1." + "1" * 90))
    exact = (Decimal("0.1"), Decimal("0.2"))
    vw = (Decimal(4), Decimal(100), Decimal(6), Decimal(110))
    errors, start = [], threading.Barrier(2, timeout=HANG)

    def worker(which):
        try:
            start.wait()
            for _ in range(2000):
                if which == 0:
                    assert oe._exact_sum(*inexact) is None
                    assert oe._decimal_vwap(Decimal(1), Decimal(1),
                                            Decimal("1." + "1" * 100),
                                            Decimal(3)) is None
                else:
                    assert oe._exact_sum(*exact) == Decimal("0.3")
                    assert oe._decimal_vwap(*vw) == Decimal(106)
        except BaseException as e:  # noqa: B902
            errors.append(e)
    ts = [threading.Thread(target=worker, args=(i,)) for i in (0, 1)]
    for t in ts:
        t.start()
    for t in ts:
        t.join(HANG * 3)
    assert errors == [] and not any(t.is_alive() for t in ts)
    assert _templates_clean()


def _midpoint_distance(exact: Fraction, f: float) -> Fraction:
    """Relative distance from `exact` to the nearest binary64 midpoint."""
    lo = math.nextafter(f, 0.0)
    hi = math.nextafter(f, math.inf)
    mids = [(Fraction(lo) + Fraction(f)) / 2, (Fraction(f) + Fraction(hi)) / 2]
    return min(abs(exact - m) for m in mids) / exact


def test_n03_vwap_rounding_oracle():
    """NB-6(b): faithfully rounded (< 1 ulp) and equal to the correctly
    rounded double except within 1e-50 relative of a binary64 midpoint."""
    rng = random.Random(20261107)
    exceptions = 0
    for _ in range(10000):
        q1 = Decimal(rng.randint(1, 10 ** 12)).scaleb(-9)
        q2 = Decimal(rng.randint(1, 10 ** 12)).scaleb(-9)
        p1 = Decimal(rng.randint(1, 10 ** 11)).scaleb(-6)
        p2 = Decimal(rng.randint(1, 10 ** 11)).scaleb(-6)
        v = oe._decimal_vwap(q1, p1, q2, p2)
        assert v is not None
        got = float(v)
        exact = ((Fraction(q1) * Fraction(p1) + Fraction(q2) * Fraction(p2))
                 / (Fraction(q1) + Fraction(q2)))
        want = float(exact)                    # correctly rounded
        assert abs(Fraction(got) - exact) < Fraction(math.ulp(want))
        if got != want:
            exceptions += 1
            assert _midpoint_distance(exact, want) < Fraction(1, 10 ** 50)
    assert exceptions == 0     # none expected at this sample size
    assert _templates_clean()


def test_n04_aggregate_is_the_exact_sum_rounded_once():
    assert oe._exact_sum(Decimal("0.1"), Decimal("0.2")) == Decimal("0.3")
    assert float(oe._exact_sum(oe._exact_quantity(0.1),
                               oe._exact_quantity("0.2"))) == 0.3


def test_n05_retry_finalizes_the_same_record_object(monkeypatch):
    """NB-2(a): claim identity is the OrderRecord object; F-3 and F-4 pass
    the original record (the one in `_order_log`)."""
    res, t, ex, _, seen_kw = _market_retry_run(monkeypatch)
    rec = seen_kw["record"]
    assert rec is res.order_record
    assert any(r is rec for r in ex._order_log.values())
    assert list(ex._finalize_claims) == [id(rec)]
    res2, t2, ex2, _ = _bounded_retry_run(monkeypatch, original_avg="100",
                                          retry_avg="110")
    rec2 = res2.order_record
    assert any(r is rec2 for r in ex2._order_log.values())
    assert list(ex2._finalize_claims) == [id(rec2)]


def test_n06_distinct_records_with_one_broker_id_both_finalize():
    """The test_10c pattern: identity is per record, not per broker id."""
    ex, rec_a, reads = _setup_read(lambda oid: _order())
    rec_b = _dummy_record()
    rec_b.alpaca_order_id = OID
    ra = ex._finalize_fill(rec_a, OID, success=True, message="m")
    rb = ex._finalize_fill(rec_b, OID, success=True, message="m")
    assert ra.success is True and rb.success is True
    assert len(reads) == 2 and len(ex._finalize_claims) == 2


# ===========================================================================
# S  structural invariants (contract §9.3 / §11; brief §7)
# ===========================================================================

def _module_tree():
    return ast.parse(inspect.getsource(oe))


def _method(name):
    return ast.parse(textwrap.dedent(
        inspect.getsource(getattr(oe.OrderExecutor, name))))


def test_s01_claim_lock_is_a_plain_lock_not_the_lease():
    ex, _ = executor(FakeTrading(reads=[("filled", "10", "10")]))
    assert type(ex._finalize_claim_lock) is type(threading.Lock())
    assert type(ex._finalize_claim_lock) is not type(threading.RLock())
    lm = ex._mutation_lease_manager
    assert all(v is not ex._finalize_claim_lock for v in vars(lm).values())
    assert ex._finalize_claims == {}


def test_s02_claim_critical_section_is_dict_operations_only():
    tree = _method("_finalize_fill")
    withs = [n for n in ast.walk(tree) if isinstance(n, ast.With)
             and any(isinstance(i.context_expr, ast.Attribute)
                     and i.context_expr.attr == "_finalize_claim_lock"
                     for i in n.items)]
    assert len(withs) == 1
    calls = set()
    for n in ast.walk(withs[0]):
        if isinstance(n, ast.Call):
            f = n.func
            calls.add(f.attr if isinstance(f, ast.Attribute) else f.id)
    assert calls == {"get", "_record_decided", "_FinalizeClaim"}, calls
    # the only acquisition of the claim lock anywhere in the module
    uses = [n for n in ast.walk(_module_tree()) if isinstance(n, ast.Attribute)
            and n.attr == "_finalize_claim_lock"]
    assert len(uses) == 2           # __init__ assignment + the one `with`


def test_s03_no_claim_is_ever_removed_or_replaced():
    tree = _module_tree()
    for n in ast.walk(tree):
        if isinstance(n, ast.Attribute) and n.attr in (
                "pop", "popitem", "clear", "__delitem__", "update"):
            v = n.value
            assert not (isinstance(v, ast.Attribute)
                        and v.attr == "_finalize_claims"), ast.dump(n)
        if isinstance(n, ast.Delete):
            assert "_finalize_claims" not in ast.dump(n)
    assigns = [n for n in ast.walk(tree) if isinstance(n, ast.Assign)
               and any(isinstance(t, ast.Attribute)
                       and t.attr == "_finalize_claims" for t in n.targets)]
    assert len(assigns) == 1        # __init__ only
    inserts = [n for n in ast.walk(tree) if isinstance(n, ast.Assign)
               and any(isinstance(t, ast.Subscript)
                       and isinstance(t.value, ast.Attribute)
                       and t.value.attr == "_finalize_claims"
                       for t in n.targets)]
    assert len(inserts) == 1        # the single insertion under the lock


def test_s04_publish_record_is_the_only_finalize_writer():
    fields = {"filled_qty", "filled_avg_price", "filled_at", "status",
              "error"}
    for name in ("_finalize_fill", "_finalize_fill_claimed",
                 "_refuse_finalization"):
        tree = _method(name)
        for n in ast.walk(tree):
            if isinstance(n, (ast.Assign, ast.AugAssign, ast.AnnAssign)):
                targets = n.targets if isinstance(n, ast.Assign) else [n.target]
                for t in targets:
                    assert not (isinstance(t, ast.Attribute)
                                and t.attr in fields), (name, ast.dump(t))
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name):
                assert n.func.id != "setattr", name
            if isinstance(n, ast.Attribute):
                assert n.attr != "__dict__", name
    pubs = [n for n in ast.walk(_method("_finalize_fill_claimed"))
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
            and n.func.id == "_publish_record"]
    assert len(pubs) == 2           # Unproven branch; Proven/Mismatch branch


def test_s05_no_loose_float_parse_and_no_shared_context_use():
    for name in ("_finalize_fill_claimed",):
        for n in ast.walk(_method(name)):
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name):
                assert n.func.id != "float", name
    for fn in (oe._exact_quantity, oe._fill_evidence_exact, oe._exact_sum,
               oe._decimal_vwap):
        for n in ast.walk(ast.parse(inspect.getsource(fn))):
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name):
                assert n.func.id != "float", fn.__name__
    for n in ast.walk(_module_tree()):
        if (isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name)
                and n.value.id in ("_EXACT_CTX", "_QUOT_CTX")):
            assert n.attr in ("copy", "flags", "prec", "traps"), ast.dump(n)


def test_s06_finalize_has_no_lease_retry_cancel_or_second_read():
    for name in ("_finalize_fill", "_finalize_fill_claimed",
                 "_refuse_finalization"):
        src = inspect.getsource(getattr(oe.OrderExecutor, name))
        for banned in ("_mutation_lease", "_with_retry", "cancel_order",
                       "submit_order", ".revoke(", "acquire("):
            assert banned not in src, (name, banned)
    claimed = inspect.getsource(oe.OrderExecutor._finalize_fill_claimed)
    assert claimed.count("get_order_by_id(") == 1
    assert claimed.count("_revoke_for_unproven_submission(") == 2


def test_s07_publish_record_is_plain_per_field_assignment():
    tree = ast.parse(inspect.getsource(oe._publish_record))
    assert "__dict__" not in ast.dump(tree)
    assert any(isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
               and n.func.id == "setattr" for n in ast.walk(tree))
    rec = _dummy_record()
    oe._publish_record(rec, {"error": "x", "status": OrderStatus.PENDING})
    assert (rec.error, rec.status) == ("x", OrderStatus.PENDING)
