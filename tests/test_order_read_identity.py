"""
tests/test_order_read_identity.py

F17 RC-1: exact read identity (R3 §3; RD-9, RD-13 a; review 2b51e330).

THE ONE IDENTITY-TEST LOCATION. Every broker read the executor relies on is
classified against the order it was ISSUED for: the returned id must equal
the requested one exactly, or both must parse as UUIDs with equal canonical
text. Only `MATCH` is evidence; for every other class no field of the
returned object -- status, quantity, price -- may be used or reported.

WHAT THIS PINS ABOUT THE PUBLIC READS. `get_order_status` and `wait_for_fill`
keep their `OrderResult` return type and stay read-only. A non-matching
answer is now the SAME error-shaped `OrderResult` an ordinary failure gives,
with a fixed `identity_<CLASS>` token instead of another order's symbol,
side, quantities and status under the requested id. `_poll_for_fill`
ignores a non-matching read exactly like a failed one, so another order's
"filled" can never end the wait. None of these helpers revokes authority or
takes a lease; interrupts propagate from them unchanged.

Offline: no socket, and a fake clock replaces `time` inside the executor so
"how long did the poll wait" is an exact count rather than wall-clock.
"""
from __future__ import annotations

import ast
import pathlib
import socket
import uuid
from unittest.mock import MagicMock

import pytest

import core.order_executor as order_executor_module
from core.mutation_authority import MutationAuthorityState
from core.order_executor import (
    OrderExecutor,
    OrderResult,
    OrderStatus,
    _CANCELLED_STATUSES,
    _FILLED_STATUSES,
    _OrderIdentity,
    _TERMINAL_DEAD_STATUSES,
    _UnmatchedRead,
    _order_identity_class,
)
from tests.conftest import mutation_capabilities

UUID_A = "6f1c2c4e-8a59-4c1f-9d0e-3b2a1f0e9d8c"
UUID_B = "0d9e8f7a-6b5c-4d3e-8f2a-1b0c9d8e7f6a"


# ---------------------------------------------------------------------------
# Offline guard and a deterministic clock
# ---------------------------------------------------------------------------

class _Clock:
    """`monotonic`/`sleep` for the executor module only; sleep advances."""

    def __init__(self):
        self.now = 0.0
        self.sleeps = 0
        self.on_sleep = None

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps += 1
        if self.on_sleep is not None:
            self.on_sleep()
        self.now += seconds


@pytest.fixture(autouse=True)
def clock(monkeypatch):
    def _boom(*_a, **_k):
        raise AssertionError("this suite must not reach the network")
    monkeypatch.setattr(socket.socket, "connect", _boom, raising=False)
    monkeypatch.setattr(socket, "create_connection", _boom, raising=False)
    fake = _Clock()
    monkeypatch.setattr(order_executor_module, "time", fake)
    return fake


# ---------------------------------------------------------------------------
# Doubles
# ---------------------------------------------------------------------------

class _Order:
    def __init__(self, oid=UUID_A, status="new", qty="10", filled_qty="0",
                 avg="0", cid=None, symbol="SPY", side="buy"):
        self.id = oid
        self.status = status
        self.qty = qty
        self.filled_qty = filled_qty
        self.filled_avg_price = avg
        self.client_order_id = cid
        self.symbol = symbol
        self.side = side


class _Trading:
    """Answers successive reads from a script; the last entry repeats."""

    def __init__(self, reads):
        self.reads = list(reads)
        self.calls = []

    def get_order_by_id(self, oid):
        self.calls.append(oid)
        item = self.reads[min(len(self.calls), len(self.reads)) - 1]
        if isinstance(item, BaseException):
            raise item
        return item


class _Client:
    is_paper = True

    def __init__(self, trading):
        self._trading = trading
        self.mutations = 0

    def _mutate_once(self, fn, *a, **k):
        self.mutations += 1
        return fn(*a, **k)

    def _with_retry(self, fn, *a, **k):
        return fn(*a, **k)

    def _rate_limit(self):
        pass


def _executor(reads, *, dry_run=False):
    boundary, leases, cancel = mutation_capabilities()
    client = _Client(_Trading(reads))
    ex = OrderExecutor(
        client, object(),
        config={"broker": {"paper_trading": True,
                           "order_timeout_seconds": 0}},
        dry_run=dry_run,
        submission_boundary=boundary,
        mutation_lease_manager=leases,
        cancel_boundary=cancel)
    return ex, client


def _spy_authority(ex):
    """Count every revoke and lease acquisition the executor attempts."""
    calls = {"revoke": 0, "acquire": 0}
    manager = ex._mutation_lease_manager
    real_revoke = manager.authority.revoke
    real_acquire = manager.acquire

    def _revoke(**kw):
        calls["revoke"] += 1
        return real_revoke(**kw)

    def _acquire(**kw):
        calls["acquire"] += 1
        return real_acquire(**kw)

    manager.authority.revoke = _revoke
    manager.acquire = _acquire
    return calls


#: The fields of another order that must never surface under a mismatch.
_FOREIGN = _Order(oid=UUID_B, status="filled", qty="77", filled_qty="77",
                  avg="123.45", symbol="QQQ", side="sell")


def _assert_error_shaped(result, token, order_id=UUID_A):
    assert isinstance(result, OrderResult)
    assert result.order_id == order_id
    assert result.status == "error"
    assert result.error == token
    assert (result.symbol, result.qty, result.filled_qty,
            result.filled_avg_price) == ("", 0, 0, 0)
    assert result.side.value == "buy", "the default side, not the foreign one"
    # VALUES, not the repr: field NAMES such as `filled_qty` are not leaks.
    values = " ".join(str(getattr(result, f)) for f in (
        "order_id", "symbol", "qty", "filled_qty", "filled_avg_price",
        "status", "error"))
    for leaked in ("QQQ", "77", "123.45", "filled", "sell"):
        assert leaked not in values, leaked


def _function(name):
    tree = ast.parse(pathlib.Path("core/order_executor.py").read_text())
    klass = next(n for n in tree.body if isinstance(n, ast.ClassDef)
                 and n.name == "OrderExecutor")
    return next(f for f in klass.body if isinstance(f, ast.FunctionDef)
                and f.name == name)


# ===========================================================================
# The rule
# ===========================================================================

class TestIdentityClass:

    def test_match_exact_text(self):
        assert _order_identity_class(_Order(oid="order-1"), "order-1") is (
            _OrderIdentity.MATCH)
        assert _order_identity_class(_Order(oid=UUID_A), UUID_A) is (
            _OrderIdentity.MATCH)

    def test_match_canonical_uuid_case(self):
        assert _order_identity_class(_Order(oid=UUID_A.upper()), UUID_A) is (
            _OrderIdentity.MATCH)
        assert _order_identity_class(_Order(oid=uuid.UUID(UUID_A)),
                                     UUID_A) is _OrderIdentity.MATCH
        assert _order_identity_class(_Order(oid=UUID_A),
                                     UUID_A.upper()) is _OrderIdentity.MATCH

    def test_none_is_unreadable(self):
        assert _order_identity_class(None, UUID_A) is (
            _OrderIdentity.UNREADABLE)

    def test_missing_or_empty_id(self):
        assert _order_identity_class(_Order(oid=None), UUID_A) is (
            _OrderIdentity.ID_MISSING)
        assert _order_identity_class(_Order(oid=""), UUID_A) is (
            _OrderIdentity.ID_MISSING)
        assert _order_identity_class(object(), UUID_A) is (
            _OrderIdentity.ID_MISSING)

    def test_non_str_non_uuid_id_is_malformed(self):
        class _Hostile:
            def __str__(self):
                raise AssertionError("str() was called on a malformed id")

        class _Text(str):
            pass

        for oid in (MagicMock(), b"6f1c2c4e", 12345, _Hostile(),
                    _Text(UUID_A)):
            assert _order_identity_class(_Order(oid=oid), UUID_A) is (
                _OrderIdentity.ID_MALFORMED), oid

    def test_mismatched_id(self):
        assert _order_identity_class(_Order(oid=UUID_B), UUID_A) is (
            _OrderIdentity.ID_MISMATCH)
        assert _order_identity_class(_Order(oid="order-2"), "order-1") is (
            _OrderIdentity.ID_MISMATCH)

    def test_cid_mismatch_and_missing(self):
        def klass(cid):
            return _order_identity_class(_Order(oid=UUID_A, cid=cid),
                                         UUID_A, "cid-1")
        assert klass("cid-1") is _OrderIdentity.MATCH
        for cid in ("cid-2", "CID-1", None, "", 7, MagicMock()):
            assert klass(cid) is _OrderIdentity.CID_MISMATCH, cid
        # The broker id is decided first: a wrong order is never a CID case.
        assert _order_identity_class(_Order(oid=UUID_B, cid="cid-1"),
                                     UUID_A, "cid-1") is (
            _OrderIdentity.ID_MISMATCH)

    def test_non_match_exposes_no_fields(self):
        ex, _ = _executor([_FOREIGN])
        marker = ex._read_order(UUID_A)
        assert type(marker) is _UnmatchedRead
        assert marker._fields == ("identity",)
        assert marker.identity is _OrderIdentity.ID_MISMATCH
        _assert_error_shaped(_executor([_FOREIGN])[0].get_order_status(
            UUID_A), "identity_ID_MISMATCH")


# ===========================================================================
# The polling filter
# ===========================================================================

class TestPollIdentityFilter:

    def test_mismatched_filled_read_is_ignored(self, clock):
        ex, client = _executor([_FOREIGN])
        assert ex._poll_for_fill(UUID_A, 15) is OrderStatus.PENDING
        assert len(client._trading.calls) == 3
        assert clock.sleeps == 3, "the wait was cut short"

    def test_match_filled_returns_filled(self, clock):
        ex, client = _executor([_FOREIGN, _Order(status="filled")])
        assert ex._poll_for_fill(UUID_A, 15) is OrderStatus.FILLED
        assert clock.sleeps == 1

    def test_return_values_are_exactly_three(self):
        for status in sorted(_CANCELLED_STATUSES):
            ex, _ = _executor([_Order(status=status)])
            assert ex._poll_for_fill(UUID_A, 5) is OrderStatus.CANCELLED
        ex, _ = _executor([_Order(status="filled")])
        assert ex._poll_for_fill(UUID_A, 5) is OrderStatus.FILLED
        for status in ("new", "accepted", "partially_filled"):
            ex, _ = _executor([_Order(status=status)])
            assert ex._poll_for_fill(UUID_A, 5) is OrderStatus.PENDING
        returned = set()
        for node in ast.walk(_function("_poll_for_fill")):
            if isinstance(node, ast.Return):
                returned.add(ast.unparse(node.value))
        assert returned == {"OrderStatus.FILLED", "OrderStatus.CANCELLED",
                            "OrderStatus.PENDING"}, returned

    def test_cancelled_status_set_unchanged(self):
        assert _CANCELLED_STATUSES == {
            "canceled", "cancelled", "expired", "replaced", "done_for_day",
            "rejected", "stopped", "suspended", "pending_cancel",
            "pending_replace"}
        assert _TERMINAL_DEAD_STATUSES == {"canceled", "cancelled",
                                           "expired", "rejected"}
        assert _FILLED_STATUSES == {"filled"}
        assert {m.name for m in OrderStatus} == {
            "PENDING", "SUBMITTED", "PARTIALLY_FILLED", "FILLED",
            "CANCELLED", "EXPIRED", "FAILED"}

    def test_poll_never_revokes_or_acquires(self):
        ex, client = _executor([_FOREIGN, _Order(oid=None),
                                RuntimeError("venue down"),
                                _Order(status="pending_cancel")])
        calls = _spy_authority(ex)
        assert ex._poll_for_fill(UUID_A, 30) is OrderStatus.CANCELLED
        assert calls == {"revoke": 0, "acquire": 0}
        assert client.mutations == 0
        assert ex._mutation_lease_manager.authority.state is (
            MutationAuthorityState.ALLOWED)
        forbidden = {"revoke", "acquire", "_mutate_once", "submit_order",
                     "cancel_order", "cancel_order_by_id",
                     "_revoke_for_unproven_submission",
                     "_revoke_for_unresolved_cancel_target"}
        for name in ("_poll_for_fill", "get_order_status", "wait_for_fill"):
            used = {n.attr for n in ast.walk(_function(name))
                    if isinstance(n, ast.Attribute)}
            assert not (used & forbidden), (name, used & forbidden)


# ===========================================================================
# get_order_status
# ===========================================================================

class TestGetOrderStatusIdentity:

    def test_match_returns_order_fields(self):
        ex, _ = _executor([_Order(status="partially_filled", qty="10",
                                  filled_qty="4", avg="101.5")])
        result = ex.get_order_status(UUID_A)
        assert isinstance(result, OrderResult)
        assert (result.order_id, result.symbol, result.qty,
                result.filled_qty, result.filled_avg_price,
                result.status, result.error) == (
            UUID_A, "SPY", 10.0, 4.0, 101.5, "partially_filled", None)

    @pytest.mark.parametrize("oid,token", [
        (UUID_B, "identity_ID_MISMATCH"),
        (None, "identity_ID_MISSING"),
        ("", "identity_ID_MISSING"),
        (MagicMock(), "identity_ID_MALFORMED"),
        (7, "identity_ID_MALFORMED"),
    ], ids=["mismatch", "none", "empty", "mock", "int"])
    def test_mismatch_missing_malformed_return_error_token(self, oid, token):
        foreign = _Order(oid=oid, status="filled", qty="77", filled_qty="77",
                         avg="123.45", symbol="QQQ", side="sell")
        ex, _ = _executor([foreign])
        _assert_error_shaped(ex.get_order_status(UUID_A), token)

    def test_ordinary_error_keeps_str_exc(self):
        ex, _ = _executor([RuntimeError("venue unavailable")])
        result = ex.get_order_status(UUID_A)
        assert result.status == "error"
        assert result.error == "venue unavailable"

    @pytest.mark.parametrize("exc_type", [KeyboardInterrupt, SystemExit])
    def test_baseexception_propagates_without_revocation(self, exc_type):
        boom = exc_type()
        ex, _ = _executor([boom])
        calls = _spy_authority(ex)
        with pytest.raises(exc_type) as raised:
            ex.get_order_status(UUID_A)
        assert raised.value is boom
        assert calls == {"revoke": 0, "acquire": 0}
        assert ex._mutation_lease_manager.authority.state is (
            MutationAuthorityState.ALLOWED)

    def test_usable_in_dry_run_without_mutation(self):
        ex, client = _executor([_Order(status="new")], dry_run=True)
        assert ex.get_order_status(UUID_A).status == "new"
        assert ex.wait_for_fill(UUID_A, 0).status == "new"
        ex2, client2 = _executor([_FOREIGN], dry_run=True)
        assert ex2.get_order_status(UUID_A).error == "identity_ID_MISMATCH"
        assert client.mutations == 0 and client2.mutations == 0


# ===========================================================================
# wait_for_fill
# ===========================================================================

class TestWaitForFillCompatibility:

    def test_match_working_after_timeout(self, clock):
        ex, client = _executor([_Order(status="new")])
        result = ex.wait_for_fill(UUID_A, 10)
        assert isinstance(result, OrderResult)
        assert result.status == "new" and result.symbol == "SPY"
        assert clock.sleeps == 2
        assert len(client._trading.calls) == 3   # two polls + final read

    def test_match_filled_returns_early(self, clock):
        ex, client = _executor([_Order(status="filled", filled_qty="10")])
        result = ex.wait_for_fill(UUID_A, 60)
        assert result.status == "filled" and result.filled_qty == 10.0
        assert clock.sleeps == 0

    def test_match_pending_cancel_exact_status(self, clock):
        ex, _ = _executor([_Order(status="pending_cancel")])
        result = ex.wait_for_fill(UUID_A, 60)
        assert result.status == "pending_cancel"
        assert clock.sleeps == 0

    def test_mismatched_poll_reads_do_not_return_early(self, clock):
        ex, client = _executor([_FOREIGN, _FOREIGN, _FOREIGN,
                                _Order(status="new")])
        result = ex.wait_for_fill(UUID_A, 15)
        assert clock.sleeps == 3, "a foreign 'filled' ended the wait early"
        assert len(client._trading.calls) == 4
        assert result.status == "new" and result.symbol == "SPY"

    @pytest.mark.parametrize("oid,token", [
        (UUID_B, "identity_ID_MISMATCH"),
        (None, "identity_ID_MISSING"),
        (MagicMock(), "identity_ID_MALFORMED"),
        (7, "identity_ID_MALFORMED"),
    ], ids=["mismatch", "missing", "mock", "int"])
    def test_final_read_mismatch_error_shaped(self, oid, token):
        foreign = _Order(oid=oid, status="filled", qty="77", filled_qty="77",
                         avg="123.45", symbol="QQQ", side="sell")
        ex, _ = _executor([foreign])
        _assert_error_shaped(ex.wait_for_fill(UUID_A, 0), token)

    def test_uppercase_uuid_matches(self, clock):
        ex, _ = _executor([_Order(oid=UUID_A, status="filled",
                                  filled_qty="10")])
        result = ex.wait_for_fill(UUID_A.upper(), 60)
        assert result.status == "filled"
        assert clock.sleeps == 0

    def test_keyboardinterrupt_and_systemexit_propagate_unchanged(self,
                                                                  clock):
        ex, _ = _executor([_Order(status="new")])
        calls = _spy_authority(ex)
        interrupt = KeyboardInterrupt()

        def _raise():
            raise interrupt
        clock.on_sleep = _raise
        with pytest.raises(KeyboardInterrupt) as raised:
            ex.wait_for_fill(UUID_A, 60)
        assert raised.value is interrupt

        stop = SystemExit()
        ex2, _ = _executor([stop])
        calls2 = _spy_authority(ex2)
        with pytest.raises(SystemExit) as raised2:
            ex2.wait_for_fill(UUID_A, 0)
        assert raised2.value is stop
        assert calls == calls2 == {"revoke": 0, "acquire": 0}
        for e in (ex, ex2):
            assert e._mutation_lease_manager.authority.state is (
                MutationAuthorityState.ALLOWED)

    def test_never_revokes_never_leases(self, clock):
        scripts = [[_FOREIGN], [_Order(status="filled")],
                   [RuntimeError("down")], [_Order(oid=None)],
                   [_Order(status="pending_cancel")]]
        for reads in scripts:
            ex, client = _executor(reads)
            calls = _spy_authority(ex)
            ex.wait_for_fill(UUID_A, 10)
            assert calls == {"revoke": 0, "acquire": 0}, reads
            assert client.mutations == 0
            assert ex._mutation_lease_manager.authority.state is (
                MutationAuthorityState.ALLOWED)
