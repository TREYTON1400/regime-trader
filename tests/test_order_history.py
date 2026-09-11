"""
tests/test_order_history.py — F16: `get_order_history` must query CLOSED orders.

WHAT THIS PINS. Two independent defects lived on one construction line, and
both were invisible from Python: the request carried no `status`, so the venue
defaulted to OPEN and the method returned the opposite of its contract; and
`start=`/`end=` are not fields of `GetOrdersRequest` at all, so pydantic
discarded them silently and the documented date range never reached the wire.

MEASURED AT THE SDK BOUNDARY, DELIBERATELY. Every assertion below inspects the
`GetOrdersRequest` the client hands to alpaca-py -- and mostly its
`to_request_fields()`, which is literally what `TradingClient.get_orders` turns
into query parameters. Asserting on the request OBJECT alone would not have
caught defect two: `GetOrdersRequest(start=...)` constructs happily and simply
drops the value. Only the serialized fields show what the venue is asked.

Fully offline: the client is built with `__new__`, so no credential is read, no
SDK client is constructed and no connection is attempted, and `_trading` is a
recorder that returns no orders.
"""
import ast
import collections
import logging
from datetime import datetime, timezone
from pathlib import Path

import pytest

from alpaca.trading.enums import QueryOrderStatus
from alpaca.trading.requests import GetOrdersRequest

from core.alpaca_client import AlpacaClient, ConnectionStatus


T_START = datetime(2026, 9, 1, 13, 30, tzinfo=timezone.utc)
T_END = datetime(2026, 9, 10, 20, 0, tzinfo=timezone.utc)


class _RecordingTrading:
    """Captures the filter it is handed and returns no orders."""

    def __init__(self):
        self.calls = []
        self.mutations = []

    def get_orders(self, filter=None):
        self.calls.append(filter)
        return []

    # Any mutation reaching this fake is a test failure, not a no-op.
    def __getattr__(self, name):
        def _boom(*a, **kw):
            self.mutations.append(name)
            raise AssertionError(f"order-query path called mutation {name!r}")
        return _boom


def _offline_client(monkeypatch):
    """An AlpacaClient with only what the order-query path touches."""
    c = AlpacaClient.__new__(AlpacaClient)
    c._logger = logging.getLogger("test_order_history")
    c._reconnect_attempts = 1
    c._reconnect_base_delay = 0.0
    c._status = ConnectionStatus.CONNECTED
    c._request_times = collections.deque()
    c._max_rpm = 10_000
    c._trading = _RecordingTrading()
    monkeypatch.setattr("core.alpaca_client.time.sleep", lambda s: None)
    return c


def _sent(client):
    """The one request handed to the SDK, and the fields it serializes to."""
    assert len(client._trading.calls) == 1, client._trading.calls
    request = client._trading.calls[0]
    assert isinstance(request, GetOrdersRequest)
    return request, request.to_request_fields()


class TestClosedStatus:
    """Defect one: the status the venue is actually asked for."""

    def test_01_request_carries_closed_status(self, monkeypatch):
        c = _offline_client(monkeypatch)
        c.get_order_history()
        request, fields = _sent(c)
        assert request.status is QueryOrderStatus.CLOSED
        assert fields["status"] is QueryOrderStatus.CLOSED

    def test_02_status_is_never_omitted(self, monkeypatch):
        """
        The precise regression. An omitted status is not a neutral default:
        `GetOrdersRequest` leaves it `None`, `to_request_fields()` drops the
        key entirely, and the venue then answers with OPEN orders.
        """
        c = _offline_client(monkeypatch)
        c.get_order_history()
        _, fields = _sent(c)
        assert "status" in fields, (
            "no status reaches the venue, which defaults to OPEN orders -- "
            "the exact F16 defect")

    def test_03_not_open_and_not_all(self, monkeypatch):
        """CLOSED is the contract: filled/cancelled/expired, nothing else."""
        c = _offline_client(monkeypatch)
        c.get_order_history()
        request, _ = _sent(c)
        assert request.status is not QueryOrderStatus.OPEN
        assert request.status is not QueryOrderStatus.ALL


class TestDateBoundMapping:
    """Defect two: `start`/`end` must reach the wire as `after`/`until`."""

    def test_04_start_and_end_map_to_after_and_until(self, monkeypatch):
        c = _offline_client(monkeypatch)
        c.get_order_history(start=T_START, end=T_END)
        request, fields = _sent(c)
        assert request.after == T_START
        assert request.until == T_END
        assert "after" in fields and "until" in fields

    def test_05_start_and_end_are_not_sent_as_sdk_fields(self, monkeypatch):
        """
        `start`/`end` are not fields of `GetOrdersRequest`. Passing them
        through unchanged constructs without error and sends nothing, which
        is why the old date range was inert rather than broken loudly.
        """
        c = _offline_client(monkeypatch)
        c.get_order_history(start=T_START, end=T_END)
        request, fields = _sent(c)
        assert "start" not in fields and "end" not in fields
        assert not hasattr(request, "start") and not hasattr(request, "end")

    def test_06_the_old_construction_would_send_no_bounds(self):
        """
        The control that gives test_04 its meaning: built the old way, the
        same datetimes reach the venue as nothing at all.
        """
        old = GetOrdersRequest(start=T_START, end=T_END, limit=100)
        assert old.to_request_fields() == {"limit": 100}
        assert old.status is None

    def test_07_omitted_bounds_send_no_bound_keys(self, monkeypatch):
        """An unbounded query stays unbounded -- no None leaks into params."""
        c = _offline_client(monkeypatch)
        c.get_order_history()
        _, fields = _sent(c)
        assert "after" not in fields and "until" not in fields
        assert set(fields) == {"status", "limit"}

    def test_08_iso_8601_strings_still_work(self, monkeypatch):
        """The docstring promises datetime OR ISO-8601 string."""
        c = _offline_client(monkeypatch)
        c.get_order_history(start="2026-09-01T13:30:00Z")
        request, fields = _sent(c)
        assert request.after == T_START
        assert "after" in fields


class TestLimit:
    def test_09_limit_propagates_unchanged(self, monkeypatch):
        c = _offline_client(monkeypatch)
        c.get_order_history(limit=7)
        request, fields = _sent(c)
        assert request.limit == 7
        assert fields["limit"] == 7

    def test_10_default_limit_is_unchanged(self, monkeypatch):
        c = _offline_client(monkeypatch)
        c.get_order_history()
        request, _ = _sent(c)
        assert request.limit == 100

    def test_11_no_pagination_is_performed(self, monkeypatch):
        """
        One request per call. `limit` caps the newest closed orders; nothing
        here sweeps full history, and a future sweep must be a deliberate
        change rather than an accident.
        """
        c = _offline_client(monkeypatch)
        c.get_order_history(limit=1)
        assert len(c._trading.calls) == 1


class TestNoMutation:
    """The query path must never reach a mutating endpoint."""

    def test_12_only_get_orders_is_called(self, monkeypatch):
        c = _offline_client(monkeypatch)
        c.get_order_history()
        assert c._trading.mutations == []

    def test_13_source_names_no_mutation_method(self):
        """
        Structural backstop: read the method itself rather than trusting the
        fake to have been asked the right questions.

        EVERY ATTRIBUTE NAME, NOT JUST CALLED ONES. This path hands
        `self._trading.get_orders` to `_with_retry` as a REFERENCE rather
        than calling it, so a check restricted to call sites would see
        neither the query nor a mutation passed the same way.
        """
        src = Path(__file__).resolve().parents[1] / "core" / "alpaca_client.py"
        fn = next(n for n in ast.walk(ast.parse(src.read_text()))
                  if isinstance(n, ast.FunctionDef)
                  and n.name == "get_order_history")
        names = {n.attr for n in ast.walk(fn) if isinstance(n, ast.Attribute)}
        for forbidden in ("submit_order", "cancel_order", "cancel_orders",
                          "cancel_order_by_id", "cancel_all_orders",
                          "replace_order", "replace_order_by_id",
                          "close_position", "close_all_positions",
                          "liquidate_all"):
            assert forbidden not in names, forbidden
        assert "get_orders" in names


class TestOpenOrdersUnchanged:
    """Sibling regression: the fix must not disturb `get_open_orders`."""

    def test_14_open_orders_still_requests_open(self, monkeypatch):
        c = _offline_client(monkeypatch)
        c.get_open_orders()
        request, fields = _sent(c)
        assert request.status is QueryOrderStatus.OPEN
        assert fields == {"status": QueryOrderStatus.OPEN}

    def test_15_the_two_methods_ask_for_different_things(self, monkeypatch):
        """
        The distinction the whole finding is about: before the fix both
        methods asked the venue for open orders.
        """
        a = _offline_client(monkeypatch)
        a.get_order_history()
        b = _offline_client(monkeypatch)
        b.get_open_orders()
        assert _sent(a)[0].status is not _sent(b)[0].status
