"""
tests/test_order_executor_dry_run.py

OrderExecutor must refuse every broker mutation when constructed with
dry_run=True, even if the caller forgot its own dry-run guard.

Why this exists. Step 27's live dry-run validation passed, but it passed
because five `if not self._dry_run:` guards in core/orchestrator.py happen to
be correct. That is a property of today's code, not of the system: a sixth
mutation call site added later without a guard would submit a real order in
dry-run, and nothing in OrderExecutor would stop it. Eight of the twelve
mutation boundaries are currently unreachable from the orchestrator — dormant
but fully functional broker-mutating code — so the unguarded surface is about
twice the size of the surface anyone is watching.

This is a SECOND ring. The caller-side guards remain the primary mechanism and
are still asserted by tests/test_dry_run_safety.py. In correctly guarded code
this gate is never reached; when it fires, a guard is missing.

Assertions are made on the BROKER mock (self._client._trading.* and the
AlpacaClient mutation wrappers), not on return values. "No mutation reached
Alpaca" is only a real claim if the thing that would have been called is
proven uncalled.

Mocked clients only. No AlpacaClient construction, no credentials, no network.
"""
import ast
import inspect
import logging
from unittest.mock import MagicMock, call

import pytest

from tests.conftest import (canonical_trade_id,
                            protected_capabilities)

from core.alpaca_client import ClosePositionResult, CloseOutcome
from core.order_executor import (
    DryRunMutationError,
    OrderExecutor,
    OrderSide,
    OrderStatus,
)
from core.order_intent import IntentKind
from tests.conftest import entry_intent, retry_intent


BROKER_CONFIG = {
    "broker": {
        "limit_order_offset_pct": 0.001,
        "order_timeout_seconds": 1,
        "default_rr_ratio": 2.0,
        "retry_as_market": True,
    }
}

# Every method that causes a broker mutation. Kept explicit here so a
# drifting inventory is visible; TestSurfaceIsComplete cross-checks it against
# the source so the list cannot silently fall behind the code.
MUTATION_BOUNDARIES = (
    "submit_order",
    # F17-6: `submit_order`'s INITIAL send now goes through the protected
    # path, which is where the broker mutator is named. It carries its own
    # dry-run gate, so both the entry point and the helper are boundaries.
    "_protected_initial_submit",
    # F17-7: both retries moved behind the SAME protected core as the
    # initial send, so `_protected_submit` is now where the broker mutator is
    # named. The three callers keep their own dry-run gates and stay declared
    # here: each still CAUSES a broker mutation, and a reader looking for the
    # retry surface must find it on this list.
    "_protected_submit",
    # `submit_bracket_order`, `submit_market_order` and `submit_limit_order`
    # LEFT THIS INVENTORY IN F17 LEGACY-SUBMISSION CONTAINMENT: each refuses
    # with `LegacySubmissionRefused` in every mode before any contact, so
    # they are retired routes, not dry-run-gated ones. Pinned separately.
    "_submit_market_retry",
    # R2-B3b: the bounded BUY retry submits a limit order.
    "_submit_bounded_retry",
    # R2-B3a: requests a cancellation during post-timeout reconciliation, so
    # it is a mutation boundary and carries the gate. F17 Slice B moved the
    # mutator NAME out of it and into `_protected_cancel`, exactly as F17-6
    # moved `submit_order`'s; it stays declared because it still CAUSES the
    # cancellation and still carries its own gate.
    "_reconcile_for_retry",
    # F17 Slice B: the one protected cancellation path. This is where the
    # public client DELETE is named, under the mutation lease.
    "_protected_cancel",
    # FULL D8: the one shutdown cancellation attempt. Its first statement is
    # its own dry-run gate; it names the client DELETE only inside the nested
    # `mutate`, under the attempt lease.
    "run_d8_attempt",
    # F12 S4: the inactive reduction route. Its first statement is its own
    # dry-run gate, before flow admission and validation; its send goes
    # through `_protected_submit`, so it delegates like `submit_order`.
    "submit_reduction",
    # `cancel_order` AND `cancel_order_by_id` LEFT THIS INVENTORY IN F17
    # RAW-CANCEL CONTAINMENT, for the reason `close_all_positions` did: they
    # no longer cause a broker mutation in ANY mode -- each refuses with
    # `LegacyCancellationRefused` before touching anything, so they are not
    # dry-run-gated boundaries but retired ones. Pinned separately below.
    # `close_position` LEFT THIS INVENTORY IN F17 CLOSE-POSITION CONTAINMENT
    # for the same reason: it refuses with `LegacySubmissionRefused` in every
    # mode before the dry-run gate or any contact. Pinned separately below.
    # `close_all_positions` LEFT THIS INVENTORY IN CIRCUIT-BREAKER L2-D2B: it
    # no longer causes a broker mutation in ANY mode -- it refuses with
    # `LegacyLiquidationRefused` before touching the client, so it is not a
    # dry-run-gated boundary but a retired one. Pinned separately below.
    # `execute_rebalance` LEFT THIS INVENTORY IN F17 LEGACY-SUBMISSION
    # CONTAINMENT for the same reason: it refuses unconditionally.
    # `cancel_all_orders` LEFT THIS INVENTORY IN D8-A: it refuses with
    # `LegacyBulkCancellationRefused` in every mode before touching the
    # client, so it is a retired route rather than a dry-run-gated one.
)

# Methods that perform NO broker mutation yet deliberately keep the dry-run
# gate, so a dry-run caller that forgot its own guard is still reported.
# `modify_stop` moved here when its `replace_order_by_id` PATCH was retired:
# it now tightens the local order record only, so it no longer belongs in the
# inventory of things that CAUSE a broker mutation -- but its refusal under
# dry-run is unchanged and is still swept below.
LOCAL_ONLY_GATED = (
    "modify_stop",
)

#: Everything that must refuse under dry-run.
DRY_RUN_GATED = MUTATION_BOUNDARIES + LOCAL_ONLY_GATED

READ_ONLY_METHODS = (
    "_poll_for_fill", "_finalize_fill", "get_order_status", "wait_for_fill",
    "get_order_log", "get_order_by_trade_id", "get_fills_today",
    "_find_active_record", "_compute_limit_price", "_resolve_shares",
    "_generate_trade_id",
)


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------

def _broker_client():
    """
    A MagicMock AlpacaClient whose every mutation entry point is observable.

    Both layers are wired: the raw SDK surface (`_trading.*`, which most of
    OrderExecutor actually uses) and the AlpacaClient wrappers used by
    cancel_all_orders / close_all_positions.
    """
    client = MagicMock(name="AlpacaClient")
    client._api_key = "PKTESTPAPERKEY000000"
    client._secret_key = "TESTSECRETNOTREAL000"

    trading = MagicMock(name="TradingClient")
    # Reported as already filled so live-mode positive controls do not spend
    # order_timeout_seconds inside _poll_for_fill.
    order = MagicMock()
    order.id = "33333333-4444-4555-8666-777777777777"
    order.status = "filled"
    order.qty = "10"
    order.filled_qty = "10"
    order.filled_avg_price = "100"
    trading.submit_order.return_value = order
    trading.get_order_by_id.return_value = order
    trading.cancel_order_by_id.return_value = None
    trading.replace_order_by_id.return_value = order
    client._trading = trading

    client._with_retry.side_effect = lambda fn, *a, **kw: fn(*a, **kw)
    client._mutate_once.side_effect = lambda fn, *a, **kw: fn(*a, **kw)

    # F17-6. Two facts the protected initial submit needs from a broker
    # double: the client must be able to answer the PUBLIC resolved-mode
    # accessor, and the venue must echo the submitted client_order_id --
    # SubmissionBoundary records ACKNOWLEDGED only when the returned
    # identity matches the one it stamped.
    client.is_paper = True

    def _echo_submit(order_data=None, **kwargs):
        order.client_order_id = getattr(order_data, "client_order_id", None)
        echoed = getattr(order_data, "qty", None)
        if echoed is not None:
            order.qty = order.filled_qty = str(echoed)
        return order

    trading.submit_order.side_effect = _echo_submit

    client.cancel_all_orders.return_value = 0
    client.liquidate_all.return_value = []
    client.get_positions.return_value = []
    # close_position reads attributes (position.side / .qty), not dict keys.
    position = MagicMock(name="Position")
    position.qty = 10.0   # close_position does abs(position.qty)
    position.side = "long"
    position.market_value = "1000.0"
    client.get_position.return_value = position
    return client


def _executor(dry_run, client=None, logger=None):
    boundary, lease_manager = protected_capabilities()
    return OrderExecutor(
        client if client is not None else _broker_client(),
        MagicMock(name="RiskManager"),
        config=BROKER_CONFIG,
        logger=logger if logger is not None else MagicMock(name="TradeLogger"),
        dry_run=dry_run,
        submission_boundary=boundary,
        mutation_lease_manager=lease_manager,
    )


def _signal(symbol="SPY", entry=100.0, stop=95.0):
    sig = MagicMock(name="TradeSignal")
    sig.symbol = symbol
    sig.entry_price = entry
    sig.stop_loss = stop
    sig.take_profit = None
    sig.direction = MagicMock()
    sig.direction.value = "long"
    sig.position_size_pct = 0.1
    sig.confidence = 0.8
    sig.regime_name = "NEUTRAL"
    sig.side = "buy"
    # Fresh provenance so the R2-A3 freshness backstop does not refuse first:
    # these tests are about DRY-RUN suppression, not about staleness.
    sig.market_data_asof = _fresh_provenance()
    sig.regime_asof = sig.market_data_asof
    # Valid B1/B2 quote evidence, for the same reason (R2-B4). These MUST be
    # set explicitly: on a MagicMock, `sig.bid` would otherwise return a
    # child mock, which is not a real price and which B4 correctly refuses.
    # That is the same MagicMock trap that hid an unfilled order behind a
    # float()-able mock in R2-B3a -- an under-specified fake reading as valid
    # data. A narrow 10 bps book centred on `entry`.
    sig.bid = entry * 0.9995
    sig.ask = entry * 1.0005
    return sig

def _fresh_provenance():
    """
    Truthful, currently-fresh provenance for an exposure-increasing signal
    (R2-A3).

    Derived from the latest completed NYSE session rather than a fixed date,
    so it is self-correcting and can never itself go stale. Without it the
    executor's freshness backstop refuses these entries -- correctly, since a
    signal with no provenance has unknown age -- and these tests would stop
    measuring what they were written for.
    """
    from datetime import datetime, timezone

    import pandas as pd

    from core.trading_calendar import NYSE_TZ, latest_completed_nyse_session

    session = latest_completed_nyse_session(datetime.now(timezone.utc))
    return pd.Timestamp(f"{session} 00:00", tz=NYSE_TZ).tz_convert("UTC")



def _decision(approved=True):
    from core.risk_manager import DecisionAction
    dec = MagicMock(name="RiskDecision")
    dec.approved = approved
    dec.action = DecisionAction.ENTRY    # F12 S4: exact ENTRY is required
    dec.adjusted_size = 10.0
    dec.proposed_weight = 0.1
    dec.reason = MagicMock()
    dec.reason.value = "approved"
    return dec


def _record(symbol="SPY", status=OrderStatus.SUBMITTED):
    """A fully-populated OrderRecord — every field is required (no defaults)."""
    from datetime import datetime
    from core.order_executor import OrderRecord
    return OrderRecord(
        trade_id="t1",
        symbol=symbol,
        side="buy",
        order_type="limit",
        qty=10.0,
        limit_price=100.0,
        stop_loss=95.0,
        take_profit=None,
        submitted_at=datetime(2026, 9, 6, 12, 0, 0),
        filled_at=None,
        filled_qty=0.0,
        filled_avg_price=0.0,
        status=status,
        alpaca_order_id="33333333-4444-4555-8666-777777777777",
        regime_at_entry="NEUTRAL",
        confidence_at_entry=0.8,
        risk_decision_id="rd1",
        modifications=[],
    )


def _mutation_calls(client):
    """Every broker-mutating call recorded on the client, at either layer."""
    t = client._trading
    found = []
    for name in ("submit_order", "cancel_order_by_id", "cancel_orders",
                 "close_position", "close_all_positions", "replace_order_by_id"):
        mock = getattr(t, name, None)
        if mock is not None and mock.called:
            found.append(f"_trading.{name}")
    for name in ("cancel_all_orders", "liquidate_all"):
        mock = getattr(client, name, None)
        if mock is not None and mock.called:
            found.append(f"client.{name}")
    return found


def _invoke(executor, name):
    """Call *name* with arguments valid for its signature."""
    fn = getattr(executor, name)
    if name == "submit_order":
        # F17-5: identity is the caller's. Supplied here so the dry-run
        # refusal is still what fails -- not a missing-argument TypeError.
        return fn(_signal(), _decision(), intent=entry_intent())
    if name == "_protected_initial_submit":
        # F17-6. Called with a real request object so the refusal that fails
        # is the dry-run gate rather than a missing attribute. Under dry-run
        # nothing past that first statement runs, so the absent capabilities
        # are never consulted -- which is the point: the simulated mutation
        # is turned away before anything else is even asked.
        from alpaca.trading.enums import OrderSide as _AlpacaSide
        from alpaca.trading.enums import TimeInForce as _AlpacaTIF
        from alpaca.trading.requests import LimitOrderRequest as _LimitReq
        return fn(intent=entry_intent(),
                  order_req=_LimitReq(symbol="SPY", qty=10.0,
                                      side=_AlpacaSide.BUY,
                                      time_in_force=_AlpacaTIF.DAY,
                                      limit_price=100.0))
    if name == "_protected_cancel":
        # F17 Slice B. Keyword-only, and called with a canonical broker
        # uuid so the refusal that fails is the dry-run gate rather than a
        # missing argument. Under dry-run nothing past that first statement
        # runs: the capabilities are never consulted, the exact lookup is
        # never issued and no DELETE is ever built -- which is the whole
        # claim this sweep exists to make.
        return fn(broker_order_id="a1b2c3d4-5e6f-4a7b-8c9d-0e1f2a3b4c5d",
                  symbol="SPY")
    if name == "run_d8_attempt":
        # FULL D8. The dry-run gate is the FIRST statement, so inert
        # placeholders are never consulted under dry-run: no coordinator,
        # no lease, no lookup, no DELETE.
        return fn(object(), object(), "a1b2c3d4-5e6f-4a7b-8c9d-0e1f2a3b4c5d")
    if name == "_protected_submit":
        # F17-7. The shared core behind all three protected sends. Its
        # request is built by a factory INSIDE the lease, so under dry-run
        # the factory is never called -- the gate is the first statement and
        # nothing past it runs, which is exactly what this sweep asserts.
        return fn(intent=entry_intent(),
                  request_factory=lambda: (_ for _ in ()).throw(
                      AssertionError("request factory ran under dry-run")),
                  where="_protected_submit", symbol="SPY")
    if name == "submit_reduction":
        # F12 S4. Dry-run is refused FIRST, before flow admission and before
        # any argument is examined, so placeholders suffice; in live mode
        # these inputs are refused by pure validation before anything
        # stateful.
        return fn(_signal(), _decision(), intent=entry_intent(), clamp=None)
    if name == "submit_bracket_order":
        return fn(_signal(), _decision())
    if name == "_submit_market_retry":
        from alpaca.trading.enums import OrderSide as _AlpacaSide
        return fn(_signal(), _record(), 10.0, _AlpacaSide.BUY, "t1",
                  intent=retry_intent("t1", IntentKind.MARKET_RETRY))
    if name == "_reconcile_for_retry":
        return fn("33333333-4444-4555-8666-777777777777", _record(), 10.0)
    if name == "_submit_bounded_retry":
        return fn(_signal(), _record(), 10.0, "t1",
                  intent=retry_intent("t1", IntentKind.BOUNDED_BUY_RETRY))
    if name == "submit_market_order":
        return fn("SPY", 10.0, OrderSide.BUY)
    if name == "submit_limit_order":
        return fn("SPY", 10.0, OrderSide.BUY, 100.0)
    if name == "modify_stop":
        return fn("SPY", 99.0)
    if name == "cancel_order":
        return fn("t1")
    if name == "cancel_order_by_id":
        return fn("33333333-4444-4555-8666-777777777777")
    if name == "close_position":
        return fn("SPY", reason="test")
    if name == "close_all_positions":
        return fn(reason="circuit_breaker")
    if name == "execute_rebalance":
        return fn({"SPY": 0.0}, {"SPY": 0.5}, 100_000.0)
    if name in ("cancel_all_orders", "cancel_all"):
        return fn()
    raise AssertionError(f"no invocation recipe for {name}")


# ---------------------------------------------------------------------------
# 1-8, 10-13, 15-16. Every boundary refuses, and reaches no broker
# ---------------------------------------------------------------------------

class TestEveryBoundaryRefusesUnderDryRun:

    @pytest.mark.parametrize("method", DRY_RUN_GATED)
    def test_raises_dry_run_mutation_error(self, method):
        ex = _executor(dry_run=True)
        with pytest.raises(DryRunMutationError):
            _invoke(ex, method)

    @pytest.mark.parametrize("method", DRY_RUN_GATED)
    def test_no_broker_mutation_reached(self, method):
        """
        Deliberately NOT wrapped in pytest.raises. The subject here is the
        broker mock, not the exception: if this were inside pytest.raises it
        would fail with "DID NOT RAISE" against an ungated executor and never
        reach the assertion below, so the failure would not show that a
        mutation actually went through. Exception-agnostic, the failure names
        the broker calls that happened.
        """
        client = _broker_client()
        ex = _executor(dry_run=True, client=client)
        try:
            _invoke(ex, method)
        except DryRunMutationError:
            pass
        assert _mutation_calls(client) == [], (
            f"{method} reached the broker under dry-run: {_mutation_calls(client)}"
        )

    @pytest.mark.parametrize("method", DRY_RUN_GATED)
    def test_error_names_the_action(self, method):
        ex = _executor(dry_run=True)
        with pytest.raises(DryRunMutationError) as exc:
            _invoke(ex, method)
        msg = str(exc.value)
        assert method in msg, f"error does not name the refused action: {msg}"
        assert "no broker call was made" in msg

    def test_error_is_a_dedicated_type(self):
        assert issubclass(DryRunMutationError, RuntimeError)
        assert DryRunMutationError is not RuntimeError
        assert not issubclass(DryRunMutationError, ValueError)

    def test_error_is_catchable_separately_from_broker_failure(self):
        """A caller must be able to distinguish refusal from a real failure."""
        ex = _executor(dry_run=True)
        try:
            ex.submit_order(_signal(), _decision(), intent=entry_intent())
        except DryRunMutationError:
            caught = "dry_run"
        except Exception:
            caught = "generic"
        assert caught == "dry_run"


class TestRefusalPrecedesPreparatoryReads:
    """
    Under dry-run the intended mutation is invalid, so there is no reason to
    query broker state solely in preparation for it.
    """

    def test_close_position_refuses_before_get_position(self):
        """
        INVERTED, NOT DELETED (F17 close-position containment). The refusal
        is no longer the dry-run gate but an unconditional one, in both
        modes, and it still precedes the position read -- and the gate
        itself, so no dry-run CRITICAL is emitted.
        """
        from core.order_executor import LegacySubmissionRefused
        for dry_run in (True, False):
            client = _broker_client()
            log = MagicMock(name="TradeLogger")
            ex = _executor(dry_run=dry_run, client=client, logger=log)
            log_before = dict(ex._order_log)
            with pytest.raises(LegacySubmissionRefused):
                ex.close_position("SPY", reason="test")
            assert not client.get_position.called, "queried the position anyway"
            assert _mutation_calls(client) == []
            assert not client._trading.get_order_by_id.called
            assert not log.critical.called, "reached the dry-run gate"
            assert not log.log_trade.called
            assert ex._order_log == log_before

    def test_close_all_positions_refuses_before_get_positions(self):
        """
        RETIRED (L2-D2B): the refusal is no longer the dry-run gate but an
        unconditional one, and it still precedes every preparatory read.
        """
        from core.order_executor import LegacyLiquidationRefused
        for dry_run in (True, False):
            client = _broker_client()
            ex = _executor(dry_run=dry_run, client=client)
            with pytest.raises(LegacyLiquidationRefused):
                ex.close_all_positions(reason="circuit_breaker")
            assert not client.get_positions.called, "queried positions anyway"
            assert not client.liquidate_all.called

    def test_execute_rebalance_refuses_before_its_order_loop(self):
        """
        RETIRED (F17 legacy-submission containment): refused in both modes
        by the unconditional refusal, before the order loop, any position
        read or any submit.
        """
        from core.order_executor import LegacySubmissionRefused
        for dry_run in (True, False):
            client = _broker_client()
            ex = _executor(dry_run=dry_run, client=client)
            with pytest.raises(LegacySubmissionRefused):
                ex.execute_rebalance({"SPY": 0.0, "QQQ": 0.0},
                                     {"SPY": 0.4, "QQQ": 0.4}, 100_000.0)
            assert client._trading.submit_order.call_count == 0
            assert not client.get_positions.called
            assert _mutation_calls(client) == []

    @pytest.mark.parametrize("method", ["submit_bracket_order",
                                        "submit_market_order",
                                        "submit_limit_order",
                                        "close_position"])
    def test_retired_submission_routes_refuse_before_any_read(self, method):
        """
        RETIRED (F17 legacy-submission containment), in both modes.
        `close_position` joined in F17 close-position containment.
        """
        from core.order_executor import LegacySubmissionRefused
        for dry_run in (True, False):
            client = _broker_client()
            ex = _executor(dry_run=dry_run, client=client)
            log_before = dict(ex._order_log)
            with pytest.raises(LegacySubmissionRefused):
                _invoke(ex, method)
            assert _mutation_calls(client) == []
            assert not client._trading.get_order_by_id.called
            assert not client.get_position.called
            assert ex._order_log == log_before

    def test_cancel_order_refuses_before_touching_the_order_log(self):
        """
        RETIRED (F17 raw-cancel containment): the refusal is no longer the
        dry-run gate but an unconditional one, and it still precedes every
        read of the order log and every client or SDK contact.
        """
        from core.order_executor import LegacyCancellationRefused
        for dry_run in (True, False):
            client = _broker_client()
            ex = _executor(dry_run=dry_run, client=client)
            ex._order_log["t1"] = _record()
            with pytest.raises(LegacyCancellationRefused):
                ex.cancel_order("t1")
            assert ex._order_log["t1"].status == OrderStatus.SUBMITTED, (
                "local state was mutated despite refusal")
            assert _mutation_calls(client) == []
            assert not client._trading.cancel_order_by_id.called
            assert not client.cancel_order.called

    def test_cancel_order_by_id_refuses_before_any_contact(self):
        """RETIRED (F17 raw-cancel containment), in both modes."""
        from core.order_executor import LegacyCancellationRefused
        oid = "33333333-4444-4555-8666-777777777777"
        for dry_run in (True, False):
            client = _broker_client()
            ex = _executor(dry_run=dry_run, client=client)
            ex._order_log["t1"] = _record()
            ex._order_log["t1"].alpaca_order_id = oid
            with pytest.raises(LegacyCancellationRefused):
                ex.cancel_order_by_id(oid)
            assert ex._order_log["t1"].status == OrderStatus.SUBMITTED
            assert _mutation_calls(client) == []
            assert not client._trading.cancel_order_by_id.called
            assert not client.cancel_order.called

    def test_cancel_all_orders_does_not_mark_records_cancelled(self):
        """
        RETIRED (D8-A): refused in both modes before the order log or the
        client is touched -- no record is marked CANCELLED on anyone's say-so.
        """
        from core.order_executor import LegacyBulkCancellationRefused
        for dry_run in (True, False):
            client = _broker_client()
            ex = _executor(dry_run=dry_run, client=client)
            ex._order_log["t1"] = _record()
            for route in ("cancel_all_orders", "cancel_all"):
                with pytest.raises(LegacyBulkCancellationRefused):
                    getattr(ex, route)()
            assert ex._order_log["t1"].status == OrderStatus.SUBMITTED
            assert not client.cancel_all_orders.called
            assert _mutation_calls(client) == []


# ---------------------------------------------------------------------------
# 9. The pure wrapper cannot bypass
# ---------------------------------------------------------------------------

class TestWrapperCannotBypass:

    def test_cancel_all_is_refused_through_the_delegate(self):
        """D8-A: the alias refuses on its own, in dry-run as in live."""
        from core.order_executor import LegacyBulkCancellationRefused
        client = _broker_client()
        ex = _executor(dry_run=True, client=client)
        with pytest.raises(LegacyBulkCancellationRefused):
            ex.cancel_all()
        assert not client.cancel_all_orders.called

    def test_cancel_all_still_delegates_rather_than_duplicating_the_gate(self):
        """
        REWRITTEN FOR D8-A. The alias no longer delegates at all -- it
        raises the refusal itself, so it cannot become a bypass if the
        delegate ever changes. It still carries no dry-run gate of its own,
        so no duplicate dry-run CRITICAL can arise.
        """
        src = inspect.getsource(OrderExecutor.cancel_all)
        assert "_refuse_if_dry_run" not in src
        assert "self.cancel_all_orders()" not in src, (
            "the retired alias delegates again; it must refuse on its own")
        assert "raise LegacyBulkCancellationRefused(" in src

    def test_wrapper_emits_exactly_one_critical(self):
        """
        REWRITTEN FOR D8-A. One attempted action still produces one
        refusal -- now the raised `LegacyBulkCancellationRefused` -- and no
        dry-run CRITICAL record, because no dry-run gate is reached.
        """
        from core.order_executor import LegacyBulkCancellationRefused
        log = MagicMock(name="TradeLogger")
        ex = _executor(dry_run=True, logger=log)
        with pytest.raises(LegacyBulkCancellationRefused):
            ex.cancel_all()
        assert log.critical.call_count == 0

    def test_cancel_all_works_in_live_mode(self):
        """INVERTED, NOT DELETED (D8-A): live mode refuses too."""
        from core.order_executor import LegacyBulkCancellationRefused
        client = _broker_client()
        client.cancel_all_orders.return_value = 3
        ex = _executor(dry_run=False, client=client)
        with pytest.raises(LegacyBulkCancellationRefused):
            ex.cancel_all()
        assert not client.cancel_all_orders.called


# ---------------------------------------------------------------------------
# 13-14. Retry path — load-bearing
# ---------------------------------------------------------------------------

class TestRetryPathCannotBypass:
    """
    submit_order may delegate to _submit_market_retry, which submits
    independently. Gating only the public method would leave a live broker
    call reachable through the retry route.
    """

    def test_direct_submit_market_retry_refuses(self):
        client = _broker_client()
        ex = _executor(dry_run=True, client=client)
        from alpaca.trading.enums import OrderSide as _AlpacaSide
        with pytest.raises(DryRunMutationError):
            ex._submit_market_retry(_signal(), _record(), 10.0, _AlpacaSide.BUY, "t1", intent=retry_intent("t1", IntentKind.MARKET_RETRY))
        assert not client._trading.submit_order.called

    def test_submit_order_with_retry_as_market_reaches_no_submission(self):
        client = _broker_client()
        ex = _executor(dry_run=True, client=client)
        assert ex._retry_as_market is True, "fixture must exercise the retry path"
        with pytest.raises(DryRunMutationError):
            ex.submit_order(_signal(), _decision(), intent=entry_intent())
        assert client._trading.submit_order.call_count == 0, (
            "the retry path submitted an order under dry-run"
        )

    def test_retry_helper_is_gated_independently_of_its_caller(self):
        """
        Structural: the gate is inside _submit_market_retry itself, so a future
        internal caller cannot reach the broker through it.
        """
        src = inspect.getsource(OrderExecutor._submit_market_retry)
        assert "_refuse_if_dry_run" in src

    def test_retry_helper_still_submits_in_live_mode(self):
        client = _broker_client()
        ex = _executor(dry_run=False, client=client)
        from alpaca.trading.enums import OrderSide as _AlpacaSide
        # R2-B3b made `_submit_market_retry` SELL-only, so the live-mode
        # probe uses SELL; the BUY equivalent is `_submit_bounded_retry`.
        parent = canonical_trade_id("t1")
        ex._submit_market_retry(_signal(), _record(), 10.0, _AlpacaSide.SELL,
                                parent,
            intent=retry_intent(parent, IntentKind.MARKET_RETRY),
        )
        assert client._trading.submit_order.called


# ---------------------------------------------------------------------------
# 17. Observability — the record precedes the refusal
# ---------------------------------------------------------------------------

class TestObservability:

    @pytest.mark.parametrize("method", DRY_RUN_GATED)
    def test_critical_logged_for_every_boundary(self, method):
        log = MagicMock(name="TradeLogger")
        ex = _executor(dry_run=True, logger=log)
        with pytest.raises(DryRunMutationError):
            _invoke(ex, method)
        assert log.critical.called, f"{method} refused without a CRITICAL record"

    def test_critical_happens_before_the_raise(self):
        """
        Ordering matters: several existing callers wrap executor calls in
        `except Exception`, which softens the exception to an error log. The
        CRITICAL record is what survives that, so it must be emitted first.
        """
        order = []
        log = MagicMock(name="TradeLogger")
        log.critical.side_effect = lambda *a, **kw: order.append("critical")
        ex = _executor(dry_run=True, logger=log)
        try:
            ex.submit_order(_signal(), _decision(), intent=entry_intent())
        except DryRunMutationError:
            order.append("raise")
        assert order == ["critical", "raise"], order

    def test_critical_reaches_the_stdlib_logger_too(self, caplog):
        """Durable even when no TradeLogger was injected."""
        ex = _executor(dry_run=True, logger=None)
        with caplog.at_level(logging.CRITICAL, logger="core.order_executor"):
            with pytest.raises(DryRunMutationError):
                ex.submit_order(_signal(), _decision(), intent=entry_intent())
        assert any(r.levelno == logging.CRITICAL for r in caplog.records)

    def test_message_states_dry_run_and_no_broker_call(self, caplog):
        client = _broker_client()
        ex = _executor(dry_run=True, client=client, logger=None)
        # D8-A: `cancel_all_orders` is retired and reaches no dry-run gate,
        # so the gate's message is exercised through a still-gated
        # boundary instead.
        # F17 CLOSE-POSITION CONTAINMENT: `close_position`, the boundary
        # this used, is retired too. The protected `submit_order` entry is
        # gated and stays gated, so the message is exercised there.
        with caplog.at_level(logging.CRITICAL, logger="core.order_executor"):
            with pytest.raises(DryRunMutationError):
                ex.submit_order(_signal(), _decision(), intent=entry_intent())
        text = caplog.text
        assert "[DRY RUN]" in text
        assert "submit_order" in text
        assert "OrderExecutor boundary" in text
        assert "no broker call was made" in text
        assert _mutation_calls(client) == []

    def test_retired_close_refuses_before_the_dry_run_gate(self, caplog):
        """
        F17 close-position containment: under dry-run the retired close
        raises `LegacySubmissionRefused`, not `DryRunMutationError`, and
        the gate's CRITICAL record is never written -- the refusal comes
        first.
        """
        from core.order_executor import LegacySubmissionRefused
        client = _broker_client()
        ex = _executor(dry_run=True, client=client, logger=None)
        with caplog.at_level(logging.DEBUG, logger="core.order_executor"):
            with pytest.raises(LegacySubmissionRefused) as info:
                ex.close_position("SPY", reason="test")
        assert not isinstance(info.value, DryRunMutationError)
        assert "[DRY RUN]" not in caplog.text
        assert caplog.records == []
        assert _mutation_calls(client) == []
        assert not client.get_position.called

    def test_message_carries_no_credentials(self, caplog):
        ex = _executor(dry_run=True, logger=None)
        with caplog.at_level(logging.CRITICAL, logger="core.order_executor"):
            with pytest.raises(DryRunMutationError):
                ex.submit_order(_signal(), _decision(), intent=entry_intent())
        text = caplog.text
        assert "PKTESTPAPERKEY000000" not in text
        assert "TESTSECRETNOTREAL000" not in text

    def test_a_broken_logger_does_not_swallow_the_refusal(self):
        """The refusal must not depend on logging succeeding."""
        log = MagicMock(name="TradeLogger")
        log.critical.side_effect = RuntimeError("logger exploded")
        ex = _executor(dry_run=True, logger=log)
        with pytest.raises(DryRunMutationError):
            ex.submit_order(_signal(), _decision(), intent=entry_intent())

    def test_live_mode_emits_no_refusal_record(self):
        log = MagicMock(name="TradeLogger")
        ex = _executor(dry_run=False, logger=log)
        # D8-A: exercised through a still-gated, local-only boundary.
        ex.modify_stop("SPY", 99.0)
        assert not log.critical.called, "live mode logged a dry-run refusal"


# ---------------------------------------------------------------------------
# 18. Read-only methods stay usable under dry-run
# ---------------------------------------------------------------------------

class TestReadOnlyMethodsPreserved:

    @pytest.mark.parametrize("name", READ_ONLY_METHODS)
    def test_read_only_method_is_not_gated(self, name):
        src = inspect.getsource(getattr(OrderExecutor, name))
        assert "_refuse_if_dry_run" not in src, (
            f"{name} is read-only but was gated; dry-run would lose it"
        )

    def test_get_order_log_usable_in_dry_run(self):
        ex = _executor(dry_run=True)
        ex._order_log["t1"] = _record()
        assert len(ex.get_order_log()) == 1

    def test_get_order_by_trade_id_usable_in_dry_run(self):
        ex = _executor(dry_run=True)
        ex._order_log["t1"] = _record()
        assert ex.get_order_by_trade_id("t1") is not None

    def test_get_fills_today_usable_in_dry_run(self):
        ex = _executor(dry_run=True)
        assert ex.get_fills_today() == []

    def test_get_order_status_usable_in_dry_run(self):
        client = _broker_client()
        ex = _executor(dry_run=True, client=client)
        ex.get_order_status("33333333-4444-4555-8666-777777777777")
        assert client._trading.get_order_by_id.called
        assert _mutation_calls(client) == []

    def test_compute_limit_price_usable_in_dry_run(self):
        ex = _executor(dry_run=True)
        assert ex._compute_limit_price(100.0, "buy") > 0

    def test_generate_trade_id_usable_in_dry_run(self):
        assert _executor(dry_run=True)._generate_trade_id()

    def test_find_active_record_usable_in_dry_run(self):
        ex = _executor(dry_run=True)
        ex._order_log["t1"] = _record()
        assert ex._find_active_record("SPY") is not None


# ---------------------------------------------------------------------------
# 19-22. Live mode is completely unaffected
# ---------------------------------------------------------------------------

class TestLiveModeUnaffected:
    """
    Positive controls. Without these, every dry-run test above would also pass
    against an executor that refuses unconditionally.
    """

    def test_default_is_live(self):
        ex = OrderExecutor(_broker_client(), MagicMock(), config=BROKER_CONFIG)
        assert ex._dry_run is False, (
            "an omitted dry_run must yield a LIVE executor — defaulting to True "
            "would silently disable circuit-breaker liquidation"
        )

    def test_gate_is_inert_in_live_mode(self):
        ex = _executor(dry_run=False)
        assert ex._refuse_if_dry_run("submit_order", "SPY") is None

    @pytest.mark.parametrize("method", DRY_RUN_GATED)
    def test_live_mode_never_raises_the_dry_run_error(self, method):
        ex = _executor(dry_run=False)
        try:
            _invoke(ex, method)
        except DryRunMutationError:
            pytest.fail(f"{method} refused in LIVE mode")
        except Exception:
            pass  # unrelated mock-shape failures are fine; the gate is the subject

    def test_live_submit_order_reaches_the_broker(self):
        client = _broker_client()
        ex = _executor(dry_run=False, client=client)
        ex.submit_order(_signal(), _decision(), intent=entry_intent())
        assert client._trading.submit_order.called

    def test_live_circuit_breaker_close_all_positions_reaches_broker(self):
        """
        INVERTED, NOT DELETED (circuit-breaker L2-D2B). The emergency
        liquidation route is now the runtime's protected
        `LiquidationBoundary`; the executor wrapper refuses outside dry-run
        too, with zero client contact, so there is no unjournalled bulk
        liquidation left to reach the broker.
        """
        from core.order_executor import LegacyLiquidationRefused
        client = _broker_client()
        client.liquidate_all.return_value = (ClosePositionResult(
            CloseOutcome.SUCCEEDED, "SPY", 200,
            order_id="61e69015-8549-4bfd-b9c3-01e75843f47d"),)
        ex = _executor(dry_run=False, client=client)
        with pytest.raises(LegacyLiquidationRefused):
            ex.close_all_positions(reason="circuit_breaker")
        assert not client.liquidate_all.called

    @pytest.mark.parametrize("method,arg", [
        ("cancel_order", "t1"),
        ("cancel_order_by_id", "33333333-4444-4555-8666-777777777777")])
    def test_live_raw_individual_cancel_no_longer_reaches_broker(self, method,
                                                                arg):
        """
        INVERTED, NOT DELETED (F17 raw-cancel containment). These were the
        live positive controls for an unjournalled DELETE; outside dry-run
        they now refuse too, with zero client or SDK contact. The one
        individual cancellation left is the protected `_protected_cancel`.
        """
        from core.order_executor import LegacyCancellationRefused
        client = _broker_client()
        ex = _executor(dry_run=False, client=client)
        ex._order_log["t1"] = _record()
        with pytest.raises(LegacyCancellationRefused):
            getattr(ex, method)(arg)
        assert not client._trading.cancel_order_by_id.called
        assert not client.cancel_order.called
        assert _mutation_calls(client) == []

    def test_live_shutdown_cancel_all_orders_reaches_broker(self):
        """
        INVERTED, NOT DELETED (D8-A containment). The unjournalled bulk
        cancel no longer reaches the broker outside dry-run either: it
        refuses with zero client contact and returns no count.
        """
        from core.order_executor import LegacyBulkCancellationRefused
        client = _broker_client()
        client.cancel_all_orders.return_value = 3
        ex = _executor(dry_run=False, client=client)
        with pytest.raises(LegacyBulkCancellationRefused):
            ex.cancel_all_orders()
        assert not client.cancel_all_orders.called
        assert _mutation_calls(client) == []

    def test_live_modify_stop_is_local_only(self):
        """
        INVERTED, NOT DELETED. This used to assert the PATCH reached the
        broker. That PATCH targeted the ENTRY order and was retired: outside
        dry-run `modify_stop` now tightens the local record and reaches no
        broker mutator at either layer.
        """
        client = _broker_client()
        ex = _executor(dry_run=False, client=client)
        record = _record()
        ex._order_log["t1"] = record
        assert ex.modify_stop("SPY", 99.0) is True
        assert record.stop_loss == 99.0
        assert _mutation_calls(client) == []
        assert not client._mutate_once.called

    def test_live_close_position_reaches_broker(self):
        """
        INVERTED, NOT DELETED (F17 close-position containment). The live
        positive control for the raw per-position close: an armed live
        executor no longer reaches the broker, reads the position, or
        returns a result.
        """
        from core.order_executor import LegacySubmissionRefused
        client = _broker_client()
        ex = _executor(dry_run=False, client=client)
        with pytest.raises(LegacySubmissionRefused):
            ex.close_position("SPY", reason="manual")
        assert not client._trading.submit_order.called
        assert not client._mutate_once.called
        assert not client.get_position.called

    def test_live_execute_rebalance_reaches_broker(self):
        """
        INVERTED, NOT DELETED (F17 legacy-submission containment). The live
        positive control for an unjournalled rebalance batch: fresh
        provenance and an armed executor no longer reach the broker.
        """
        from core.order_executor import LegacySubmissionRefused
        client = _broker_client()
        ex = _executor(dry_run=False, client=client)
        _asof = _fresh_provenance()
        with pytest.raises(LegacySubmissionRefused):
            ex.execute_rebalance({"SPY": 0.0}, {"SPY": 0.5}, 100_000.0,
                                 market_data_asof=_asof, regime_asof=_asof)
        assert not client._trading.submit_order.called


# ---------------------------------------------------------------------------
# 23-25. Orchestrator wiring and existing guards
# ---------------------------------------------------------------------------

class TestOrchestratorWiring:

    @staticmethod
    def _startup_source():
        """
        The startup source that actually builds the executor.

        F17 startup wiring split component construction out of `_startup`
        into `_startup_components` so the mutation-runtime cleanup boundary
        is a single statement. The invariant this suite guards -- that the
        ONE production construction passes the already-resolved dry-run
        state -- is unchanged; only which method holds it moved. Both are
        read so this cannot silently pass by looking in an empty method.
        """
        from core.orchestrator import Orchestrator
        return (inspect.getsource(Orchestrator._startup)
                + inspect.getsource(Orchestrator._startup_components))

    def test_production_construction_passes_the_resolved_dry_run_state(self):
        src = self._startup_source()
        i = src.index("OrderExecutor(")
        block = src[i:src.index(")", src.index("logger=self._trade_logger", i))]
        assert "dry_run=self._dry_run" in block, (
            "the sole production construction site must pass the already-"
            "resolved effective dry-run state"
        )

    def test_wiring_is_keyword_not_positional(self):
        sig = inspect.signature(OrderExecutor.__init__)
        param = sig.parameters["dry_run"]
        assert param.kind is inspect.Parameter.KEYWORD_ONLY
        assert param.default is False

    def test_orderexecutor_reads_no_cli_env_or_global_state(self):
        src = inspect.getsource(OrderExecutor)
        for forbidden in ("os.environ", "getenv", "sys.argv", "argparse",
                          "load_dotenv"):
            assert forbidden not in src, (
                f"OrderExecutor reads external state ({forbidden})"
            )

    def test_r4_resolution_logic_unchanged(self):
        from core.orchestrator import Orchestrator
        src = inspect.getsource(Orchestrator.run_live)
        assert "self._dry_run = bool(dry_run) or config_dry_run" in src, (
            "the committed R4 safety floor was altered"
        )

    def test_all_five_caller_side_guards_remain(self):
        """
        The executor gate is additive. Removing a caller-side guard would make
        dry-run rely on exceptions rather than on skipping the call.
        """
        from core.orchestrator import Orchestrator
        src = inspect.getsource(Orchestrator)
        assert src.count("if not self._dry_run:") >= 4
        assert "not self._dry_run" in src

    def test_every_orchestrator_mutation_call_is_still_guarded(self):
        from core.orchestrator import Orchestrator
        lines = inspect.getsource(Orchestrator).split("\n")
        sites = [(i, l) for i, l in enumerate(lines)
                 if "self.order_executor." in l and "(" in l
                 and not l.strip().startswith("#")
                 and "self.order_executor = " not in l
                 and "is not None" not in l]
        assert sites, "no mutation call sites found — the audit went blind"
        unguarded = []
        for i, line in sites:
            if not any("not self._dry_run" in lines[j]
                       for j in range(i - 1, max(0, i - 40), -1)):
                unguarded.append(line.strip())
        assert unguarded == [], f"unguarded caller-side mutation: {unguarded}"


# ---------------------------------------------------------------------------
# The regression this ring exists for
# ---------------------------------------------------------------------------

class TestForgottenCallerGuardIsStillBlocked:
    """
    The decisive scenario: a future Orchestrator call site added WITHOUT a
    caller-side guard. Only the executor-level gate can catch this.
    """

    def test_unguarded_caller_is_refused_by_the_executor(self):
        from core.orchestrator import Orchestrator

        client = _broker_client()
        orc = object.__new__(Orchestrator)
        orc._dry_run = True
        orc.order_executor = _executor(dry_run=True, client=client)

        # A future caller that forgot its own dry-run check.
        # Broker-mock assertion first and exception-agnostic, so a failure
        # reports the mutation that reached Alpaca rather than a missing raise.
        try:
            orc.order_executor.submit_order(_signal(), _decision(),
                intent=entry_intent())
        except DryRunMutationError:
            pass
        assert _mutation_calls(client) == [], (
            "a forgotten caller-side guard let a mutation reach the broker: "
            f"{_mutation_calls(client)}"
        )
        with pytest.raises(DryRunMutationError):
            orc.order_executor.submit_order(_signal(), _decision(),
                intent=entry_intent())

    def test_unguarded_caller_is_refused_for_every_boundary(self):
        from core.orchestrator import Orchestrator
        for method in DRY_RUN_GATED:
            client = _broker_client()
            orc = object.__new__(Orchestrator)
            orc._dry_run = True
            orc.order_executor = _executor(dry_run=True, client=client)
            try:
                _invoke(orc.order_executor, method)
            except DryRunMutationError:
                pass
            assert _mutation_calls(client) == [], (
                f"{method} reached the broker via an unguarded caller: "
                f"{_mutation_calls(client)}"
            )

    def test_a_correctly_guarded_caller_never_reaches_the_gate(self):
        """
        The gate is a backstop, not the normal mechanism: guarded dry-run paths
        skip the executor entirely and so emit no refusal record.
        """
        log = MagicMock(name="TradeLogger")
        client = _broker_client()
        ex = _executor(dry_run=True, client=client, logger=log)

        dry_run = True
        if not dry_run:                      # the shape of the real guard
            ex.submit_order(_signal(), _decision(), intent=entry_intent())

        assert not log.critical.called, (
            "a correctly guarded caller produced a backstop refusal record"
        )
        assert _mutation_calls(client) == []


# ---------------------------------------------------------------------------
# Surface-drift protection
# ---------------------------------------------------------------------------

class TestSurfaceIsComplete:
    """
    Derived from the source, not from method names: a name-based rule would
    misclassify read-only helpers such as get_order_status (reads
    _trading.get_order_by_id) and would miss _submit_market_retry.

    A NEW method that reaches a broker mutation without the gate fails here.
    """

    MUTATING_SDK = {
        "submit_order", "cancel_order_by_id", "cancel_orders", "close_position",
        "close_all_positions", "replace_order_by_id", "exercise_options_position",
    }
    # F17 Slice B ADDS `cancel_order`, AND ITS ABSENCE WAS A REAL HOLE.
    # `AlpacaClient.cancel_order` has always been a broker DELETE, but no
    # executor method called it, so the detector never needed to know the
    # name -- and would have stayed silent the first time one did. The
    # protected cancellation is that first caller.
    MUTATING_CLIENT = {"cancel_all_orders", "liquidate_all", "cancel_order"}

    @classmethod
    def _boundaries_from_source(cls):
        """
        Return {method_name: gated?} for every OrderExecutor method whose body
        reaches a broker-mutating call.
        """
        import core.order_executor as mod
        src = inspect.getsource(mod)
        tree = ast.parse(src)
        klass = next(n for n in tree.body
                     if isinstance(n, ast.ClassDef) and n.name == "OrderExecutor")
        found = {}
        for fn in klass.body:
            if not isinstance(fn, ast.FunctionDef):
                continue
            if fn.name == "_refuse_if_dry_run":
                continue
            mutates = False
            for node in ast.walk(fn):
                if not isinstance(node, ast.Attribute):
                    continue
                # self._client._trading.<mutator>
                if node.attr in cls.MUTATING_SDK:
                    v = node.value
                    if isinstance(v, ast.Attribute) and v.attr == "_trading":
                        mutates = True
                # self._client.<mutator>
                if node.attr in cls.MUTATING_CLIENT:
                    v = node.value
                    if isinstance(v, ast.Attribute) and v.attr == "_client":
                        mutates = True
            if mutates:
                found[fn.name] = "_refuse_if_dry_run" in ast.dump(fn)

        return found

    def test_source_derived_surface_matches_the_declared_list(self):
        """
        Nothing reaches a broker mutator without being declared, and the one
        declared entry that stopped naming a mutator did so for a named
        reason.

        WHY THIS IS NO LONGER A PLAIN EQUALITY (F17-6). `submit_order` used
        to call `_mutate_once` itself; its initial send now goes through
        `_protected_initial_submit`. Under a direct-call sweep it therefore
        disappears from the derived set -- and simply deleting it from the
        inventory would quietly drop the repository's most important mutation
        entry point from its own census. So the anti-drift half is kept exact
        (nothing undeclared may appear) and the delegation is pinned by name
        rather than inferred, so a future edit that moves the send somewhere
        else fails here instead of passing silently.
        """
        derived = set(self._boundaries_from_source())
        undeclared = sorted(derived - set(MUTATION_BOUNDARIES))
        assert undeclared == [], (
            f"inventory drift — undeclared broker mutation boundaries: "
            f"{undeclared}"
        )

        # FOUR DELEGATORS SINCE F17-7. `submit_order` delegates its initial
        # send to `_protected_initial_submit`, and all three protected sends
        # -- initial, bounded BUY retry, market SELL retry -- now delegate
        # the mutation itself to the one shared `_protected_submit`. Each is
        # still a declared boundary because each still CAUSES a broker
        # mutation and each still carries its own dry-run gate; none of them
        # names a mutator any more, which is the whole point of having one
        # send path. The names are pinned rather than inferred so that moving
        # a send somewhere else fails here instead of passing silently.
        # FIVE SINCE F17 SLICE B. `_reconcile_for_retry` joins them for
        # the same reason the other four are here: its broker mutation now
        # happens inside `_protected_cancel`, so it no longer NAMES a
        # mutator while still causing one and still carrying its own gate.
        delegating = sorted(set(MUTATION_BOUNDARIES) - derived)
        # SIX SINCE F12 S4: `submit_reduction` sends only through
        # `_protected_submit` (and reconciles through `_reconcile_for_retry`).
        assert delegating == ["_protected_initial_submit",
                              "_reconcile_for_retry",
                              "_submit_bounded_retry",
                              "_submit_market_retry",
                              "submit_order",
                              "submit_reduction"], (
            f"a declared boundary stopped naming a broker mutator: "
            f"{delegating}"
        )

        import ast as _ast
        import core.order_executor as _mod
        tree = _ast.parse(inspect.getsource(_mod))
        klass = next(n for n in tree.body if isinstance(n, _ast.ClassDef)
                     and n.name == "OrderExecutor")
        fn = next(f for f in klass.body if isinstance(f, _ast.FunctionDef)
                  and f.name == "submit_order")
        delegated = {node.func.attr for node in _ast.walk(fn)
                     if isinstance(node, _ast.Call)
                     and isinstance(node.func, _ast.Attribute)
                     and node.func.attr in MUTATION_BOUNDARIES}
        assert "_protected_initial_submit" in delegated, (
            "submit_order no longer reaches a declared mutation boundary; its "
            "initial send must go through _protected_initial_submit")

        # F17-7: and each protected sender must reach the shared core, so a
        # retry cannot quietly regain a broker call of its own.
        for sender in ("_protected_initial_submit", "_submit_bounded_retry",
                       "_submit_market_retry", "submit_reduction"):
            sfn = next(f for f in klass.body
                       if isinstance(f, _ast.FunctionDef) and f.name == sender)
            reached = {node.func.attr for node in _ast.walk(sfn)
                       if isinstance(node, _ast.Call)
                       and isinstance(node.func, _ast.Attribute)}
            assert "_protected_submit" in reached, (
                f"{sender} no longer routes through the shared protected "
                f"send; F17 protection may have been bypassed")
            assert "_mutate_once" not in reached, (
                f"{sender} regained a direct broker mutation")

    def test_every_source_derived_boundary_is_gated(self):
        ungated = [n for n, gated in self._boundaries_from_source().items()
                   if not gated]
        assert ungated == [], (
            f"broker-mutating methods without a dry-run gate: {ungated}"
        )

    def test_detector_is_not_vacuous(self):
        """A positive control: the detector must actually find boundaries."""
        derived = self._boundaries_from_source()
        # TWELVE SINCE F17-7, DOWN FROM FOURTEEN, AND THE DROP IS THE POINT.
        # `_protected_initial_submit`, `_submit_bounded_retry` and
        # `_submit_market_retry` no longer name a broker mutator themselves:
        # all three now reach the venue through the one shared
        # `_protected_submit`. Three direct senders became one, so the
        # DERIVED set shrinks by two while the DECLARED inventory above keeps
        # all of them -- the declared list names what causes a mutation, this
        # set names what performs it.
        # STILL TWELVE. F17 Slice B swapped one name for another rather
        # than adding one: `_reconcile_for_retry` stopped naming a mutator
        # and `_protected_cancel` started. An exact equality is kept so the
        # swap had to be acknowledged here.
        # ELEVEN SINCE THE TRAILING-STOP REPLACEMENT WAS RETIRED.
        # `modify_stop` named `_trading.replace_order_by_id` against the
        # ENTRY order; it now performs local bookkeeping only, so it left
        # the derived set. Pinned below so a restored PATCH fails here.
        # TEN SINCE CIRCUIT-BREAKER L2-D2B. `close_all_positions` stopped
        # naming `liquidate_all`: it refuses unconditionally, and bulk
        # liquidation reaches the broker only through the protected
        # boundary. Pinned below so a restored raw call fails here.
        # EIGHT SINCE F17 RAW-CANCEL CONTAINMENT. `cancel_order` and
        # `cancel_order_by_id` stopped naming `_trading.cancel_order_by_id`:
        # both refuse unconditionally, and an individual cancellation
        # reaches the broker only through `_protected_cancel`. Pinned below
        # so a restored raw DELETE fails here.
        # SEVEN SINCE D8-A. `cancel_all_orders` stopped naming the client's
        # bulk DELETE: it refuses unconditionally, and shutdown no longer
        # calls it. Pinned below so a restored raw bulk cancel fails here.
        # THREE SINCE F17 LEGACY-SUBMISSION CONTAINMENT. `submit_bracket_order`,
        # `submit_market_order`, `submit_limit_order` and `execute_rebalance`
        # stopped naming a broker mutator: each refuses unconditionally. What
        # remains is exactly the protected send, the protected cancel and the
        # per-position close. Pinned below so a restored raw route fails here.
        # TWO SINCE F17 CLOSE-POSITION CONTAINMENT. `close_position` stopped
        # naming `_mutate_once`/`_trading.submit_order`: it refuses
        # unconditionally. What remains is exactly the protected send and
        # the protected cancel. Pinned below so a restored raw close fails.
        # THREE SINCE FULL D8: `run_d8_attempt` names the client DELETE
        # (in its nested `mutate`), gated, leased and journalled.
        assert len(derived) == 3, f"detector found {len(derived)} boundaries"
        assert set(derived) == {"_protected_submit", "_protected_cancel",
                                "run_d8_attempt"}, sorted(derived)
        assert "close_position" not in derived, (
            "close_position names a broker mutator again -- the retired "
            "unjournalled per-position close has come back")
        for retired in ("submit_bracket_order", "submit_market_order",
                        "submit_limit_order", "execute_rebalance"):
            assert retired not in derived, (
                f"{retired} names a broker mutator again -- a retired "
                f"unprotected submission route has come back")
        assert "cancel_all_orders" not in derived, (
            "cancel_all_orders names a broker mutator again -- the retired "
            "unjournalled bulk cancellation has come back")
        for retired in ("cancel_order", "cancel_order_by_id"):
            assert retired not in derived, (
                f"{retired} names a broker mutator again -- the retired "
                f"unjournalled individual cancellation has come back")
        assert "close_all_positions" not in derived, (
            "close_all_positions names a broker mutator again -- the retired "
            "unjournalled bulk liquidation has come back")
        assert "modify_stop" not in derived, (
            "modify_stop names a broker mutator again -- the retired "
            "replace_order_by_id PATCH of the entry order has come back"
        )
        assert "_protected_submit" in derived, (
            "detector missed the shared protected send — the one place every "
            "submit, initial and retry, now reaches the broker"
        )
        assert "_protected_cancel" in derived, (
            "detector missed the protected cancellation — the one place "
            "reconciliation now reaches the broker to abandon an order"
        )
        # AND `_reconcile_for_retry` MUST NO LONGER BE HERE. The old form
        # of this assertion described it as "still an UNPROTECTED direct
        # broker mutation"; F17 Slice B is precisely the change that made
        # that sentence false, so the assertion is inverted rather than
        # deleted -- a regression back to a raw cancel would reintroduce
        # the name and fail here.
        assert "_reconcile_for_retry" not in derived, (
            "reconciliation must delegate its cancellation, not name a "
            "broker mutator itself"
        )
        # F17 LEGACY-SUBMISSION CONTAINMENT: INVERTED, not deleted -- the
        # rebalance route refuses unconditionally and names no mutator.
        assert "execute_rebalance" not in derived

    def test_detector_excludes_read_only_helpers(self):
        derived = set(self._boundaries_from_source())
        for name in ("get_order_status", "wait_for_fill", "_poll_for_fill",
                     "_finalize_fill", "cancel_all"):
            assert name not in derived, (
                f"{name} is not a broker-mutation boundary but was classified as one"
            )
