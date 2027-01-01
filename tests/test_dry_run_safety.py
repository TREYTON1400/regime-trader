"""
tests/test_dry_run_safety.py

--mode dry-run must never mutate broker state.

Two paths previously called the broker with no _dry_run guard:
  * _update_trailing_stops -> order_executor.modify_stop  (replace_order_by_id;
    that broker call has since been retired and modify_stop is local-only,
    but its executor dry-run gate and this caller guard both remain)
  * shutdown               -> order_executor.cancel_all_orders

These tests assert the guards exist. They FAIL against the pre-fix
implementation and PASS against the fixed one.

Mocks only. No network, no Alpaca connection, no credentials.
"""
from unittest.mock import MagicMock, patch

import pytest

from core.orchestrator import Orchestrator


# Every OrderExecutor method that reaches a broker mutation, plus the pure
# wrapper (cancel_all) which delegates to one. Previously this list omitted
# execute_rebalance and _submit_market_retry -- the private retry path is
# exactly the kind of boundary a name-based rule or a hand-maintained list
# loses track of. TestMutationSurfaceHasNotDrifted below re-derives the set
# from the source so the list cannot silently fall behind the code again.
MUTATING_METHODS = [
    "submit_order",
    # F17-6: `submit_order`'s INITIAL send moved behind the protected path,
    # which is where the broker mutator is now named. It carries its own
    # dry-run gate, so the entry point and the helper are both boundaries.
    "_protected_initial_submit",
    # F17-7: both retries moved behind the SAME protected core as the
    # initial send, so `_protected_submit` is now where the broker mutator is
    # named. The three callers keep their own dry-run gates and stay declared
    # here: each still CAUSES a broker mutation, and a reader looking for the
    # retry surface must find it on this list.
    "_protected_submit",
    "submit_bracket_order", "submit_market_order",
    "submit_limit_order", "_submit_market_retry",
    # R2-B3b: the bounded BUY retry submits a limit order.
    "_submit_bounded_retry",
    # R2-B3a: post-timeout reconciliation requests a cancellation. F17
    # Slice B routed it through `_protected_cancel`, which is listed here
    # too -- reconciliation still CAUSES the cancellation, the helper is
    # where it is now named.
    "_reconcile_for_retry", "_protected_cancel",
    # `modify_stop` no longer reaches the broker (its entry-order PATCH was
    # retired), but it keeps its executor dry-run gate, so a dry-run caller
    # must still never invoke it. Kept here for that caller-side sweep.
    "modify_stop",
    "cancel_order", "cancel_all_orders", "cancel_all", "cancel_order_by_id",
    "close_position", "close_all_positions", "execute_rebalance",
    # FULL D8: the one shutdown cancellation attempt. It carries its OWN
    # dry-run gate as its first statement (refusal exercised in
    # tests/test_order_executor_dry_run.py and test_d8_cancel_boundary).
    "run_d8_attempt",
    # F12 S4: the inactive reduction route. It carries its own dry-run gate
    # as its first statement and sends through `_protected_submit`; no
    # orchestrator flow calls it, and a dry-run caller must never do so.
    "submit_reduction",
]


def _orchestrator(dry_run: bool):
    """Bare Orchestrator with only the attributes the paths under test touch."""
    orc = object.__new__(Orchestrator)
    orc._dry_run = dry_run
    orc.order_executor = MagicMock()
    orc.tracker = MagicMock()
    orc.market_data = MagicMock()
    orc._bar_timeframe = "1Day"
    return orc


def _position(symbol="SPY", stop_loss=100.0):
    pos = MagicMock()
    pos.symbol = symbol
    pos.stop_loss = stop_loss
    return pos


def _regime(label="low volatility", confirmed=True):
    regime = MagicMock()
    regime.label = label
    regime.is_confirmed = confirmed
    return regime


def _bars_that_force_a_tighter_stop():
    """Bars whose ATR yields new_stop > pos.stop_loss, so the path is entered."""
    import pandas as pd
    n = 30
    return pd.DataFrame({
        "open":  [500.0] * n,
        "high":  [501.0] * n,
        "low":   [499.0] * n,
        "close": [500.0] * n,
        "volume": [1_000_000] * n,
    })


def _no_mutation_called(executor):
    return [m for m in MUTATING_METHODS if getattr(executor, m).called]


class TestTrailingStopsDryRun:

    def test_dry_run_does_not_modify_broker_stop(self):
        """modify_stop carries a dry-run gate, so the caller must not reach it."""
        orc = _orchestrator(dry_run=True)
        orc.tracker.get_all_positions.return_value = [_position()]
        orc.market_data.get_latest_bars.return_value = _bars_that_force_a_tighter_stop()

        pos = orc.tracker.get_all_positions.return_value[0]
        original_stop = pos.stop_loss

        orc._update_trailing_stops(_regime())

        # Positive control: prove the tightening branch was actually entered,
        # so "modify_stop not called" cannot pass because the method bailed out.
        assert pos.stop_loss != original_stop, (
            "test is vacuous — _update_trailing_stops never reached the "
            "tightening branch, so the guard was never exercised"
        )
        assert not orc.order_executor.modify_stop.called, (
            "dry-run called modify_stop — its executor dry-run gate would refuse"
        )

    def test_live_mode_still_modifies_stop(self):
        """Guard must not disable the real behaviour outside dry-run."""
        orc = _orchestrator(dry_run=False)
        orc.tracker.get_all_positions.return_value = [_position()]
        orc.market_data.get_latest_bars.return_value = _bars_that_force_a_tighter_stop()

        orc._update_trailing_stops(_regime())

        assert orc.order_executor.modify_stop.called, (
            "non-dry-run must still tighten the local order-record stop"
        )

    def test_dry_run_still_updates_in_memory_stop(self):
        """Simulation fidelity: local state should still advance."""
        orc = _orchestrator(dry_run=True)
        pos = _position(stop_loss=100.0)
        orc.tracker.get_all_positions.return_value = [pos]
        orc.market_data.get_latest_bars.return_value = _bars_that_force_a_tighter_stop()

        orc._update_trailing_stops(_regime())

        assert pos.stop_loss > 100.0, "dry-run should still simulate the tightened stop"

    def test_dry_run_calls_no_mutating_method_at_all(self):
        orc = _orchestrator(dry_run=True)
        orc.tracker.get_all_positions.return_value = [_position()]
        orc.market_data.get_latest_bars.return_value = _bars_that_force_a_tighter_stop()

        pos = orc.tracker.get_all_positions.return_value[0]
        original_stop = pos.stop_loss

        orc._update_trailing_stops(_regime())

        assert pos.stop_loss != original_stop, "test is vacuous — branch not entered"
        assert _no_mutation_called(orc.order_executor) == []


class TestShutdownDryRun:

    def _shutdown_orchestrator(self, dry_run):
        """
        Fully-populated bare Orchestrator.

        shutdown() touches nine attributes; every one is supplied here.
        `session_id` in particular is read on the third statement of the
        method — omitting it aborts shutdown() long before the cancellation
        block, which is exactly how an absence-based assertion turns vacuous.

        There is deliberately NO try/except around shutdown() in these tests:
        a fixture defect must fail loudly, not be absorbed.
        """
        orc = _orchestrator(dry_run)
        orc._shutdown_requested = False
        orc._running = False
        orc.session_id = "test-session"
        orc.dashboard = None
        orc.client = MagicMock()
        orc._save_snapshot = MagicMock()
        orc._print_session_summary = MagicMock()
        return orc

    @staticmethod
    def _assert_shutdown_completed(orc):
        """
        Positive control.

        _save_snapshot (step 6) and _print_session_summary (step 7) both run
        AFTER the step-5 cancellation block. If they were called, shutdown()
        provably reached and evaluated the dry-run guard.
        """
        assert orc._save_snapshot.called, (
            "shutdown() aborted before step 6 — the cancellation block was "
            "never reached, so this test proves nothing"
        )
        assert orc._print_session_summary.called, (
            "shutdown() did not run to completion"
        )

    def test_dry_run_shutdown_does_not_cancel_orders(self):
        """Every clean dry-run shutdown previously cancelled all open orders."""
        orc = self._shutdown_orchestrator(dry_run=True)

        orc.shutdown()

        self._assert_shutdown_completed(orc)
        assert not orc.order_executor.cancel_all_orders.called, (
            "dry-run shutdown cancelled real broker orders"
        )

    def test_live_shutdown_still_cancels_orders(self):
        """
        INVERTED, NOT DELETED (D8-A containment, owner-approved). A
        non-dry-run shutdown now performs NO broker cancellation either:
        the unjournalled bulk cancel is gone and nothing replaces it yet.
        Shutdown still runs to completion.
        """
        orc = self._shutdown_orchestrator(dry_run=False)

        orc.shutdown()

        self._assert_shutdown_completed(orc)
        assert not orc.order_executor.cancel_all_orders.called, (
            "non-dry-run shutdown issued the retired unjournalled bulk cancel"
        )
        assert not orc.order_executor.cancel_all.called
        assert not orc.order_executor.close_all_positions.called
        assert not orc.order_executor.close_position.called

    def test_dry_run_shutdown_closes_no_positions(self):
        orc = self._shutdown_orchestrator(dry_run=True)

        orc.shutdown()

        self._assert_shutdown_completed(orc)
        assert not orc.order_executor.close_all_positions.called
        assert not orc.order_executor.close_position.called

    def test_dry_run_shutdown_calls_no_mutating_method_at_all(self):
        orc = self._shutdown_orchestrator(dry_run=True)

        orc.shutdown()

        self._assert_shutdown_completed(orc)
        assert _no_mutation_called(orc.order_executor) == []


class TestExistingGuardsStillHold:
    """Regression guards for the three sites that were already correct."""

    def test_submit_order_guard_present_at_both_sites(self):
        import inspect
        src = inspect.getsource(Orchestrator)
        for line in src.split("\n"):
            if "order_executor.submit_order(" in line:
                assert "[DRY RUN]" not in line
        assert src.count("if not self._dry_run:") >= 4, (
            "expected dry-run guards on submit (x2), close_all_positions, and modify_stop"
        )

    def test_no_unguarded_mutation_call_remains(self):
        """Static audit: every mutating call sits under a dry-run guard."""
        import inspect, re
        lines = inspect.getsource(Orchestrator).split("\n")
        pattern = re.compile(
            r"order_executor\.(submit_order|submit_bracket_order|"
            r"submit_market_order|submit_limit_order|_submit_market_retry|"
            r"cancel_order|cancel_all_orders|cancel_all|cancel_order_by_id|"
            r"close_position|close_all_positions|execute_rebalance|"
            r"modify_stop)\("
        )
        unguarded = []
        for i, line in enumerate(lines):
            if not pattern.search(line):
                continue
            guarded = False
            for j in range(i - 1, max(0, i - 40), -1):
                if "not self._dry_run" in lines[j]:
                    guarded = True
                    break
                if re.match(r"\s{4}def ", lines[j]):
                    break
            if not guarded:
                unguarded.append(line.strip())

        assert unguarded == [], f"unguarded broker mutations reachable in dry-run: {unguarded}"


class TestConfigDryRunIsASafetyFloor:
    """
    system.dry_run is a FLOOR: run_live may ADD suppression, never clear it.

    Before the fix run_live did `self._dry_run = dry_run`, so `--mode live`
    (main.py passes dry_run=False) silently discarded `system.dry_run: true`
    that the operator had set in config. An operator could see the key set,
    see it echoed by --mode status, and still have orders submitted.

    Effective state must be:  dry_run OR config['system']['dry_run']

    Mocks and fabricated config only. No Alpaca client is constructed, no
    network call is made, no order is placed.
    """

    @staticmethod
    def _orchestrator_with_config(config_dry_run: bool):
        """
        Real Orchestrator from a fabricated config.

        Orchestrator.__init__ is documented as cheap — no network calls — and
        reads system/broker with defaults, so a two-key config suffices.
        """
        config = {"system": {"dry_run": config_dry_run}, "broker": {}}
        return Orchestrator(
            config=config, logger_instance=MagicMock(), session_id="test-session"
        )

    @staticmethod
    def _resolve(orc, mode_dry_run: bool) -> bool:
        """
        Enter run_live only far enough to resolve the flag, then abort.

        `self._dry_run` is assigned before `_startup()` is called, so patching
        _startup to raise halts execution immediately after resolution: no
        broker client, no bar subscription, no dashboard thread, no network.
        run_live re-raises RuntimeError from startup, which is caught here.
        """
        sentinel = "halt-after-flag-resolution"
        with patch.object(Orchestrator, "_startup", side_effect=RuntimeError(sentinel)):
            with pytest.raises(RuntimeError, match=sentinel):
                orc.run_live(dry_run=mode_dry_run, show_dashboard=False)
        return orc._dry_run

    # -- Truth table ---------------------------------------------------------

    @pytest.mark.parametrize(
        "config_dry_run, mode_dry_run, expected",
        [
            (False, False, False),  # --mode live,    config off -> orders allowed
            (False, True,  True),   # --mode dry-run, config off -> suppressed
            (True,  False, True),   # --mode live,    config ON  -> THE FIX
            (True,  True,  True),   # both                       -> suppressed
        ],
        ids=[
            "config_off__mode_live__allows_orders",
            "config_off__mode_dryrun__suppresses",
            "config_on__mode_live__suppresses",
            "config_on__mode_dryrun__suppresses",
        ],
    )
    def test_effective_dry_run_truth_table(self, config_dry_run, mode_dry_run, expected):
        orc = self._orchestrator_with_config(config_dry_run)
        assert self._resolve(orc, mode_dry_run) is expected

    def test_config_dry_run_survives_mode_live(self):
        """
        The central regression. FAILS against `self._dry_run = dry_run`.

        --mode live passes dry_run=False; config says true. Config must win.
        """
        orc = self._orchestrator_with_config(config_dry_run=True)
        assert self._resolve(orc, mode_dry_run=False) is True, (
            "config system.dry_run=true was discarded by --mode live"
        )

    def test_config_dry_run_false_does_not_force_suppression(self):
        """No over-correction: the floor must not pin dry-run on permanently."""
        orc = self._orchestrator_with_config(config_dry_run=False)
        assert self._resolve(orc, mode_dry_run=False) is False, (
            "orders suppressed even though neither config nor mode asked for it"
        )

    def test_missing_config_key_defaults_to_no_suppression(self):
        """An absent system.dry_run must behave as false, not crash."""
        orc = Orchestrator(
            config={"system": {}, "broker": {}},
            logger_instance=MagicMock(),
            session_id="test-session",
        )
        assert self._resolve(orc, mode_dry_run=False) is False

    # -- Mutation safety -----------------------------------------------------

    def test_config_forced_dry_run_calls_no_mutating_method(self):
        """
        Config-forced suppression must reach the GUARDS, not just the flag.

        Resolves the flag through run_live (config true, mode false), then
        drives both previously-unguarded mutation paths and asserts no
        broker-mutating method was called. Positive controls confirm each
        path was actually entered, so the absence assertion is not vacuous.
        """
        orc = self._orchestrator_with_config(config_dry_run=True)
        assert self._resolve(orc, mode_dry_run=False) is True

        orc.order_executor = MagicMock()
        orc.tracker = MagicMock()
        orc.market_data = MagicMock()
        orc._bar_timeframe = "1Day"

        # Path 1: _update_trailing_stops -> modify_stop
        pos = _position(stop_loss=100.0)
        orc.tracker.get_all_positions.return_value = [pos]
        orc.market_data.get_latest_bars.return_value = _bars_that_force_a_tighter_stop()

        orc._update_trailing_stops(_regime())

        # Positive control: the in-memory stop moved, so the branch was entered.
        assert pos.stop_loss != 100.0, (
            "trailing-stop path was never entered — this test proves nothing"
        )

        # Path 2: shutdown -> cancel_all_orders
        orc._shutdown_requested = False
        orc._running = False
        orc.client = MagicMock()
        orc._save_snapshot = MagicMock()
        orc._print_session_summary = MagicMock()

        orc.shutdown()

        # Positive control: steps 6 and 7 run after the step-5 cancel block.
        assert orc._save_snapshot.called, (
            "shutdown() aborted before the cancellation block was reached"
        )
        assert orc._print_session_summary.called

        assert _no_mutation_called(orc.order_executor) == [], (
            "config-forced dry-run reached a broker mutation"
        )


class TestMutationSurfaceHasNotDrifted:
    """
    Self-maintaining inventory.

    A hand-written list of mutation methods drifts from the code it guards --
    this file's own list had lost execute_rebalance and _submit_market_retry.
    A name-based rule ("anything containing submit/cancel/close") is not the
    fix either: it would classify get_order_status and _poll_for_fill as
    mutations (they call _trading.get_order_by_id) and would still miss
    _submit_market_retry's role.

    Instead the surface is derived by AST inspection of what each method
    actually calls on the broker. A NEW method that reaches a broker mutation
    without a dry-run gate fails these tests.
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
    def _derive(cls):
        """{method: is_gated} for every OrderExecutor broker-mutation boundary."""
        import ast
        import inspect

        import core.order_executor as mod
        from core.order_executor import OrderExecutor

        tree = ast.parse(inspect.getsource(mod))
        klass = next(n for n in tree.body
                     if isinstance(n, ast.ClassDef) and n.name == OrderExecutor.__name__)
        out = {}
        for fn in klass.body:
            if not isinstance(fn, ast.FunctionDef) or fn.name == "_refuse_if_dry_run":
                continue
            mutates = False
            for node in ast.walk(fn):
                if not isinstance(node, ast.Attribute):
                    continue
                parent = node.value
                if (node.attr in cls.MUTATING_SDK
                        and isinstance(parent, ast.Attribute)
                        and parent.attr == "_trading"):
                    mutates = True
                if (node.attr in cls.MUTATING_CLIENT
                        and isinstance(parent, ast.Attribute)
                        and parent.attr == "_client"):
                    mutates = True
            if mutates:
                out[fn.name] = "_refuse_if_dry_run" in ast.dump(fn)
        return out

    def test_every_broker_mutation_boundary_has_a_dry_run_gate(self):
        ungated = sorted(n for n, gated in self._derive().items() if not gated)
        assert ungated == [], (
            "OrderExecutor methods reach a broker mutation with no dry-run "
            f"gate: {ungated}. Add self._refuse_if_dry_run(...) as the first "
            "statement, and add the method to MUTATING_METHODS."
        )

    def test_derived_surface_is_covered_by_the_declared_inventory(self):
        derived = set(self._derive())
        missing = sorted(derived - set(MUTATING_METHODS))
        assert missing == [], (
            f"MUTATING_METHODS has drifted; missing boundaries: {missing}"
        )

    def test_detector_is_not_vacuous(self):
        """Positive control: an empty derivation would make the above pass."""
        derived = self._derive()
        # ELEVEN SINCE THE TRAILING-STOP REPLACEMENT WAS RETIRED:
        # `modify_stop` no longer names `replace_order_by_id` and left the
        # derived set. Pinned by name so a restored PATCH fails here rather
        # than being absorbed by the lower bound.
        # TEN SINCE CIRCUIT-BREAKER L2-D2B: `close_all_positions` stopped
        # naming `liquidate_all` (it refuses unconditionally; bulk
        # liquidation goes only through the protected boundary). Pinned by
        # name so a restored raw call fails here.
        # EIGHT SINCE F17 RAW-CANCEL CONTAINMENT: `cancel_order` and
        # `cancel_order_by_id` refuse unconditionally and no longer name a
        # raw DELETE. Pinned by name so a restored raw cancel fails here.
        # SEVEN SINCE D8-A: `cancel_all_orders` refuses unconditionally and
        # no longer names the client's bulk DELETE. Pinned by name.
        # THREE SINCE F17 LEGACY-SUBMISSION CONTAINMENT: the bracket,
        # backward-compat market/limit and rebalance routes refuse
        # unconditionally and no longer name a broker mutator. Pinned by
        # name, so a restored raw route fails here rather than being absorbed.
        # TWO SINCE F17 CLOSE-POSITION CONTAINMENT: `close_position` stopped
        # naming the SDK send (it refuses unconditionally). The protected
        # send and the protected cancel remain and are pinned below.
        assert len(derived) >= 2, f"detector found only {len(derived)} boundaries"
        for retired in ("submit_bracket_order", "submit_market_order",
                        "submit_limit_order", "execute_rebalance"):
            assert retired not in derived, sorted(derived)
        # F17 CLOSE-POSITION CONTAINMENT: INVERTED, not deleted --
        # `close_position` refuses unconditionally and no longer names the
        # SDK send. Pinned by name so a restored raw close fails here.
        assert "close_position" not in derived, sorted(derived)
        assert "cancel_all_orders" not in derived, sorted(derived)
        assert "cancel_order" not in derived, sorted(derived)
        assert "cancel_order_by_id" not in derived, sorted(derived)
        assert "modify_stop" not in derived, sorted(derived)
        assert "close_all_positions" not in derived, sorted(derived)
        # F17 Slice B: the protected cancellation is a broker mutator site
        # in its own right, and the detector must see it. Pinned by name so
        # the count above cannot be satisfied by some other method drifting
        # into the set while this one drifts out.
        assert "_protected_cancel" in derived, sorted(derived)
        # F17-7 moved both retries behind `_protected_submit`, so the shared
        # core -- not the retry helper -- is what the detector now finds
        # naming a broker mutator.
        assert "_protected_submit" in derived
        # F17 SLICE B. `_reconcile_for_retry` no longer NAMES a mutator --
        # its cancellation moved into `_protected_cancel`, asserted above.
        # The old form of this line read "detector missed the private
        # reconciliation cancel -- still an UNPROTECTED direct broker
        # mutation", and that sentence has stopped being true: it is the
        # one cancellation in this codebase that is now protected.
        assert "_reconcile_for_retry" not in derived
        # F17 LEGACY-SUBMISSION CONTAINMENT: INVERTED, not deleted -- the
        # rebalance route refuses unconditionally and names no mutator.
        assert "execute_rebalance" not in derived

    def test_detector_does_not_misclassify_read_only_helpers(self):
        derived = set(self._derive())
        for name in ("get_order_status", "wait_for_fill", "_poll_for_fill",
                     "_finalize_fill", "get_order_log", "cancel_all"):
            assert name not in derived, (
                f"{name} does not mutate the broker but was classified as a boundary"
            )

    def test_wrapper_reaches_a_gated_delegate(self):
        """
        REWRITTEN FOR D8-A. `cancel_all` used to reach the broker only via
        its gated delegate. Both are retired now, and the alias refuses ON
        ITS OWN rather than delegating, so it cannot become a bypass: its
        body is a docstring and one raise, and neither route names a broker
        mutator.
        """
        import ast
        import inspect

        from core.order_executor import OrderExecutor
        for name in ("cancel_all", "cancel_all_orders"):
            fn = ast.parse(inspect.cleandoc(
                "\n" + inspect.getsource(getattr(OrderExecutor, name))
            )).body[0]
            assert len(fn.body) == 2 and isinstance(fn.body[1], ast.Raise), (
                name)
            assert ast.unparse(fn.body[1].exc).startswith(
                "LegacyBulkCancellationRefused("), name
            assert name not in self._derive()
