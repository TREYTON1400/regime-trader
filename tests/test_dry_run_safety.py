"""
tests/test_dry_run_safety.py

--mode dry-run must never mutate broker state.

Two paths previously called the broker with no _dry_run guard:
  * _update_trailing_stops -> order_executor.modify_stop  (replace_order_by_id)
  * shutdown               -> order_executor.cancel_all_orders

These tests assert the guards exist. They FAIL against the pre-fix
implementation and PASS against the fixed one.

Mocks only. No network, no Alpaca connection, no credentials.
"""
from unittest.mock import MagicMock, patch

import pytest

from core.orchestrator import Orchestrator


MUTATING_METHODS = [
    "submit_order", "submit_bracket_order", "submit_market_order",
    "submit_limit_order", "modify_stop", "cancel_order", "cancel_all_orders",
    "cancel_all", "cancel_order_by_id", "close_position", "close_all_positions",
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
        """modify_stop reaches replace_order_by_id — forbidden under dry-run."""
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
            "dry-run called modify_stop — this modifies a live broker order"
        )

    def test_live_mode_still_modifies_stop(self):
        """Guard must not disable the real behaviour outside dry-run."""
        orc = _orchestrator(dry_run=False)
        orc.tracker.get_all_positions.return_value = [_position()]
        orc.market_data.get_latest_bars.return_value = _bars_that_force_a_tighter_stop()

        orc._update_trailing_stops(_regime())

        assert orc.order_executor.modify_stop.called, (
            "non-dry-run must still tighten the broker stop"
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
        """The guard must not disable cancellation outside dry-run."""
        orc = self._shutdown_orchestrator(dry_run=False)

        orc.shutdown()

        self._assert_shutdown_completed(orc)
        assert orc.order_executor.cancel_all_orders.called, (
            "non-dry-run shutdown must still cancel pending orders"
        )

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
            r"order_executor\.(submit_order|submit_bracket_order|cancel_order|"
            r"cancel_all_orders|cancel_order_by_id|close_position|"
            r"close_all_positions|modify_stop)\("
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
