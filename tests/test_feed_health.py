"""
tests/test_feed_health.py

Persistent equity feed-health escalation (R2-A4).

What this does and does not add. R2-A1 already refuses new exposure on the
FIRST stale market-data cycle, and A2/A3 back that up. At the threshold the
exposure outcome is identical to failure #1 -- nothing additional is blocked.
A4 adds consecutive feed-health STATE, one escalation, CRITICAL observability,
the existing DATA_FEED_DOWN alert, and recovery observability via the existing
DATA_FEED_RESTORED alert. That distinction is asserted here so no future
reader mistakes the threshold for the blocking point.

The load-bearing fix. `self._missed_bars = 0` used to sit ABOVE the A1 gate in
`_on_bar`, so a refused cycle still cleared the counter and the threshold was
unreachable -- the control was dead in two ways, not one. The reset now happens
only when A1 passes. `test_19` drives three consecutive stale cycles and
asserts the count reaches 3; it fails against the old placement.

Scope, per the approved design: equity only, A1 market-data failures only,
self-clearing, no crypto counter, and the existing AlertManager hooks reused
rather than a new alert path.

Frozen clocks and fabricated frames. No AlpacaClient, no network, no order,
and the real state_snapshot.json is never written.
"""
import inspect
import json
import re
from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from core.data_freshness import EQUITY_BAR_MAX_AGE_DAYS
from core.orchestrator import Orchestrator, _validate_max_bars_without_data
from core.trading_calendar import NYSE_TZ


UTC = timezone.utc

#: Labor Day 2026, 12:00 ET. Latest completed NYSE session is Fri 2026-09-04.
NOW = datetime(2026, 9, 7, 16, 0, tzinfo=UTC)


def _window(last, n=1500):
    """A tz-aware UTC daily window ending on *last*, as MarketData emits."""
    end = pd.Timestamp(f"{last} 00:00", tz=NYSE_TZ)
    idx = pd.date_range(end=end, periods=n, freq="B", tz=NYSE_TZ).tz_convert("UTC")
    return pd.DataFrame({"open": 1.0, "high": 1.0, "low": 1.0,
                         "close": 1.0, "volume": 1.0}, index=idx)


FRESH = _window("2026-09-04")
STALE = _window("2024-02-26")
MALFORMED = pd.DataFrame({"close": [1.0, 2.0]}, index=[0, 1])


class _FrozenNow:
    """Freeze only the clock the orchestrator reads."""

    def __init__(self, now=NOW):
        self.now = now

    def __enter__(self):
        self._p = patch("core.orchestrator.datetime")
        m = self._p.__enter__()
        m.now.return_value = self.now
        m.side_effect = lambda *a, **kw: datetime(*a, **kw)
        return m

    def __exit__(self, *a):
        self._p.__exit__(*a)


def _orc(threshold=3, bars=None, dry_run=False):
    """Bare Orchestrator carrying only what the traced paths touch."""
    orc = object.__new__(Orchestrator)
    orc._dry_run = dry_run
    orc._primary = "SPY"
    orc._bar_timeframe = "1Day"
    orc._symbols = ["SPY"]
    orc._crypto_symbols = ["BTC/USD"]
    orc._crypto_allocation_scale = 0.5
    orc._equity_bar_max_age_days = EQUITY_BAR_MAX_AGE_DAYS
    orc._crypto_bar_max_age = timedelta(hours=26)
    orc._max_missed_bars = threshold
    orc._missed_bars = 0
    orc._stale_since = None
    orc._feed_degraded = False
    orc._last_bar_time = None
    orc._current_regime_label = ""
    orc._current_regime_confidence = 0.0
    orc._current_regime_asof = None
    orc._regime_distribution = {}
    orc._trades_this_session = 0
    orc._hmm_lock = MagicMock()
    orc._hmm_lock.__enter__ = MagicMock(return_value=None)
    orc._hmm_lock.__exit__ = MagicMock(return_value=False)
    orc._trade_logger = MagicMock()
    orc.config = {"strategy": {"rebalance_threshold": 0.03}}

    orc.market_data = MagicMock()
    orc.market_data.get_latest_bars.return_value = FRESH if bars is None else bars
    orc.feature_engineer = MagicMock()
    orc.hmm = MagicMock()
    orc.hmm.predict_regime.return_value = MagicMock(
        label="NEUTRAL", probability=0.8, is_confirmed=True,
        timestamp=pd.Timestamp("2026-09-04 04:00", tz="UTC"),
    )
    orc.strategy = MagicMock()
    orc.strategy.compute_allocation.return_value = MagicMock(
        symbol_weights={"SPY": 0.9})
    orc.strategy.should_rebalance.return_value = False
    orc.tracker = MagicMock()
    orc.tracker.get_all_positions.return_value = []
    orc.tracker.get_weights.return_value = {}
    orc.tracker.get_portfolio_value.return_value = 100_000.0
    orc.risk_manager = MagicMock()
    orc.circuit_breaker = MagicMock()
    orc.circuit_breaker.is_halted.return_value = False
    orc.order_executor = MagicMock()
    orc.alert_manager = MagicMock()
    return orc


def _cycle(orc, bars, now=NOW):
    """Run one _on_bar cycle with *bars* and a frozen clock."""
    orc.market_data.get_latest_bars.return_value = bars
    with _FrozenNow(now):
        with patch.object(orc, "_save_snapshot"), \
             patch.object(orc, "_check_weekly_retrain"):
            orc._on_bar("SPY", pd.Series({"close": 1.0}))


def _criticals(caplog):
    return [r for r in caplog.records if r.levelname == "CRITICAL"]


def _code(fn):
    """Source with docstrings and comments stripped."""
    TQ = chr(34) * 3
    s = re.sub(TQ + ".*?" + TQ, "", inspect.getsource(fn), flags=re.S)
    return "\n".join(l for l in s.splitlines() if not l.strip().startswith("#"))


# ---------------------------------------------------------------------------
# 1-10  COUNTER / THRESHOLD
# ---------------------------------------------------------------------------

class TestCounterAndThreshold:

    def test_1_initial_count_is_zero(self):
        assert _orc()._missed_bars == 0

    def test_2_initial_not_degraded(self):
        orc = _orc()
        assert orc._feed_degraded is False
        assert orc._stale_since is None

    def test_3_first_failure_counts_one(self):
        orc = _orc()
        _cycle(orc, STALE)
        assert orc._missed_bars == 1
        assert orc._feed_degraded is False
        assert orc._stale_since is not None
        assert not orc.alert_manager.data_feed_down.called

    def test_4_second_consecutive_failure_counts_two(self):
        orc = _orc()
        _cycle(orc, STALE)
        _cycle(orc, STALE)
        assert orc._missed_bars == 2
        assert orc._feed_degraded is False
        assert not orc.alert_manager.data_feed_down.called

    def test_5_third_failure_reaches_threshold_and_degrades(self):
        orc = _orc(threshold=3)
        for _ in range(3):
            _cycle(orc, STALE)
        assert orc._missed_bars == 3
        assert orc._feed_degraded is True
        assert orc.alert_manager.data_feed_down.call_count == 1

    def test_6_fourth_failure_keeps_counting_and_stays_degraded(self):
        orc = _orc(threshold=3)
        for _ in range(4):
            _cycle(orc, STALE)
        assert orc._missed_bars == 4
        assert orc._feed_degraded is True

    def test_7_critical_fires_exactly_once(self, caplog):
        import logging
        orc = _orc(threshold=3)
        with caplog.at_level(logging.CRITICAL, logger="core.orchestrator"):
            for _ in range(6):
                _cycle(orc, STALE)
        degraded = [r for r in _criticals(caplog)
                    if "FEED DEGRADED" in r.getMessage()]
        assert len(degraded) == 1, [r.getMessage()[:60] for r in degraded]
        assert orc._missed_bars == 6

    def test_8_data_feed_down_fires_exactly_once(self):
        orc = _orc(threshold=3)
        for _ in range(6):
            _cycle(orc, STALE)
        assert orc.alert_manager.data_feed_down.call_count == 1

    def test_9_custom_threshold_two_activates_on_the_second(self):
        orc = _orc(threshold=2)
        _cycle(orc, STALE)
        assert orc._feed_degraded is False
        _cycle(orc, STALE)
        assert orc._feed_degraded is True
        assert orc.alert_manager.data_feed_down.call_count == 1

    def test_10_threshold_one_activates_on_the_first(self):
        orc = _orc(threshold=1)
        _cycle(orc, STALE)
        assert orc._missed_bars == 1
        assert orc._feed_degraded is True
        assert orc.alert_manager.data_feed_down.call_count == 1

    def test_threshold_comes_from_config_not_a_literal(self):
        src = _code(Orchestrator._record_equity_feed_failure)
        assert "self._max_missed_bars" in src
        assert "== 3" not in src and "< 3" not in src

    def test_critical_message_states_the_required_facts(self, caplog):
        import logging
        orc = _orc(threshold=3)
        with caplog.at_level(logging.CRITICAL, logger="core.orchestrator"):
            for _ in range(3):
                _cycle(orc, STALE)
        msg = next(r.getMessage() for r in _criticals(caplog)
                   if "FEED DEGRADED" in r.getMessage())
        assert "SPY" in msg and "1Day" in msg          # equity feed/path
        assert "3 consecutive" in msg                  # count
        assert "threshold 3" in msg                    # configured threshold
        assert "2024-02-26" in msg                     # failed venue observation
        assert "since failure #1" in msg               # A1 already blocking
        assert "Risk-reducing operations" in msg       # exits still available

    def test_critical_message_carries_no_sensitive_state(self, caplog):
        import logging
        orc = _orc(threshold=1)
        with caplog.at_level(logging.CRITICAL, logger="core.orchestrator"):
            _cycle(orc, STALE)
        t = caplog.text.lower()
        for forbidden in ("account", "balance", "equity=", "qty", "api", "secret"):
            assert forbidden not in t, forbidden

    def test_alert_failure_does_not_break_the_cycle(self):
        orc = _orc(threshold=1)
        orc.alert_manager.data_feed_down.side_effect = RuntimeError("smtp down")
        _cycle(orc, STALE)             # must not raise
        assert orc._feed_degraded is True


# ---------------------------------------------------------------------------
# 11-18  RESET / RECOVERY
# ---------------------------------------------------------------------------

class TestResetAndRecovery:

    def test_11_fresh_after_one_failure_resets(self):
        orc = _orc()
        _cycle(orc, STALE)
        _cycle(orc, FRESH)
        assert orc._missed_bars == 0
        assert orc._stale_since is None
        assert orc._feed_degraded is False

    def test_12_fresh_after_two_failures_resets(self):
        orc = _orc()
        _cycle(orc, STALE)
        _cycle(orc, STALE)
        _cycle(orc, FRESH)
        assert orc._missed_bars == 0

    def test_12b_sub_threshold_recovery_is_silent(self):
        """Alerting on a self-healing blip would train operators to ignore it."""
        orc = _orc(threshold=3)
        _cycle(orc, STALE)
        _cycle(orc, STALE)
        _cycle(orc, FRESH)
        assert not orc.alert_manager.data_feed_restored.called
        assert not orc.alert_manager.data_feed_down.called

    def test_13_fresh_while_degraded_clears_all_state(self):
        orc = _orc(threshold=2)
        _cycle(orc, STALE)
        _cycle(orc, STALE)
        assert orc._feed_degraded is True
        _cycle(orc, FRESH)
        assert orc._missed_bars == 0
        assert orc._stale_since is None
        assert orc._feed_degraded is False

    def test_14_data_feed_restored_fires_exactly_once(self):
        orc = _orc(threshold=2)
        _cycle(orc, STALE)
        _cycle(orc, STALE)
        _cycle(orc, FRESH)
        assert orc.alert_manager.data_feed_restored.call_count == 1
        downtime = orc.alert_manager.data_feed_restored.call_args[0][0]
        assert isinstance(downtime, float) and downtime >= 0.0

    def test_15_recovery_info_logged_exactly_once(self, caplog):
        import logging
        orc = _orc(threshold=2)
        with caplog.at_level(logging.INFO, logger="core.orchestrator"):
            _cycle(orc, STALE)
            _cycle(orc, STALE)
            _cycle(orc, FRESH)
        restored = [r for r in caplog.records if "FEED RESTORED" in r.getMessage()]
        assert len(restored) == 1
        msg = restored[0].getMessage()
        assert "2 consecutive" in msg            # previous failure count
        assert "minutes" in msg                  # downtime
        assert "fresh venue data returned" in msg
        assert "resumes in this cycle" in msg

    def test_16_recovery_cycle_continues_downstream_same_cycle(self):
        """Recovery must not cost an extra bar."""
        orc = _orc(threshold=2)
        _cycle(orc, STALE)
        _cycle(orc, STALE)
        _cycle(orc, FRESH)
        assert orc.feature_engineer.compute_features.called, (
            "the recovering cycle did not continue to the decision path"
        )
        assert orc.hmm.predict_regime.called
        assert orc._current_regime_label == "NEUTRAL"

    def test_17_next_fresh_cycle_emits_no_second_recovery(self):
        orc = _orc(threshold=2)
        _cycle(orc, STALE)
        _cycle(orc, STALE)
        _cycle(orc, FRESH)
        _cycle(orc, FRESH)
        _cycle(orc, FRESH)
        assert orc.alert_manager.data_feed_restored.call_count == 1

    def test_18_can_escalate_again_after_recovery(self):
        orc = _orc(threshold=2)
        _cycle(orc, STALE); _cycle(orc, STALE)      # degraded
        _cycle(orc, FRESH)                          # recovered
        _cycle(orc, STALE); _cycle(orc, STALE)      # degraded again
        assert orc._feed_degraded is True
        assert orc.alert_manager.data_feed_down.call_count == 2
        assert orc.alert_manager.data_feed_restored.call_count == 1

    def test_healthy_run_never_touches_the_alert_channel(self):
        orc = _orc()
        for _ in range(5):
            _cycle(orc, FRESH)
        assert not orc.alert_manager.data_feed_down.called
        assert not orc.alert_manager.data_feed_restored.called
        assert orc._missed_bars == 0

    def test_downtime_uses_wall_clock_not_venue_time(self):
        """
        `_stale_since` measures how long WE have been refusing, so local time
        is correct here -- and only here. Venue time would make the downtime
        equal the data's age, which is a different quantity.
        """
        src = _code(Orchestrator._record_equity_feed_failure)
        assert "pd.Timestamp.now()" in src, "_stale_since must be wall clock"
        rec = _code(Orchestrator._record_equity_feed_recovery)
        assert "self._stale_since" in rec


# ---------------------------------------------------------------------------
# 19-20  PLACEMENT (the load-bearing fix)
# ---------------------------------------------------------------------------

class TestResetPlacement:

    def test_19_three_consecutive_stale_cycles_reach_three(self):
        """
        The reset used to sit ABOVE the A1 gate, so every invocation cleared
        the counter and it could never exceed 1. This is the regression test
        for that placement.
        """
        orc = _orc(threshold=3)
        counts = []
        for _ in range(3):
            _cycle(orc, STALE)
            counts.append(orc._missed_bars)
        assert counts == [1, 2, 3], counts

    def test_20_reset_is_not_above_the_gate(self):
        """
        Structural companion to test 19: no unconditional reset may precede
        the freshness gate in _on_bar.
        """
        src = _code(Orchestrator._on_bar)
        gate = src.index("_bars_are_fresh")
        assert "_missed_bars = 0" not in src, (
            "an unconditional reset is back in _on_bar"
        )
        assert src.index("_record_equity_feed_recovery") > gate
        assert src.index("_record_equity_feed_failure") > gate

    def test_recovery_precedes_feature_engineering(self):
        src = _code(Orchestrator._on_bar)
        assert (src.index("_record_equity_feed_recovery")
                < src.index("compute_features"))

    def test_failure_path_returns_without_deciding(self):
        orc = _orc()
        _cycle(orc, STALE)
        assert not orc.feature_engineer.compute_features.called
        assert not orc.hmm.predict_regime.called
        assert orc.order_executor.method_calls == []


# ---------------------------------------------------------------------------
# 21-27  SCOPE
# ---------------------------------------------------------------------------

class TestScope:

    def test_21_stale_crypto_does_not_increment_the_equity_counter(self):
        orc = _orc()
        orc._current_regime_label = "NEUTRAL"
        orc._current_regime_asof = pd.Timestamp("2026-09-04 04:00", tz="UTC")
        orc.market_data.get_latest_bars.return_value = pd.DataFrame(
            {"open": 1.0, "high": 1.0, "low": 1.0, "close": 60000.0, "volume": 1.0},
            index=pd.date_range(end=pd.Timestamp("2026-09-01", tz="UTC"),
                                periods=60, freq="D"))
        with _FrozenNow(datetime(2026, 9, 7, 3, tzinfo=UTC)):
            for _ in range(5):
                orc._on_crypto_bar("BTC/USD", {"close": 60000.0})
        assert orc._missed_bars == 0
        assert orc._feed_degraded is False

    def test_21b_no_crypto_counter_attribute_exists(self):
        orc = _orc()
        assert not any("crypto" in a and ("miss" in a or "degrad" in a)
                       for a in vars(orc))
        src = _code(Orchestrator._on_crypto_bar)
        assert "_missed_bars" not in src
        assert "_record_equity_feed_failure" not in src
        assert "_feed_degraded" not in src

    def test_22_regime_refusal_does_not_increment(self):
        """A stale stored regime is a different fault from a dead feed."""
        orc = _orc()
        orc._current_regime_label = "STRONG_BEAR"
        orc._current_regime_asof = pd.Timestamp("2026-06-01 04:00", tz="UTC")
        with _FrozenNow(datetime(2026, 9, 7, 3, tzinfo=UTC)):
            for _ in range(4):
                orc._on_crypto_bar("BTC/USD", {"close": 60000.0})
        assert orc._missed_bars == 0

    def test_23_flat_signal_does_not_increment(self):
        orc = _orc()
        orc.strategy.should_rebalance.return_value = False
        for _ in range(3):
            _cycle(orc, FRESH)
        assert orc._missed_bars == 0

    def test_24_risk_rejection_does_not_increment(self):
        orc = _orc()
        orc.strategy.should_rebalance.return_value = True
        orc.risk_manager.validate_signal.return_value = MagicMock(
            approved=False, reason=MagicMock(value="rejected"))
        for _ in range(3):
            _cycle(orc, FRESH)
        assert orc._missed_bars == 0

    def test_25_no_rebalance_does_not_increment(self):
        orc = _orc()
        orc.strategy.should_rebalance.return_value = False
        _cycle(orc, FRESH)
        assert orc._missed_bars == 0

    def test_26_dry_run_refusal_does_not_increment(self):
        orc = _orc(dry_run=True)
        orc.strategy.should_rebalance.return_value = True
        for _ in range(3):
            _cycle(orc, FRESH)
        assert orc._missed_bars == 0
        assert orc._feed_degraded is False

    def test_26b_hmm_failure_does_not_increment(self):
        orc = _orc()
        orc.hmm.predict_regime.side_effect = RuntimeError("model exploded")
        for _ in range(3):
            _cycle(orc, FRESH)
        assert orc._missed_bars == 0

    def test_27_weekend_and_holiday_fresh_data_does_not_increment(self):
        """
        A Friday bar on Saturday, Sunday and Labor Day is legitimately fresh;
        a duration-based rule would have counted all three as failures.
        """
        for label, now in (("Sat", datetime(2026, 9, 5, 14, tzinfo=UTC)),
                           ("Sun", datetime(2026, 9, 6, 16, tzinfo=UTC)),
                           ("LaborDay", datetime(2026, 9, 7, 16, tzinfo=UTC))):
            orc = _orc()
            _cycle(orc, FRESH, now=now)
            assert orc._missed_bars == 0, label
            assert not orc.alert_manager.data_feed_down.called, label

    def test_only_a1_result_drives_the_counter(self):
        src = _code(Orchestrator._on_bar)
        i = src.index("_record_equity_feed_failure")
        window = src[max(0, i - 260):i]
        assert "_bars_are_fresh" in window, (
            "the counter is not driven by the A1 gate result"
        )


# ---------------------------------------------------------------------------
# 28-31  FAILED OBSERVATION PROVENANCE
# ---------------------------------------------------------------------------

class TestFailedObservationProvenance:

    def test_28_stale_well_formed_frame_sends_the_venue_timestamp(self):
        orc = _orc(threshold=1)
        _cycle(orc, STALE)
        _, observed = orc.alert_manager.data_feed_down.call_args[0]
        assert isinstance(observed, pd.Timestamp)
        assert observed == STALE.index[-1]
        assert observed.date().year == 2024

    def test_29_last_bar_time_is_not_used_as_provenance(self):
        orc = _orc(threshold=1)
        orc._last_bar_time = pd.Timestamp("2026-09-04 20:00")   # fresh-looking
        _cycle(orc, STALE)
        _, observed = orc.alert_manager.data_feed_down.call_args[0]
        assert observed != orc._last_bar_time
        assert observed.date().year == 2024, (
            "the callback clock was reported as the failed observation"
        )

    def test_29b_source_never_reaches_for_the_rejected_clocks(self):
        for fn in (Orchestrator._failed_observation_label,
                   Orchestrator._record_equity_feed_failure):
            src = _code(fn)
            for forbidden in ("_last_bar_time", "snapshot_time", "st_mtime"):
                assert forbidden not in src, (fn.__name__, forbidden)

    def test_30_malformed_frame_never_manufactures_a_timestamp(self):
        orc = _orc(threshold=1)
        _cycle(orc, MALFORMED)
        _, observed = orc.alert_manager.data_feed_down.call_args[0]
        assert observed == "unavailable"
        assert not isinstance(observed, pd.Timestamp)

    def test_30b_empty_frame_also_reports_unavailable(self):
        orc = _orc(threshold=1)
        _cycle(orc, pd.DataFrame())
        _, observed = orc.alert_manager.data_feed_down.call_args[0]
        assert observed == "unavailable"

    def test_30c_naive_frame_reports_unavailable_not_a_guess(self):
        naive = pd.DataFrame(
            {"close": [1.0]},
            index=pd.DatetimeIndex([pd.Timestamp("2026-09-04 04:00")]))
        orc = _orc(threshold=1)
        _cycle(orc, naive)
        _, observed = orc.alert_manager.data_feed_down.call_args[0]
        assert observed == "unavailable"

    def test_31_snapshot_time_is_not_used(self):
        src = _code(Orchestrator._record_equity_feed_failure)
        assert "snapshot_time" not in src

    def test_provenance_helper_reuses_the_public_extractor(self):
        src = _code(Orchestrator._failed_observation_label)
        assert "latest_bar_timestamp(" in src

    def test_latest_bar_timestamp_itself_unchanged(self):
        import core.data_freshness as mod
        assert "index[-1]" in inspect.getsource(mod.latest_bar_timestamp)


# ---------------------------------------------------------------------------
# 32-36  RISK REDUCTION WHILE DEGRADED
# ---------------------------------------------------------------------------

class TestRiskReductionWhileDegraded:
    """
    A degraded feed must never trap the bot in exposure. A4 adds state and
    alerting; it must add no gate.
    """

    @staticmethod
    def _degraded():
        orc = _orc(threshold=1)
        _cycle(orc, STALE)
        assert orc._feed_degraded is True
        return orc

    def test_32_modify_stop_available_while_degraded(self):
        orc = self._degraded()
        orc.tracker.get_all_positions.return_value = []
        orc._update_trailing_stops(MagicMock(is_confirmed=True, label="low_vol"))
        # no gate raised, and no A4 state consulted
        assert "_feed_degraded" not in _code(Orchestrator._update_trailing_stops)

    def test_33_cancellation_available_while_degraded(self):
        assert "_feed_degraded" not in _code(Orchestrator.shutdown)
        assert "_missed_bars" not in _code(Orchestrator.shutdown)

    def test_34_35_close_and_liquidation_ungated(self):
        from core.order_executor import OrderExecutor
        src = inspect.getsource(OrderExecutor)
        for token in ("_feed_degraded", "_missed_bars", "_max_missed_bars"):
            assert token not in src, token

    def test_36_exposure_reducing_rebalance_ungated(self):
        from core.order_executor import OrderExecutor
        assert "_feed_degraded" not in inspect.getsource(
            OrderExecutor.execute_rebalance)

    def test_a4_adds_no_new_gate_anywhere(self):
        """
        A4 state must be CONFINED to __init__ and its own two helpers. If any
        decision or mutation path read it, A4 would be blocking rather than
        observing -- and the exposure outcome at the threshold would differ
        from the outcome at failure #1, which is exactly what this step is
        not allowed to do.

        Asserted by locality (which methods mention it) rather than by line
        shape: the declaration and a compound guard are both legitimate.
        """
        import ast
        tree = ast.parse(inspect.getsource(Orchestrator).lstrip())
        cls = tree.body[0]
        allowed = {"__init__", "_record_equity_feed_failure",
                   "_record_equity_feed_recovery"}
        offenders = []
        for fn in cls.body:
            if not isinstance(fn, ast.FunctionDef) or fn.name in allowed:
                continue
            dump = ast.dump(fn)
            if any(t in dump for t in ("_feed_degraded", "_stale_since",
                                       "_max_missed_bars")):
                offenders.append(fn.name)
        assert offenders == [], offenders

    def test_a4_counter_is_only_mutated_by_its_own_helpers(self):
        import ast
        tree = ast.parse(inspect.getsource(Orchestrator).lstrip())
        cls = tree.body[0]
        allowed = {"__init__", "_record_equity_feed_failure",
                   "_record_equity_feed_recovery"}
        offenders = []
        for fn in cls.body:
            if not isinstance(fn, ast.FunctionDef) or fn.name in allowed:
                continue
            for node in ast.walk(fn):
                tgts = ([node.target] if isinstance(node, ast.AnnAssign)
                        else getattr(node, "targets", [])
                        or ([node.target] if isinstance(node, ast.AugAssign) else []))
                for t in tgts:
                    if isinstance(t, ast.Attribute) and t.attr == "_missed_bars":
                        offenders.append(fn.name)
        assert offenders == [], offenders


# ---------------------------------------------------------------------------
# 37-39  RESTART
# ---------------------------------------------------------------------------

class TestRestart:

    def test_37_a4_state_absent_from_the_snapshot(self, tmp_path):
        orc = _orc()
        orc._snapshot_path = str(tmp_path / "snap.json")
        orc.session_id = "s1"
        orc._model_path = str(tmp_path / "m.pkl")
        orc._session_start_equity = 100_000.0
        snap_obj = MagicMock()
        snap_obj.weekly_pnl = 0.0
        snap_obj.weekly_pnl_pct = 0.0
        snap_obj.weekly_start_equity = 100_000.0
        orc.tracker.get_snapshot.return_value = snap_obj
        orc.tracker.snapshot.return_value = {"daily_pnl": 0.0, "cash": 20_000.0}
        orc.tracker.get_peak_equity.return_value = 100_000.0
        orc.circuit_breaker.status.value = "clear"
        orc._missed_bars = 3
        orc._feed_degraded = True
        orc._save_snapshot()
        raw = json.loads((tmp_path / "snap.json").read_text())
        for k in raw:
            assert "missed" not in k and "degraded" not in k and "stale" not in k, k

    def test_37b_save_snapshot_does_not_reference_a4_state(self):
        src = _code(Orchestrator._save_snapshot)
        for t in ("_missed_bars", "_feed_degraded", "_stale_since"):
            assert t not in src, t

    def test_37c_restore_does_not_reference_a4_state(self):
        src = _code(Orchestrator._restore_snapshot)
        for t in ("_feed_degraded", "_stale_since"):
            assert t not in src, t

    def test_38_a_new_orchestrator_starts_clean(self):
        orc = _orc()
        assert orc._missed_bars == 0
        assert orc._feed_degraded is False
        assert orc._stale_since is None

    def test_39_first_stale_cycle_after_restart_is_still_refused(self):
        """A1 does not depend on feed-health state."""
        orc = _orc()
        _cycle(orc, STALE)
        assert not orc.feature_engineer.compute_features.called
        assert orc.order_executor.method_calls == []
        assert orc._missed_bars == 1


# ---------------------------------------------------------------------------
# 40-45  CONFIG VALIDATION
# ---------------------------------------------------------------------------

class TestConfigValidation:

    @pytest.mark.parametrize("bad", [0, -1, -5])
    def test_40_41_non_positive_rejected(self, bad):
        with pytest.raises(ValueError, match=">= 1"):
            _validate_max_bars_without_data(bad)

    @pytest.mark.parametrize("bad", [3.0, 0.5, 2.9])
    def test_42_float_rejected(self, bad):
        with pytest.raises(ValueError, match="positive integer"):
            _validate_max_bars_without_data(bad)

    @pytest.mark.parametrize("bad", ["3", "three", ""])
    def test_43_string_rejected(self, bad):
        with pytest.raises(ValueError, match="positive integer"):
            _validate_max_bars_without_data(bad)

    @pytest.mark.parametrize("bad", [True, False])
    def test_44_bool_rejected(self, bad):
        """
        bool subclasses int in Python, so True would silently become a
        threshold of 1 without an explicit check.
        """
        with pytest.raises(ValueError, match="positive integer"):
            _validate_max_bars_without_data(bad)

    @pytest.mark.parametrize("bad", [None, [], {}, 3 + 0j])
    def test_other_types_rejected(self, bad):
        with pytest.raises(ValueError):
            _validate_max_bars_without_data(bad)

    @pytest.mark.parametrize("good", [1, 2, 3, 10, 1000])
    def test_45_positive_integer_accepted(self, good):
        assert _validate_max_bars_without_data(good) == good

    def test_nothing_is_clamped_or_coerced(self):
        src = _code(_validate_max_bars_without_data)
        assert "max(" not in src and "min(" not in src
        assert "int(" not in src, "coercion would hide a misconfiguration"

    def test_configured_default_remains_three(self):
        import yaml
        cfg = yaml.safe_load(open("config/settings.yaml"))
        assert cfg["system"]["max_bars_without_data"] == 3

    def test_orchestrator_validates_at_ingestion(self):
        src = _code(Orchestrator.__init__)
        assert "_validate_max_bars_without_data(" in src


# ---------------------------------------------------------------------------
# 46-50  BOUNDARY
# ---------------------------------------------------------------------------

class TestBoundary:

    def test_46_a1_remains_the_only_market_data_predicate(self):
        src = _code(Orchestrator)
        assert src.count("assert_bars_fresh(") == 1
        for token in ("latest_completed_nyse_session", "timedelta(hours=26)"):
            assert token not in src, token

    def test_47_a2_regime_gate_unchanged(self):
        src = inspect.getsource(Orchestrator)
        assert "_regime_is_fresh_for_new_exposure" in src
        assert "assert_regime_fresh" in src

    def test_48_a3_executor_backstop_unchanged(self):
        from core.order_executor import OrderExecutor
        assert hasattr(OrderExecutor, "_refuse_if_stale_for_new_exposure")
        from core.risk_manager import TradeSignal
        f = set(TradeSignal.__dataclass_fields__)
        assert {"market_data_asof", "regime_asof"} <= f

    def test_49_alert_manager_methods_unchanged(self):
        from core.alerts import AlertManager
        for name, sig in (("data_feed_down", ("missed_bars", "last_bar_time")),
                          ("data_feed_restored", ("downtime_minutes",))):
            params = tuple(inspect.signature(getattr(AlertManager, name))
                           .parameters)[1:]
            assert params == sig, (name, params)

    def test_49b_no_new_alert_type_was_added(self):
        from core.alerts import AlertEventType
        assert hasattr(AlertEventType, "DATA_FEED_DOWN")
        assert hasattr(AlertEventType, "DATA_FEED_RESTORED")
        assert not any("DEGRADED" in m for m in dir(AlertEventType))

    def test_50_threshold_comparison_is_now_executable(self):
        """
        Before A4, `_max_missed_bars` was read from config and never compared
        to anything -- the control was documented in four places and could
        not fire.
        """
        src = _code(Orchestrator)
        comparisons = [l.strip() for l in src.splitlines()
                       if "_max_missed_bars" in l
                       and any(op in l for op in ("<", ">", "=="))]
        assert comparisons, "no executable threshold comparison exists"

    def test_counter_is_actually_incremented(self):
        src = _code(Orchestrator._record_equity_feed_failure)
        assert "self._missed_bars += 1" in src

    def test_quote_spread_and_sector_still_untouched(self):
        from core.risk_manager import RiskManager
        # R2-B2b replaced check_spread's fail-open guard with a fail-closed
        # gate that consumes a QuoteVerdict. The boundary this test defends
        # is that THIS step did not touch it, so pin the post-B2b shape.
        assert "assess_spread" in inspect.getsource(RiskManager.check_spread)
        assert "if signal.ask <= 0 or signal.bid <= 0" not in \
            inspect.getsource(RiskManager.check_spread)
        assert "sector_exposure={}" in inspect.getsource(
            Orchestrator._build_portfolio_state)
