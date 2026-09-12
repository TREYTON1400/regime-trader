"""
tests/test_regime_freshness.py

A regime may authorise new exposure only if its provenance is truthful and
current (R2-A2).

The incident. Step 27's live snapshot carried:

    snapshot_time  : 2026-09-06T23:13...
    last_bar_time  : 2026-06-01T07:46...
    current_regime : STRONG_BEAR   confidence 0.1233
    regime_asof    : ABSENT

`_restore_snapshot` restored that regime unconditionally, and
`_on_crypto_bar` then built a synthetic RegimeState stamped
`pd.Timestamp.now()`, which made a three-month-old equity regime look
current. Seven crypto decision cycles ran on it. Risk rejected the signals
for unrelated reasons -- concurrency and confidence limits -- so nothing was
submitted, but nothing about the design prevented it.

Regime age is judged by EQUITY session semantics because the regime comes
from the daily equity HMM. That holds even where crypto borrows it: a
borrowed regime is judged by the market clock that created it. Judging it by
the crypto 26-hour rule would refuse a perfectly valid Friday regime every
Sunday. Whether crypto should borrow an equity regime at all is R6's
question, not this one.

`now` is injected everywhere. Snapshots are written under tmp_path only --
the real state_snapshot.json is never touched.
"""
import json
from datetime import date, datetime, timedelta, timezone
import uuid
from unittest.mock import MagicMock, patch
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

from core.data_freshness import (
    EQUITY_BAR_MAX_AGE_DAYS,
    EQUITY_PUBLICATION_GRACE,
    FUTURE_SKEW_TOLERANCE,
    StaleMarketDataError,
    StaleRegimeError,
    assert_regime_fresh,
    regime_asof_from_state,
)
from core.trading_calendar import NYSE_TZ, NaiveTimestampError


UTC = timezone.utc


def _et(y, m, d, hh=12, mm=0):
    return datetime(y, m, d, hh, mm, tzinfo=NYSE_TZ)


def _asof(d):
    """
    A venue-style daily observation timestamp: midnight Eastern, expressed in
    UTC.

    Localised from ET rather than hardcoded to 04:00Z, because the UTC label
    of a daily bar shifts with DST -- 04:00Z under EDT and 05:00Z under EST.
    A fixed 04:00Z lands on the PREVIOUS Eastern day every winter, which
    silently turns an expected-session bar into a grace-session one.
    """
    return pd.Timestamp(f"{d} 00:00", tz=NYSE_TZ).tz_convert("UTC")


def _regime(label="NEUTRAL", ts=None, prob=0.8):
    """Duck-typed RegimeState stand-in."""
    r = MagicMock()
    r.label = label
    r.probability = prob
    r.timestamp = ts
    r.is_confirmed = True
    return r


def _fresh(asof, now, **kw):
    try:
        assert_regime_fresh(asof, now, label="NEUTRAL", **kw)
        return True
    except StaleRegimeError:
        return False


# ---------------------------------------------------------------------------
# 1-8  FRESH REGIME
# ---------------------------------------------------------------------------

class TestFreshRegime:

    def test_1_inferred_regime_stores_the_exact_regimestate_timestamp(self):
        ts = _asof("2026-09-04")
        got = regime_asof_from_state(_regime(ts=ts))
        assert got == ts
        assert got.tzinfo is not None

    def test_2_no_local_current_time_substitution(self):
        """
        The extracted value must be the observation, not the clock. A
        substitution would land within seconds of `now`.
        """
        ts = _asof("2026-09-04")
        got = regime_asof_from_state(_regime(ts=ts))
        assert abs((got - pd.Timestamp.now(tz="UTC")).total_seconds()) > 3600
        assert got.date() == date(2026, 9, 4)

    def test_3_friday_regime_accepted_saturday(self):
        assert _fresh(_asof("2026-09-04"), _et(2026, 9, 5, 10))

    def test_4_friday_regime_accepted_sunday(self):
        assert _fresh(_asof("2026-09-04"), _et(2026, 9, 6, 12))
        assert _fresh(_asof("2026-09-04"), _et(2026, 9, 6, 23, 30))

    def test_5_friday_regime_accepted_labor_day_2026_09_07(self):
        """The Step-27 date. A Friday regime is legitimately current here."""
        for hh in (6, 12, 16, 23):
            assert _fresh(_asof("2026-09-04"), _et(2026, 9, 7, hh)), hh

    def test_6_friday_regime_accepted_tuesday_2026_09_08_before_close(self):
        assert _fresh(_asof("2026-09-04"), _et(2026, 9, 8, 12))
        assert _fresh(_asof("2026-09-04"), _et(2026, 9, 8, 15, 59))

    def test_7_current_expected_session_accepted(self):
        assert _fresh(_asof("2026-09-08"), _et(2026, 9, 8, 16, 5))
        assert _fresh(_asof("2026-09-14"), _et(2026, 9, 15, 12))

    def test_8_previous_session_accepted_only_within_grace(self):
        # Just after Tuesday's close, Friday's regime may still be the newest.
        assert _fresh(_asof("2026-09-04"), _et(2026, 9, 8, 16, 5))
        assert _fresh(_asof("2026-09-04"), _et(2026, 9, 8, 17, 55))
        assert EQUITY_PUBLICATION_GRACE == timedelta(hours=2)

    def test_holiday_and_multi_day_closure(self):
        assert _fresh(_asof("2026-04-02"), _et(2026, 4, 3, 12))   # Good Friday
        assert _fresh(_asof("2026-07-02"), _et(2026, 7, 6, 9))    # Jul-3 + weekend
        assert _fresh(_asof("2026-11-25"), _et(2026, 11, 27, 11))  # Thanksgiving

    def test_returns_normalised_utc(self):
        got = assert_regime_fresh(
            pd.Timestamp("2026-09-04 00:00", tz=NYSE_TZ),
            _et(2026, 9, 6, 12), label="NEUTRAL",
        )
        assert str(got.tz) == "UTC"


# ---------------------------------------------------------------------------
# 9-16  STALE / UNKNOWN
# ---------------------------------------------------------------------------

class TestStaleOrUnknownRegime:

    def test_9_previous_session_outside_grace_rejected(self):
        assert not _fresh(_asof("2026-09-04"), _et(2026, 9, 8, 18, 5))
        assert not _fresh(_asof("2026-09-04"), _et(2026, 9, 9, 12))

    def test_10_june_regime_rejected_in_september(self):
        """The Step-27 age, judged as a bare predicate."""
        assert not _fresh(_asof("2026-06-01"), _et(2026, 9, 7, 12))

    def test_11_step_27_shape_reproduced_and_blocked(self):
        """
        The exact live snapshot shape: a June regime beside a September
        snapshot_time, consumed on Labor Day.
        """
        snap = {
            "snapshot_time": "2026-09-06T23:13:01.553789",
            "last_bar_time": "2026-06-01T07:46:00.280729",
            "current_regime": "STRONG_BEAR",
            "regime_confidence": 0.12329092873652885,
        }
        assert "regime_asof" not in snap
        with pytest.raises(StaleRegimeError, match="UNKNOWN REGIME PROVENANCE"):
            assert_regime_fresh(None, _et(2026, 9, 7, 12),
                                label=snap["current_regime"])
        # And with the true observation recorded, it is refused as stale.
        with pytest.raises(StaleRegimeError, match="STALE REGIME"):
            assert_regime_fresh(_asof("2026-06-01"), _et(2026, 9, 7, 12),
                                label=snap["current_regime"])

    def test_12_missing_regime_asof_rejected(self):
        with pytest.raises(StaleRegimeError, match="no regime_asof"):
            assert_regime_fresh(None, _et(2026, 9, 7, 12), label="NEUTRAL")

    def test_13_malformed_regime_asof_rejected(self):
        for bad in ("not-a-timestamp", "2026-13-45T99:99", object()):
            with pytest.raises((StaleRegimeError, ValueError, TypeError)):
                assert_regime_fresh(bad, _et(2026, 9, 7, 12), label="NEUTRAL")

    def test_14_naive_regime_asof_rejected(self):
        with pytest.raises(StaleRegimeError, match="timezone-naive"):
            assert_regime_fresh(pd.Timestamp("2026-09-04 04:00"),
                                _et(2026, 9, 7, 12), label="NEUTRAL")

    def test_14b_naive_rejected_even_when_the_date_would_be_fresh(self):
        """Refusal is about provenance, not about the value."""
        assert not _fresh(pd.Timestamp("2026-09-04 04:00"), _et(2026, 9, 6, 12))

    def test_15_nat_rejected(self):
        with pytest.raises(StaleRegimeError, match="NaT"):
            assert_regime_fresh(pd.NaT, _et(2026, 9, 7, 12), label="NEUTRAL")

    def test_16_materially_future_regime_asof_rejected(self):
        for ahead in ("2026-09-09", "2026-10-07", "2027-09-07"):
            with pytest.raises(StaleRegimeError):
                assert_regime_fresh(_asof(ahead), _et(2026, 9, 7, 12),
                                    label="NEUTRAL")

    def test_16b_small_future_skew_tolerated(self):
        now = datetime(2026, 9, 8, 20, 30, tzinfo=UTC)   # 16:30 EDT, Tue
        assert _fresh(pd.Timestamp("2026-09-08 20:33", tz="UTC"), now)   # +3m
        assert not _fresh(pd.Timestamp("2026-09-08 20:40", tz="UTC"), now)  # +10m
        assert FUTURE_SKEW_TOLERANCE == timedelta(minutes=5)

    def test_secondary_cap_applies_to_regimes_too(self):
        bars_ok = _asof("2026-09-04")
        assert _fresh(bars_ok, _et(2026, 9, 8, 12))
        assert not _fresh(bars_ok, _et(2026, 9, 8, 12), max_age_days=0)
        assert EQUITY_BAR_MAX_AGE_DAYS == 7

    def test_error_is_a_dedicated_type_distinct_from_market_data(self):
        assert issubclass(StaleRegimeError, RuntimeError)
        assert StaleRegimeError is not StaleMarketDataError
        assert not issubclass(StaleRegimeError, StaleMarketDataError)
        assert not issubclass(StaleMarketDataError, StaleRegimeError)

    def test_naive_now_refused(self):
        with pytest.raises(NaiveTimestampError):
            assert_regime_fresh(_asof("2026-09-04"), datetime(2026, 9, 7, 12),
                                label="NEUTRAL")

    def test_message_is_diagnosable(self):
        with pytest.raises(StaleRegimeError) as exc:
            assert_regime_fresh(_asof("2026-06-01"), _et(2026, 9, 7, 12),
                                label="STRONG_BEAR")
        m = str(exc.value)
        assert "STRONG_BEAR" in m
        assert "2026-06-01" in m
        assert "2026-09-04" in m, "must name the expected session"
        assert "2026-09-07" in m, "must name now"
        assert "display" in m, "must say it stays available for display"


class TestEquityClockGovernsBorrowedRegime:
    """
    Explicit in code and tests: a borrowed equity regime is judged by the
    equity market clock, never by the crypto rule.
    """

    def test_regime_predicate_uses_the_session_rule_not_a_duration(self):
        import inspect

        import core.data_freshness as mod
        src = inspect.getsource(mod.assert_regime_fresh)
        assert "equity_session_verdict" in src
        assert "CRYPTO_BAR_MAX_AGE_HOURS" not in src
        assert "timedelta(hours=26)" not in src

    def test_a_sunday_regime_verdict_differs_from_the_crypto_rule(self):
        """
        A Friday regime is fresh on Sunday under session semantics. A 26-hour
        duration rule would refuse it — which is the whole reason regimes are
        not judged by the crypto clock.
        """
        friday, sunday = _asof("2026-09-04"), _et(2026, 9, 6, 12)
        assert _fresh(friday, sunday)
        age = pd.Timestamp(sunday).tz_convert("UTC") - friday
        assert age > timedelta(hours=26), (
            "the case is only meaningful if a 26h rule would have refused it"
        )

    def test_one_shared_session_rule(self):
        """A1 and A2 must not drift into two calendars."""
        import inspect

        import core.data_freshness as mod
        assert "equity_session_verdict" in inspect.getsource(
            mod._assert_equity_daily_fresh)
        assert "equity_session_verdict" in inspect.getsource(
            mod.assert_regime_fresh)


# ---------------------------------------------------------------------------
# 36-40  HMM fail-closed provenance
# ---------------------------------------------------------------------------

class TestHmmTimestampFailsClosed:

    @staticmethod
    def _engine():
        from core.hmm_engine import HMMEngine
        return HMMEngine.__new__(HMMEngine)

    def _ts(self, frame):
        from core.hmm_engine import HMMEngine
        return HMMEngine._require_observation_timestamp(frame)

    def test_36_rejects_non_datetime_index(self):
        f = pd.DataFrame({"a": [1.0, 2.0]}, index=[0, 1])
        with pytest.raises(StaleRegimeError, match="not a DatetimeIndex"):
            self._ts(f)

    def test_36b_rejects_string_index(self):
        f = pd.DataFrame({"a": [1.0]}, index=["2026-09-04"])
        with pytest.raises(StaleRegimeError):
            self._ts(f)

    def test_37_rejects_empty_index(self):
        f = pd.DataFrame({"a": []}, index=pd.DatetimeIndex([], tz="UTC"))
        with pytest.raises(StaleRegimeError, match="empty"):
            self._ts(f)

    def test_38_rejects_nat(self):
        f = pd.DataFrame({"a": [1.0, 2.0]},
                         index=pd.DatetimeIndex([pd.Timestamp("2026-09-03", tz="UTC"),
                                                 pd.NaT]))
        with pytest.raises(StaleRegimeError, match="NaT"):
            self._ts(f)

    def test_39_rejects_naive_timestamp(self):
        f = pd.DataFrame({"a": [1.0]},
                         index=pd.DatetimeIndex([pd.Timestamp("2026-09-04 04:00")]))
        with pytest.raises(StaleRegimeError, match="timezone-naive"):
            self._ts(f)

    def test_40_valid_tz_aware_index_retains_the_exact_timestamp(self):
        """Positive control: the fail-closed path must not refuse valid data."""
        want = pd.Timestamp("2026-09-04 04:00", tz="UTC")
        f = pd.DataFrame({"a": [1.0, 2.0]},
                         index=pd.DatetimeIndex([pd.Timestamp("2026-09-03 04:00", tz="UTC"),
                                                 want]))
        assert self._ts(f) == want

    def test_no_current_time_is_ever_manufactured(self):
        import inspect

        from core.hmm_engine import HMMEngine
        import re
        src = inspect.getsource(HMMEngine._require_observation_timestamp)
        # Strip the docstring first: it NAMES pd.Timestamp.now() to explain
        # the fail-open behaviour that was removed, so a raw substring check
        # would match prose rather than code.
        TQ = chr(34) * 3
        code = re.sub(TQ + ".*?" + TQ, "", src, flags=re.S)
        code = "\n".join(l for l in code.splitlines()
                         if not l.strip().startswith("#"))
        assert "pd.Timestamp.now()" not in code

    def test_predict_regime_no_longer_has_the_fallback(self):
        import inspect

        from core.hmm_engine import HMMEngine
        src = inspect.getsource(HMMEngine.predict_regime)
        assert "pd.Timestamp.now()" not in src
        assert "_require_observation_timestamp" in src

    def test_prediction_math_untouched(self):
        import inspect

        from core.hmm_engine import HMMEngine
        for name in ("predict_regime_filtered", "predict_regime_proba",
                     "batch_predict", "fit", "_update_stability"):
            src = inspect.getsource(getattr(HMMEngine, name))
            assert "_require_observation_timestamp" not in src, name


# ---------------------------------------------------------------------------
# 17-24  SNAPSHOT
# ---------------------------------------------------------------------------

def _orc(tmp_path, **kw):
    """Bare Orchestrator with only what the snapshot paths touch."""
    from core.orchestrator import Orchestrator
    orc = object.__new__(Orchestrator)
    orc._snapshot_path = str(tmp_path / "state_snapshot.json")
    orc.session_id = "sess-1"
    orc._dry_run = True
    orc._primary = "SPY"
    orc._bar_timeframe = "1Day"
    orc._symbols = ["SPY"]
    orc._crypto_symbols = ["BTC/USD"]
    orc._crypto_allocation_scale = 0.5
    orc._equity_bar_max_age_days = EQUITY_BAR_MAX_AGE_DAYS
    orc._crypto_bar_max_age = timedelta(hours=26)
    orc._model_path = str(tmp_path / "m.pkl")
    orc._current_regime_label = ""
    orc._current_regime_confidence = 0.0
    orc._current_regime_asof = None
    orc._last_bar_time = None
    orc._missed_bars = 0
    # R2-A4 feed-health state. Production __init__ always sets these; these
    # harnesses build the Orchestrator with object.__new__, so without them
    # the recovery path raises AttributeError, _on_bar swallows it, and the
    # cycle aborts before the behaviour under test.
    orc._max_missed_bars = 3
    orc._stale_since = None
    orc._feed_degraded = False
    orc._trades_this_session = 0
    orc._session_start_equity = 100_000.0
    orc._regime_distribution = {}
    orc._trade_logger = MagicMock()
    orc._hmm_lock = MagicMock()
    orc._hmm_lock.__enter__ = MagicMock(return_value=None)
    orc._hmm_lock.__exit__ = MagicMock(return_value=False)
    orc.config = {"strategy": {"rebalance_threshold": 0.03}}
    orc.tracker = MagicMock()
    orc.tracker.get_portfolio_value.return_value = 100_000.0
    orc.tracker.get_peak_equity.return_value = 100_000.0
    orc.tracker.get_all_positions.return_value = []
    orc.tracker.get_weights.return_value = {}
    orc.tracker.snapshot.return_value = {"daily_pnl": 0.0, "cash": 20_000.0}
    # Real numbers, not bare MagicMocks: _save_snapshot writes these and
    # _restore_snapshot float()s them back, so a MagicMock repr in the JSON
    # breaks the round trip for reasons unrelated to regime provenance.
    snap_obj = MagicMock()
    snap_obj.weekly_pnl = 0.0
    snap_obj.weekly_pnl_pct = 0.0
    snap_obj.weekly_start_equity = 100_000.0
    orc.tracker.get_snapshot.return_value = snap_obj
    orc.circuit_breaker = MagicMock()
    orc.circuit_breaker.is_halted.return_value = False
    orc.circuit_breaker.status.value = "clear"
    orc.market_data = MagicMock()
    orc.feature_engineer = MagicMock()
    orc.hmm = MagicMock()
    orc.strategy = MagicMock()
    orc.risk_manager = MagicMock()
    orc.order_executor = MagicMock()
    orc.alert_manager = MagicMock()
    for k, v in kw.items():
        setattr(orc, k, v)
    return orc


class TestSnapshotSchema:

    def test_17_regime_asof_saved_as_tz_aware_iso8601(self, tmp_path):
        orc = _orc(tmp_path)
        orc._current_regime_label = "STRONG_BULL"
        orc._current_regime_confidence = 0.81
        orc._current_regime_asof = _asof("2026-09-04")
        orc._save_snapshot()

        raw = json.loads((tmp_path / "state_snapshot.json").read_text())
        # September is EDT, so midnight ET is 04:00Z.
        assert raw["regime_asof"] == "2026-09-04T04:00:00+00:00"
        assert isinstance(raw["regime_asof"], str), "never an object repr"
        assert "+00:00" in raw["regime_asof"], "must be timezone-aware"
        assert pd.Timestamp(raw["regime_asof"]).tzinfo is not None

    def test_none_asof_serialises_as_null_not_a_guess(self, tmp_path):
        orc = _orc(tmp_path)
        orc._current_regime_label = "NEUTRAL"
        orc._save_snapshot()
        raw = json.loads((tmp_path / "state_snapshot.json").read_text())
        assert raw["regime_asof"] is None

    def test_18_regime_asof_restored_and_normalised_to_utc(self, tmp_path):
        snap = {"current_regime": "STRONG_BULL", "regime_confidence": 0.81,
                "regime_asof": "2026-09-04T00:00:00-04:00",
                "snapshot_time": datetime.now().isoformat()}
        (tmp_path / "state_snapshot.json").write_text(json.dumps(snap))
        orc = _orc(tmp_path)
        orc._restore_snapshot()
        assert orc._current_regime_asof == pd.Timestamp("2026-09-04 04:00", tz="UTC")
        assert str(orc._current_regime_asof.tz) == "UTC"

    def test_round_trip_preserves_the_instant(self, tmp_path):
        orc = _orc(tmp_path)
        orc._current_regime_label = "NEUTRAL"
        orc._current_regime_asof = _asof("2026-09-04")
        orc._save_snapshot()
        orc2 = _orc(tmp_path)
        orc2._restore_snapshot()
        assert orc2._current_regime_asof == orc._current_regime_asof

    def test_19_snapshot_time_newer_than_regime_asof_does_not_refresh(self, tmp_path):
        """The Step-27 shape: a September snapshot carrying a June regime."""
        snap = {"current_regime": "STRONG_BEAR", "regime_confidence": 0.1233,
                "regime_asof": "2026-06-01T04:00:00+00:00",
                "snapshot_time": "2026-09-06T23:13:01.553789"}
        (tmp_path / "state_snapshot.json").write_text(json.dumps(snap))
        orc = _orc(tmp_path)
        orc._restore_snapshot()
        assert orc._current_regime_asof == pd.Timestamp("2026-06-01 04:00", tz="UTC")
        assert not _fresh(orc._current_regime_asof, _et(2026, 9, 7, 12))

    def test_20_last_bar_time_newer_than_regime_asof_does_not_refresh(self, tmp_path):
        snap = {"current_regime": "STRONG_BEAR", "regime_confidence": 0.1233,
                "regime_asof": "2026-06-01T04:00:00+00:00",
                "last_bar_time": "2026-09-04T20:00:00",
                "snapshot_time": "2026-09-06T23:13:01"}
        (tmp_path / "state_snapshot.json").write_text(json.dumps(snap))
        orc = _orc(tmp_path)
        orc._restore_snapshot()
        assert orc._current_regime_asof.date() == date(2026, 6, 1)
        assert not _fresh(orc._current_regime_asof, _et(2026, 9, 7, 12))

    def test_21_legacy_snapshot_loads_but_gets_none(self, tmp_path):
        """Backward compatibility means it can LOAD, not that it can TRADE."""
        snap = {"snapshot_time": "2026-09-06T23:13:01.553789",
                "last_bar_time": "2026-06-01T07:46:00.280729",
                "current_regime": "STRONG_BEAR",
                "regime_confidence": 0.12329092873652885}
        (tmp_path / "state_snapshot.json").write_text(json.dumps(snap))
        orc = _orc(tmp_path)
        orc._restore_snapshot()                      # must not raise
        assert orc._current_regime_label == "STRONG_BEAR", "display preserved"
        assert orc._current_regime_confidence == pytest.approx(0.1233, abs=1e-4)
        assert orc._current_regime_asof is None, (
            "legacy age must not be inferred from snapshot_time or last_bar_time"
        )

    @pytest.mark.parametrize("bad", ["", "not-a-timestamp", "2026-13-45T99:99:99",
                                     "2026-09-04T04:00:00", 12345, [], {}])
    def test_22_malformed_regime_asof_loads_safely_as_none(self, tmp_path, bad):
        snap = {"current_regime": "NEUTRAL", "regime_confidence": 0.6,
                "regime_asof": bad,
                "snapshot_time": datetime.now().isoformat()}
        (tmp_path / "state_snapshot.json").write_text(json.dumps(snap))
        orc = _orc(tmp_path)
        orc._restore_snapshot()                      # must not raise
        assert orc._current_regime_asof is None, bad
        assert orc._current_regime_label == "NEUTRAL"

    def test_22b_naive_regime_asof_is_not_localised(self, tmp_path):
        snap = {"current_regime": "NEUTRAL", "regime_confidence": 0.6,
                "regime_asof": "2026-09-04T04:00:00",
                "snapshot_time": datetime.now().isoformat()}
        (tmp_path / "state_snapshot.json").write_text(json.dumps(snap))
        orc = _orc(tmp_path)
        orc._restore_snapshot()
        assert orc._current_regime_asof is None

    def test_restore_never_infers_asof_from_other_fields(self):
        import inspect
        import re

        from core.orchestrator import Orchestrator
        src = inspect.getsource(Orchestrator._parse_restored_regime_asof)
        TQ = chr(34) * 3
        code = re.sub(TQ + ".*?" + TQ, "", src, flags=re.S)
        code = "\n".join(l for l in code.splitlines()
                         if not l.strip().startswith("#"))
        for forbidden in ("snapshot_time", "last_bar_time", "st_mtime",
                          "datetime.now", "Timestamp.now"):
            assert forbidden not in code, forbidden

    def test_23_snapshot_mode_remains_600(self, tmp_path):
        import stat
        orc = _orc(tmp_path)
        orc._current_regime_label = "NEUTRAL"
        orc._current_regime_asof = _asof("2026-09-04")
        orc._save_snapshot()
        p = tmp_path / "state_snapshot.json"
        assert stat.S_IMODE(p.stat().st_mode) == 0o600

    def test_24_atomic_save_leaves_no_temp_file(self, tmp_path):
        orc = _orc(tmp_path)
        orc._current_regime_asof = _asof("2026-09-04")
        orc._save_snapshot()
        assert list(tmp_path.glob("*.tmp")) == []
        assert (tmp_path / "state_snapshot.json").exists()
        assert json.loads((tmp_path / "state_snapshot.json").read_text())

    def test_24b_snapshot_still_holds_the_pre_a2_fields(self, tmp_path):
        """regime_asof is additive; nothing else changed meaning."""
        orc = _orc(tmp_path)
        orc._current_regime_label = "NEUTRAL"
        orc._save_snapshot()
        raw = json.loads((tmp_path / "state_snapshot.json").read_text())
        for k in ("current_regime", "regime_confidence", "snapshot_time",
                  "last_bar_time", "hmm_model_path", "session_id",
                  "current_equity", "peak_equity", "trades_today",
                  "circuit_breaker_status", "positions_at_close"):
            assert k in raw, k


# ---------------------------------------------------------------------------
# 25-31  CRYPTO INTEGRATION
# ---------------------------------------------------------------------------

def _crypto_bars(last="2026-09-07", n=60):
    idx = pd.date_range(end=pd.Timestamp(f"{last} 00:00", tz="UTC"),
                        periods=n, freq="D")
    return pd.DataFrame({"open": 1.0, "high": 1.0, "low": 1.0,
                         "close": 60000.0, "volume": 1.0}, index=idx)


class _FrozenNow:
    def __init__(self, now):
        self.now = now

    def __enter__(self):
        self._p = patch("core.orchestrator.datetime")
        m = self._p.__enter__()
        m.now.return_value = self.now
        m.side_effect = lambda *a, **kw: datetime(*a, **kw)
        return m

    def __exit__(self, *a):
        self._p.__exit__(*a)


CRYPTO_NOW = datetime(2026, 9, 7, 3, 0, tzinfo=UTC)     # Labor Day, 23:00 ET Sun


def _crypto_orc(tmp_path, *, label, asof, crypto_last="2026-09-07"):
    orc = _orc(tmp_path)
    # dry_run False so order_executor.submit_order is genuinely reachable.
    # With dry_run True the executor is never called whatever the regime, and
    # "zero executor calls" would pass for the wrong reason.
    orc._dry_run = False
    orc._current_regime_label = label
    orc._current_regime_confidence = 0.8
    orc._current_regime_asof = asof
    orc.market_data.get_latest_bars.return_value = _crypto_bars(crypto_last)
    orc.tracker.get_weights.return_value = {}
    orc.strategy.compute_allocation.return_value = MagicMock(
        symbol_weights={"SPY": 0.8})
    orc.risk_manager.validate_signal.return_value = MagicMock(
        approved=True, reason=MagicMock(value="approved"))
    # F17-5: the decision layer now mints the trade identity through the
    # executor's single generator, and `new_intent` refuses anything that is
    # not canonical uuid text -- a bare MagicMock included. Returning a real
    # one keeps this harness reaching the executor, which is precisely what
    # test_27b's positive control depends on.
    orc.order_executor.generate_trade_id.side_effect = (
        lambda: str(uuid.uuid4()))
    return orc


class TestCryptoIntegration:

    def test_25_stale_restored_regime_creates_no_signal(self, tmp_path):
        orc = _crypto_orc(tmp_path, label="STRONG_BEAR", asof=_asof("2026-06-01"))
        with _FrozenNow(CRYPTO_NOW):
            orc._on_crypto_bar("BTC/USD", {"close": 60000.0})
        assert not orc.risk_manager.validate_signal.called

    def test_26_stale_restored_regime_reaches_no_risk_validation(self, tmp_path):
        orc = _crypto_orc(tmp_path, label="STRONG_BEAR", asof=_asof("2026-06-01"))
        with _FrozenNow(CRYPTO_NOW):
            orc._on_crypto_bar("BTC/USD", {"close": 60000.0})
        assert orc.risk_manager.method_calls == []

    def test_27_stale_restored_regime_causes_no_executor_call(self, tmp_path):
        orc = _crypto_orc(tmp_path, label="STRONG_BEAR", asof=_asof("2026-06-01"))
        with _FrozenNow(CRYPTO_NOW):
            orc._on_crypto_bar("BTC/USD", {"close": 60000.0})
        assert orc.order_executor.method_calls == []

    def test_28_missing_regime_asof_creates_no_signal(self, tmp_path):
        orc = _crypto_orc(tmp_path, label="STRONG_BEAR", asof=None)
        with _FrozenNow(CRYPTO_NOW):
            orc._on_crypto_bar("BTC/USD", {"close": 60000.0})
        assert not orc.risk_manager.validate_signal.called
        assert orc.order_executor.method_calls == []

    def test_27b_the_executor_is_reachable_when_the_regime_is_fresh(self, tmp_path):
        """
        Positive control for test 27. Without it, "zero executor calls" could
        pass because the harness never reaches the executor at all.
        """
        orc = _crypto_orc(tmp_path, label="NEUTRAL", asof=_asof("2026-09-04"))
        with _FrozenNow(CRYPTO_NOW):
            orc._on_crypto_bar("BTC/USD", {"close": 60000.0})
        assert orc.order_executor.submit_order.called, (
            "the fresh path never reached the executor, so test 27 cannot "
            "distinguish a refusal from a broken harness"
        )

    def test_29_fresh_restored_regime_lets_crypto_proceed(self, tmp_path):
        """
        Positive control. The suite must fail if A2 simply disables crypto:
        a Friday regime on Labor Day is legitimately current.
        """
        orc = _crypto_orc(tmp_path, label="NEUTRAL", asof=_asof("2026-09-04"))
        with _FrozenNow(CRYPTO_NOW):
            orc._on_crypto_bar("BTC/USD", {"close": 60000.0})
        assert orc.risk_manager.validate_signal.called, (
            "a fresh borrowed regime was refused — A2 is over-strict"
        )

    def test_30_synthetic_regimestate_timestamp_equals_regime_asof(self, tmp_path):
        """The direct fix for the Step-27 bug."""
        asof = _asof("2026-09-04")
        orc = _crypto_orc(tmp_path, label="NEUTRAL", asof=asof)
        captured = {}
        orc.strategy.compute_allocation.side_effect = (
            lambda regime, *a, **kw: captured.setdefault("regime", regime)
            or MagicMock(symbol_weights={"SPY": 0.8})
        )
        with _FrozenNow(CRYPTO_NOW):
            orc._on_crypto_bar("BTC/USD", {"close": 60000.0})
        assert "regime" in captured, "the crypto path never built a RegimeState"
        assert captured["regime"].timestamp == asof, (
            f"synthetic RegimeState carried {captured['regime'].timestamp} "
            f"instead of the true observation {asof}"
        )

    def test_31_synthetic_regimestate_never_uses_local_now(self, tmp_path):
        asof = _asof("2026-09-04")
        orc = _crypto_orc(tmp_path, label="NEUTRAL", asof=asof)
        captured = {}
        orc.strategy.compute_allocation.side_effect = (
            lambda regime, *a, **kw: captured.setdefault("regime", regime)
            or MagicMock(symbol_weights={"SPY": 0.8})
        )
        with _FrozenNow(CRYPTO_NOW):
            orc._on_crypto_bar("BTC/USD", {"close": 60000.0})
        ts = captured["regime"].timestamp
        assert abs((pd.Timestamp(ts) - pd.Timestamp.now(tz="UTC")).total_seconds()) > 3600
        assert pd.Timestamp(ts).date() == date(2026, 9, 4)

    def test_31b_source_no_longer_stamps_now_on_the_regime(self):
        import inspect

        from core.orchestrator import Orchestrator
        src = inspect.getsource(Orchestrator._on_crypto_bar)
        i = src.index("dummy_regime = RegimeState(")
        block = src[i:src.index(")", src.index("consecutive_bars", i))]
        assert "timestamp=regime_asof" in block
        assert "pd.Timestamp.now()" not in block

    def test_regime_gate_precedes_signal_construction(self):
        import inspect

        from core.orchestrator import Orchestrator
        src = inspect.getsource(Orchestrator._on_crypto_bar)
        g = src.index("_regime_is_fresh_for_new_exposure")
        for later in ("Signal(", "validate_signal", "order_executor.submit_order"):
            assert g < src.index(later), later

    def test_empty_regime_label_still_short_circuits(self, tmp_path):
        orc = _crypto_orc(tmp_path, label="", asof=_asof("2026-09-04"))
        with _FrozenNow(CRYPTO_NOW):
            orc._on_crypto_bar("BTC/USD", {"close": 60000.0})
        assert not orc.risk_manager.validate_signal.called


# ---------------------------------------------------------------------------
# 32-35  EQUITY INTEGRATION
# ---------------------------------------------------------------------------

def _equity_bars(last="2026-09-04", n=1500):
    end = pd.Timestamp(f"{last} 00:00", tz=NYSE_TZ)
    idx = pd.date_range(end=end, periods=n, freq="B", tz=NYSE_TZ).tz_convert("UTC")
    return pd.DataFrame({"open": 1.0, "high": 1.0, "low": 1.0,
                         "close": 1.0, "volume": 1.0}, index=idx)


EQUITY_NOW = datetime(2026, 9, 7, 16, 0, tzinfo=UTC)     # Labor Day, 12:00 ET


class TestEquityIntegration:

    @staticmethod
    def _eq(tmp_path, bars, regime):
        orc = _orc(tmp_path)
        orc.market_data.get_latest_bars.return_value = bars
        orc.hmm.predict_regime.return_value = regime
        orc.strategy.compute_allocation.return_value = MagicMock(
            symbol_weights={"SPY": 0.9})
        orc.strategy.should_rebalance.return_value = False
        return orc

    def test_32_fresh_inference_stores_label_confidence_and_asof(self, tmp_path):
        asof = _asof("2026-09-04")
        orc = self._eq(tmp_path, _equity_bars("2026-09-04"),
                       _regime("STRONG_BULL", ts=asof, prob=0.83))
        with _FrozenNow(EQUITY_NOW):
            with patch.object(orc, "_save_snapshot"), \
                 patch.object(orc, "_check_weekly_retrain"):
                orc._on_bar("SPY", pd.Series({"close": 1.0}))
        assert orc._current_regime_label == "STRONG_BULL"
        assert orc._current_regime_confidence == pytest.approx(0.83)
        assert orc._current_regime_asof == asof, "asof stored with the rest"

    def test_33_market_data_freshness_still_runs_before_inference(self, tmp_path):
        orc = self._eq(tmp_path, _equity_bars("2024-02-26"),
                       _regime("STRONG_BULL", ts=_asof("2024-02-26")))
        with _FrozenNow(EQUITY_NOW):
            with patch.object(orc, "_save_snapshot"), \
                 patch.object(orc, "_check_weekly_retrain"):
                orc._on_bar("SPY", pd.Series({"close": 1.0}))
        assert not orc.feature_engineer.compute_features.called, "A1 was bypassed"
        assert not orc.hmm.predict_regime.called

    def test_34_stale_market_data_cannot_update_regime_asof(self, tmp_path):
        prior = _asof("2026-09-04")
        orc = self._eq(tmp_path, _equity_bars("2024-02-26"),
                       _regime("CRASH", ts=_asof("2024-02-26")))
        orc._current_regime_label = "NEUTRAL"
        orc._current_regime_asof = prior
        with _FrozenNow(EQUITY_NOW):
            with patch.object(orc, "_save_snapshot"), \
                 patch.object(orc, "_check_weekly_retrain"):
                orc._on_bar("SPY", pd.Series({"close": 1.0}))
        assert orc._current_regime_label == "NEUTRAL"
        assert orc._current_regime_asof == prior, "stale data advanced asof"

    def test_35_failed_inference_cannot_advance_regime_asof(self, tmp_path):
        prior = _asof("2026-09-04")
        orc = self._eq(tmp_path, _equity_bars("2026-09-04"), None)
        orc.hmm.predict_regime.side_effect = RuntimeError("model exploded")
        orc._current_regime_label = "NEUTRAL"
        orc._current_regime_asof = prior
        with _FrozenNow(EQUITY_NOW):
            with patch.object(orc, "_save_snapshot"), \
                 patch.object(orc, "_check_weekly_retrain"):
                orc._on_bar("SPY", pd.Series({"close": 1.0}))
        assert orc._current_regime_asof == prior

    def test_35b_untruthful_inference_provenance_cannot_be_stored(self, tmp_path):
        """A regime whose own timestamp is unusable never becomes the stored one."""
        prior = _asof("2026-09-04")
        orc = self._eq(tmp_path, _equity_bars("2026-09-04"),
                       _regime("CRASH", ts=None))
        orc._current_regime_label = "NEUTRAL"
        orc._current_regime_asof = prior
        with _FrozenNow(EQUITY_NOW):
            with patch.object(orc, "_save_snapshot"), \
                 patch.object(orc, "_check_weekly_retrain"):
                orc._on_bar("SPY", pd.Series({"close": 1.0}))
        assert orc._current_regime_label == "NEUTRAL"
        assert orc._current_regime_asof == prior

    def test_naive_inference_provenance_cannot_be_stored(self, tmp_path):
        orc = self._eq(tmp_path, _equity_bars("2026-09-04"),
                       _regime("CRASH", ts=pd.Timestamp("2026-09-04 04:00")))
        with _FrozenNow(EQUITY_NOW):
            with patch.object(orc, "_save_snapshot"), \
                 patch.object(orc, "_check_weekly_retrain"):
                orc._on_bar("SPY", pd.Series({"close": 1.0}))
        assert orc._current_regime_asof is None
        assert orc._current_regime_label == ""

    def test_equity_path_does_not_re_infer(self):
        """One inference per cycle; A2 must not add a second."""
        import inspect

        from core.orchestrator import Orchestrator
        src = inspect.getsource(Orchestrator._on_bar)
        assert src.count("predict_regime(") == 1


# ---------------------------------------------------------------------------
# 41-44  BOUNDARY
# ---------------------------------------------------------------------------

class TestBoundary:

    def test_41_risk_reducing_paths_carry_no_regime_gate(self):
        import inspect

        from core.orchestrator import Orchestrator
        for name in ("_update_trailing_stops", "shutdown"):
            src = inspect.getsource(getattr(Orchestrator, name))
            assert "_regime_is_fresh_for_new_exposure" not in src, name
            assert "assert_regime_fresh" not in src, name

    def test_41b_risk_reducing_executor_methods_carry_no_regime_gate(self):
        """
        R2-A3 added a regime check to the ENTRY boundaries. The exit
        boundaries must stay ungated: stale provenance must never trap the
        bot in a position.
        """
        import inspect

        from core.order_executor import OrderExecutor
        for name in ("modify_stop", "cancel_order", "cancel_order_by_id",
                     "cancel_all_orders", "close_position",
                     "close_all_positions", "cancel_all"):
            src = inspect.getsource(getattr(OrderExecutor, name))
            assert "_refuse_if_stale_for_new_exposure" not in src, name

    def test_42_a2_added_no_executor_gate_of_its_own(self):
        """
        A2's enforcement is Orchestrator-side. The executor backstop is A3's
        and judges the provenance carried on a TradeSignal.
        """
        import inspect

        from core.order_executor import OrderExecutor
        src = inspect.getsource(OrderExecutor)
        assert "_regime_is_fresh_for_new_exposure" not in src

    def test_43_tradesignal_provenance_arrived_in_a3(self):
        """
        A2 asserted these fields did not exist yet; A3 added them. quote_asof
        is still R2-B's, and adding it before a quote source exists would
        create a None that must mean unknown and therefore block everything.
        """
        from core.risk_manager import TradeSignal
        fields = set(TradeSignal.__dataclass_fields__)
        assert "market_data_asof" in fields
        assert "regime_asof" in fields
        assert "quote_asof" not in fields, "quote provenance belongs to R2-B"

    def test_44_max_bars_without_data_is_not_a_regime_counter(self):
        """
        A2 asserted this control was entirely inert. R2-A4 gave it real
        semantics -- consecutive A1 MARKET-DATA freshness failures -- so what
        matters now is that regime staleness does not feed it. A stale stored
        regime and a dead feed are different faults, and counting both would
        make the DATA_FEED_DOWN alert ambiguous.
        """
        import inspect
        import re

        from core.orchestrator import Orchestrator
        TQ = chr(34) * 3
        for name in ("_regime_is_fresh_for_new_exposure",
                     "_parse_restored_regime_asof", "_on_crypto_bar"):
            src = re.sub(TQ + ".*?" + TQ, "",
                         inspect.getsource(getattr(Orchestrator, name)), flags=re.S)
            for token in ("_missed_bars", "_max_missed_bars", "_feed_degraded"):
                assert token not in src, (name, token)

    def test_risk_manager_has_no_regime_freshness_check(self):
        import inspect

        import core.risk_manager as mod
        src = inspect.getsource(mod)
        assert "StaleRegimeError" not in src
        assert "assert_regime_fresh" not in src

    def test_crypto_partial_bar_behaviour_unchanged(self):
        """R6 owns completed-vs-partial; A2 must not change it."""
        import inspect

        from core.orchestrator import Orchestrator
        src = inspect.getsource(Orchestrator._on_crypto_bar)
        assert 'sym_bars["close"].iloc[-1]' in src

    def test_refusal_logs_at_warning_not_critical(self):
        import inspect

        from core.orchestrator import Orchestrator
        src = inspect.getsource(Orchestrator._regime_is_fresh_for_new_exposure)
        assert "logger.warning" in src
        assert "logger.critical" not in src
