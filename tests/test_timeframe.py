"""
tests/test_timeframe.py

Timeframe resolution must fail closed, and the configured strategy timeframe
must match what the code actually requests.

Background: `TF_MAP.get(timeframe, TimeFrame.Day)` silently substituted daily
bars for any unsupported value. Because TF_MAP has never contained "5Min",
`system.bar_timeframe: "5Min"` drove daily-bar decisions from the first commit
onward with no warning. Substituting a frequency the caller did not ask for
changes the strategy, so an unsupported value must now raise.

Mocks and static inspection only. No AlpacaClient, no MarketData client, no
network call, no order.
"""
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import yaml
from alpaca.data.timeframe import TimeFrame, TimeFrameUnit

from core.market_data import TF_MAP, MarketData, resolve_timeframe


REPO_ROOT = Path(__file__).resolve().parent.parent
SETTINGS = REPO_ROOT / "config" / "settings.yaml"


def _same_timeframe(a: TimeFrame, b: TimeFrame) -> bool:
    """
    Structural comparison.

    alpaca-py's TimeFrame does not implement __eq__ and `TimeFrame.Day`
    returns a fresh instance on each access, so `==` and `is` both fail on
    two objects representing the same frequency. Compare the fields instead.
    """
    return (
        a.amount_value == b.amount_value
        and a.unit_value == b.unit_value
        and a.value == b.value
    )


# ---------------------------------------------------------------------------
# Supported resolution
# ---------------------------------------------------------------------------

class TestSupportedTimeframes:

    def test_1day_resolves_to_day(self):
        tf = resolve_timeframe("1Day")
        assert _same_timeframe(tf, TimeFrame.Day)
        assert tf.unit_value == TimeFrameUnit.Day
        assert tf.amount_value == 1

    @pytest.mark.parametrize("alias", ["1Day", "1day", "day", "Day"])
    def test_day_aliases_preserved(self, alias):
        assert _same_timeframe(resolve_timeframe(alias), TimeFrame.Day)

    @pytest.mark.parametrize("alias", ["1Hour", "1hour", "hour", "Hour"])
    def test_hour_aliases_preserved(self, alias):
        assert _same_timeframe(resolve_timeframe(alias), TimeFrame.Hour)

    @pytest.mark.parametrize("alias", ["1Min", "1min", "min", "Min"])
    def test_minute_aliases_preserved(self, alias):
        assert _same_timeframe(resolve_timeframe(alias), TimeFrame.Minute)

    def test_no_supported_alias_was_dropped(self):
        """Support must not narrow: every TF_MAP key still resolves."""
        assert len(TF_MAP) == 12, "TF_MAP membership changed unexpectedly"
        for key, expected in TF_MAP.items():
            assert _same_timeframe(resolve_timeframe(key), expected), key

    def test_five_minute_support_was_not_added(self):
        """This operation deliberately did NOT add real 5-minute support."""
        assert "5Min" not in TF_MAP


# ---------------------------------------------------------------------------
# Fail-closed resolution
# ---------------------------------------------------------------------------

class TestUnsupportedTimeframesFailClosed:

    def test_5min_raises(self):
        """The exact value that silently fell back to daily for the repo's life."""
        with pytest.raises(ValueError, match="Unsupported timeframe"):
            resolve_timeframe("5Min")

    def test_typo_raises(self):
        with pytest.raises(ValueError, match="Unsupported timeframe"):
            resolve_timeframe("1Dya")

    @pytest.mark.parametrize(
        "bad", ["5Min", "5min", "15Min", "1Week", "1Dya", "daily", "", "DAY", "1D"]
    )
    def test_unsupported_values_raise(self, bad):
        with pytest.raises(ValueError):
            resolve_timeframe(bad)

    def test_error_names_the_value_and_the_supported_set(self):
        with pytest.raises(ValueError) as exc:
            resolve_timeframe("5Min")
        msg = str(exc.value)
        assert "'5Min'" in msg, "error must name the offending value"
        assert "1Day" in msg and "1Min" in msg, "error must list supported values"
        assert "Refusing to substitute" in msg

    def test_never_silently_substitutes(self):
        """No unsupported value may return a TimeFrame instead of raising."""
        for bad in ("5Min", "15Min", "1Week", "nonsense"):
            with pytest.raises(ValueError):
                resolve_timeframe(bad)


# ---------------------------------------------------------------------------
# Refusal happens before any client work
# ---------------------------------------------------------------------------

class TestRefusalPrecedesAnyRequest:
    """
    The guard must fire before the rate limiter, the cache, and the request.
    A MagicMock client records every attribute touch, so "not called" is a
    real assertion rather than an absence of network traffic.
    """

    @staticmethod
    def _market_data(tmp_path):
        client = MagicMock()
        client._api_key = "PKTESTPAPERKEY000000"
        client._secret_key = "TESTSECRETNOTREAL000"
        md = MarketData(client, config={}, logger=MagicMock(),
                        cache_dir=str(tmp_path / "cache"))
        client.reset_mock()
        return md, client

    def test_get_latest_bars_refuses_before_any_client_call(self, tmp_path):
        md, client = self._market_data(tmp_path)

        with pytest.raises(ValueError, match="Unsupported timeframe"):
            md.get_latest_bars("SPY", 100, "5Min")

        assert not client._rate_limit.called, "rate limiter ran before the guard"
        assert not client._with_retry.called, "a market-data request was attempted"

    def test_get_historical_bars_refuses_before_any_client_call(self, tmp_path):
        md, client = self._market_data(tmp_path)
        md._load_cache = MagicMock(name="_load_cache")

        with pytest.raises(ValueError, match="Unsupported timeframe"):
            md.get_historical_bars("SPY", "5Min", "2024-01-01", "2024-06-01")

        assert not client._rate_limit.called, "rate limiter ran before the guard"
        assert not client._with_retry.called, "a market-data request was attempted"
        assert not md._load_cache.called, "cache was read before the guard"

    def test_supported_timeframe_still_reaches_the_client(self, tmp_path):
        """Positive control: the guard does not block supported values."""
        md, client = self._market_data(tmp_path)
        client._with_retry.side_effect = RuntimeError("stop-after-guard")

        with pytest.raises(RuntimeError, match="stop-after-guard"):
            md.get_latest_bars("SPY", 100, "1Day")

        assert client._rate_limit.called
        assert client._with_retry.called


# ---------------------------------------------------------------------------
# Configured strategy timeframe
# ---------------------------------------------------------------------------

class TestConfiguredTimeframeIsDaily:

    @staticmethod
    def _settings():
        return yaml.safe_load(SETTINGS.read_text(encoding="utf-8"))

    def test_config_bar_timeframe_is_1day(self):
        assert self._settings()["system"]["bar_timeframe"] == "1Day"

    def test_config_bar_timeframe_resolves_to_daily(self):
        """The runtime path that reads config must resolve to daily bars."""
        tf = resolve_timeframe(self._settings()["system"]["bar_timeframe"])
        assert _same_timeframe(tf, TimeFrame.Day)

    def test_config_bar_timeframe_is_supported(self):
        """Regression guard: an unsupported value would now break startup."""
        assert self._settings()["system"]["bar_timeframe"] in TF_MAP

    def test_orchestrator_reads_the_configured_timeframe(self):
        from core.orchestrator import Orchestrator
        orc = Orchestrator(
            config=self._settings(), logger_instance=MagicMock(), session_id="t"
        )
        assert orc._bar_timeframe == "1Day"
        assert _same_timeframe(resolve_timeframe(orc._bar_timeframe), TimeFrame.Day)


# ---------------------------------------------------------------------------
# Training / backtest paths remain daily (static source assertions)
# ---------------------------------------------------------------------------

class TestTrainingAndBacktestRemainDaily:
    """
    All training and backtest fetches omit the timeframe argument and so take
    get_latest_bars' "1Day" default. These are static source assertions: they
    fail if someone later threads a non-daily timeframe into these paths
    without revisiting the daily feature windows and sqrt(252) annualization.
    """

    @staticmethod
    def _orchestrator_source():
        import inspect
        from core import orchestrator
        return inspect.getsource(orchestrator)

    def test_get_latest_bars_default_is_daily(self):
        import inspect
        sig = inspect.signature(MarketData.get_latest_bars)
        assert sig.parameters["timeframe"].default == "1Day"

    @pytest.mark.parametrize(
        "call",
        [
            "bars = self.market_data.get_latest_bars(self._primary, 2000)",
            "bars = self.market_data.get_latest_bars(sym, 2000)",
        ],
    )
    def test_training_and_backtest_calls_omit_timeframe(self, call):
        assert call in self._orchestrator_source(), (
            "a training/backtest fetch changed shape — confirm it is still daily"
        )

    def test_stress_test_still_hardcodes_1day(self):
        assert '[sym], "1Day",' in self._orchestrator_source()

    def test_crypto_path_still_hardcodes_1day(self):
        assert 'get_latest_bars(symbol, 60, "1Day")' in self._orchestrator_source()

    def test_performance_annualization_untouched(self):
        from core import performance
        assert performance.TRADING_DAYS == 252
