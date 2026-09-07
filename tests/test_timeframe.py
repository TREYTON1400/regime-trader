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

from core.market_data import TF_MAP, MarketData, canonicalize_timeframe, resolve_timeframe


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

    def test_persisted_training_paths_request_daily_explicitly(self):
        """
        Persisted-model training now names its timeframe rather than relying
        on get_latest_bars' "1Day" default, so one value supplies both the
        data request and the artifact provenance. Previously these calls
        omitted the argument; this asserts the stronger invariant.
        """
        from core.orchestrator import TRAINING_TIMEFRAME
        assert TRAINING_TIMEFRAME == "1Day"

        src = self._orchestrator_source()
        assert "bars = self.market_data.get_latest_bars(self._primary, 2000)" not in src, (
            "a persisted training path reverted to the implicit default"
        )
        assert src.count("training_symbol, 2000, TRAINING_TIMEFRAME") == 3, (
            "expected all three persisted training paths to request "
            "TRAINING_TIMEFRAME explicitly"
        )

    def test_backtest_fetches_still_use_the_daily_default(self):
        """
        run_backtest / run_compare are unchanged: they omit the timeframe and
        take the "1Day" default. Fails if a non-daily timeframe is threaded in
        without revisiting the daily feature windows and sqrt(252) annualization.
        """
        assert "bars = self.market_data.get_latest_bars(sym, 2000)" in (
            self._orchestrator_source()
        )

    def test_stress_test_still_hardcodes_1day(self):
        assert '[sym], "1Day",' in self._orchestrator_source()

    def test_crypto_path_still_hardcodes_1day(self):
        assert 'get_latest_bars(symbol, 60, "1Day")' in self._orchestrator_source()

    def test_performance_annualization_untouched(self):
        from core import performance
        assert performance.TRADING_DAYS == 252


# ---------------------------------------------------------------------------
# Canonical timeframe representation (prerequisite for model provenance)
# ---------------------------------------------------------------------------

DAY_ALIASES = ["1Day", "1day", "day", "Day"]
HOUR_ALIASES = ["1Hour", "1hour", "hour", "Hour"]
MIN_ALIASES = ["1Min", "1min", "min", "Min"]


class TestCanonicalizeTimeframe:
    """
    One frequency must collapse to exactly one persisted string.

    TF_MAP holds 4 aliases per frequency, so raw alias strings cannot be
    compared. canonicalize_timeframe() exists so a timeframe can be stored as
    metadata (e.g. in a model artifact) and compared later without relying on
    alpaca-py TimeFrame equality, which is unsafe: TimeFrame implements no
    __eq__ and TimeFrame.Day returns a fresh instance on each access.
    """

    def test_every_tf_map_alias_canonicalizes(self):
        for alias in TF_MAP:
            assert isinstance(canonicalize_timeframe(alias), str), alias

    @pytest.mark.parametrize("alias", DAY_ALIASES)
    def test_day_aliases_canonicalize_to_1day(self, alias):
        assert canonicalize_timeframe(alias) == "1Day"

    @pytest.mark.parametrize("alias", HOUR_ALIASES)
    def test_hour_aliases_canonicalize_to_1hour(self, alias):
        assert canonicalize_timeframe(alias) == "1Hour"

    @pytest.mark.parametrize("alias", MIN_ALIASES)
    def test_minute_aliases_canonicalize_to_1min(self, alias):
        assert canonicalize_timeframe(alias) == "1Min"

    def test_exactly_three_canonical_values(self):
        assert {canonicalize_timeframe(a) for a in TF_MAP} == {"1Day", "1Hour", "1Min"}

    def test_alias_groups_cover_tf_map_exactly(self):
        """Guard against a new alias slipping in untested."""
        assert set(DAY_ALIASES + HOUR_ALIASES + MIN_ALIASES) == set(TF_MAP)

    # -- the core invariant, both directions ---------------------------------

    @pytest.mark.parametrize("group", [DAY_ALIASES, HOUR_ALIASES, MIN_ALIASES])
    def test_same_frequency_gives_same_canonical_string(self, group):
        """Aliases of one structural frequency must agree."""
        canon = {canonicalize_timeframe(a) for a in group}
        assert len(canon) == 1, f"{group} disagreed: {canon}"
        # cross-check against the structural frequency, not object equality
        structural = {
            (resolve_timeframe(a).amount_value, str(resolve_timeframe(a).unit_value))
            for a in group
        }
        assert len(structural) == 1, f"{group} are not the same frequency: {structural}"

    def test_different_frequencies_give_different_canonical_strings(self):
        canon = [
            canonicalize_timeframe(DAY_ALIASES[0]),
            canonicalize_timeframe(HOUR_ALIASES[0]),
            canonicalize_timeframe(MIN_ALIASES[0]),
        ]
        assert len(set(canon)) == 3, f"frequencies collided: {canon}"

    def test_canonical_is_stable_under_repeated_application(self):
        """canonicalize(canonicalize(x)) == canonicalize(x) — idempotent."""
        for alias in TF_MAP:
            once = canonicalize_timeframe(alias)
            assert canonicalize_timeframe(once) == once, alias

    def test_canonical_value_is_itself_a_supported_alias(self):
        """A stored canonical string must feed back through resolve_timeframe."""
        for alias in TF_MAP:
            canon = canonicalize_timeframe(alias)
            assert canon in TF_MAP
            assert _same_timeframe(resolve_timeframe(canon), resolve_timeframe(alias))

    # -- fail closed ---------------------------------------------------------

    def test_5min_raises(self):
        with pytest.raises(ValueError, match="Unsupported timeframe"):
            canonicalize_timeframe("5Min")

    def test_typo_raises(self):
        with pytest.raises(ValueError, match="Unsupported timeframe"):
            canonicalize_timeframe("1Dya")

    @pytest.mark.parametrize(
        "bad", ["5Min", "15Min", "1Week", "1Month", "1Dya", "daily", "", "DAY", "1D"]
    )
    def test_unsupported_values_raise(self, bad):
        with pytest.raises(ValueError):
            canonicalize_timeframe(bad)

    def test_no_silent_fallback_to_1day(self):
        """The plausible bad implementation returns '1Day' for anything."""
        for bad in ("5Min", "1Week", "nonsense", ""):
            try:
                got = canonicalize_timeframe(bad)
            except ValueError:
                continue
            pytest.fail(f"{bad!r} silently canonicalized to {got!r}")

    def test_raw_input_is_not_returned_unchanged(self):
        """The other plausible bad implementation is a pass-through."""
        assert canonicalize_timeframe("day") != "day"
        assert canonicalize_timeframe("Min") != "Min"

    # -- no TimeFrame object comparison ---------------------------------------

    def test_implementation_makes_no_timeframe_equality_assumption(self):
        """
        Static guard. TimeFrame has no __eq__ and TimeFrame.Day is a fresh
        object per access, so any `== TimeFrame.X` / `is TimeFrame.X` in the
        resolution path would be silently wrong.
        """
        import inspect
        import re
        from core import market_data

        src = inspect.getsource(market_data.canonicalize_timeframe)
        assert not re.search(r"(==|!=|\bis\b)\s*TimeFrame\.", src)
        assert not re.search(r"TimeFrame\.\w+\s*(==|!=)", src)

    def test_timeframe_equality_really_is_unsafe(self):
        """Documents why: this is the trap the design avoids."""
        from alpaca.data.timeframe import TimeFrame
        assert TimeFrame.Day is not TimeFrame.Day
        assert TimeFrame.__eq__ is object.__eq__


class TestCanonicalizationDidNotDisturbResolution:
    """This step must change no existing behaviour."""

    def test_tf_map_still_exactly_twelve_aliases(self):
        assert len(TF_MAP) == 12
        assert set(TF_MAP) == set(DAY_ALIASES + HOUR_ALIASES + MIN_ALIASES)
        assert "5Min" not in TF_MAP

    def test_resolve_timeframe_unchanged_for_every_alias(self):
        for alias, expected in TF_MAP.items():
            assert _same_timeframe(resolve_timeframe(alias), expected), alias

    def test_resolve_timeframe_still_fails_closed(self):
        with pytest.raises(ValueError, match="Unsupported timeframe"):
            resolve_timeframe("5Min")
