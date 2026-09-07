"""
tests/test_market_data_window.py

`get_latest_bars(symbol, n, timeframe)` must return the MOST RECENT n bars,
never the oldest n after `start`.

Background (measured, not hypothesised). The request was built as::

    calendar_days = n * 2
    start         = utcnow() - calendar_days
    limit         = n + 50          # <-- the defect

Alpaca returns bars ASCENDING from `start` and applies `limit` by keeping the
OLDEST matching bars. The buffered window holds ~1.38*n stock bars
(2n * 252/365) and ~2n crypto bars, both larger than n + 50, so the response
stopped early and the recent tail was never requested. The later `.iloc[-n:]`
trim then selected the last n rows of an already-displaced frame -- a correct
slice of the wrong window.

Empirically, on 2026-09-07 with Alpaca holding SPY daily data through
2026-09-04:

    get_latest_bars("SPY", 2000, "1Day") -> 2016-03-16 .. 2024-02-26  (923d old)
    get_latest_bars("SPY", 1500, "1Day") -> 2018-08-31 .. 2024-08-19  (749d old)

The fix removes the finite `limit` from both request branches. `start` still
bounds the payload; `.iloc[-n:]` still selects the most recent n.

Fabricated responses and static inspection only. No AlpacaClient, no network
call, no order, no model, no cache write.
"""
import inspect
from typing import Optional
from unittest.mock import MagicMock

import pandas as pd
import pytest

from core.market_data import MarketData


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

class _FakeBarsResponse:
    """Stands in for an alpaca-py BarSet: only `.df` is consumed."""

    def __init__(self, df: pd.DataFrame) -> None:
        self.df = df


def _ascending_bars(rows: int, symbol: str = "SPY", freq: str = "B",
                    start: str = "2016-01-04", multiindex: bool = True) -> pd.DataFrame:
    """
    Build an ascending OHLCV frame whose close price equals its row ordinal.

    Encoding the ordinal in `close` is what makes "which slice was returned"
    directly assertable: the newest n rows of an m-row frame must have closes
    m-n .. m-1. A test that only checked row COUNT would have passed against
    the buggy implementation, which also returned exactly n rows.
    """
    idx = pd.date_range(start, periods=rows, freq=freq, tz="UTC")
    ordinal = pd.Series(range(rows), dtype="float64")
    df = pd.DataFrame(
        {
            "open": ordinal.values + 0.5,
            "high": ordinal.values + 1.0,
            "low": ordinal.values + 0.25,
            "close": ordinal.values,
            "volume": (ordinal.values + 1) * 1000.0,
        },
        index=idx,
    )
    # close must stay > 0: _validate_data rejects non-positive closes.
    df["close"] = df["close"] + 1.0
    df["open"] = df["open"] + 1.0
    df["low"] = df["low"] + 1.0
    df["high"] = df["high"] + 1.0
    if multiindex:
        df.index = pd.MultiIndex.from_arrays(
            [[symbol] * rows, idx], names=["symbol", "timestamp"]
        )
    return df


def _market_data(tmp_path, response_df: Optional[pd.DataFrame] = None):
    """
    A MarketData wired to a MagicMock client that returns *response_df*.

    Returns (md, client, captured) where `captured` accumulates the request
    objects actually handed to the client, so request construction can be
    asserted on the real object rather than on source text.
    """
    client = MagicMock()
    client._api_key = "PKTESTPAPERKEY000000"
    client._secret_key = "TESTSECRETNOTREAL000"

    captured: list = []

    def _with_retry(fn, req, *a, **kw):
        captured.append(req)
        return _FakeBarsResponse(
            response_df if response_df is not None else pd.DataFrame()
        )

    client._with_retry.side_effect = _with_retry
    md = MarketData(client, config={}, logger=MagicMock(),
                    cache_dir=str(tmp_path / "cache"))
    return md, client, captured


def _closes(df: pd.DataFrame) -> list:
    return [round(c, 6) for c in df["close"].tolist()]


# ---------------------------------------------------------------------------
# 1 + 2. Request construction sends no truncating limit
# ---------------------------------------------------------------------------

class TestRequestCarriesNoTruncatingLimit:
    """
    Asserted on the request OBJECT handed to the client, not on source text,
    so the guarantee survives a refactor that keeps the defect but moves it.
    """

    def test_stock_request_has_no_finite_limit(self, tmp_path):
        md, _client, captured = _market_data(tmp_path, _ascending_bars(300))
        md.get_latest_bars("SPY", 200, "1Day")

        assert len(captured) == 1
        req = captured[0]
        limit = getattr(req, "limit", None)
        assert limit is None, (
            f"StockBarsRequest carries limit={limit!r}; any finite limit keeps "
            f"the OLDEST bars and truncates the recent tail"
        )

    def test_crypto_request_has_no_finite_limit(self, tmp_path):
        md, _client, captured = _market_data(tmp_path, _ascending_bars(300, "BTC/USD"))
        md.get_latest_bars("BTC/USD", 200, "1Day")

        assert len(captured) == 1
        req = captured[0]
        limit = getattr(req, "limit", None)
        assert limit is None, (
            f"CryptoBarsRequest carries limit={limit!r}; crypto is worse than "
            f"stock here because 2n calendar days yields ~2n bars"
        )

    def test_crypto_branch_was_actually_taken(self, tmp_path):
        """Positive control: the crypto assertion above is not vacuous."""
        md, _client, captured = _market_data(tmp_path, _ascending_bars(300, "BTC/USD"))
        md.get_latest_bars("BTC/USD", 200, "1Day")
        assert type(captured[0]).__name__ == "CryptoBarsRequest"

    def test_stock_branch_was_actually_taken(self, tmp_path):
        md, _client, captured = _market_data(tmp_path, _ascending_bars(300))
        md.get_latest_bars("SPY", 200, "1Day")
        assert type(captured[0]).__name__ == "StockBarsRequest"

    @pytest.mark.parametrize("n", [5, 60, 200, 1500, 2000])
    def test_no_limit_at_any_n(self, tmp_path, n):
        """
        The old defect only bit for n > ~131 (stocks). Pin every n so a
        reintroduced limit cannot hide behind a small-n test.
        """
        md, _client, captured = _market_data(tmp_path, _ascending_bars(n + 10))
        md.get_latest_bars("SPY", n, "1Day")
        assert getattr(captured[0], "limit", None) is None, f"limit present at n={n}"

    def test_start_window_still_bounded(self, tmp_path):
        """Removing limit must not turn this into an unbounded full-history pull."""
        md, _client, captured = _market_data(tmp_path, _ascending_bars(300))
        md.get_latest_bars("SPY", 200, "1Day")
        assert getattr(captured[0], "start", None) is not None, (
            "start must still bound the payload"
        )

    def test_start_window_arithmetic_unchanged(self, tmp_path):
        """
        calendar_days = n * 2 was deliberately NOT changed by this fix; the
        smallest correction was removing the limit alone.
        """
        src = inspect.getsource(MarketData.get_latest_bars)
        assert "calendar_days = n * 2" in src

    def test_no_end_parameter_was_introduced(self, tmp_path):
        """
        Adding `end` does not fix this (Alpaca still truncates the tail) and
        would pin the window to a clock the caller does not control.
        """
        md, _client, captured = _market_data(tmp_path, _ascending_bars(300))
        md.get_latest_bars("SPY", 200, "1Day")
        assert getattr(captured[0], "end", None) is None


# ---------------------------------------------------------------------------
# 3-9. Returned window is the RECENT tail
# ---------------------------------------------------------------------------

class TestReturnedWindowIsMostRecent:

    def test_returns_exactly_the_final_n_rows(self, tmp_path):
        md, _client, _cap = _market_data(tmp_path, _ascending_bars(300))
        out = md.get_latest_bars("SPY", 100, "1Day")

        assert len(out) == 100
        # ordinals 200..299 -> closes 201..300
        assert _closes(out) == [float(i) for i in range(201, 301)]

    def test_stock_2685_rows_n2000_returns_the_newest_2000(self, tmp_path):
        """
        The measured production shape: Alpaca had ~2685 SPY daily bars from
        2016-01-04, the old code requested limit=2050 and returned bars
        2016-03-16..2024-02-26. The newest 2000 is the only correct answer.
        """
        raw = _ascending_bars(2685)
        md, _client, _cap = _market_data(tmp_path, raw)
        out = md.get_latest_bars("SPY", 2000, "1Day")

        assert len(out) == 2000
        raw_ts = raw.index.get_level_values("timestamp")
        assert out.index[-1] == raw_ts[-1], "window must end on the newest raw bar"
        assert out.index[0] == raw_ts[685], "window must start 685 bars in"
        # The old implementation would have ended at raw ordinal 2049.
        assert _closes(out)[-1] == 2685.0
        assert _closes(out)[0] == 686.0
        assert 2050.0 not in (_closes(out)[-1],), "old truncated tail was returned"

    def test_crypto_more_rows_than_n_behaves_identically(self, tmp_path):
        raw = _ascending_bars(4000, "BTC/USD", freq="D")
        md, _client, _cap = _market_data(tmp_path, raw)
        out = md.get_latest_bars("BTC/USD", 2000, "1Day")

        assert len(out) == 2000
        raw_ts = raw.index.get_level_values("timestamp")
        assert out.index[-1] == raw_ts[-1]
        assert out.index[0] == raw_ts[2000]
        assert _closes(out)[-1] == 4000.0

    @pytest.mark.parametrize("n", [5, 60, 300, 1500, 2000])
    def test_final_n_at_each_call_site_n(self, tmp_path, n):
        """
        Every n used by a real call site: 5/60 (were already safe), 1500 (live
        inference), 2000 (training, backtest, compare).
        """
        total = n + 700
        raw = _ascending_bars(total)
        md, _client, _cap = _market_data(tmp_path, raw)
        out = md.get_latest_bars("SPY", n, "1Day")

        assert len(out) == n
        raw_ts = raw.index.get_level_values("timestamp")
        assert out.index[-1] == raw_ts[-1], f"n={n} did not end on the newest bar"
        assert out.index[0] == raw_ts[total - n], f"n={n} started at the wrong bar"
        assert _closes(out)[-1] == float(total)

    def test_n5_control(self, tmp_path):
        """n=5 was never truncated; it must stay correct after the fix."""
        md, _client, _cap = _market_data(tmp_path, _ascending_bars(8))
        out = md.get_latest_bars("SPY", 5, "1Day")
        assert _closes(out) == [4.0, 5.0, 6.0, 7.0, 8.0]

    def test_n60_control(self, tmp_path):
        md, _client, _cap = _market_data(tmp_path, _ascending_bars(90))
        out = md.get_latest_bars("SPY", 60, "1Day")
        assert len(out) == 60
        assert _closes(out)[-1] == 90.0
        assert _closes(out)[0] == 31.0


# ---------------------------------------------------------------------------
# 10. Fewer rows than requested
# ---------------------------------------------------------------------------

class TestInsufficientData:

    def test_fewer_than_n_returns_all_available(self, tmp_path):
        md, _client, _cap = _market_data(tmp_path, _ascending_bars(40))
        out = md.get_latest_bars("SPY", 2000, "1Day")
        assert len(out) == 40, "must return what exists"
        assert _closes(out)[0] == 1.0 and _closes(out)[-1] == 40.0

    def test_no_data_is_invented_to_reach_n(self, tmp_path):
        md, _client, _cap = _market_data(tmp_path, _ascending_bars(40))
        out = md.get_latest_bars("SPY", 2000, "1Day")
        assert not out.isna().any().any(), "padding rows were synthesised"

    def test_exactly_n_rows_returns_all(self, tmp_path):
        md, _client, _cap = _market_data(tmp_path, _ascending_bars(100))
        out = md.get_latest_bars("SPY", 100, "1Day")
        assert len(out) == 100
        assert _closes(out)[0] == 1.0

    def test_empty_response_returns_empty_frame(self, tmp_path):
        md, _client, _cap = _market_data(tmp_path, pd.DataFrame())
        out = md.get_latest_bars("SPY", 100, "1Day")
        assert out.empty
        assert md._logger.warning.called


# ---------------------------------------------------------------------------
# 11 + 12. Ordering and validation unchanged
# ---------------------------------------------------------------------------

class TestOrderingAndValidationUnchanged:

    def test_result_is_monotonic_ascending(self, tmp_path):
        md, _client, _cap = _market_data(tmp_path, _ascending_bars(500))
        out = md.get_latest_bars("SPY", 300, "1Day")
        assert out.index.is_monotonic_increasing

    def test_shuffled_response_is_sorted_before_slicing(self, tmp_path):
        """
        The slice is positional, so ordering must be established first or the
        "last n rows" would be an arbitrary n.
        """
        raw = _ascending_bars(500)
        shuffled = raw.sample(frac=1.0, random_state=7)
        md, _client, _cap = _market_data(tmp_path, shuffled)
        out = md.get_latest_bars("SPY", 300, "1Day")

        assert out.index.is_monotonic_increasing
        assert _closes(out)[-1] == 500.0, "newest bar lost to unsorted slicing"
        assert _closes(out)[0] == 201.0

    def test_duplicate_timestamps_still_deduplicated_keep_last(self, tmp_path):
        raw = _ascending_bars(100)
        dup = pd.concat([raw, raw.iloc[[-1]]])
        md, _client, _cap = _market_data(tmp_path, dup)
        out = md.get_latest_bars("SPY", 50, "1Day")

        assert not out.index.duplicated().any()
        assert md._logger.warning.called, "duplicate warning no longer emitted"

    def test_non_positive_close_still_rejected(self, tmp_path):
        raw = _ascending_bars(100)
        raw.iloc[50, raw.columns.get_loc("close")] = -1.0
        md, _client, _cap = _market_data(tmp_path, raw)
        with pytest.raises(ValueError):
            md.get_latest_bars("SPY", 100, "1Day")

    def test_validate_data_still_called(self, tmp_path):
        md, _client, _cap = _market_data(tmp_path, _ascending_bars(200))
        md._validate_data = MagicMock(side_effect=lambda df, sym: df)
        md.get_latest_bars("SPY", 100, "1Day")
        assert md._validate_data.called, "validation was bypassed"

    def test_plain_index_response_still_parsed(self, tmp_path):
        """Non-MultiIndex responses must still work."""
        md, _client, _cap = _market_data(
            tmp_path, _ascending_bars(200, multiindex=False)
        )
        out = md.get_latest_bars("SPY", 100, "1Day")
        assert len(out) == 100
        assert _closes(out)[-1] == 200.0


# ---------------------------------------------------------------------------
# 13. Unsupported timeframe still fails before any client work
# ---------------------------------------------------------------------------

class TestTimeframeGuardStillFiresFirst:

    def test_unsupported_timeframe_refused_before_request(self, tmp_path):
        md, client, captured = _market_data(tmp_path, _ascending_bars(200))
        client.reset_mock()

        with pytest.raises(ValueError, match="Unsupported timeframe"):
            md.get_latest_bars("SPY", 2000, "5Min")

        assert not client._rate_limit.called, "rate limiter ran before the guard"
        assert not client._with_retry.called, "a request was attempted"
        assert captured == []

    def test_five_min_support_still_absent(self, tmp_path):
        from core.market_data import TF_MAP
        assert "5Min" not in TF_MAP, "this operation must not add 5Min support"

    def test_supported_timeframe_still_reaches_client(self, tmp_path):
        """Positive control for the two assertions above."""
        md, client, captured = _market_data(tmp_path, _ascending_bars(200))
        md.get_latest_bars("SPY", 100, "1Day")
        assert client._rate_limit.called and len(captured) == 1


# ---------------------------------------------------------------------------
# 14 + 15. get_historical_bars and caching untouched
# ---------------------------------------------------------------------------

class TestHistoricalAndCacheUnchanged:

    def test_get_latest_bars_reads_no_cache(self, tmp_path):
        md, _client, _cap = _market_data(tmp_path, _ascending_bars(200))
        md._load_cache = MagicMock(name="_load_cache")
        md._save_cache = MagicMock(name="_save_cache")

        md.get_latest_bars("SPY", 100, "1Day")

        assert not md._load_cache.called, "get_latest_bars read the cache"
        assert not md._save_cache.called, "get_latest_bars wrote the cache"

    def test_get_latest_bars_creates_no_cache_file(self, tmp_path):
        cache = tmp_path / "cache"
        md, _client, _cap = _market_data(tmp_path, _ascending_bars(200))
        md.get_latest_bars("SPY", 100, "1Day")
        assert list(cache.glob("*.parquet")) == [], "a cache file was written"

    def test_get_historical_bars_still_sends_start_and_end(self, tmp_path):
        """
        get_historical_bars was explicitly out of scope. It bounds its request
        with start AND end rather than a limit, so it never had this defect.
        """
        md, _client, captured = _market_data(tmp_path, _ascending_bars(200))
        md._load_cache = MagicMock(return_value=None)
        md._save_cache = MagicMock()

        md.get_historical_bars("SPY", "1Day", "2016-01-01", "2016-06-01")

        assert len(captured) == 1
        req = captured[0]
        assert getattr(req, "start", None) is not None
        assert getattr(req, "end", None) is not None
        assert getattr(req, "limit", None) is None

    def test_get_historical_bars_still_uses_cache(self, tmp_path):
        md, _client, _cap = _market_data(tmp_path, _ascending_bars(200))
        md._load_cache = MagicMock(return_value=None)
        md._save_cache = MagicMock()

        md.get_historical_bars("SPY", "1Day", "2016-01-01", "2016-06-01")

        assert md._load_cache.called, "historical cache read was removed"
        assert md._save_cache.called, "historical cache write was removed"

    def test_get_historical_bars_source_untouched(self):
        """No line of get_historical_bars changed in this operation."""
        src = inspect.getsource(MarketData.get_historical_bars)
        assert "use_cache" in src
        assert "_load_cache" in src and "_save_cache" in src
        assert "limit=" not in src


# ---------------------------------------------------------------------------
# Regression pin: the exact production shape that was measured
# ---------------------------------------------------------------------------

class TestMeasuredProductionShape:
    """
    Reconstructs the two windows observed against the live venue on
    2026-09-07 and pins that the newest bar is now reachable.
    """

    #  2016-01-04 .. 2026-09-04 is ~2685 SPY daily bars.
    def test_training_window_reaches_the_newest_bar(self, tmp_path):
        raw = _ascending_bars(2685)
        md, _client, _cap = _market_data(tmp_path, raw)
        out = md.get_latest_bars("SPY", 2000, "1Day")

        newest = raw.index.get_level_values("timestamp")[-1]
        assert out.index[-1] == newest, (
            "training window still ends short of the newest available bar "
            "(the 2024-02-26 defect)"
        )
        # Old behaviour: last row was raw ordinal 2049 (2050th bar).
        old_tail = raw.index.get_level_values("timestamp")[2049]
        assert out.index[-1] != old_tail

    def test_live_inference_window_reaches_the_newest_bar(self, tmp_path):
        raw = _ascending_bars(2685)
        md, _client, _cap = _market_data(tmp_path, raw)
        out = md.get_latest_bars("SPY", 1500, "1Day")

        newest = raw.index.get_level_values("timestamp")[-1]
        assert out.index[-1] == newest, (
            "live inference window still ends short of the newest bar "
            "(the 2024-08-19 defect)"
        )
        old_tail = raw.index.get_level_values("timestamp")[1549]
        assert out.index[-1] != old_tail

    def test_windows_differ_at_the_start_not_the_end(self, tmp_path):
        """
        The invariant that distinguishes fixed from broken: changing n must
        move only the START of the window.
        """
        raw = _ascending_bars(2685)
        md, _client, _cap = _market_data(tmp_path, raw)

        w2000 = md.get_latest_bars("SPY", 2000, "1Day")
        w1500 = md.get_latest_bars("SPY", 1500, "1Day")
        w5 = md.get_latest_bars("SPY", 5, "1Day")

        assert w2000.index[-1] == w1500.index[-1] == w5.index[-1], (
            "windows of different n ended on different bars"
        )
        assert w2000.index[0] < w1500.index[0] < w5.index[0], (
            "larger n must reach further back, not further forward"
        )


# ---------------------------------------------------------------------------
# Venue-semantics regression: the behavioural guarantee
# ---------------------------------------------------------------------------

class _VenueClient:
    """
    A fake that emulates the VENUE, not just the SDK.

    Alpaca filters to bars at/after `start`, returns them ASCENDING, then
    applies `limit` by keeping the OLDEST matching rows. Reproducing all three
    behaviours is what lets these tests fail with *stale tail* evidence rather
    than merely detecting that a `limit` kwarg exists. A fake that ignores
    `limit` would pass against the defective implementation; a fake that
    ignores `start` would wrongly condemn small n, which was never affected.
    """

    def __init__(self, full: pd.DataFrame) -> None:
        self._full = full
        self._api_key = "PKTESTPAPERKEY000000"
        self._secret_key = "TESTSECRETNOTREAL000"
        # get_latest_bars passes self._client._data_client.get_stock_bars as
        # the callable; the fake never invokes it, but it must be reachable.
        self._data_client = MagicMock()
        self.requests: list = []

    def _rate_limit(self):
        return None

    def _with_retry(self, fn, req, *a, **kw):
        self.requests.append(req)
        served = self._full
        start = getattr(req, "start", None)
        if start is not None:
            ts = pd.Timestamp(str(start), tz="UTC")
            served = served[served.index.get_level_values("timestamp") >= ts]
        limit = getattr(req, "limit", None)
        if limit is not None:
            served = served.iloc[:limit]
        return _FakeBarsResponse(served.copy())


#  Alpaca's SPY daily history is ~2685 bars deep.
_VENUE_ROWS = 2685


def _venue_market_data(tmp_path, rows: int = _VENUE_ROWS, symbol: str = "SPY",
                       freq: str = "B"):
    """MarketData backed by a venue-faithful fake ending on 'today'."""
    idx = pd.date_range(end=pd.Timestamp.utcnow().normalize(), periods=rows,
                        freq=freq, tz="UTC")
    ordinal = pd.Series(range(rows), dtype="float64") + 1.0
    full = pd.DataFrame(
        {
            "open": ordinal.values,
            "high": ordinal.values + 1.0,
            "low": ordinal.values - 0.5,
            "close": ordinal.values,
            "volume": ordinal.values * 1000.0,
        },
        index=idx,
    )
    full.index = pd.MultiIndex.from_arrays(
        [[symbol] * rows, idx], names=["symbol", "timestamp"]
    )
    client = _VenueClient(full)
    md = MarketData(client, config={}, logger=MagicMock(),
                    cache_dir=str(tmp_path / "cache"))
    return md, client, full


class TestVenueSemantics:
    """
    Against a venue-faithful fake, every window must end on the newest bar the
    venue holds. Run against the pre-fix `limit=n + 50` implementation these
    fail reporting a ~2-year-stale tail, which is the defect Step 24C measured
    in production (n=2000 -> 2024-02-26, n=1500 -> 2024-08-19).
    """

    def test_training_window_n2000_ends_on_newest_venue_bar(self, tmp_path):
        md, _client, full = _venue_market_data(tmp_path)
        out = md.get_latest_bars("SPY", 2000, "1Day")
        newest = full.index.get_level_values("timestamp")[-1]

        assert out.index[-1] == newest, (
            f"STALE TAIL: training window ends {out.index[-1].date()} but the "
            f"venue's newest bar is {newest.date()} "
            f"({(newest - out.index[-1]).days} days short)"
        )
        assert len(out) == 2000

    def test_live_inference_window_n1500_ends_on_newest_venue_bar(self, tmp_path):
        md, _client, full = _venue_market_data(tmp_path)
        out = md.get_latest_bars("SPY", 1500, "1Day")
        newest = full.index.get_level_values("timestamp")[-1]

        assert out.index[-1] == newest, (
            f"STALE TAIL: live inference window ends {out.index[-1].date()}, "
            f"venue newest is {newest.date()}"
        )
        assert len(out) == 1500

    def test_all_n_share_the_same_newest_bar(self, tmp_path):
        """
        The invariant that separates fixed from broken: n changes the START of
        the window only.
        """
        md, _client, full = _venue_market_data(tmp_path)
        newest = full.index.get_level_values("timestamp")[-1]

        ends = {n: md.get_latest_bars("SPY", n, "1Day").index[-1]
                for n in (5, 60, 300, 1500, 2000)}

        assert set(ends.values()) == {newest}, (
            "windows of different n ended on different bars: "
            + ", ".join(f"n={n} -> {ts.date()}" for n, ts in ends.items())
        )

    def test_larger_n_reaches_further_back(self, tmp_path):
        md, _client, _full = _venue_market_data(tmp_path)
        starts = [md.get_latest_bars("SPY", n, "1Day").index[0]
                  for n in (5, 60, 300, 1500, 2000)]
        assert starts == sorted(starts, reverse=True), (
            f"start timestamps not monotonically earlier as n grows: {starts}"
        )

    def test_small_n_was_never_affected(self, tmp_path):
        """
        Positive control. n=5 was correct BEFORE the fix too (its 10-day start
        window holds fewer bars than the old limit allowed), so this test
        passing against the old code is the expected result and proves the
        fake is not simply failing everything.
        """
        md, _client, full = _venue_market_data(tmp_path)
        out = md.get_latest_bars("SPY", 5, "1Day")
        assert out.index[-1] == full.index.get_level_values("timestamp")[-1]
        assert len(out) == 5

    def test_crypto_window_ends_on_newest_venue_bar(self, tmp_path):
        """Crypto trades 7 days/week, so the old limit discarded ~half."""
        md, _client, full = _venue_market_data(
            tmp_path, rows=4000, symbol="BTC/USD", freq="D"
        )
        out = md.get_latest_bars("BTC/USD", 2000, "1Day")
        newest = full.index.get_level_values("timestamp")[-1]

        assert out.index[-1] == newest, (
            f"STALE TAIL (crypto): ends {out.index[-1].date()}, "
            f"venue newest {newest.date()}"
        )
        assert len(out) == 2000

    def test_venue_fake_honours_limit(self, tmp_path):
        """
        Meta-control: prove the fake would actually expose a limit. Without
        this, a fake that silently ignored `limit` would make every test above
        vacuous against the defective implementation.
        """
        md, client, full = _venue_market_data(tmp_path)
        md.get_latest_bars("SPY", 2000, "1Day")
        req = client.requests[0]

        # Re-serve the same request with a limit forced on, and confirm the
        # fake truncates the recent tail.
        class _Limited:
            start = req.start
            limit = 2050

        served = client._with_retry(None, _Limited()).df
        assert len(served) == 2050
        assert served.index.get_level_values("timestamp")[-1] < \
            full.index.get_level_values("timestamp")[-1], (
            "the fake does not emulate limit truncation — controls are vacuous"
        )
