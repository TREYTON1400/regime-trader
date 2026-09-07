"""
market_data.py
Fetches historical OHLCV data and real-time quotes from Alpaca.
Handles caching, rate limits, data validation, and WebSocket streams.
"""

import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import pandas as pd

from alpaca.data.historical import StockHistoricalDataClient, CryptoHistoricalDataClient
from alpaca.data.live import StockDataStream, CryptoDataStream
from alpaca.data.requests import (
    StockBarsRequest,
    StockLatestBarRequest,
    StockLatestQuoteRequest,
    StockSnapshotRequest,
    CryptoBarsRequest,
    CryptoLatestBarRequest,
    CryptoLatestQuoteRequest,
)
from alpaca.data.timeframe import TimeFrame

from core.alpaca_client import AlpacaClient


# ---------------------------------------------------------------------------
# Timeframe mapping
# ---------------------------------------------------------------------------

TF_MAP: Dict[str, TimeFrame] = {
    "1Day":  TimeFrame.Day,
    "1day":  TimeFrame.Day,
    "day":   TimeFrame.Day,
    "Day":   TimeFrame.Day,
    "1Hour": TimeFrame.Hour,
    "1hour": TimeFrame.Hour,
    "hour":  TimeFrame.Hour,
    "Hour":  TimeFrame.Hour,
    "1Min":  TimeFrame.Minute,
    "1min":  TimeFrame.Minute,
    "min":   TimeFrame.Minute,
    "Min":   TimeFrame.Minute,
}


def resolve_timeframe(timeframe: str) -> TimeFrame:
    """
    Map a timeframe string to an Alpaca TimeFrame, failing closed.

    Resolution is deliberately strict. A silent `TF_MAP.get(timeframe,
    TimeFrame.Day)` fallback previously let an unsupported value resolve to
    daily bars with no warning, which is how `system.bar_timeframe: "5Min"` --
    a value TF_MAP has never contained -- silently drove daily-bar decisions.
    Substituting a different frequency than the caller asked for changes the
    strategy, so an unsupported value must stop the request instead.

    Args:
        timeframe: Timeframe string, e.g. "1Day". See TF_MAP for aliases.

    Returns:
        The mapped alpaca-py TimeFrame.

    Raises:
        ValueError: *timeframe* is not a supported value. Raised before any
            cache read, rate-limit call, or market-data request is made.
    """
    try:
        return TF_MAP[timeframe]
    except KeyError:
        raise ValueError(
            f"Unsupported timeframe {timeframe!r}. Supported values: "
            f"{', '.join(sorted(TF_MAP))}. Refusing to substitute a different "
            f"frequency — set system.bar_timeframe (or the caller's timeframe "
            f"argument) to a supported value."
        ) from None


def canonicalize_timeframe(timeframe: str) -> str:
    """
    Return the canonical string form of a supported timeframe.

    TF_MAP holds several aliases per frequency ("1Day", "1day", "day", "Day"),
    so raw alias strings cannot be compared for equality. This collapses every
    alias of one frequency to a single stable string suitable for persisting
    as metadata and comparing later:

        "1Day" / "1day" / "day" / "Day"      -> "1Day"
        "1Hour" / "1hour" / "hour" / "Hour"  -> "1Hour"
        "1Min" / "1min" / "min" / "Min"      -> "1Min"

    The form is derived from the resolved TimeFrame's own amount and unit
    rather than from a second alias table, so there is exactly one definition
    of which values are supported (TF_MAP, via resolve_timeframe) and no
    parallel map to drift. Note this deliberately compares nothing: alpaca-py's
    TimeFrame implements no __eq__ and TimeFrame.Day returns a fresh instance
    on each access, so `==` and `is` are both unsafe on those objects.

    The return value is METADATA — a plain string. It is not a TimeFrame and
    must not be used where a TimeFrame is expected; pass it back through
    resolve_timeframe() for that.

    Args:
        timeframe: Any supported timeframe alias. See TF_MAP.

    Returns:
        The canonical alias string, itself a valid TF_MAP key.

    Raises:
        ValueError: *timeframe* is not supported. Propagated unchanged from
            resolve_timeframe — there is no silent fallback.
    """
    tf = resolve_timeframe(timeframe)
    return f"{tf.amount_value}{tf.unit_value.value}"


# ---------------------------------------------------------------------------
# Public data types
# ---------------------------------------------------------------------------

@dataclass
class Quote:
    symbol: str
    bid: float
    ask: float
    mid: float
    spread: float
    spread_pct: float
    timestamp: datetime


@dataclass
class Snapshot:
    symbol: str
    latest_bar: pd.Series
    latest_quote: Quote
    daily_change_pct: float
    prev_close: float


# ---------------------------------------------------------------------------
# MarketData
# ---------------------------------------------------------------------------

class MarketData:
    """
    Provides clean OHLCV data for all symbols.
    Caches to parquet to avoid redundant API calls.
    Validates data for gaps, outliers, and staleness.

    Cache files are stored as <cache_dir>/<symbol>_<timeframe>.parquet.
    On each historical fetch the cache is checked first; only missing bars
    are fetched from the API and appended to the cache file.
    """

    def __init__(
        self,
        client: AlpacaClient,
        config: dict = None,
        logger: Any = None,
        cache_dir: str = "data/",
    ) -> None:
        """
        Initialize with an authenticated AlpacaClient.

        Args:
            client:    AlpacaClient instance (provides _api_key, _secret_key,
                       _data_client, _with_retry, _rate_limit).
            config:    Optional full config dict (or broker sub-dict).  Used
                       for future broker-level settings.  Pass None to use
                       all defaults.
            logger:    Optional logger instance.  Falls back to stdlib logger.
            cache_dir: Directory for parquet cache files.
        """
        self._client: AlpacaClient = client
        self._logger: logging.Logger = (
            logger if logger is not None else logging.getLogger(__name__)
        )

        # Accept full config or broker sub-dict
        bc: dict = (config or {}).get("broker", config or {})
        _ = bc  # reserved for future broker-level settings

        self._cache_dir: Path = Path(cache_dir)
        self._cache_dir.mkdir(parents=True, exist_ok=True)

        # Crypto historical client (no auth required for public market data)
        self._crypto_data_client = CryptoHistoricalDataClient(
            api_key=self._client._api_key,
            secret_key=self._client._secret_key,
        )

        # WebSocket state
        self._bar_stream: Optional[StockDataStream] = None
        self._quote_stream: Optional[StockDataStream] = None
        self._crypto_stream: Optional[CryptoDataStream] = None
        self._bar_thread: Optional[threading.Thread] = None
        self._quote_thread: Optional[threading.Thread] = None
        self._crypto_thread: Optional[threading.Thread] = None

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _is_crypto(symbol: str) -> bool:
        return "/" in symbol

    # ------------------------------------------------------------------
    # Historical data
    # ------------------------------------------------------------------

    def get_latest_bars(
        self,
        symbol: str,
        n: int = 300,
        timeframe: str = "1Day",
    ) -> pd.DataFrame:
        """
        Return the *n* most recent bars for *symbol*.

        The window ends on the latest bar the venue has available; only the
        start of the window moves with *n*. If fewer than *n* bars exist in the
        buffered search window, every available bar is returned -- no data is
        synthesised to reach *n*.

        Args:
            symbol:    Ticker symbol.
            n:         Maximum number of bars to return (the most recent ones).
            timeframe: Alpaca timeframe string (default "1Day").

        Returns:
            DataFrame with DatetimeIndex and lowercase OHLCV columns, holding
            at most *n* rows and ending on the most recent available bar.

        Raises:
            ValueError: *timeframe* is unsupported (before any client work).
        """
        tf = resolve_timeframe(timeframe)

        # Generous calendar buffer: crypto trades 24/7, stocks need ~40% for weekends/holidays
        calendar_days = n * 2
        start_dt = datetime.utcnow() - timedelta(days=calendar_days)
        start_str = start_dt.strftime("%Y-%m-%d")

        # No `limit` is sent, deliberately. Alpaca returns bars ASCENDING from
        # `start` and applies `limit` by keeping the OLDEST matching bars, so a
        # finite limit truncates the recent tail before it can ever be seen
        # here. The previous `limit=n + 50` was smaller than the number of bars
        # inside the buffered window (~1.38*n for stocks, ~2*n for crypto),
        # which silently returned the oldest n+50 bars: get_latest_bars("SPY",
        # 2000, "1Day") ended on 2024-02-26 while Alpaca had data through
        # 2026-09-04. `start` already bounds the payload and the .iloc[-n:]
        # trim below already selects the most recent n, so re-adding a limit
        # here would only restore the defect.

        self._client._rate_limit()
        if self._is_crypto(symbol):
            req = CryptoBarsRequest(
                symbol_or_symbols=symbol,
                timeframe=tf,
                start=start_str,
            )
            raw = self._client._with_retry(
                self._crypto_data_client.get_crypto_bars, req
            )
        else:
            req = StockBarsRequest(
                symbol_or_symbols=symbol,
                timeframe=tf,
                start=start_str,
            )
            raw = self._client._with_retry(
                self._client._data_client.get_stock_bars, req
            )

        df = self._parse_bars_response(raw, symbol)

        if df.empty:
            self._logger.warning(
                "get_latest_bars: no data returned for %s (n=%d)", symbol, n
            )
            return df

        # Take last n rows
        df = df.sort_index().iloc[-n:] if len(df) >= n else df.sort_index()

        df = self._validate_data(df, symbol)
        return df

    def get_historical_bars(
        self,
        symbol: str,
        timeframe: str,
        start: str,
        end: str,
        use_cache: bool = True,
    ) -> pd.DataFrame:
        """
        Return OHLCV bars for *symbol* between *start* and *end*.

        Checks parquet cache first; fetches from the API only for the
        uncached date range, then merges and updates the cache.

        Args:
            symbol:    Ticker symbol.
            timeframe: Alpaca timeframe string.
            start:     ISO 8601 start date string (e.g. "2020-01-01").
            end:       ISO 8601 end date string.
            use_cache: Whether to read/write the parquet cache.

        Returns:
            DataFrame with DatetimeIndex and lowercase OHLCV columns.
        """
        tf = resolve_timeframe(timeframe)
        start_dt = pd.Timestamp(start, tz="UTC")
        end_dt = pd.Timestamp(end, tz="UTC")

        cached: Optional[pd.DataFrame] = None
        fetch_start = start_dt
        fetch_end = end_dt

        if use_cache:
            cached = self._load_cache(symbol, timeframe)
            if cached is not None and not cached.empty:
                cache_min = cached.index.min()
                cache_max = cached.index.max()

                # Determine missing ranges
                need_before = start_dt < cache_min
                need_after = end_dt > cache_max

                if not need_before and not need_after:
                    # Fully cached
                    mask = (cached.index >= start_dt) & (cached.index <= end_dt)
                    return self._validate_data(cached.loc[mask].copy(), symbol)

                # Only fetch the missing tail (most common case)
                if not need_before and need_after:
                    fetch_start = cache_max + timedelta(days=1)
                    fetch_end = end_dt
                # If we need data before the cache start, fetch the full range
                # and let the merge handle deduplication

        self._client._rate_limit()
        if self._is_crypto(symbol):
            req = CryptoBarsRequest(
                symbol_or_symbols=symbol,
                timeframe=tf,
                start=fetch_start.strftime("%Y-%m-%d"),
                end=fetch_end.strftime("%Y-%m-%d"),
            )
            raw = self._client._with_retry(
                self._crypto_data_client.get_crypto_bars, req
            )
        else:
            req = StockBarsRequest(
                symbol_or_symbols=symbol,
                timeframe=tf,
                start=fetch_start.strftime("%Y-%m-%d"),
                end=fetch_end.strftime("%Y-%m-%d"),
            )
            raw = self._client._with_retry(
                self._client._data_client.get_stock_bars, req
            )
        new_df = self._parse_bars_response(raw, symbol)

        # Merge with cache
        if use_cache and cached is not None and not cached.empty and not new_df.empty:
            merged = pd.concat([cached, new_df])
            merged = merged[~merged.index.duplicated(keep="last")]
            merged = merged.sort_index()
            self._save_cache(symbol, timeframe, merged)
        elif use_cache and not new_df.empty:
            self._save_cache(symbol, timeframe, new_df)
            merged = new_df
        else:
            merged = new_df if not new_df.empty else (cached if cached is not None else pd.DataFrame())

        if merged.empty:
            return merged

        mask = (merged.index >= start_dt) & (merged.index <= end_dt)
        result = merged.loc[mask].copy()
        return self._validate_data(result, symbol)

    def get_multi_historical(
        self,
        symbols: List[str],
        timeframe: str,
        start: str,
        end: str,
    ) -> Dict[str, pd.DataFrame]:
        """
        Fetch historical bars for multiple symbols in parallel.

        Args:
            symbols:   List of ticker symbols.
            timeframe: Alpaca timeframe string.
            start:     ISO 8601 start date.
            end:       ISO 8601 end date.

        Returns:
            Dict {symbol: DataFrame}.  Symbols that fail are omitted.
        """
        results: Dict[str, pd.DataFrame] = {}

        def _fetch(sym: str) -> tuple:
            return sym, self.get_historical_bars(sym, timeframe, start, end)

        with ThreadPoolExecutor(max_workers=min(8, len(symbols))) as pool:
            futures = {pool.submit(_fetch, s): s for s in symbols}
            for future in as_completed(futures):
                sym = futures[future]
                try:
                    sym_out, df = future.result()
                    results[sym_out] = df
                except Exception as exc:
                    self._logger.warning(
                        "get_multi_historical: failed to fetch %s — %s", sym, exc
                    )

        return results

    def get_latest_bar(self, symbol: str) -> pd.Series:
        """
        Return the most recent bar for *symbol* as a Series.

        Args:
            symbol: Ticker symbol.

        Returns:
            pd.Series with keys: open, high, low, close, volume, vwap, timestamp.
        """
        self._client._rate_limit()
        if self._is_crypto(symbol):
            req = CryptoLatestBarRequest(symbol_or_symbols=symbol)
            raw = self._client._with_retry(
                self._crypto_data_client.get_crypto_latest_bar, req
            )
        else:
            req = StockLatestBarRequest(symbol_or_symbols=symbol)
            raw = self._client._with_retry(
                self._client._data_client.get_stock_latest_bar, req
            )
        bar = raw[symbol]

        return pd.Series({
            "open":      float(bar.open),
            "high":      float(bar.high),
            "low":       float(bar.low),
            "close":     float(bar.close),
            "volume":    float(bar.volume),
            "vwap":      float(bar.vwap) if bar.vwap is not None else float("nan"),
            "timestamp": bar.timestamp,
        })

    def get_latest_quote(self, symbol: str) -> Quote:
        """
        Return the latest NBBO quote for *symbol*.

        Args:
            symbol: Ticker symbol.

        Returns:
            Quote dataclass.
        """
        self._client._rate_limit()
        if self._is_crypto(symbol):
            req = CryptoLatestQuoteRequest(symbol_or_symbols=symbol)
            raw = self._client._with_retry(
                self._crypto_data_client.get_crypto_latest_quote, req
            )
        else:
            req = StockLatestQuoteRequest(symbol_or_symbols=symbol)
            raw = self._client._with_retry(
                self._client._data_client.get_stock_latest_quote, req
            )
        q = raw[symbol]

        ask = float(q.ask_price)
        bid = float(q.bid_price)
        mid = (ask + bid) / 2.0
        spread = ask - bid
        spread_pct = spread / mid if mid > 0 else 0.0

        return Quote(
            symbol=symbol,
            bid=bid,
            ask=ask,
            mid=mid,
            spread=spread,
            spread_pct=spread_pct,
            timestamp=q.timestamp,
        )

    def get_snapshot(self, symbol: str) -> Snapshot:
        """
        Return a combined snapshot of the latest bar, quote, and daily change.

        Args:
            symbol: Ticker symbol.

        Returns:
            Snapshot dataclass.
        """
        latest_bar = self.get_latest_bar(symbol)
        latest_quote = self.get_latest_quote(symbol)

        # Use StockSnapshotRequest for daily change / prev_close
        snap_req = StockSnapshotRequest(symbol_or_symbols=symbol)
        self._client._rate_limit()
        snap_raw = self._client._with_retry(
            self._client._data_client.get_stock_snapshot, snap_req
        )
        snap = snap_raw[symbol]

        prev_close = 0.0
        daily_change_pct = 0.0
        try:
            prev_close = float(snap.previous_daily_bar.close)
            current_close = float(latest_bar["close"])
            if prev_close > 0:
                daily_change_pct = (current_close - prev_close) / prev_close
        except Exception:
            pass

        return Snapshot(
            symbol=symbol,
            latest_bar=latest_bar,
            latest_quote=latest_quote,
            daily_change_pct=daily_change_pct,
            prev_close=prev_close,
        )

    # ------------------------------------------------------------------
    # WebSocket streaming
    # ------------------------------------------------------------------

    def subscribe_bars(
        self,
        symbols: List[str],
        timeframe: str,
        callback: Callable,
    ) -> None:
        """
        Subscribe to real-time bar updates for *symbols*.

        The callback is called with (symbol: str, bar: dict) on each update.
        The stream runs in a daemon thread and reconnects automatically.

        Args:
            symbols:   List of ticker symbols.
            timeframe: Timeframe string (used for logging; stream always uses
                       the default subscription granularity).
            callback:  Callable(symbol: str, bar: dict).
        """
        stream = StockDataStream(
            self._client._api_key,
            self._client._secret_key,
        )

        async def _handler(bar):
            try:
                callback(bar.symbol, {
                    "symbol":    bar.symbol,
                    "open":      float(bar.open),
                    "high":      float(bar.high),
                    "low":       float(bar.low),
                    "close":     float(bar.close),
                    "volume":    float(bar.volume),
                    "vwap":      float(bar.vwap) if bar.vwap is not None else None,
                    "timestamp": bar.timestamp,
                })
            except Exception as exc:
                self._logger.error("subscribe_bars callback error: %s", exc)

        stream.subscribe_bars(_handler, *symbols)

        thread = threading.Thread(
            target=stream.run,
            name=f"bar-stream-{','.join(symbols[:3])}",
            daemon=True,
        )
        thread.start()

        self._bar_stream = stream
        self._bar_thread = thread

        self._logger.info(
            "Bar stream started for %s (timeframe=%s)", symbols, timeframe
        )

    def subscribe_crypto_bars(
        self,
        symbols: List[str],
        callback: Callable,
    ) -> None:
        """
        Subscribe to real-time bar updates for crypto symbols (e.g. BTC/USD).

        Runs in a daemon thread via CryptoDataStream. Crypto streams receive
        1-minute bars; the callback signature matches subscribe_bars.

        Args:
            symbols:  List of crypto symbols (e.g. ["BTC/USD", "ETH/USD"]).
            callback: Callable(symbol: str, bar: dict).
        """
        stream = CryptoDataStream(
            self._client._api_key,
            self._client._secret_key,
        )

        async def _handler(bar):
            try:
                callback(bar.symbol, {
                    "symbol":    bar.symbol,
                    "open":      float(bar.open),
                    "high":      float(bar.high),
                    "low":       float(bar.low),
                    "close":     float(bar.close),
                    "volume":    float(bar.volume),
                    "vwap":      float(bar.vwap) if bar.vwap is not None else None,
                    "timestamp": bar.timestamp,
                })
            except Exception as exc:
                self._logger.error("subscribe_crypto_bars callback error: %s", exc)

        stream.subscribe_bars(_handler, *symbols)

        thread = threading.Thread(
            target=stream.run,
            name=f"crypto-stream-{','.join(s.replace('/', '') for s in symbols[:3])}",
            daemon=True,
        )
        thread.start()

        self._crypto_stream = stream
        self._crypto_thread = thread

        self._logger.info("Crypto bar stream started for %s", symbols)

    def subscribe_quotes(
        self,
        symbols: List[str],
        callback: Callable,
    ) -> None:
        """
        Subscribe to real-time quote updates for *symbols*.

        The callback is called with (symbol: str, quote: dict) on each update.
        The stream runs in a daemon thread.

        Args:
            symbols:  List of ticker symbols.
            callback: Callable(symbol: str, quote: dict).
        """
        stream = StockDataStream(
            self._client._api_key,
            self._client._secret_key,
        )

        async def _handler(quote):
            try:
                ask = float(quote.ask_price)
                bid = float(quote.bid_price)
                mid = (ask + bid) / 2.0
                callback(quote.symbol, {
                    "symbol":    quote.symbol,
                    "ask":       ask,
                    "bid":       bid,
                    "mid":       mid,
                    "spread":    ask - bid,
                    "timestamp": quote.timestamp,
                })
            except Exception as exc:
                self._logger.error("subscribe_quotes callback error: %s", exc)

        stream.subscribe_quotes(_handler, *symbols)

        thread = threading.Thread(
            target=stream.run,
            name=f"quote-stream-{','.join(symbols[:3])}",
            daemon=True,
        )
        thread.start()

        self._quote_stream = stream
        self._quote_thread = thread

        self._logger.info("Quote stream started for %s", symbols)

    def unsubscribe_all(self) -> None:
        """Stop all active WebSocket streams."""
        if self._bar_stream is not None:
            try:
                self._bar_stream.stop()
                self._logger.info("Bar stream stopped.")
            except Exception as exc:
                self._logger.warning("Error stopping bar stream: %s", exc)
            finally:
                self._bar_stream = None
                self._bar_thread = None

        if self._quote_stream is not None:
            try:
                self._quote_stream.stop()
                self._logger.info("Quote stream stopped.")
            except Exception as exc:
                self._logger.warning("Error stopping quote stream: %s", exc)
            finally:
                self._quote_stream = None
                self._quote_thread = None

        if self._crypto_stream is not None:
            try:
                self._crypto_stream.stop()
                self._logger.info("Crypto stream stopped.")
            except Exception as exc:
                self._logger.warning("Error stopping crypto stream: %s", exc)
            finally:
                self._crypto_stream = None
                self._crypto_thread = None

    # ------------------------------------------------------------------
    # Cache helpers
    # ------------------------------------------------------------------

    def _load_cache(
        self,
        symbol: str,
        timeframe: str,
    ) -> Optional[pd.DataFrame]:
        """
        Load cached parquet for *symbol* / *timeframe*.

        Returns:
            DataFrame or None if no cache file exists or columns are invalid.
        """
        path = self._cache_dir / f"{symbol}_{timeframe}.parquet"
        if not path.exists():
            return None
        try:
            df = pd.read_parquet(path)
            required = {"open", "high", "low", "close", "volume"}
            if not required.issubset(set(df.columns)):
                self._logger.warning(
                    "_load_cache: cache for %s/%s is missing required columns — ignoring.",
                    symbol, timeframe,
                )
                return None
            # Ensure UTC-aware index
            if df.index.tz is None:
                df.index = df.index.tz_localize("UTC")
            return df
        except Exception as exc:
            self._logger.warning(
                "_load_cache: failed to load cache for %s/%s: %s",
                symbol, timeframe, exc,
            )
            return None

    def _save_cache(
        self,
        symbol: str,
        timeframe: str,
        df: pd.DataFrame,
    ) -> None:
        """
        Persist *df* to parquet for *symbol* / *timeframe*.

        Args:
            symbol:    Ticker symbol.
            timeframe: Timeframe string.
            df:        OHLCV DataFrame to persist.
        """
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        path = self._cache_dir / f"{symbol}_{timeframe}.parquet"
        try:
            df.to_parquet(path)
        except Exception as exc:
            self._logger.warning(
                "_save_cache: failed to save cache for %s/%s: %s",
                symbol, timeframe, exc,
            )

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    def _validate_data(self, df: pd.DataFrame, symbol: str) -> pd.DataFrame:
        """
        Clean and validate an OHLCV DataFrame.

        Operations (in order):
          1. Drop duplicate index entries (keep last).
          2. Sort by index.
          3. Forward-fill NaN in close / volume (logs WARNING).
          4. Raise ValueError if any close <= 0.
          5. Detect multi-day gaps and log WARNING.

        Args:
            df:     OHLCV DataFrame with DatetimeIndex.
            symbol: Ticker symbol (for log messages).

        Returns:
            Cleaned DataFrame.
        """
        if df.empty:
            return df

        # 1. Drop duplicate timestamps
        if df.index.duplicated().any():
            n_dups = df.index.duplicated().sum()
            self._logger.warning(
                "_validate_data: %s has %d duplicate timestamps — keeping last.",
                symbol, n_dups,
            )
            df = df[~df.index.duplicated(keep="last")]

        # 2. Sort
        df = df.sort_index()

        # 3. Forward-fill NaN in close / volume
        for col in ("close", "volume"):
            if col in df.columns and df[col].isna().any():
                n_nan = df[col].isna().sum()
                self._logger.warning(
                    "_validate_data: %s column '%s' has %d NaN — forward-filling.",
                    symbol, col, n_nan,
                )
                df[col] = df[col].ffill()

        # 4. Reject non-positive close prices
        if "close" in df.columns:
            bad = (df["close"] <= 0) | df["close"].isna()
            if bad.any():
                self._logger.error(
                    "_validate_data: %s has %d bars with close <= 0 — data is invalid.",
                    symbol, bad.sum(),
                )
                raise ValueError(
                    f"{symbol}: {bad.sum()} bar(s) with close <= 0 detected."
                )

        # 5. Gap detection
        df = self._handle_gaps(df, symbol)

        return df

    def _handle_gaps(self, df: pd.DataFrame, symbol: str) -> pd.DataFrame:
        """
        Log WARNING for multi-trading-day gaps in *df*.

        Does NOT fill gaps — that decision belongs to the caller.

        Args:
            df:     OHLCV DataFrame with sorted DatetimeIndex.
            symbol: Ticker symbol (for log messages).

        Returns:
            df unchanged.
        """
        if df.empty or len(df) < 2:
            return df

        # Only makes sense for daily data; skip intraday
        idx = df.index
        # Compute differences in calendar days between consecutive bars
        diffs = pd.Series(idx).diff().dropna()
        # A gap is >3 calendar days (Fri→Mon=3, holiday weeks may be 4+)
        gap_threshold = timedelta(days=4)
        large_gaps = diffs[diffs > gap_threshold]

        if not large_gaps.empty:
            for pos, gap_size in large_gaps.items():
                gap_date = idx[pos]
                prev_date = idx[pos - 1]
                calendar_days = gap_size.days
                # Rough trading-day estimate (5/7 of calendar days)
                trading_days_approx = max(0, calendar_days - 2)
                self._logger.warning(
                    "_handle_gaps: %s has a %d-calendar-day gap (≈%d trading days) "
                    "between %s and %s.",
                    symbol, calendar_days, trading_days_approx,
                    prev_date.date(), gap_date.date(),
                )

        return df

    def _get_market_holidays(self, year: int) -> List[date]:
        """
        Return a list of NYSE holidays for *year*.

        Includes adjustment for holidays falling on weekends:
          - Saturday → observed Friday
          - Sunday   → observed Monday

        Args:
            year: Calendar year.

        Returns:
            List of date objects.
        """
        def _adjust(d: date) -> date:
            """Move Saturday back to Friday, Sunday forward to Monday."""
            wd = d.weekday()
            if wd == 5:   # Saturday
                return d - timedelta(days=1)
            if wd == 6:   # Sunday
                return d + timedelta(days=1)
            return d

        def _nth_weekday(year: int, month: int, weekday: int, n: int) -> date:
            """Return the n-th occurrence (1-based) of *weekday* in *month*/*year*."""
            first = date(year, month, 1)
            offset = (weekday - first.weekday()) % 7
            return first + timedelta(days=offset + (n - 1) * 7)

        def _last_weekday(year: int, month: int, weekday: int) -> date:
            """Return the last occurrence of *weekday* in *month*/*year*."""
            # Start from the last day of the month
            if month == 12:
                last = date(year + 1, 1, 1) - timedelta(days=1)
            else:
                last = date(year, month + 1, 1) - timedelta(days=1)
            offset = (last.weekday() - weekday) % 7
            return last - timedelta(days=offset)

        def _easter(year: int) -> date:
            """Compute Easter Sunday using the Anonymous Gregorian algorithm."""
            a = year % 19
            b = year // 100
            c = year % 100
            d = b // 4
            e = b % 4
            f = (b + 8) // 25
            g = (b - f + 1) // 3
            h = (19 * a + b - d - g + 15) % 30
            i = c // 4
            k = c % 4
            l = (32 + 2 * e + 2 * i - h - k) % 7
            m = (a + 11 * h + 22 * l) // 451
            month = (h + l - 7 * m + 114) // 31
            day = ((h + l - 7 * m + 114) % 31) + 1
            return date(year, month, day)

        holidays: List[date] = []

        # New Year's Day — Jan 1 (adjusted)
        holidays.append(_adjust(date(year, 1, 1)))

        # MLK Day — 3rd Monday in January
        holidays.append(_nth_weekday(year, 1, 0, 3))

        # Presidents Day — 3rd Monday in February
        holidays.append(_nth_weekday(year, 2, 0, 3))

        # Good Friday — Easter minus 2 days
        good_friday = _easter(year) - timedelta(days=2)
        holidays.append(good_friday)

        # Memorial Day — last Monday in May
        holidays.append(_last_weekday(year, 5, 0))

        # Juneteenth — June 19 (adjusted; added to NYSE calendar from 2022)
        if year >= 2022:
            holidays.append(_adjust(date(year, 6, 19)))

        # Independence Day — July 4 (adjusted)
        holidays.append(_adjust(date(year, 7, 4)))

        # Labor Day — 1st Monday in September
        holidays.append(_nth_weekday(year, 9, 0, 1))

        # Thanksgiving — 4th Thursday in November
        holidays.append(_nth_weekday(year, 11, 3, 4))

        # Christmas — Dec 25 (adjusted)
        holidays.append(_adjust(date(year, 12, 25)))

        return sorted(set(holidays))

    # ------------------------------------------------------------------
    # Stream reconnect
    # ------------------------------------------------------------------

    def _reconnect_stream(self, stream_type: str) -> None:
        """
        Attempt to reconnect the named stream with exponential back-off.

        Args:
            stream_type: "bars" or "quotes" — which stream to reconnect.
        """
        max_attempts = 10
        base_delay = 1.0

        for attempt in range(max_attempts):
            delay = base_delay * (2 ** attempt)
            self._logger.warning(
                "_reconnect_stream: attempt %d/%d for %s stream — waiting %.1fs",
                attempt + 1, max_attempts, stream_type, delay,
            )
            time.sleep(delay)

            try:
                # Rebuild the appropriate stream
                if stream_type == "bars" and self._bar_stream is not None:
                    self._bar_stream.stop()
                    # Caller should re-call subscribe_bars with original args;
                    # we signal success by returning without raising.
                    self._logger.info(
                        "_reconnect_stream: %s stream reconnect triggered (attempt %d).",
                        stream_type, attempt + 1,
                    )
                    return
                elif stream_type == "quotes" and self._quote_stream is not None:
                    self._quote_stream.stop()
                    self._logger.info(
                        "_reconnect_stream: %s stream reconnect triggered (attempt %d).",
                        stream_type, attempt + 1,
                    )
                    return
                else:
                    return  # Nothing to reconnect
            except Exception as exc:
                self._logger.warning(
                    "_reconnect_stream: attempt %d failed for %s: %s",
                    attempt + 1, stream_type, exc,
                )

        self._logger.critical(
            "_reconnect_stream: CRITICAL — all %d reconnect attempts failed for %s stream.",
            max_attempts, stream_type,
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _parse_bars_response(
        self,
        raw_response,
        symbol: str,
    ) -> pd.DataFrame:
        """
        Convert a raw alpaca-py bars response into a clean single-symbol DataFrame.

        Handles both MultiIndex (symbol, timestamp) and plain timestamp index.

        Returns:
            DataFrame with UTC DatetimeIndex and lowercase OHLCV columns,
            or an empty DataFrame on failure.
        """
        try:
            df = raw_response.df
        except Exception as exc:
            self._logger.error(
                "_parse_bars_response: could not access .df for %s: %s", symbol, exc
            )
            return pd.DataFrame()

        if df is None or df.empty:
            return pd.DataFrame()

        # Unwrap MultiIndex (symbol, timestamp)
        if isinstance(df.index, pd.MultiIndex):
            level_values = df.index.get_level_values(0)
            if symbol in level_values:
                df = df.xs(symbol, level=0)
            else:
                # Take whatever is there (should only be one symbol)
                df = df.reset_index(level=0, drop=True)

        df.index = pd.to_datetime(df.index, utc=True)
        df.columns = [c.lower() for c in df.columns]

        # Ensure required columns exist
        for col in ("open", "high", "low", "close", "volume"):
            if col not in df.columns:
                self._logger.warning(
                    "_parse_bars_response: %s missing column '%s'.", symbol, col
                )

        df = df.sort_index()
        return df

    # ------------------------------------------------------------------
    # Backward-compatibility aliases
    # ------------------------------------------------------------------

    def fetch_bars(
        self,
        symbol: str,
        start: str,
        end: str,
        timeframe: str = "1Day",
    ) -> pd.DataFrame:
        """Alias for get_historical_bars (backward compatibility)."""
        return self.get_historical_bars(
            symbol=symbol,
            timeframe=timeframe,
            start=start,
            end=end,
        )

    def fetch_multi(
        self,
        symbols: List[str],
        start: str,
        end: str,
    ) -> Dict[str, pd.DataFrame]:
        """Alias for get_multi_historical (backward compatibility)."""
        return self.get_multi_historical(
            symbols=symbols,
            timeframe="1Day",
            start=start,
            end=end,
        )

    def get_latest_price(self, symbol: str) -> float:
        """
        Return the latest close price for *symbol*.

        Args:
            symbol: Ticker symbol.

        Returns:
            Latest close price in USD.
        """
        return float(self.get_latest_bar(symbol)["close"])

    def validate_data(self, df: pd.DataFrame, symbol: str) -> pd.DataFrame:
        """Alias for _validate_data (backward compatibility)."""
        return self._validate_data(df, symbol)

    def load_cache(self, symbol: str) -> Optional[pd.DataFrame]:
        """
        Load cached parquet for *symbol* using the default "1Day" timeframe.

        Args:
            symbol: Ticker symbol.

        Returns:
            DataFrame or None.
        """
        return self._load_cache(symbol, "1Day")

    def save_cache(self, symbol: str, df: pd.DataFrame) -> None:
        """
        Save *df* to parquet for *symbol* using the default "1Day" timeframe.

        Args:
            symbol: Ticker symbol.
            df:     OHLCV DataFrame to persist.
        """
        self._save_cache(symbol, "1Day", df)
