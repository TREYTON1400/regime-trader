"""
market_data.py
Fetches historical OHLCV data and real-time quotes from Alpaca.
Handles caching, rate limits, data validation, and WebSocket streams.
"""

import logging
import math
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
    """
    One normalized provider quote for a single symbol.

    Holds FACTS as the provider reported them, plus arithmetic derived from
    those facts. It holds no policy: nothing here decides whether a quote is
    fresh enough, wide enough, or structurally usable for trading. Those are
    separate decisions (R2-B1 freshness/structural validation, R2-B2 spread
    policy) deliberately kept out of the retrieval layer, exactly as Step 32
    kept freshness policy out of `get_latest_bars`.

    Consequences of "facts only" that callers must expect:

    * `bid` may exceed `ask` (a crossed provider quote). It is NOT reordered.
    * values may be negative, NaN or inf if the provider sent them.
    * `spread_pct` is NaN when the denominator is not a usable positive
      finite number -- never 0.0, which would read as a perfect spread.
    * `quote_asof` may be None, meaning the provider supplied no timestamp.
      None means UNKNOWN. It is never the local clock.
    """
    symbol: str
    bid: float
    ask: float
    mid: float
    spread: float
    spread_pct: float
    #: Provider-supplied quote instant, normalised to timezone-aware UTC, or
    #: None when the provider supplied no timestamp at all (UNKNOWN).
    #:
    #: Named `quote_asof` rather than `timestamp` on purpose. R2-A2/A3
    #: established that a generic `timestamp` field becomes ambiguous the
    #: moment several clocks coexist: `TradeSignal.timestamp` is a LOCAL
    #: dedup time, `market_data_asof` is a venue bar time, `regime_asof` is
    #: the observation behind a regime. A quote carries a fourth, distinct
    #: clock -- an execution-time instant -- and conflating it with any of the
    #: others is how a fresh-looking stale price reaches an order.
    #:
    #: It comes ONLY from the provider's quote timestamp. Never
    #: datetime.now(), pd.Timestamp.now(), the local fetch time, a WebSocket
    #: callback time, a snapshot time, or a file mtime. Each of those moves
    #: independently of the price and would report fresh while the quote was
    #: old.
    quote_asof: Optional[pd.Timestamp]


@dataclass
class Snapshot:
    symbol: str
    latest_bar: pd.Series
    latest_quote: Quote
    daily_change_pct: float
    prev_close: float


# ---------------------------------------------------------------------------
# Quote normalization (R2-B0)
#
# Separated from retrieval so the normalization rules are unit-testable with
# fabricated provider objects and no client, no mocks and no network. Kept
# module-level rather than folded into get_latest_quote for the same reason
# the repository keeps its freshness predicates in their own module: a rule
# buried in an I/O method is a rule that only gets exercised when the
# network is up.
#
# Note the deliberate absence of any import from the freshness module. This
# file must not depend on it -- an A1 test asserts exactly that, because a
# retrieval layer that reached for decision policy is how a gate acquires a
# bypass flag.
#
# These functions normalise. They do NOT judge. A quote that no strategy
# should ever trade on -- crossed, zero, NaN -- still normalises into a Quote,
# because refusing to REPRESENT it would leave R2-B1 nothing to inspect and
# would push structural policy into the retrieval layer. The single exception
# is a value that cannot be represented truthfully at all (below).
# ---------------------------------------------------------------------------


def _normalize_quote_price(value: Any, *, symbol: str, field: str) -> float:
    """
    Convert one provider price field to float, preserving the provider fact.

    Deliberately does NOT repair anything. Negative values keep their sign,
    NaN and inf pass through, and a crossed pair is not reordered -- the
    caller of a quote needs to know what the provider actually said, and
    every "helpful" repair here would erase the evidence that something is
    wrong with the feed.

    The one thing it refuses to do is invent a number. A missing field
    becomes an error, not 0.0: a fabricated zero is indistinguishable from a
    genuinely-reported zero, and `RiskManager.check_spread` currently treats
    a zero bid/ask as "not provided" and PASSES. Silently producing 0.0 here
    would therefore manufacture, at the retrieval layer, exactly the inert
    spread check R2-B2 exists to remove.

    Args:
        value:  Raw provider value.
        symbol: Ticker, for the message.
        field:  Provider field name, for the message.

    Returns:
        float, including nan/inf/negative when that is what the provider sent.

    Raises:
        ValueError: *value* is None (absent) or not convertible to a number.
    """
    if value is None:
        raise ValueError(
            f"{symbol}: provider quote is missing {field}. It is NOT "
            f"substituted with 0.0 -- a fabricated zero is indistinguishable "
            f"from a real zero price, and a zero bid/ask is currently read "
            f"downstream as 'no quote provided'."
        )
    if isinstance(value, bool):
        # bool is a subclass of int, so float(True) == 1.0 would silently
        # turn a flag into a price. Refuse rather than convert.
        raise ValueError(
            f"{symbol}: provider quote {field} is a bool ({value!r}), not a "
            f"price."
        )
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"{symbol}: provider quote {field}={value!r} "
            f"({type(value).__name__}) is not convertible to a price."
        ) from exc


def _normalize_quote_asof(value: Any, *, symbol: str) -> Optional[pd.Timestamp]:
    """
    Normalise a provider quote timestamp to tz-aware UTC, or refuse.

    Three outcomes, and the difference between the first two is the whole
    point of this function:

    * absent (None)  -> None. The provider supplied no timestamp, so the
      instant is genuinely UNKNOWN and is preserved as UNKNOWN. B0 does not
      decide whether UNKNOWN is tradeable; there are still zero trading
      consumers, and that decision belongs to R2-B1's fail-closed validation.
    * NaT / not a datetime -> raise. This is NOT the same as absent. NaT is a
      corrupt value wearing a timestamp's type, and every comparison against
      it evaluates False -- which is precisely how a fail-closed age check
      turns into a fail-open one. It must never be mistaken for a real
      instant, so it fails normalization outright.
    * timezone-aware -> converted to UTC, instant preserved exactly.

    A naive provider timestamp raises rather than being localised. Guessing
    is unsafe in both directions: assuming the host zone makes the answer
    depend on where this process runs, and assuming UTC silently shifts the
    instant by hours. `NaiveTimestampError` is reused from
    core.trading_calendar rather than introduced here -- the repository
    already has exactly one name for this failure, and it subclasses
    ValueError so existing handlers still catch it.

    Args:
        value:  Raw provider timestamp.
        symbol: Ticker, for the message.

    Returns:
        tz-aware UTC pd.Timestamp, or None when the provider supplied none.

    Raises:
        NaiveTimestampError: *value* is a timezone-naive datetime.
        ValueError:          *value* is NaT or is not a datetime at all.
    """
    from core.trading_calendar import NaiveTimestampError

    if value is None:
        return None

    # pd.NaT IS an instance of datetime, so this check must come first or a
    # NaT would fall through and be reported as merely "naive".
    if not isinstance(value, datetime):
        raise ValueError(
            f"{symbol}: provider quote timestamp {value!r} is "
            f"{type(value).__name__}, not a datetime. It is not parsed by "
            f"guesswork and not replaced with the current time."
        )
    if pd.isna(value):
        raise ValueError(
            f"{symbol}: provider quote timestamp is NaT. A NaT compares "
            f"False against every bound, so it is refused here rather than "
            f"carried forward as an instant, and it is not replaced with the "
            f"current time."
        )

    ts = pd.Timestamp(value)
    if ts.tzinfo is None or ts.tzinfo.utcoffset(ts) is None:
        raise NaiveTimestampError(
            f"{symbol}: provider quote timestamp {ts} is timezone-naive. It "
            f"is not localised to a guessed zone -- assuming the host zone "
            f"would make the instant depend on where this process runs, and "
            f"assuming UTC would shift it silently."
        )
    return ts.tz_convert("UTC")


def _normalize_quote(symbol: str, q: Any) -> Quote:
    """
    Build a Quote from one raw provider quote object.

    Shared by both asset classes on purpose: `get_stock_latest_quote` and
    `get_crypto_latest_quote` both return `Dict[str, alpaca.data.models.Quote]`
    -- the same model class -- so one constructor is the truthful
    normalization, not a convenient approximation.

    What is deliberately NOT normalised away is the semantic difference
    between the two feeds: a stock quote comes from whichever equity feed the
    account is entitled to, while a crypto quote comes from Alpaca's single
    `us` crypto feed and is not a consolidated best bid/offer. That
    distinction lives in the callers' docstrings, because no field here can
    express it.

    Derived values use the repository's existing canonical formula, unchanged:
    mid = (ask + bid) / 2, spread = ask - bid, spread_pct = spread / mid.

    Args:
        symbol: The symbol as REQUESTED by the caller (see get_latest_quote).
        q:      Provider quote object exposing bid_price, ask_price and
                (optionally) timestamp.

    Returns:
        Quote.

    Raises:
        ValueError:          missing/unconvertible price, or NaT/non-datetime
                             timestamp.
        NaiveTimestampError: timezone-naive provider timestamp.
    """
    bid = _normalize_quote_price(
        getattr(q, "bid_price", None), symbol=symbol, field="bid_price")
    ask = _normalize_quote_price(
        getattr(q, "ask_price", None), symbol=symbol, field="ask_price")
    quote_asof = _normalize_quote_asof(
        getattr(q, "timestamp", None), symbol=symbol)

    mid = (ask + bid) / 2.0
    spread = ask - bid

    # NaN, not 0.0, when the denominator is unusable. The previous
    # `spread / mid if mid > 0 else 0.0` reported a perfect 0% spread for a
    # quote with no prices at all -- the most permissive possible answer to
    # an arithmetic question that has no answer. NaN keeps the field a float
    # (no schema widening) while comparing False against any threshold, so a
    # later policy layer cannot mistake it for a tight spread.
    if math.isfinite(mid) and mid > 0.0:
        spread_pct = spread / mid
    else:
        spread_pct = float("nan")

    return Quote(
        symbol=symbol,
        bid=bid,
        ask=ask,
        mid=mid,
        spread=spread,
        spread_pct=spread_pct,
        quote_asof=quote_asof,
    )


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
        Return the latest quote for *symbol* from the configured Alpaca feed.

        NOT described as an NBBO quote, because nothing here guarantees one.
        Neither branch selects a feed explicitly, so an equity quote is
        whichever feed the account's market-data entitlement defaults to --
        a single-venue IEX quote on a basic plan, consolidated SIP on a paid
        one. Those can differ materially in width, and a quote is used to
        judge execution cost, so claiming "NBBO" while possibly reading one
        venue would be exactly the kind of untruthful provenance R2-A2
        removed from the regime path. The feed is deliberately NOT pinned in
        R2-B0: selecting iex or sip here would itself change which prices
        arrive, before the account's actual entitlement has been verified.

        Crypto is different in kind, not just in default: Alpaca serves
        crypto from a single `us` feed with no venue consolidation at all, so
        a crypto quote is a single-feed best bid/offer by construction.

        Both classes normalise through the same `_normalize_quote`, which is
        truthful rather than convenient -- `get_stock_latest_quote` and
        `get_crypto_latest_quote` return the same provider model class. See
        that function for what is preserved and what is refused.

        This method reports facts. It applies no freshness, structural or
        spread policy, and it has no trading-decision caller: those arrive
        with R2-B1/B2/B3.

        Args:
            symbol: Ticker symbol. Equity form ("SPY") or slash-bearing
                    crypto form ("BTC/USD"), classified by `_is_crypto`.

        Returns:
            Quote dataclass. `quote_asof` is tz-aware UTC, or None when the
            provider supplied no timestamp.

        Raises:
            KeyError:            the provider response is not keyed by the
                                 requested symbol (see below).
            ValueError:          missing/unconvertible price, or a NaT or
                                 non-datetime provider timestamp.
            NaiveTimestampError: timezone-naive provider timestamp.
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

        # Exact-key lookup, preserved as-is. The response is a dict keyed by
        # symbol, and for crypto that key is expected to be the slash-bearing
        # symbol exactly as requested ("BTC/USD"). No heuristic rewrite is
        # applied: guessing between "BTC/USD", "BTCUSD" and "BTC-USD" could
        # silently return a DIFFERENT instrument's quote, which is worse than
        # a KeyError. The real response key is one of the items to be
        # confirmed by the later read-only venue verification; until then this
        # exact-key expectation is pinned by tests rather than assumed.
        q = raw[symbol]

        # `symbol` is the REQUESTED symbol, not q.symbol, so the returned
        # Quote is addressed by the identifier the caller asked about.
        return _normalize_quote(symbol, q)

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

        Thin delegate to core.trading_calendar, which owns the one holiday
        algorithm in this repository. The call signature and return type are
        unchanged.

        One inherited defect was corrected during extraction: the generic
        weekend rule used to move a Saturday January 1 back to the preceding
        Friday, emitting December 31 of the PREVIOUS year as a closure. The
        NYSE keeps that Friday open, so it is no longer produced. Nine years
        between 2000 and 2060 are affected, each losing exactly that one
        false date; no same-year holiday changed. This method had no callers,
        so nothing observed the old output.

        Args:
            year: Calendar year.

        Returns:
            Sorted list of date objects.
        """
        from core.trading_calendar import _holiday_list

        return _holiday_list(year)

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
