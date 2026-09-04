"""
feature_engineering.py
Computes all features used by the HMM regime engine.
All features are standardized with rolling z-scores (252-bar lookback)
to remove non-stationarity and keep scales comparable across regimes.
"""
import numpy as np
import pandas as pd
from typing import Optional
from sklearn.preprocessing import StandardScaler
import logging

logger = logging.getLogger(__name__)

# Canonical feature order — index 0 (ret_1) is used by HMM to sort regimes by return.
FEATURE_NAMES: list[str] = [
    "ret_1",            # 1-period log return
    "ret_5",            # 5-period log return
    "ret_20",           # 20-period log return
    "realized_vol_20",  # 20-period annualized realized vol
    "vol_ratio",        # short/long vol ratio (5-bar / 20-bar)
    "volume_zscore",    # volume z-score vs 50-bar rolling mean
    "volume_trend",     # relative slope of 10-bar volume SMA
    "adx_14",           # 14-period ADX trend strength
    "sma50_slope",      # relative slope of 50-bar SMA (normalized by price)
    "rsi_zscore",       # rolling z-score of RSI(14)
    "dist_200sma",      # (close - SMA200) / SMA200
    "roc_10",           # 10-period rate of change
    "roc_20",           # 20-period rate of change
    "norm_atr",         # 14-period ATR / close
]


class FeatureEngineer:
    """
    Transforms raw OHLCV data into normalized HMM input features.

    Pipeline:
      1. Compute 14 raw features from OHLCV.
      2. Standardize each feature with a 252-bar rolling z-score so the
         HMM sees stationary, zero-mean, unit-variance signals.
      3. Drop leading NaN rows from rolling windows.

    The rolling z-score is the primary normalization. fit_scaler / normalize
    are retained for compatibility with batch pipelines that require a fixed
    scaler (e.g. cross-asset inference on a pre-fitted scaler).
    """

    def __init__(self, config: dict) -> None:
        """
        Args:
            config: Top-level settings dict. Reserved for future window overrides.
        """
        self.config = config
        self._scaler: Optional[StandardScaler] = None

    # ------------------------------------------------------------------
    # Main pipeline
    # ------------------------------------------------------------------

    def compute_features(self, ohlcv: pd.DataFrame) -> pd.DataFrame:
        """
        Run the full feature pipeline on raw OHLCV data.

        Args:
            ohlcv: DataFrame with columns open, high, low, close, volume
                   and a DatetimeIndex (or integer index).

        Returns:
            DataFrame of shape (n_valid_bars, 14) with FEATURE_NAMES columns.
            Leading rows with NaN (from rolling windows) are dropped.
        """
        ohlcv = ohlcv.copy()
        close = ohlcv["close"]
        volume = ohlcv["volume"]

        log_ret = self.log_returns(close, period=1)

        raw: pd.DataFrame = pd.DataFrame(index=ohlcv.index)

        # --- Returns ---
        raw["ret_1"] = log_ret
        raw["ret_5"] = self.log_returns(close, period=5)
        raw["ret_20"] = self.log_returns(close, period=20)

        # --- Volatility ---
        raw["realized_vol_20"] = self.realized_vol(log_ret, window=20)
        raw["vol_ratio"] = self.vol_ratio(log_ret, short=5, long=20)

        # --- Volume ---
        raw["volume_zscore"] = self.volume_zscore(volume, window=50)
        raw["volume_trend"] = self.volume_trend(volume, window=10)

        # --- Trend ---
        raw["adx_14"] = self.adx(ohlcv, window=14)
        raw["sma50_slope"] = self.sma_slope(close, window=50)

        # --- Mean reversion ---
        raw["rsi_zscore"] = self._rolling_zscore(self.rsi(close, window=14), window=252)
        raw["dist_200sma"] = self.dist_from_sma(close, window=200)

        # --- Momentum ---
        raw["roc_10"] = self.roc(close, period=10)
        raw["roc_20"] = self.roc(close, period=20)

        # --- Range ---
        raw["norm_atr"] = self.norm_atr(ohlcv, window=14)

        # Apply rolling z-score to every feature (rsi already z-scored above)
        features = pd.DataFrame(index=raw.index, columns=FEATURE_NAMES, dtype=float)
        for col in FEATURE_NAMES:
            if col == "rsi_zscore":
                features[col] = raw[col]  # already standardized
            else:
                features[col] = self._rolling_zscore(raw[col], window=252)

        n_before = len(features)
        features = features.dropna()
        n_dropped = n_before - len(features)
        if n_dropped > 0:
            logger.debug("Dropped %d leading NaN rows from feature window warmup.", n_dropped)

        return features

    # ------------------------------------------------------------------
    # Individual feature methods
    # ------------------------------------------------------------------

    def log_returns(self, close: pd.Series, period: int = 1) -> pd.Series:
        """Log return over `period` bars: ln(close_t / close_{t-period})."""
        c = close.to_numpy(dtype=float)
        c_shifted = close.shift(period).to_numpy(dtype=float)
        return pd.Series(np.log(c / c_shifted), index=close.index, dtype=float)

    def realized_vol(self, returns: pd.Series, window: int = 20) -> pd.Series:
        """Annualized rolling standard deviation of log returns."""
        return returns.rolling(window, min_periods=window).std() * np.sqrt(252)

    def vol_ratio(self, returns: pd.Series, short: int = 5, long: int = 20) -> pd.Series:
        """
        Ratio of short-window vol to long-window vol.
        Values > 1 signal expanding volatility; < 1 signal contraction.
        """
        short_vol = returns.rolling(short, min_periods=short).std()
        long_vol = returns.rolling(long, min_periods=long).std()
        return short_vol / (long_vol + 1e-8)

    def volume_zscore(self, volume: pd.Series, window: int = 50) -> pd.Series:
        """Volume z-score relative to a rolling mean and std."""
        mean = volume.rolling(window, min_periods=window).mean()
        std = volume.rolling(window, min_periods=window).std()
        return (volume - mean) / (std + 1e-8)

    def volume_trend(self, volume: pd.Series, window: int = 10) -> pd.Series:
        """
        Relative slope of the `window`-bar volume SMA.
        Normalizing by the SMA value gives a scale-invariant trend signal.
        """
        sma = volume.rolling(window, min_periods=window).mean()
        slope = self._rolling_slope(sma, window=window)
        return slope / (sma.abs() + 1e-8)

    def adx(self, ohlcv: pd.DataFrame, window: int = 14) -> pd.Series:
        """14-period Average Directional Index via the `ta` library."""
        from ta.trend import ADXIndicator
        indicator = ADXIndicator(
            high=ohlcv["high"],
            low=ohlcv["low"],
            close=ohlcv["close"],
            window=window,
            fillna=False,
        )
        return indicator.adx()

    def sma_slope(self, close: pd.Series, window: int = 50) -> pd.Series:
        """
        Relative slope of the `window`-bar SMA, normalized by the SMA level.
        Units: fractional price change per bar (scale-invariant).
        """
        sma = close.rolling(window, min_periods=window).mean()
        slope = self._rolling_slope(sma, window=window)
        return slope / (sma.abs() + 1e-8)

    def rsi(self, close: pd.Series, window: int = 14) -> pd.Series:
        """14-period RSI via the `ta` library. Range [0, 100]."""
        from ta.momentum import RSIIndicator
        indicator = RSIIndicator(close=close, window=window, fillna=False)
        return indicator.rsi()

    def dist_from_sma(self, close: pd.Series, window: int = 200) -> pd.Series:
        """(close - SMA_window) / SMA_window — fractional distance from moving average."""
        sma = close.rolling(window, min_periods=window).mean()
        return (close - sma) / (sma + 1e-8)

    def roc(self, close: pd.Series, period: int = 10) -> pd.Series:
        """Rate of change: (close_t - close_{t-period}) / close_{t-period}."""
        return (close - close.shift(period)) / (close.shift(period) + 1e-8)

    def norm_atr(self, ohlcv: pd.DataFrame, window: int = 14) -> pd.Series:
        """14-period Average True Range divided by close price."""
        from ta.volatility import AverageTrueRange
        indicator = AverageTrueRange(
            high=ohlcv["high"],
            low=ohlcv["low"],
            close=ohlcv["close"],
            window=window,
            fillna=False,
        )
        return indicator.average_true_range() / (ohlcv["close"] + 1e-8)

    def normalize(self, features: pd.DataFrame) -> pd.DataFrame:
        """
        Apply the pre-fitted StandardScaler to a feature DataFrame.
        Must call fit_scaler() first on in-sample data.
        """
        if self._scaler is None:
            raise RuntimeError("Call fit_scaler() before normalize().")
        scaled = self._scaler.transform(features.values)
        return pd.DataFrame(scaled, index=features.index, columns=features.columns)

    def fit_scaler(self, features: pd.DataFrame) -> None:
        """
        Fit a StandardScaler on in-sample feature data.
        Only call on training data to avoid look-ahead bias.
        """
        self._scaler = StandardScaler()
        self._scaler.fit(features.values)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _rolling_zscore(series: pd.Series, window: int = 252) -> pd.Series:
        """
        Rolling z-score: (x - rolling_mean) / rolling_std.
        Uses min_periods=window to avoid partial-window distortion.
        """
        mean = series.rolling(window, min_periods=window).mean()
        std = series.rolling(window, min_periods=window).std()
        return (series - mean) / (std + 1e-8)

    @staticmethod
    def _rolling_slope(series: pd.Series, window: int) -> pd.Series:
        """
        OLS slope of a rolling window via centered x-coordinates.
        Centering x improves numerical stability vs raw [0, 1, ..., n-1].
        """
        x = np.arange(window, dtype=float)
        x -= x.mean()
        denom = float(np.dot(x, x)) + 1e-8

        def _slope(y: np.ndarray) -> float:
            if np.isnan(y).any():
                return np.nan
            return float(np.dot(x, y) / denom)

        return series.rolling(window, min_periods=window).apply(_slope, raw=True)
