"""tests/conftest.py — Shared fixtures and markers for the full test suite."""
import numpy as np
import pandas as pd
import pytest
from unittest.mock import MagicMock

from core.feature_engineering import FeatureEngineer
from core.hmm_engine import HMMEngine
from core.risk_manager import PortfolioState


# ---------------------------------------------------------------------------
# Custom markers
# ---------------------------------------------------------------------------

def pytest_configure(config):
    config.addinivalue_line("markers", "slow: marks tests as slow (deselect with -m 'not slow')")
    config.addinivalue_line("markers", "paper: marks tests that require paper-trading credentials")


# ---------------------------------------------------------------------------
# Fixture: full_config  (function scope — tmp_path is function-scoped)
# ---------------------------------------------------------------------------

@pytest.fixture
def full_config(tmp_path):
    """
    Complete configuration dict matching the real settings.yaml structure.

    Uses tmp_path for all file-system paths so tests are fully isolated and
    can run in parallel without conflicts.
    """
    log_dir = str(tmp_path / "logs")
    return {
        "broker": {
            "paper_trading": True,
            "symbols": ["SPY"],
            "timeframe": "1Day",
        },
        "hmm": {
            # n_candidates=[3] and n_init=1 keep model selection fast in tests.
            # min_train_bars=100 lets the HMM train on the ~150 valid feature bars
            # produced from 600 raw bars (rolling z-score warmup ~450 bars).
            "n_candidates": [3],
            "n_init": 1,
            "covariance_type": "diag",
            "min_train_bars": 100,
            "stability_bars": 3,
            "flicker_window": 20,
            "flicker_threshold": 4,
            "min_confidence": 0.55,
        },
        "strategy": {
            "low_vol_allocation": 0.95,
            "mid_vol_allocation_trend": 0.95,
            "mid_vol_allocation_no_trend": 0.60,
            "high_vol_allocation": 0.60,
            "low_vol_leverage": 1.25,
            "rebalance_threshold": 0.10,
            "uncertainty_size_mult": 0.50,
        },
        "risk": {
            "max_risk_per_trade": 0.01,
            "max_exposure": 0.80,
            "max_leverage": 1.25,
            "max_single_position": 0.15,
            "max_concurrent": 5,
            "max_daily_trades": 20,
            "daily_dd_reduce": 0.02,
            "daily_dd_halt": 0.03,
            "weekly_dd_reduce": 0.05,
            "weekly_dd_halt": 0.07,
            "max_dd_from_peak": 0.10,
            "max_sector_exposure": 0.30,
            "min_position_dollars": 100.0,
            "max_spread_pct": 0.005,
            "duplicate_window_seconds": 60.0,
            "overnight_gap_multiplier": 3.0,
            "overnight_gap_portfolio_pct": 0.02,
            "correlation_reduce_threshold": 0.70,
            "correlation_reject_threshold": 0.85,
            "correlation_lookback_days": 60,
            "leverage_min_confidence": 0.55,
            "leverage_max_flicker_rate": 0.30,
        },
        "backtest": {
            "slippage_pct": 0.0005,
            "initial_capital": 100_000,
            # Reduced windows so the ~150 valid features from 600 raw bars
            # is sufficient for at least one walk-forward fold
            # (train_window=100 + test_window=50 = 150 ≤ 150 valid features).
            "train_window": 100,
            "test_window": 50,
            "step_size": 50,
            "risk_free_rate": 0.045,
        },
        "monitoring": {
            "log_max_bytes": 1_048_576,
            "log_backup_count": 5,
            "log_dir": log_dir,
            "log_level": "INFO",
            "dashboard_refresh_seconds": 5,
            "alert_rate_limit_minutes": 15,
            "alert_console": False,
            "alert_email_enabled": False,
            "alert_webhook_enabled": False,
        },
        "system": {
            "model_max_age_days": 7,
            "state_snapshot_path": str(tmp_path / "state_snapshot.json"),
            "model_save_path": str(tmp_path / "models" / "hmm_model.pkl"),
            "bar_timeframe": "1Day",
            "retrain_day": "Monday",
            "pid_file": str(tmp_path / "regime_trader.pid"),
            "dry_run": True,
        },
    }


# ---------------------------------------------------------------------------
# Fixture: synthetic_bars_600  (module scope — deterministic, reusable)
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def synthetic_bars_600():
    """
    600 business-day OHLCV DataFrame with a reproducible random seed.

    Shape: (600, 5) columns = open, high, low, close, volume
    Index: tz-aware UTC DatetimeIndex starting 2020-01-01, business-day
    frequency.

    The index is timezone-aware because MarketData always produces one --
    `_parse_bars_response` applies `pd.to_datetime(df.index, utc=True)` -- and
    because regime provenance (R2-A2) refuses a naive feature timestamp rather
    than localising it to a guessed zone. A naive fixture is not a shape the
    production path can emit, and it made `predict_regime` fall back to
    `pd.Timestamp.now()`, manufacturing fake freshness.
    """
    np.random.seed(42)
    dates = pd.date_range("2020-01-01", periods=600, freq="B", tz="UTC")
    close = 400 + np.cumsum(np.random.normal(0.05, 1.5, 600))
    close = np.maximum(close, 10)
    high = close * (1 + np.abs(np.random.normal(0, 0.008, 600)))
    low = close * (1 - np.abs(np.random.normal(0, 0.008, 600)))
    open_ = pd.Series(close).shift(1).fillna(close[0]).values
    vol = np.random.randint(1_000_000, 10_000_000, 600).astype(float)
    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": vol},
        index=dates,
    )


# ---------------------------------------------------------------------------
# Fixture: trained_hmm  (function scope — depends on function-scoped full_config)
# ---------------------------------------------------------------------------

@pytest.fixture
def trained_hmm(full_config, synthetic_bars_600):
    """
    Returns (engine, fe) where engine is an HMMEngine trained on the first 120
    valid feature bars (out of ~150 total from 600 raw bars), and fe is the
    FeatureEngineer used to produce those features.

    Function-scoped to match full_config's scope (tmp_path is function-scoped).

    Note: the rolling z-score warmup (~450 raw bars) consumes most of the 600-bar
    dataset, leaving ~150 valid feature bars.  We train on the first 120 to leave
    the remaining 30 as an unseen slice for predict tests.
    """
    fe = FeatureEngineer(config=full_config)
    engine = HMMEngine(config=full_config["hmm"])
    all_features = fe.compute_features(synthetic_bars_600)
    # Train on first 120 valid features (> min_train_bars=100)
    engine.fit(all_features.iloc[:120])
    return engine, fe


# ---------------------------------------------------------------------------
# Fixture: clean_portfolio
# ---------------------------------------------------------------------------

@pytest.fixture
def clean_portfolio():
    """Fresh 100k portfolio with no positions and full buying power."""
    return PortfolioState(
        equity=100_000.0,
        buying_power=100_000.0,
        peak_equity=100_000.0,
        daily_start_equity=100_000.0,
        weekly_start_equity=100_000.0,
    )


# ---------------------------------------------------------------------------
# Fixture: mock_logger
# ---------------------------------------------------------------------------

@pytest.fixture
def mock_logger():
    """A MagicMock that satisfies the TradeLogger interface."""
    return MagicMock()
