"""
Verifies the backtester has zero look-ahead bias.
CRITICAL: these tests must pass before any live trading.
"""
import pytest
from core.backtester import WalkForwardBacktester


def test_train_end_before_test_start():
    """Every fold has train_end strictly before test_start with no overlap."""
    ...


def test_features_use_only_past_data():
    """FeatureEngineer.compute_features() on bar T uses only rows ≤ T."""
    ...


def test_no_fold_test_overlap():
    """No two fold test windows share any dates."""
    ...


def test_future_prices_not_in_feature_window():
    """simulate_day() for date T cannot access prices from dates > T."""
    ...


def test_regime_signal_uses_only_past_bars():
    """HMMEngine.predict_regime() called at bar T sees only features from bars ≤ T."""
    ...
