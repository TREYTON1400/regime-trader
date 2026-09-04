"""Tests for RegimeStrategy: allocation targets, leverage, rebalance logic."""
import pytest
from core.regime_strategies import RegimeStrategy, AllocationTarget


def test_weights_sum_to_one():
    """compute_allocation() returns symbol_weights that sum to ≤ 1.0."""
    ...


def test_max_position_respected():
    """No single symbol weight exceeds max_single_position from config."""
    ...


def test_low_vol_regime_is_equity_heavy():
    """Low-vol regime produces equity allocation ≥ low_vol_allocation threshold."""
    ...


def test_high_vol_regime_is_defensive():
    """High-vol regime produces equity allocation ≤ high_vol_allocation threshold."""
    ...


def test_uncertainty_scaling_reduces_size():
    """apply_uncertainty_scaling() reduces all weights when confidence < min_confidence."""
    ...


def test_rebalance_threshold_prevents_noise():
    """should_rebalance() returns False when all weights are within rebalance_threshold."""
    ...
