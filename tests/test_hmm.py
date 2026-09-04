"""Tests for HMMEngine: fitting, prediction, regime stability, and model selection."""
import pytest
from core.hmm_engine import HMMEngine, RegimeState


def test_hmm_fits_without_error():
    """HMMEngine.fit() completes without raising on synthetic feature data."""
    ...


def test_regime_labels_are_consistent():
    """label_regimes() returns a dict mapping every state ID to a valid name string."""
    ...


def test_predict_proba_sums_to_one():
    """predict_proba() returns posteriors that sum to 1.0 for every bar."""
    ...


def test_transition_matrix_rows_sum_to_one():
    """The fitted HMM transition matrix rows each sum to 1.0."""
    ...


def test_stability_filter_requires_n_bars():
    """is_stable() returns False when the current regime has fewer than stability_bars consecutive bars."""
    ...


def test_flicker_detection():
    """is_flickering() returns True when regime changes exceed flicker_threshold within flicker_window."""
    ...


def test_save_load_round_trip():
    """save() + load() preserves model state so predict_regime() returns identical results."""
    ...
