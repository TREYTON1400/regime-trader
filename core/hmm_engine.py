"""
hmm_engine.py
HMM-based market regime detector.

VOLATILITY CLASSIFIER — detects calm / moderate / turbulent environments.
Does NOT predict price direction. The strategy layer maps regimes to allocations.

LOOK-AHEAD-FREE DESIGN
  We implement the forward algorithm (filtered inference) instead of Viterbi.
  Viterbi runs over the full sequence and revises past states using future data —
  that is look-ahead bias. The forward algorithm computes
      P(state_t | obs_1 … obs_t)
  using only past and present observations. Backtests and live trading are
  therefore identical by construction.
"""
from __future__ import annotations

import logging
import os
import pickle
import stat as stat_module
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from hmmlearn import hmm as hmmlib
from scipy.special import logsumexp

logger = logging.getLogger(__name__)


class ModelProvenanceError(Exception):
    """
    A persisted model's provenance is missing, malformed, or does not match
    what the runtime expects.

    Deliberately its own type rather than ValueError: the orchestrator must
    catch this separately from ordinary pickle/corruption failures, which are
    recoverable by retraining. A provenance failure is NOT recoverable that
    way — auto-retraining would fetch market data and overwrite the very
    artifact whose provenance was in question. It must abort instead.
    """

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Labels assigned in ascending mean-return order after training.
REGIME_LABEL_MAP: dict[int, list[str]] = {
    3: ["BEAR", "NEUTRAL", "BULL"],
    4: ["CRASH", "BEAR", "BULL", "EUPHORIA"],
    5: ["CRASH", "BEAR", "NEUTRAL", "BULL", "EUPHORIA"],
    6: ["CRASH", "STRONG_BEAR", "WEAK_BEAR", "WEAK_BULL", "STRONG_BULL", "EUPHORIA"],
    7: ["CRASH", "STRONG_BEAR", "WEAK_BEAR", "NEUTRAL", "WEAK_BULL", "STRONG_BULL", "EUPHORIA"],
}

# (strategy_type, max_leverage, max_position_size_pct, min_confidence_to_act)
REGIME_STRATEGY_MAP: dict[str, tuple[str, float, float, float]] = {
    "CRASH":        ("cash_only",               0.00, 0.00, 0.80),
    "STRONG_BEAR":  ("defensive",               0.30, 0.05, 0.70),
    "BEAR":         ("defensive",               0.50, 0.10, 0.65),
    "WEAK_BEAR":    ("defensive",               0.70, 0.12, 0.60),
    "NEUTRAL":      ("balanced",                1.00, 0.15, 0.55),
    "WEAK_BULL":    ("growth",                  1.00, 0.15, 0.55),
    "BULL":         ("aggressive",              1.25, 0.20, 0.55),
    "STRONG_BULL":  ("aggressive",              1.25, 0.20, 0.55),
    "EUPHORIA":     ("aggressive_with_caution", 1.00, 0.15, 0.65),
}


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class RegimeInfo:
    """Static metadata for a single HMM state, derived at training time."""
    regime_id: int
    regime_name: str
    expected_return: float       # mean of ret_1 feature for this state
    expected_volatility: float   # mean of realized_vol_20 for this state
    recommended_strategy_type: str
    max_leverage_allowed: float
    max_position_size_pct: float
    min_confidence_to_act: float


@dataclass
class RegimeState:
    """Dynamic regime snapshot at a single point in time."""
    label: str
    state_id: int
    probability: float                       # P(current state | history)
    state_probabilities: np.ndarray          # full posterior over all states
    timestamp: pd.Timestamp
    is_confirmed: bool                       # persisted for stability_bars
    consecutive_bars: int                    # bars in current raw regime
    is_flickering: bool = False
    transition_probs: Optional[np.ndarray] = None   # row of transition matrix


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------

class HMMEngine:
    """
    Selects, trains, and runs a GaussianHMM regime detector.

    Model selection
      Tests n_candidates state counts; picks the lowest BIC.
      BIC = -2 * log_likelihood + n_params * log(n_samples)

    Inference
      Uses the forward algorithm only. predict_regime_filtered() returns
      P(state_t | obs_1…t) for all t — no future data ever used.

    Stability filter
      A raw regime change is only promoted to "confirmed" after persisting
      for stability_bars consecutive bars. During transition the previous
      confirmed regime is reported; size multiplier is reduced by 25 %.
      If flicker_rate > flicker_threshold, uncertainty mode is forced.
    """

    # Persisted-artifact schema version. Bump when the payload shape changes
    # in a way a reader must know about. Artifacts written before provenance
    # tracking carry no version field at all; see load().
    ARTIFACT_SCHEMA_VERSION: int = 1

    # Permission the persisted artifact must end up with, independent of the
    # process umask. Matches the other local runtime artifacts (data/*.parquet,
    # state_snapshot.json, logs/*.log, .env) which are all owner-only.
    ARTIFACT_MODE: int = stat_module.S_IRUSR | stat_module.S_IWUSR   # 0o600

    def __init__(self, config: dict) -> None:
        """
        Args:
            config: 'hmm' section of settings.yaml with keys:
                    n_candidates, n_init, covariance_type, min_train_bars,
                    stability_bars, flicker_window, flicker_threshold,
                    min_confidence.
        """
        self.config = config
        self.n_candidates: list[int] = config.get("n_candidates", [3, 4, 5, 6, 7])
        self.n_init: int = config.get("n_init", 10)
        self.cov_type: str = config.get("covariance_type", "full")
        self.min_train_bars: int = config.get("min_train_bars", 252)
        self.stability_bars: int = config.get("stability_bars", 3)
        self.flicker_window: int = config.get("flicker_window", 20)
        self.flicker_threshold: int = config.get("flicker_threshold", 4)
        self.min_confidence: float = config.get("min_confidence", 0.55)

        # Set after fit()
        self.model: Optional[hmmlib.GaussianHMM] = None
        self.n_regimes: int = 0
        self.regime_labels: dict[int, str] = {}
        self.regime_info: dict[int, RegimeInfo] = {}
        self.bic: float = float("inf")
        self.training_date: Optional[str] = None
        self._n_features: int = 0

        # Provenance of the data this model was trained on. Set by fit();
        # None until a successful fit, and None on models loaded from a legacy
        # artifact written before provenance was recorded.
        self.training_timeframe: Optional[str] = None
        self.training_symbol: Optional[str] = None
        # Schema version of a loaded artifact; None for a legacy artifact or
        # an engine that has not loaded one.
        self.artifact_schema_version: Optional[int] = None

        # Stability-filter state (live / incremental use)
        self._regime_history: list[int] = []
        self._confirmed_regime: Optional[int] = None
        self._consecutive_bars: int = 0
        self._regime_just_changed: bool = False
        self._last_log_alpha: Optional[np.ndarray] = None

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def select_best_model(self, features: pd.DataFrame) -> int:
        """
        Fit HMMs for each candidate n_components and return the best count.

        Args:
            features: Normalized feature DataFrame (n_bars × n_features).

        Returns:
            Optimal n_components with the lowest BIC.
        """
        X = features.values.astype(float)
        n_samples, n_features = X.shape
        best_n: int = self.n_candidates[0]
        best_bic: float = float("inf")

        for n in self.n_candidates:
            best_ll = -np.inf
            best_model_n: Optional[hmmlib.GaussianHMM] = None

            for trial in range(self.n_init):
                try:
                    candidate = hmmlib.GaussianHMM(
                        n_components=n,
                        covariance_type=self.cov_type,
                        n_iter=200,
                        tol=1e-4,
                        random_state=trial,
                        min_covar=1e-2,
                        verbose=False,
                    )
                    candidate.fit(X)
                    ll = float(candidate.score(X))
                    if ll > best_ll:
                        best_ll = ll
                        best_model_n = candidate
                except Exception as exc:
                    logger.debug("n=%d trial=%d failed: %s", n, trial, exc)
                    continue

            if best_model_n is None:
                logger.warning("All %d trials failed for n_components=%d, skipping.", self.n_init, n)
                continue

            n_params = self._count_params(n, n_features)
            bic = -2.0 * best_ll + n_params * np.log(n_samples)
            logger.info(
                "n_components=%d | log_lik=%.2f | BIC=%.2f | n_params=%d | converged=%s",
                n,
                best_ll,
                bic,
                n_params,
                best_model_n.monitor_.converged,
            )

            if bic < best_bic:
                best_bic = bic
                best_n = n

        logger.info("Selected n_components=%d (BIC=%.2f).", best_n, best_bic)
        return best_n

    def fit(
        self,
        features: pd.DataFrame,
        *,
        timeframe: Optional[str] = None,
        symbol: Optional[str] = None,
    ) -> None:
        """
        Train the HMM on normalized features using BIC model selection.

        Resets all stability-filter state so live predictions start fresh.

        Args:
            features: Normalized feature DataFrame with ≥ min_train_bars rows.
            timeframe: Timeframe of the bars the features were computed from,
                recorded as provenance and canonicalized before storage. Pass
                the SAME value used for the data request so the two cannot
                drift. Optional so in-memory callers that never persist a
                model (the walk-forward backtester) need not supply it.
            symbol: Symbol whose bars produced the features. Same rationale.

        Raises:
            ValueError: too few valid bars, or *timeframe* is not a supported
                timeframe string.
        """
        # Local import: core.market_data pulls in core.alpaca_client, which
        # calls load_dotenv() at module scope. Keeping it lazy avoids that
        # side effect for callers that only need the model layer.
        from core.market_data import canonicalize_timeframe

        # Canonicalize before training so an unsupported value fails fast,
        # rather than after minutes of fitting.
        canonical_timeframe = (
            canonicalize_timeframe(timeframe) if timeframe is not None else None
        )

        n_valid = len(features)
        if n_valid < self.min_train_bars:
            raise ValueError(
                f"Need at least {self.min_train_bars} valid bars; got {n_valid}."
            )

        X = features.values.astype(float)
        n_samples, n_features = X.shape
        self._n_features = n_features

        best_n = self.select_best_model(features)

        # Re-train with more restarts to get the best model for chosen n
        best_ll = -np.inf
        best_model: Optional[hmmlib.GaussianHMM] = None
        for trial in range(self.n_init):
            try:
                candidate = hmmlib.GaussianHMM(
                    n_components=best_n,
                    covariance_type=self.cov_type,
                    n_iter=200,
                    tol=1e-4,
                    random_state=1000 + trial,
                    min_covar=1e-3,
                    verbose=False,
                )
                candidate.fit(X)
                ll = float(candidate.score(X))
                if ll > best_ll:
                    best_ll = ll
                    best_model = candidate
            except Exception as exc:
                logger.debug("Final fit trial=%d failed: %s", trial, exc)

        if best_model is None:
            raise RuntimeError("HMM training failed on all restarts.")

        self.model = best_model
        self.n_regimes = best_n
        self._n_features = n_features
        n_params = self._count_params(best_n, n_features)
        self.bic = -2.0 * best_ll + n_params * np.log(n_samples)
        self.training_date = pd.Timestamp.now().isoformat()
        self.training_timeframe = canonical_timeframe
        self.training_symbol = symbol

        self.regime_labels = self.label_regimes()
        self.regime_info = self._build_regime_info(features)

        # Reset live-state
        self._regime_history = []
        self._confirmed_regime = None
        self._consecutive_bars = 0
        self._regime_just_changed = False
        self._last_log_alpha = None

        logger.warning(
            "HMM trained | n_regimes=%d | BIC=%.2f | converged=%s | labels=%s",
            best_n,
            self.bic,
            self.model.monitor_.converged,
            self.regime_labels,
        )

    # ------------------------------------------------------------------
    # Inference — FORWARD ALGORITHM (no look-ahead bias)
    # ------------------------------------------------------------------

    def predict_regime_filtered(self, features: pd.DataFrame) -> np.ndarray:
        """
        Compute filtered posteriors P(state_t | obs_1…t) via the forward
        algorithm. Uses ONLY past and present observations — no look-ahead.

        This is the correct method for backtests and live use.
        DO NOT use model.predict() (Viterbi) — it uses the entire sequence
        and therefore leaks future information into past predictions.

        Args:
            features: Normalized feature DataFrame, shape (T, n_features).

        Returns:
            posteriors: np.ndarray of shape (T, n_components) where each
                        row is a valid probability distribution.
        """
        self._require_fitted()
        assert self.model is not None

        # Clip extreme z-scores: values beyond ±6 σ are outliers that cause
        # numerical overflow in the multivariate Gaussian log-pdf.
        observations = np.clip(features.values.astype(float), -6.0, 6.0)
        T = observations.shape[0]
        n_states = self.model.n_components

        log_emit = self._compute_log_emission(observations)         # (T, n_states)
        log_transmat = np.log(self.model.transmat_ + 1e-300)        # (n_states, n_states)

        log_alpha = np.empty((T, n_states), dtype=float)

        # t = 0 : initialize from startprob
        log_alpha[0] = np.log(self.model.startprob_ + 1e-300) + log_emit[0]
        log_alpha[0] -= logsumexp(log_alpha[0])                     # normalize to log-prob

        # t > 0 : forward recursion — each step uses only obs_0 … obs_t
        for t in range(1, T):
            # log_alpha[t-1][:, None] shape (n_states, 1)
            # log_transmat shape (n_states, n_states) where [i,j] = log P(j|i)
            # logsumexp over axis=0 marginalizes previous states → shape (n_states,)
            log_alpha[t] = (
                logsumexp(log_alpha[t - 1][:, np.newaxis] + log_transmat, axis=0)
                + log_emit[t]
            )
            log_alpha[t] -= logsumexp(log_alpha[t])                 # normalize

        # Cache last log_alpha for incremental live updates
        self._last_log_alpha = log_alpha[-1].copy()

        return np.exp(log_alpha)

    @staticmethod
    def _require_observation_timestamp(features: pd.DataFrame) -> pd.Timestamp:
        """
        Return the newest market observation behind *features*, or refuse.

        This is the provenance every downstream freshness check depends on.
        It used to fall back to `pd.Timestamp.now()` whenever the index was
        not a DatetimeIndex, which manufactured a *fresh-looking* timestamp
        out of the local clock and would have made any regime-freshness check
        pass unconditionally -- a fail-open guard sitting directly upstream of
        the invariant it was meant to support.

        Market-data freshness (R2-A1) already refuses a bar window without a
        usable tz-aware DatetimeIndex before inference is reached, so this is
        the second ring rather than the first. It exists because the fallback
        was latent, not because A1 is insufficient.

        The prediction math is untouched; only the timestamp is validated.

        Args:
            features: Feature frame handed to inference.

        Returns:
            Newest observation timestamp, timezone-aware.

        Raises:
            StaleRegimeError: The frame carries no usable observation
                timestamp -- non-DatetimeIndex, empty, NaT, or naive. A naive
                value is not localised; guessing a zone would invent the
                provenance this check exists to establish.
        """
        from core.data_freshness import StaleRegimeError

        index = features.index
        if not isinstance(index, pd.DatetimeIndex):
            raise StaleRegimeError(
                f"Cannot establish regime provenance: feature index is "
                f"{type(index).__name__}, not a DatetimeIndex, so the market "
                f"observation behind this regime is unknown. Refusing to "
                f"substitute the current time."
            )
        if len(index) == 0:
            raise StaleRegimeError(
                "Cannot establish regime provenance: feature index is empty."
            )
        ts = index[-1]
        if pd.isna(ts):
            raise StaleRegimeError(
                "Cannot establish regime provenance: newest feature "
                "timestamp is NaT."
            )
        if ts.tzinfo is None:
            raise StaleRegimeError(
                f"Cannot establish regime provenance: newest feature "
                f"timestamp {ts} is timezone-naive. Refusing to localise it "
                f"to a guessed zone."
            )
        return ts

    def predict_regime(self, features: pd.DataFrame) -> RegimeState:
        """
        Run the full forward pass, update stability-filter state, and return
        the current RegimeState with stability / flicker annotations.

        Intended for live use when called with recent history each bar.
        The stability filter is updated for every bar in features so that
        internal counters stay consistent.

        Args:
            features: Normalized feature DataFrame ending at current bar.

        Returns:
            RegimeState for the last bar in features.
        """
        self._require_fitted()
        assert self.model is not None

        posteriors = self.predict_regime_filtered(features)

        # Walk through every bar to keep stability counters in sync
        for post in posteriors:
            raw_regime = int(np.argmax(post))
            self._update_stability(raw_regime)

        current_post = posteriors[-1]
        raw_regime = int(np.argmax(current_post))
        effective_id = self._confirmed_regime if self._confirmed_regime is not None else raw_regime

        is_flicker = self.is_flickering(self._regime_history)
        label = self.regime_labels.get(effective_id, "UNKNOWN")
        ts = self._require_observation_timestamp(features)

        state = RegimeState(
            label=label,
            state_id=effective_id,
            probability=float(current_post[effective_id]),
            state_probabilities=current_post.copy(),
            timestamp=ts,
            is_confirmed=self._consecutive_bars >= self.stability_bars,
            consecutive_bars=self._consecutive_bars,
            is_flickering=is_flicker,
            transition_probs=self.model.transmat_[effective_id].copy(),
        )

        if is_flicker:
            logger.warning("Regime flickering detected (rate=%d/%d).",
                           self.get_regime_flicker_rate(), self.flicker_window)

        return state

    def predict_regime_proba(self, features: pd.DataFrame) -> pd.DataFrame:
        """
        Return filtered posteriors as a labeled DataFrame.

        Args:
            features: Normalized feature DataFrame, shape (T, n_features).

        Returns:
            DataFrame of shape (T, n_components) with regime name columns
            and the same index as features.
        """
        posteriors = self.predict_regime_filtered(features)
        cols = [self.regime_labels.get(i, f"state_{i}") for i in range(posteriors.shape[1])]
        return pd.DataFrame(posteriors, index=features.index, columns=cols)

    def batch_predict(self, features: pd.DataFrame) -> list[RegimeState]:
        """
        Run the forward algorithm and stability filter over a full sequence.

        This is the correct method to use in the backtester. It does NOT
        mutate any persistent instance state so it is safe to call multiple
        times without interfering with live-mode state.

        Args:
            features: Normalized feature DataFrame, shape (T, n_features).

        Returns:
            List of RegimeState — one per bar in features.
        """
        self._require_fitted()
        assert self.model is not None

        posteriors = self.predict_regime_filtered(features)

        # Local copies — do not touch self._ state
        regime_history: list[int] = []
        confirmed: Optional[int] = None
        consecutive = 0

        states: list[RegimeState] = []
        for t, post in enumerate(posteriors):
            raw = int(np.argmax(post))

            # Stability update (local copy)
            if not regime_history or raw != regime_history[-1]:
                consecutive = 1
            else:
                consecutive += 1
            regime_history.append(raw)

            if consecutive >= self.stability_bars and confirmed != raw:
                old = confirmed
                confirmed = raw
                if old is not None:
                    logger.warning(
                        "Regime confirmed: %s → %s",
                        self.regime_labels.get(old, str(old)),
                        self.regime_labels.get(raw, str(raw)),
                    )
                else:
                    logger.info("Initial regime: %s", self.regime_labels.get(raw, str(raw)))

            effective = confirmed if confirmed is not None else raw
            flicker_rate = self._compute_flicker_rate(regime_history)
            is_flicker = flicker_rate > self.flicker_threshold
            label = self.regime_labels.get(effective, "UNKNOWN")

            if isinstance(features.index, pd.DatetimeIndex):
                ts = features.index[t]
            else:
                ts = pd.Timestamp.now()

            states.append(RegimeState(
                label=label,
                state_id=effective,
                probability=float(post[effective]),
                state_probabilities=post.copy(),
                timestamp=ts,
                is_confirmed=consecutive >= self.stability_bars,
                consecutive_bars=consecutive,
                is_flickering=is_flicker,
                transition_probs=self.model.transmat_[effective].copy(),
            ))

        return states

    # ------------------------------------------------------------------
    # Stability filter helpers
    # ------------------------------------------------------------------

    def is_stable(self, regime_history: list[int]) -> bool:
        """
        Return True if the most recent regime has persisted for stability_bars bars.

        Args:
            regime_history: Raw regime IDs, most recent last.
        """
        if len(regime_history) < self.stability_bars:
            return False
        tail = regime_history[-self.stability_bars:]
        return len(set(tail)) == 1

    def is_flickering(self, regime_history: list[int]) -> bool:
        """
        Return True if regime changes in the last flicker_window bars exceed threshold.

        Args:
            regime_history: Raw regime IDs, most recent last.
        """
        return self._compute_flicker_rate(regime_history) > self.flicker_threshold

    def get_regime_stability(self) -> int:
        """Return the number of consecutive bars in the current raw regime."""
        return self._consecutive_bars

    def get_regime_flicker_rate(self) -> int:
        """Return the number of regime transitions in the last flicker_window bars."""
        return self._compute_flicker_rate(self._regime_history)

    def detect_regime_change(self) -> bool:
        """
        Return True if a confirmed regime change occurred on the most recent bar.
        Resets automatically on the next call.
        """
        changed = self._regime_just_changed
        self._regime_just_changed = False
        return changed

    def get_transition_matrix(self) -> np.ndarray:
        """Return the learned transition probability matrix (n_states × n_states)."""
        self._require_fitted()
        assert self.model is not None
        return self.model.transmat_.copy()

    # ------------------------------------------------------------------
    # Labeling and metadata
    # ------------------------------------------------------------------

    def label_regimes(self) -> dict[int, str]:
        """
        Map HMM state IDs to regime names sorted by mean log return (ascending).

        States are sorted on means_[:, 0] (ret_1 feature) so the lowest-return
        state gets the "bearish" label and the highest gets the "bullish" label.

        Returns:
            Dict {state_id: label_string}.
        """
        self._require_fitted()
        assert self.model is not None

        sorted_states = np.argsort(self.model.means_[:, 0])   # ascending by ret_1
        labels = REGIME_LABEL_MAP.get(
            self.n_regimes,
            [f"REGIME_{i}" for i in range(self.n_regimes)],
        )
        return {int(sorted_states[i]): labels[i] for i in range(self.n_regimes)}

    def get_regime_info(self, state_id: int) -> Optional[RegimeInfo]:
        """Return RegimeInfo for a state ID, or None if not found."""
        return self.regime_info.get(state_id)

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: str) -> None:
        """
        Serialize the fitted engine to disk, atomically.

        Saves: schema version, training provenance (timeframe, symbol), model,
        regime_labels, regime_info, BIC, training_date, config, n_features.

        The write goes to a temporary file in the destination's own directory,
        is hardened to ARTIFACT_MODE (0o600), and is then moved into place with
        Path.replace(), which is atomic on the same filesystem. A previously
        saved model therefore survives a failed serialization instead of being
        truncated by an in-place overwrite.

        The chmod happens before the replacement so the destination is never
        observable at a looser mode: Path.replace() carries the temp file's
        permissions across, and a freshly created temp file would otherwise
        inherit the process umask (0o644 under the common 022). The resulting
        mode does not depend on umask, and an existing destination's mode is
        replaced rather than preserved — so a previously 0o644 artifact becomes
        0o600 on the next save.

        Args:
            path: File path for the .pkl output.

        Raises:
            Whatever pickling or the filesystem raises. The destination is
            left untouched in that case and the temporary file is removed.
        """
        payload = {
            # Provenance — see load(). Legacy artifacts carry none of these.
            "artifact_schema_version": self.ARTIFACT_SCHEMA_VERSION,
            "training_timeframe": self.training_timeframe,
            "training_symbol": self.training_symbol,
            # Existing fields, unchanged.
            "model": self.model,
            "n_regimes": self.n_regimes,
            "regime_labels": self.regime_labels,
            "regime_info": self.regime_info,
            "bic": self.bic,
            "training_date": self.training_date,
            "config": self.config,
            "n_features": self._n_features,
        }

        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(dest.name + ".tmp")

        try:
            with tmp.open("wb") as fh:
                pickle.dump(payload, fh, protocol=pickle.HIGHEST_PROTOCOL)
            # Harden BEFORE the replacement, not after. Path.replace() carries
            # the temp file's mode onto the destination, and tmp.open() creates
            # with the process umask (0o644 under the common 022). Hardening
            # after the replace would leave a window in which the active model
            # is group/world readable; hardening the temp first means the
            # artifact is never visible at a looser mode.
            os.chmod(tmp, self.ARTIFACT_MODE)
            tmp.replace(dest)
        except BaseException:
            # Never leave a partial temp file behind, and never leave the
            # destination worse than it was. BaseException so a KeyboardInterrupt
            # mid-write still cleans up. Applies equally to a chmod or replace
            # failure: the destination has not been touched at that point.
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
            raise

        logger.info(
            "HMMEngine saved to %s (n_regimes=%d, BIC=%.2f, timeframe=%s, symbol=%s).",
            path, self.n_regimes, self.bic,
            self.training_timeframe, self.training_symbol,
        )

    @classmethod
    def _validate_provenance(
        cls,
        payload: dict,
        path: str,
        expected_timeframe: str,
        expected_symbol: str,
        expected_n_features: int,
    ) -> None:
        """
        Refuse a payload whose provenance is absent, malformed, or mismatched.

        Every failure raises ModelProvenanceError with an actionable message.
        Nothing is repaired, upgraded, or inferred: an artifact that cannot
        prove what it was trained on is not usable for inference.

        Raises:
            ModelProvenanceError: on any provenance problem.
        """
        # Local import — see fit() for why this is not module-level.
        from core.market_data import canonicalize_timeframe

        retrain_hint = (
            "Retrain explicitly with:  python main.py --mode train-only"
        )

        # --- schema version -------------------------------------------------
        if "artifact_schema_version" not in payload:
            raise ModelProvenanceError(
                f"{path} is a LEGACY model artifact: it records no "
                f"artifact_schema_version, so the timeframe and symbol it was "
                f"trained on cannot be established. Refusing to use it for "
                f"inference rather than assuming its provenance. {retrain_hint}"
            )

        version = payload["artifact_schema_version"]
        # bool is an int subclass; reject it explicitly.
        if isinstance(version, bool) or not isinstance(version, int):
            raise ModelProvenanceError(
                f"{path} has a malformed artifact_schema_version "
                f"(type {type(version).__name__}); expected an integer. "
                f"{retrain_hint}"
            )
        if version < 1:
            raise ModelProvenanceError(
                f"{path} has an invalid artifact_schema_version ({version}); "
                f"expected {cls.ARTIFACT_SCHEMA_VERSION}. {retrain_hint}"
            )
        if version > cls.ARTIFACT_SCHEMA_VERSION:
            raise ModelProvenanceError(
                f"{path} was written with artifact_schema_version {version}, "
                f"newer than this code understands "
                f"({cls.ARTIFACT_SCHEMA_VERSION}). Refusing to guess at its "
                f"contents — upgrade the code, or {retrain_hint.lower()}"
            )

        # --- timeframe ------------------------------------------------------
        stored_tf = payload.get("training_timeframe")
        if not isinstance(stored_tf, str) or not stored_tf.strip():
            raise ModelProvenanceError(
                f"{path} has a missing or malformed training_timeframe "
                f"(type {type(stored_tf).__name__}); expected a timeframe "
                f"string. {retrain_hint}"
            )
        try:
            canonical_stored = canonicalize_timeframe(stored_tf)
        except ValueError as exc:
            raise ModelProvenanceError(
                f"{path} records training_timeframe {stored_tf!r}, which is "
                f"not a supported timeframe ({exc}). {retrain_hint}"
            ) from None
        # Expected side canonicalized too, so "day" matches an artifact's
        # "1Day". Compared as strings — never as TimeFrame objects, which have
        # no usable __eq__.
        canonical_expected = canonicalize_timeframe(expected_timeframe)
        if canonical_stored != canonical_expected:
            raise ModelProvenanceError(
                f"{path} was trained on {canonical_stored} bars but the "
                f"runtime expects {canonical_expected}. A model fitted at one "
                f"frequency must not be used for inference at another. "
                f"{retrain_hint}"
            )

        # --- symbol ---------------------------------------------------------
        stored_sym = payload.get("training_symbol")
        if not isinstance(stored_sym, str) or not stored_sym.strip():
            raise ModelProvenanceError(
                f"{path} has a missing or malformed training_symbol "
                f"(type {type(stored_sym).__name__}); expected a symbol "
                f"string. {retrain_hint}"
            )
        # Exact comparison. No ticker aliasing, no case folding — two
        # different symbol strings are two different training universes.
        if stored_sym != expected_symbol:
            raise ModelProvenanceError(
                f"{path} was trained on {stored_sym!r} but the runtime "
                f"expects {expected_symbol!r}. {retrain_hint}"
            )

        # --- feature count --------------------------------------------------
        stored_nf = payload.get("n_features")
        if isinstance(stored_nf, bool) or not isinstance(stored_nf, int) or stored_nf <= 0:
            raise ModelProvenanceError(
                f"{path} has a missing or malformed n_features "
                f"({stored_nf!r}); expected a positive integer. {retrain_hint}"
            )
        if stored_nf != expected_n_features:
            raise ModelProvenanceError(
                f"{path} was trained on {stored_nf} features but the current "
                f"feature schema produces {expected_n_features}. The feature "
                f"set changed since this model was fitted. {retrain_hint}"
            )

    def load(
        self,
        path: str,
        *,
        expected_timeframe: str,
        expected_symbol: str,
        expected_n_features: int,
    ) -> None:
        """
        Load a previously saved engine from disk, enforcing its provenance.

        Stability-filter state is reset to a clean slate after loading.

        The expectations are REQUIRED keyword arguments and must be supplied
        by the caller. They are deliberately not read from config here: the
        caller knows what frequency, symbol, and feature schema the runtime
        will actually use, and making them explicit means a model cannot be
        loaded without someone declaring what it is expected to be.

        Nothing is mutated until validation passes, so a refused artifact
        leaves this engine untouched.

        Args:
            path: File path of the .pkl to load.
            expected_timeframe: Timeframe the runtime will use. Any supported
                alias; canonicalized before comparison, so "day" matches an
                artifact recorded as "1Day".
            expected_symbol: Symbol the runtime will trade/infer on. Compared
                exactly — no aliasing, no case folding.
            expected_n_features: Width of the current feature schema.

        Raises:
            ModelProvenanceError: provenance is absent (legacy artifact),
                malformed, unsupported, or does not match the expectations.
                Not a subclass of the ordinary load errors, so callers can
                distinguish "this model is wrong for this runtime" from
                "this file is corrupt".
            Exception: ordinary unpickling/IO failures propagate unchanged.
        """
        with open(path, "rb") as fh:
            payload: dict = pickle.load(fh)

        # Validate BEFORE touching any instance state, so a refusal cannot
        # leave the engine half-populated.
        self._validate_provenance(
            payload,
            path,
            expected_timeframe=expected_timeframe,
            expected_symbol=expected_symbol,
            expected_n_features=expected_n_features,
        )

        self.artifact_schema_version = payload["artifact_schema_version"]
        self.training_timeframe = payload["training_timeframe"]
        self.training_symbol = payload["training_symbol"]

        self.model = payload["model"]
        self.n_regimes = payload["n_regimes"]
        self.regime_labels = payload["regime_labels"]
        self.regime_info = payload["regime_info"]
        self.bic = payload.get("bic", float("inf"))
        self.training_date = payload.get("training_date")
        self._n_features = payload.get("n_features", 0)

        # Always start with clean stability state after load
        self._regime_history = []
        self._confirmed_regime = None
        self._consecutive_bars = 0
        self._regime_just_changed = False
        self._last_log_alpha = None

        logger.info(
            "HMMEngine loaded from %s (n_regimes=%d, trained=%s, "
            "schema=%s, timeframe=%s, symbol=%s).",
            path,
            self.n_regimes,
            self.training_date,
            self.artifact_schema_version,
            self.training_timeframe,
            self.training_symbol,
        )

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _require_fitted(self) -> None:
        if self.model is None:
            raise RuntimeError("HMMEngine has not been trained. Call fit() first.")

    def _count_params(self, n_components: int, n_features: int) -> int:
        """
        Count the number of free parameters in a GaussianHMM.

        For covariance_type='full':
          start_probs:  n_components - 1
          transmat:     n_components * (n_components - 1)
          means:        n_components * n_features
          covariances:  n_components * n_features * (n_features + 1) / 2
        """
        p_start = n_components - 1
        p_trans = n_components * (n_components - 1)
        p_means = n_components * n_features
        if self.cov_type == "full":
            p_cov = n_components * n_features * (n_features + 1) // 2
        elif self.cov_type == "diag":
            p_cov = n_components * n_features
        elif self.cov_type == "tied":
            p_cov = n_features * (n_features + 1) // 2
        else:  # spherical
            p_cov = n_components
        return p_start + p_trans + p_means + p_cov

    def _compute_log_emission(self, observations: np.ndarray) -> np.ndarray:
        """
        Compute log P(obs_t | state=k) for all bars t and states k via a
        direct Cholesky decomposition.

        Using scipy.stats.multivariate_normal is avoided because it raises
        RuntimeWarning: divide-by-zero when the covariance is ill-conditioned
        even with modest regularization. The Cholesky approach lets us apply
        adaptive regularization and is numerically identical for well-posed
        covariances.

        Formula:
            log p(x | μ, Σ) = -½ [d·log(2π) + log|Σ| + (x-μ)ᵀ Σ⁻¹ (x-μ)]
        where log|Σ| = 2·Σᵢ log L[i,i]  (L = Cholesky factor of Σ)
        and the Mahalanobis term = ‖L⁻¹(x-μ)‖²  via back-substitution.

        Args:
            observations: shape (T, n_features), already ±6-clipped.

        Returns:
            log_emit: shape (T, n_states)
        """
        assert self.model is not None
        observations = np.clip(observations, -6.0, 6.0)
        T, n_features = observations.shape
        n_states = self.model.n_components
        log_emit = np.full((T, n_states), -1e300, dtype=float)
        log_2pi_d = n_features * np.log(2.0 * np.pi)

        for k in range(n_states):
            mean = self.model.means_[k]
            cov = self.model.covars_[k].copy()

            # Attempt Cholesky with increasing regularization until PD
            reg = 1e-4
            L: Optional[np.ndarray] = None
            for _ in range(5):
                try:
                    L = np.linalg.cholesky(cov + reg * np.eye(n_features))
                    break
                except np.linalg.LinAlgError:
                    reg *= 10.0

            if L is None:
                # Last resort: diagonal approximation
                logger.warning("State %d: covariance singular at reg=%.0e — using diagonal.", k, reg)
                L = np.diag(np.sqrt(np.maximum(np.diag(cov), 1e-4)))

            log_det = 2.0 * np.sum(np.log(np.diag(L)))            # Mahalanobis: solve L z = (x - μ)ᵀ  →  z shape (n_features, T)
            diff = (observations - mean).T                          # (n_features, T)
            z = np.linalg.solve(L, diff)                            # (n_features, T)
            maha = np.einsum("ij,ij->j", z, z)                     # (T,)

            log_emit[:, k] = -0.5 * (log_2pi_d + log_det + maha)

        return log_emit

    def _update_stability(self, raw_regime: int) -> None:
        """Update stability-filter state with a new raw regime observation."""
        if not self._regime_history or raw_regime != self._regime_history[-1]:
            self._consecutive_bars = 1
        else:
            self._consecutive_bars += 1
        self._regime_history.append(raw_regime)

        if self._consecutive_bars >= self.stability_bars:
            old = self._confirmed_regime
            if old != raw_regime:
                self._confirmed_regime = raw_regime
                self._regime_just_changed = True
                if old is not None:
                    logger.warning(
                        "Regime change confirmed: %s → %s",
                        self.regime_labels.get(old, str(old)),
                        self.regime_labels.get(raw_regime, str(raw_regime)),
                    )
                else:
                    logger.info(
                        "Initial regime confirmed: %s",
                        self.regime_labels.get(raw_regime, str(raw_regime)),
                    )

    def _compute_flicker_rate(self, history: list[int]) -> int:
        """Count regime transitions in the last flicker_window bars of history."""
        window = history[-self.flicker_window:] if len(history) >= self.flicker_window else history
        return sum(1 for i in range(1, len(window)) if window[i] != window[i - 1])

    def _build_regime_info(self, features: pd.DataFrame) -> dict[int, RegimeInfo]:
        """Build RegimeInfo for each state from model statistics."""
        assert self.model is not None
        info: dict[int, RegimeInfo] = {}
        for state_id, label in self.regime_labels.items():
            means = self.model.means_[state_id]
            # ret_1 is feature index 0; realized_vol_20 is index 3 (see FEATURE_NAMES)
            exp_ret = float(means[0]) if len(means) > 0 else 0.0
            exp_vol = float(means[3]) if len(means) > 3 else 0.0
            strategy, max_lev, max_pos, min_conf = REGIME_STRATEGY_MAP.get(
                label, ("balanced", 1.0, 0.15, 0.55)
            )
            info[state_id] = RegimeInfo(
                regime_id=state_id,
                regime_name=label,
                expected_return=exp_ret,
                expected_volatility=exp_vol,
                recommended_strategy_type=strategy,
                max_leverage_allowed=max_lev,
                max_position_size_pct=max_pos,
                min_confidence_to_act=min_conf,
            )
        return info
