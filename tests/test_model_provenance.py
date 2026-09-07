"""
tests/test_model_provenance.py

Newly saved HMM artifacts must record the frequency and symbol they were
trained on, and the save must be atomic. Legacy artifacts must keep loading
exactly as before.

Scope note: this covers the WRITE side only. Missing, malformed, and
mismatched provenance all still load successfully here — load-time refusal is
a separate change. Several tests below pin that permissive behaviour
deliberately, so they are expected to change when enforcement lands.

Fabricated payloads and tmp_path only. The real models/hmm_model.pkl is never
opened for writing, never deleted, and never used as a fixture.
"""
import hashlib
import inspect
import pickle
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from core.hmm_engine import HMMEngine
from core.market_data import canonicalize_timeframe
from core.orchestrator import TRAINING_TIMEFRAME, Orchestrator


REPO_ROOT = Path(__file__).resolve().parent.parent
REAL_ARTIFACT = REPO_ROOT / "models" / "hmm_model.pkl"

TEST_SYMBOL = "TESTSYM"


# ---------------------------------------------------------------------------
# Helpers — fabricated payloads, no real model
# ---------------------------------------------------------------------------

class _FakeModel:
    """
    Picklable stand-in for a fitted GaussianHMM.

    MagicMock cannot be pickled, and load() only stores payload["model"] on
    the instance without touching it, so a plain object is sufficient.
    """

    def __init__(self, n_components: int = 3) -> None:
        self.n_components = n_components


def _v1_payload(timeframe="1Day", symbol=TEST_SYMBOL, schema=1):
    """A provenance-bearing payload with a picklable stand-in model."""
    return {
        "artifact_schema_version": schema,
        "training_timeframe": timeframe,
        "training_symbol": symbol,
        "model": _FakeModel(),
        "n_regimes": 3,
        "regime_labels": {0: "BEAR", 1: "NEUTRAL", 2: "BULL"},
        "regime_info": {},
        "bic": 123.45,
        "training_date": "2026-01-01T00:00:00",
        "config": {"covariance_type": "diag"},
        "n_features": 14,
    }


def _legacy_payload():
    """Exactly the pre-provenance payload shape: the three keys are absent."""
    p = _v1_payload()
    for k in ("artifact_schema_version", "training_timeframe", "training_symbol"):
        del p[k]
    return p


def _write(path: Path, payload: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as fh:
        pickle.dump(payload, fh, protocol=pickle.HIGHEST_PROTOCOL)
    return path


def _read(path: Path) -> dict:
    with path.open("rb") as fh:
        return pickle.load(fh)


@pytest.fixture
def engine(full_config):
    """Unfitted engine with the test hmm config."""
    return HMMEngine(full_config["hmm"])


@pytest.fixture
def fitted_engine(trained_hmm):
    """A genuinely fitted engine from the shared synthetic-data fixture."""
    eng, _fe = trained_hmm
    return eng


# ---------------------------------------------------------------------------
# Real artifact protection
# ---------------------------------------------------------------------------

def _artifact_fingerprint():
    """(exists, size, mtime_ns, sha256) without parsing the file."""
    if not REAL_ARTIFACT.exists():
        return (False, None, None, None)
    st = REAL_ARTIFACT.stat()
    return (
        True,
        st.st_size,
        st.st_mtime_ns,
        hashlib.sha256(REAL_ARTIFACT.read_bytes()).hexdigest(),
    )


@pytest.fixture(autouse=True)
def _real_artifact_must_not_change():
    """
    Autouse guard on every test in this module.

    Requirement: the real models/hmm_model.pkl is never modified. This asserts
    it rather than merely intending it — size, mtime, and digest are compared
    before and after each test.
    """
    before = _artifact_fingerprint()
    yield
    assert _artifact_fingerprint() == before, (
        "models/hmm_model.pkl was modified by a test"
    )


class TestRealArtifactUntouched:

    def test_fingerprint_is_stable_within_a_test(self):
        assert _artifact_fingerprint() == _artifact_fingerprint()

    def test_real_artifact_present_and_nonempty(self):
        """Presence/size only — the file is never parsed or unpickled here."""
        if not REAL_ARTIFACT.exists():
            pytest.skip("no real artifact on this machine")
        assert REAL_ARTIFACT.stat().st_size > 0


# ---------------------------------------------------------------------------
# Provenance is written
# ---------------------------------------------------------------------------

class TestProvenanceIsWritten:

    def test_new_artifact_records_schema_timeframe_and_symbol(
        self, fitted_engine, tmp_path
    ):
        fitted_engine.training_timeframe = canonicalize_timeframe("1Day")
        fitted_engine.training_symbol = TEST_SYMBOL
        dest = tmp_path / "m.pkl"
        fitted_engine.save(str(dest))

        payload = _read(dest)
        assert payload["artifact_schema_version"] == 1
        assert payload["training_timeframe"] == "1Day"
        assert payload["training_symbol"] == TEST_SYMBOL

    def test_fit_records_provenance(self, engine, synthetic_bars_600, full_config):
        from core.feature_engineering import FeatureEngineer
        feats = FeatureEngineer(config=full_config).compute_features(synthetic_bars_600)

        engine.fit(feats.iloc[:120], timeframe="1Day", symbol=TEST_SYMBOL)

        assert engine.training_timeframe == "1Day"
        assert engine.training_symbol == TEST_SYMBOL

    def test_alias_is_persisted_canonically(self, engine, synthetic_bars_600, full_config):
        """fit(timeframe="day") must persist "1Day", not "day"."""
        from core.feature_engineering import FeatureEngineer
        feats = FeatureEngineer(config=full_config).compute_features(synthetic_bars_600)

        engine.fit(feats.iloc[:120], timeframe="day", symbol=TEST_SYMBOL)

        assert engine.training_timeframe == "1Day"

    @pytest.mark.parametrize("alias", ["1Day", "1day", "day", "Day"])
    def test_every_day_alias_canonicalizes_on_fit(
        self, engine, synthetic_bars_600, full_config, alias
    ):
        from core.feature_engineering import FeatureEngineer
        feats = FeatureEngineer(config=full_config).compute_features(synthetic_bars_600)
        engine.fit(feats.iloc[:120], timeframe=alias, symbol=TEST_SYMBOL)
        assert engine.training_timeframe == "1Day"

    def test_unsupported_timeframe_rejected_before_training(self, engine, full_config):
        """Fail fast: an unsupported value must not cost a full fit first."""
        with pytest.raises(ValueError, match="Unsupported timeframe"):
            engine.fit(MagicMock(name="features-never-touched"), timeframe="5Min")

    def test_persisted_timeframe_is_a_plain_string(self, fitted_engine, tmp_path):
        """Never an alpaca TimeFrame — it has no usable __eq__."""
        from alpaca.data.timeframe import TimeFrame
        fitted_engine.training_timeframe = "1Day"
        fitted_engine.training_symbol = TEST_SYMBOL
        dest = tmp_path / "m.pkl"
        fitted_engine.save(str(dest))

        stored = _read(dest)["training_timeframe"]
        assert isinstance(stored, str)
        assert not isinstance(stored, TimeFrame)

    def test_existing_payload_fields_all_retained(self, fitted_engine, tmp_path):
        dest = tmp_path / "m.pkl"
        fitted_engine.save(str(dest))
        payload = _read(dest)
        for key in ("model", "n_regimes", "regime_labels", "regime_info",
                    "bic", "training_date", "config", "n_features"):
            assert key in payload, key

    def test_unfitted_engine_saves_null_provenance_not_a_lie(self, engine, tmp_path):
        """No fit ⇒ no provenance. It must be None, never a guessed default."""
        dest = tmp_path / "m.pkl"
        engine.save(str(dest))
        payload = _read(dest)
        assert payload["training_timeframe"] is None
        assert payload["training_symbol"] is None
        assert payload["artifact_schema_version"] == 1


# ---------------------------------------------------------------------------
# Provenance comes from the training call, not from config
# ---------------------------------------------------------------------------

class TestProvenanceSourceOfTruth:
    """
    The failure this prevents: config says one frequency, the caller actually
    fetched another, and the artifact records the config value anyway.
    """

    @pytest.mark.parametrize("config_timeframe", ["1Hour", "1Min", "day", "Min"])
    def test_artifact_follows_fit_argument_not_config(
        self, engine, synthetic_bars_600, full_config, tmp_path, config_timeframe
    ):
        from core.feature_engineering import FeatureEngineer
        # Config deliberately disagrees with what the caller trains on.
        full_config["system"]["bar_timeframe"] = config_timeframe
        engine_ = HMMEngine(full_config["hmm"])
        feats = FeatureEngineer(config=full_config).compute_features(synthetic_bars_600)

        engine_.fit(feats.iloc[:120], timeframe="1Day", symbol=TEST_SYMBOL)
        dest = tmp_path / "m.pkl"
        engine_.save(str(dest))

        assert _read(dest)["training_timeframe"] == "1Day", (
            "provenance followed config instead of the explicit training argument"
        )

    def test_save_does_not_consult_config_for_timeframe(self):
        """Static guard: save() must not read a timeframe from config."""
        src = inspect.getsource(HMMEngine.save)
        assert "bar_timeframe" not in src
        assert 'get("system"' not in src
        assert '["system"]' not in src


# ---------------------------------------------------------------------------
# The three persisted training paths
# ---------------------------------------------------------------------------

class TestPersistedTrainingPathsAreExplicitlyDaily:
    """
    Static assertions on orchestrator source. All three persisted-model paths
    must pass TRAINING_TIMEFRAME to BOTH the data fetch and the provenance,
    so the two cannot diverge.
    """

    @staticmethod
    def _src():
        from core import orchestrator
        return inspect.getsource(orchestrator)

    def test_training_timeframe_constant_is_daily(self):
        assert TRAINING_TIMEFRAME == "1Day"

    @pytest.mark.parametrize(
        "func", ["_train_hmm", "_retrain_background", "run_train_only"]
    )
    def test_path_fetches_with_training_timeframe(self, func):
        body = inspect.getsource(getattr(Orchestrator, func))
        assert "get_latest_bars(" in body, func
        assert "TRAINING_TIMEFRAME" in body, f"{func} fetch omits TRAINING_TIMEFRAME"

    @pytest.mark.parametrize(
        "func", ["_train_hmm", "_retrain_background", "run_train_only"]
    )
    def test_path_passes_provenance_to_fit(self, func):
        body = inspect.getsource(getattr(Orchestrator, func))
        assert "timeframe=TRAINING_TIMEFRAME" in body, f"{func} fit lacks timeframe"
        assert "symbol=training_symbol" in body, f"{func} fit lacks symbol"

    @pytest.mark.parametrize(
        "func", ["_train_hmm", "_retrain_background", "run_train_only"]
    )
    def test_fetch_and_provenance_use_the_same_symbol_variable(self, func):
        """
        The symbol passed to fit must be the one whose bars were fetched.
        Both must be `training_symbol`, assigned from self._primary.
        """
        body = inspect.getsource(getattr(Orchestrator, func))
        assert "training_symbol = self._primary" in body, func
        assert "training_symbol, 2000, TRAINING_TIMEFRAME" in body, func
        assert "symbol=training_symbol" in body, func

    def test_no_persisted_path_still_relies_on_the_fetch_default(self):
        src = self._src()
        assert "get_latest_bars(self._primary, 2000)" not in src, (
            "a persisted training path still omits the timeframe argument"
        )


# ---------------------------------------------------------------------------
# Legacy compatibility — pinned Step 20B behaviour
# ---------------------------------------------------------------------------

class TestLegacyArtifactStillLoads:
    """
    Migration rule: new models gain provenance; legacy models keep loading
    exactly as today. Enforcement is a later change, and these tests are
    expected to be revisited then.
    """

    def test_legacy_payload_loads(self, engine, tmp_path):
        path = _write(tmp_path / "legacy.pkl", _legacy_payload())
        engine.load(str(path))
        assert engine.n_regimes == 3
        assert engine.regime_labels[1] == "NEUTRAL"

    def test_legacy_payload_leaves_provenance_none(self, engine, tmp_path):
        path = _write(tmp_path / "legacy.pkl", _legacy_payload())
        engine.load(str(path))
        assert engine.artifact_schema_version is None
        assert engine.training_timeframe is None
        assert engine.training_symbol is None

    def test_v1_matching_payload_loads(self, engine, tmp_path):
        path = _write(tmp_path / "v1.pkl", _v1_payload("1Day", TEST_SYMBOL))
        engine.load(str(path))
        assert engine.training_timeframe == "1Day"
        assert engine.training_symbol == TEST_SYMBOL
        assert engine.artifact_schema_version == 1

    def test_mismatched_timeframe_still_loads_in_this_step(self, engine, tmp_path):
        """PINNED: refusal is not implemented yet."""
        path = _write(tmp_path / "mismatch.pkl", _v1_payload("1Hour", TEST_SYMBOL))
        engine.load(str(path))                      # must not raise
        assert engine.training_timeframe == "1Hour"

    @pytest.mark.parametrize("bad", [None, "", 123, [], {"a": 1}, "5Min", "garbage"])
    def test_malformed_provenance_still_loads_in_this_step(self, engine, tmp_path, bad):
        """PINNED: no validation of the stored value yet."""
        path = _write(tmp_path / "bad.pkl", _v1_payload(bad, TEST_SYMBOL))
        engine.load(str(path))                      # must not raise
        assert engine.training_timeframe == bad

    def test_future_schema_version_still_loads_in_this_step(self, engine, tmp_path):
        """PINNED: version gating is not implemented yet."""
        path = _write(tmp_path / "v2.pkl", _v1_payload(schema=2))
        engine.load(str(path))
        assert engine.artifact_schema_version == 2

    def test_no_provenance_error_type_exists_yet(self):
        import core.hmm_engine as he
        assert not hasattr(he, "ModelProvenanceError")

    def test_load_source_contains_no_raise_statement(self):
        """
        Checks executable lines only — load()'s docstring legitimately uses
        the word "raise" while explaining that it does not.
        """
        import re
        src = inspect.getsource(HMMEngine.load)
        body = re.sub(r'"""(.*?)"""', "", src, flags=re.S)   # strip the docstring
        assert not re.search(r"^\s*raise\b", body, flags=re.M), (
            "load() must not refuse anything in this step"
        )

    def test_orchestrator_load_failure_handling_unchanged(self):
        """The broad except-and-retrain behaviour must be untouched here."""
        body = inspect.getsource(Orchestrator._load_or_train_hmm)
        assert "except Exception as exc:" in body
        assert "ModelProvenanceError" not in body


# ---------------------------------------------------------------------------
# Atomic save
# ---------------------------------------------------------------------------

class TestAtomicSave:

    def test_successful_save_leaves_no_temp_file(self, fitted_engine, tmp_path):
        dest = tmp_path / "m.pkl"
        fitted_engine.save(str(dest))
        assert dest.exists()
        assert list(tmp_path.glob("*.tmp")) == []

    def test_successful_save_produces_a_readable_artifact(self, fitted_engine, tmp_path):
        dest = tmp_path / "m.pkl"
        fitted_engine.save(str(dest))
        assert _read(dest)["n_regimes"] == fitted_engine.n_regimes

    def test_creates_missing_parent_directory(self, fitted_engine, tmp_path):
        dest = tmp_path / "deep" / "nested" / "m.pkl"
        fitted_engine.save(str(dest))
        assert dest.exists()

    def test_failed_serialization_preserves_previous_artifact(
        self, fitted_engine, tmp_path
    ):
        dest = _write(tmp_path / "m.pkl", _v1_payload("1Day", "PREVIOUS"))
        before = dest.read_bytes()

        with patch("core.hmm_engine.pickle.dump", side_effect=RuntimeError("boom")):
            with pytest.raises(RuntimeError, match="boom"):
                fitted_engine.save(str(dest))

        assert dest.exists(), "previous artifact was destroyed"
        assert dest.read_bytes() == before, "previous artifact was modified"
        assert _read(dest)["training_symbol"] == "PREVIOUS"

    def test_failed_serialization_cleans_up_temp_file(self, fitted_engine, tmp_path):
        dest = tmp_path / "m.pkl"
        with patch("core.hmm_engine.pickle.dump", side_effect=RuntimeError("boom")):
            with pytest.raises(RuntimeError):
                fitted_engine.save(str(dest))
        assert list(tmp_path.glob("*.tmp")) == [], "temp file left behind"

    def test_failed_first_save_creates_no_destination(self, fitted_engine, tmp_path):
        dest = tmp_path / "m.pkl"
        with patch("core.hmm_engine.pickle.dump", side_effect=RuntimeError("boom")):
            with pytest.raises(RuntimeError):
                fitted_engine.save(str(dest))
        assert not dest.exists()

    def test_save_does_not_open_destination_directly(self):
        """Static guard against a regression to in-place overwrite."""
        src = inspect.getsource(HMMEngine.save)
        assert 'open(path, "wb")' not in src
        assert ".replace(" in src, "atomic replace is missing"

    def test_temp_file_is_in_the_destination_directory(self, fitted_engine, tmp_path):
        """Cross-filesystem renames are not atomic; the temp must be a sibling."""
        src = inspect.getsource(HMMEngine.save)
        assert "with_name(" in src or "with_suffix(" in src
        assert "tempfile" not in src, "must not use a system temp directory"

    def test_round_trip_after_atomic_save(self, fitted_engine, tmp_path, full_config):
        dest = tmp_path / "m.pkl"
        fitted_engine.training_timeframe = "1Day"
        fitted_engine.training_symbol = TEST_SYMBOL
        fitted_engine.save(str(dest))

        reloaded = HMMEngine(full_config["hmm"])
        reloaded.load(str(dest))
        assert reloaded.n_regimes == fitted_engine.n_regimes
        assert reloaded.training_timeframe == "1Day"
        assert reloaded.training_symbol == TEST_SYMBOL


# ---------------------------------------------------------------------------
# Backwards compatibility for in-memory callers
# ---------------------------------------------------------------------------

class TestInMemoryCallersUnaffected:

    def test_fit_still_accepts_features_only(
        self, engine, synthetic_bars_600, full_config
    ):
        """The walk-forward backtester calls fit(features) with no provenance."""
        from core.feature_engineering import FeatureEngineer
        feats = FeatureEngineer(config=full_config).compute_features(synthetic_bars_600)

        engine.fit(feats.iloc[:120])

        assert engine.n_regimes > 0
        assert engine.training_timeframe is None
        assert engine.training_symbol is None

    def test_provenance_args_are_keyword_only(self):
        sig = inspect.signature(HMMEngine.fit)
        for name in ("timeframe", "symbol"):
            assert sig.parameters[name].kind is inspect.Parameter.KEYWORD_ONLY
            assert sig.parameters[name].default is None

    def test_backtester_fit_call_shape_unchanged(self):
        from core import backtester
        assert "engine.fit(is_features)" in inspect.getsource(backtester)
