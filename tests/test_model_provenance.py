"""
tests/test_model_provenance.py

Newly saved HMM artifacts must record the frequency and symbol they were
trained on, and the save must be atomic. Legacy artifacts must keep loading
exactly as before.

Provenance is ENFORCED: a legacy, malformed, unsupported, or mismatched
artifact is refused before inference, and a refusal must never trigger
automatic retraining. TestProvenanceIsNowEnforced carries the inverted form of
the temporary migration assertions from the previous step.

Fabricated payloads and tmp_path only. The real models/hmm_model.pkl is never
opened for writing, never deleted, and never used as a fixture.
"""
import hashlib
import inspect
import os
import pickle
import stat
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from core.feature_engineering import FEATURE_NAMES
from core.hmm_engine import HMMEngine, ModelProvenanceError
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

N_FEATURES = len(FEATURE_NAMES)


def _load(engine, path, timeframe="1Day", symbol=TEST_SYMBOL, n_features=None):
    """load() with the expectations it now requires."""
    engine.load(
        str(path),
        expected_timeframe=timeframe,
        expected_symbol=symbol,
        expected_n_features=N_FEATURES if n_features is None else n_features,
    )


class TestProvenanceIsNowEnforced:
    """
    MIGRATED FROM STEP 20B. That step deliberately pinned the permissive
    migration behaviour — legacy, mismatched, malformed, and future-schema
    artifacts all loaded. Each of those assertions is inverted here, so the
    transition from migration state to enforcement is explicit in history.
    """

    # -- was: test_legacy_payload_loads ------------------------------------
    def test_legacy_payload_now_refused(self, engine, tmp_path):
        path = _write(tmp_path / "legacy.pkl", _legacy_payload())
        with pytest.raises(ModelProvenanceError, match="LEGACY"):
            _load(engine, path)

    def test_legacy_refusal_message_points_to_train_only(self, engine, tmp_path):
        path = _write(tmp_path / "legacy.pkl", _legacy_payload())
        with pytest.raises(ModelProvenanceError) as exc:
            _load(engine, path)
        assert "--mode train-only" in str(exc.value)

    # -- was: test_v1_matching_payload_loads (still accepted) --------------
    def test_v1_matching_payload_still_loads(self, engine, tmp_path):
        path = _write(tmp_path / "v1.pkl", _v1_payload("1Day", TEST_SYMBOL))
        _load(engine, path)
        assert engine.training_timeframe == "1Day"
        assert engine.training_symbol == TEST_SYMBOL
        assert engine.artifact_schema_version == 1

    # -- was: test_mismatched_timeframe_still_loads_in_this_step -----------
    def test_mismatched_timeframe_now_refused(self, engine, tmp_path):
        path = _write(tmp_path / "mismatch.pkl", _v1_payload("1Hour", TEST_SYMBOL))
        with pytest.raises(ModelProvenanceError, match="trained on 1Hour"):
            _load(engine, path, timeframe="1Day")

    # -- was: test_malformed_provenance_still_loads_in_this_step -----------
    @pytest.mark.parametrize("bad", [None, "", "   ", 123, 1.5, [], {"a": 1}, True])
    def test_malformed_timeframe_now_refused(self, engine, tmp_path, bad):
        path = _write(tmp_path / "bad.pkl", _v1_payload(bad, TEST_SYMBOL))
        with pytest.raises(ModelProvenanceError, match="malformed training_timeframe"):
            _load(engine, path)

    def test_unsupported_stored_timeframe_now_refused(self, engine, tmp_path):
        path = _write(tmp_path / "bad.pkl", _v1_payload("5Min", TEST_SYMBOL))
        with pytest.raises(ModelProvenanceError, match="not a supported timeframe"):
            _load(engine, path)

    # -- was: test_future_schema_version_still_loads_in_this_step ----------
    def test_future_schema_version_now_refused(self, engine, tmp_path):
        path = _write(tmp_path / "v2.pkl", _v1_payload(schema=2))
        with pytest.raises(ModelProvenanceError, match="newer than this code"):
            _load(engine, path)

    # -- was: test_no_provenance_error_type_exists_yet ---------------------
    def test_provenance_error_type_now_exists(self):
        import core.hmm_engine as he
        assert hasattr(he, "ModelProvenanceError")
        assert issubclass(he.ModelProvenanceError, Exception)

    def test_provenance_error_is_not_a_valueerror(self):
        """
        It must be separable from ordinary load errors so the orchestrator can
        catch it without also catching corruption.
        """
        assert not issubclass(ModelProvenanceError, ValueError)
        assert not issubclass(ValueError, ModelProvenanceError)

    # -- was: test_load_source_contains_no_raise_statement -----------------
    def test_load_now_validates_before_mutating_state(self, engine, tmp_path):
        """A refused artifact must leave the engine untouched."""
        path = _write(tmp_path / "legacy.pkl", _legacy_payload())
        with pytest.raises(ModelProvenanceError):
            _load(engine, path)
        assert engine.model is None
        assert engine.n_regimes == 0
        assert engine.training_timeframe is None

    # -- was: test_orchestrator_load_failure_handling_unchanged ------------
    def test_orchestrator_now_handles_provenance_separately(self):
        body = inspect.getsource(Orchestrator._load_or_train_hmm)
        assert "except ModelProvenanceError:" in body
        assert "except Exception as exc:" in body
        assert body.index("except ModelProvenanceError:") < body.index(
            "except Exception as exc:"
        ), "the provenance handler must precede the broad handler"

    def test_load_requires_explicit_expectations(self, engine, tmp_path):
        """Fail closed: a model cannot be loaded without stated expectations."""
        path = _write(tmp_path / "v1.pkl", _v1_payload())
        with pytest.raises(TypeError):
            engine.load(str(path))

    def test_load_does_not_read_expectations_from_config(self):
        src = inspect.getsource(HMMEngine.load)
        assert "bar_timeframe" not in src
        assert "self.config" not in src


# ---------------------------------------------------------------------------
# Full load matrix
# ---------------------------------------------------------------------------

class TestLoadMatrix:
    """Every row of the required accept/refuse matrix."""

    def test_valid_all_match_accepts(self, engine, tmp_path):
        path = _write(tmp_path / "a.pkl", _v1_payload("1Day", TEST_SYMBOL))
        _load(engine, path)
        assert engine.n_regimes == 3

    @pytest.mark.parametrize("runtime_alias", ["1Day", "1day", "day", "Day"])
    def test_canonical_equivalent_runtime_alias_accepts(
        self, engine, tmp_path, runtime_alias
    ):
        """artifact "1Day" + runtime "day" must match."""
        path = _write(tmp_path / "a.pkl", _v1_payload("1Day", TEST_SYMBOL))
        _load(engine, path, timeframe=runtime_alias)
        assert engine.training_timeframe == "1Day"

    @pytest.mark.parametrize(
        "artifact_tf, runtime_tf",
        [("1Day", "1Hour"), ("1Hour", "1Day"), ("1Min", "1Day"), ("1Day", "1Min")],
    )
    def test_frequency_mismatch_refuses_both_directions(
        self, engine, tmp_path, artifact_tf, runtime_tf
    ):
        path = _write(tmp_path / "a.pkl", _v1_payload(artifact_tf, TEST_SYMBOL))
        with pytest.raises(ModelProvenanceError):
            _load(engine, path, timeframe=runtime_tf)

    def test_symbol_mismatch_refuses(self, engine, tmp_path):
        path = _write(tmp_path / "a.pkl", _v1_payload("1Day", "SPY"))
        with pytest.raises(ModelProvenanceError, match="trained on 'SPY'"):
            _load(engine, path, symbol="QQQ")

    def test_no_ticker_aliasing_is_invented(self, engine, tmp_path):
        """SPY and any other symbol are never treated as equivalent."""
        path = _write(tmp_path / "a.pkl", _v1_payload("1Day", "SPY"))
        for other in ("spy", " SPY", "SPY ", "VOO", "SPXL"):
            with pytest.raises(ModelProvenanceError):
                _load(HMMEngine({}), path, symbol=other)

    @pytest.mark.parametrize("bad", [None, "", "   ", 42, 3.5, [], {}, True])
    def test_malformed_symbol_refuses(self, engine, tmp_path, bad):
        payload = _v1_payload("1Day", TEST_SYMBOL)
        payload["training_symbol"] = bad
        path = _write(tmp_path / "a.pkl", payload)
        with pytest.raises(ModelProvenanceError, match="malformed training_symbol"):
            _load(engine, path)

    def test_missing_symbol_key_refuses(self, engine, tmp_path):
        payload = _v1_payload()
        del payload["training_symbol"]
        path = _write(tmp_path / "a.pkl", payload)
        with pytest.raises(ModelProvenanceError, match="malformed training_symbol"):
            _load(engine, path)

    def test_feature_count_mismatch_refuses(self, engine, tmp_path):
        payload = _v1_payload()
        payload["n_features"] = N_FEATURES + 1
        path = _write(tmp_path / "a.pkl", payload)
        with pytest.raises(ModelProvenanceError, match="feature"):
            _load(engine, path)

    @pytest.mark.parametrize("bad", [None, 0, -1, "14", 14.0, [], True])
    def test_malformed_feature_count_refuses(self, engine, tmp_path, bad):
        payload = _v1_payload()
        payload["n_features"] = bad
        path = _write(tmp_path / "a.pkl", payload)
        with pytest.raises(ModelProvenanceError, match="n_features"):
            _load(engine, path)

    @pytest.mark.parametrize("bad", [None, "1", 1.0, [], {}, 0, -1, True])
    def test_malformed_schema_version_refuses(self, engine, tmp_path, bad):
        path = _write(tmp_path / "a.pkl", _v1_payload(schema=bad))
        with pytest.raises(ModelProvenanceError):
            _load(engine, path)

    def test_ordinary_corrupt_pickle_raises_ordinary_error_not_provenance(
        self, engine, tmp_path
    ):
        """Corruption must stay recoverable — it is NOT a provenance failure."""
        path = tmp_path / "corrupt.pkl"
        path.write_bytes(b"this is not a pickle")
        with pytest.raises(Exception) as exc:
            _load(engine, path)
        assert not isinstance(exc.value, ModelProvenanceError)

    def test_expected_feature_count_comes_from_the_feature_schema(self):
        """Not a magic number: it is len(FEATURE_NAMES)."""
        body = inspect.getsource(Orchestrator._load_or_train_hmm)
        assert "len(FEATURE_NAMES)" in body
        assert N_FEATURES == 14


# ---------------------------------------------------------------------------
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
        reloaded.load(
            str(dest),
            expected_timeframe="1Day",
            expected_symbol=TEST_SYMBOL,
            expected_n_features=fitted_engine._n_features,
        )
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


# ---------------------------------------------------------------------------
# Auto-retrain boundary + stale-artifact ordering
# ---------------------------------------------------------------------------

class _Harness:
    """
    Bare Orchestrator wired for _load_or_train_hmm only.

    _train_hmm and market_data are mocks, so "not called" is a real assertion:
    a provenance refusal must reach neither. No client, no network, no fit.
    """

    def __init__(self, tmp_path, payload=None, age_days=0, config=None):
        self.dir = tmp_path
        self.path = tmp_path / "hmm_model.pkl"
        if payload is not None:
            _write(self.path, payload)
            if age_days:
                old = time.time() - age_days * 86400
                os.utime(self.path, (old, old))
        self.digest_before = (
            hashlib.sha256(self.path.read_bytes()).hexdigest()
            if self.path.exists() else None
        )
        self.mtime_before = self.path.stat().st_mtime_ns if self.path.exists() else None

        orc = object.__new__(Orchestrator)
        orc.config = config or {"hmm": {}, "system": {}, "broker": {}}
        orc._model_path = str(self.path)
        orc._model_max_age_days = 7
        orc._primary = TEST_SYMBOL
        orc.market_data = MagicMock(name="market_data")
        orc._train_hmm = MagicMock(name="_train_hmm", return_value="RETRAINED")
        orc.feature_engineer = MagicMock(name="feature_engineer")
        self.orc = orc

    def assert_artifact_unchanged(self):
        assert self.path.exists(), "artifact was deleted"
        assert hashlib.sha256(self.path.read_bytes()).hexdigest() == self.digest_before
        assert self.path.stat().st_mtime_ns == self.mtime_before

    def assert_no_retrain_and_no_fetch(self):
        assert not self.orc._train_hmm.called, "provenance refusal triggered a retrain"
        assert not self.orc.market_data.get_latest_bars.called, (
            "provenance refusal fetched market data"
        )
        assert not self.orc.market_data.method_calls, (
            f"market_data was touched: {self.orc.market_data.method_calls}"
        )


class TestAutoRetrainBoundary:
    """
    The critical fix. A ModelProvenanceError must abort startup — never reach
    the broad handler that retrains, fetches data, and overwrites the file.
    """

    def test_provenance_refusal_propagates(self, tmp_path):
        h = _Harness(tmp_path, _legacy_payload())
        with pytest.raises(ModelProvenanceError):
            h.orc._load_or_train_hmm()

    def test_provenance_refusal_does_not_retrain(self, tmp_path):
        h = _Harness(tmp_path, _legacy_payload())
        with pytest.raises(ModelProvenanceError):
            h.orc._load_or_train_hmm()
        h.assert_no_retrain_and_no_fetch()

    def test_provenance_refusal_does_not_fetch_market_data(self, tmp_path):
        h = _Harness(tmp_path, _v1_payload("1Hour", TEST_SYMBOL))
        with pytest.raises(ModelProvenanceError):
            h.orc._load_or_train_hmm()
        h.assert_no_retrain_and_no_fetch()

    def test_provenance_refusal_does_not_modify_the_artifact(self, tmp_path):
        h = _Harness(tmp_path, _v1_payload("1Day", "OTHERSYM"))
        with pytest.raises(ModelProvenanceError):
            h.orc._load_or_train_hmm()
        h.assert_artifact_unchanged()

    def test_ordinary_corruption_still_retrains(self, tmp_path):
        """Recovery for genuine corruption is preserved."""
        h = _Harness(tmp_path)
        h.path.write_bytes(b"not a pickle")
        h.orc._train_hmm.reset_mock()
        assert h.orc._load_or_train_hmm() == "RETRAINED"
        assert h.orc._train_hmm.called

    def test_missing_artifact_still_trains_from_scratch(self, tmp_path):
        h = _Harness(tmp_path)          # no payload written
        assert h.orc._load_or_train_hmm() == "RETRAINED"
        assert h.orc._train_hmm.called

    def test_valid_fresh_artifact_is_returned_not_retrained(self, tmp_path):
        h = _Harness(tmp_path, _v1_payload("1Day", TEST_SYMBOL), age_days=0)
        result = h.orc._load_or_train_hmm()
        assert result != "RETRAINED"
        assert isinstance(result, HMMEngine)
        assert result.training_timeframe == "1Day"
        assert not h.orc._train_hmm.called


class TestStaleArtifactOrdering:
    """
    The loophole Step 19 found: staleness was checked BEFORE load(), so a
    stale artifact was retrained without its provenance ever being read.

    The real artifact is >97 days old against a 7-day threshold, so without
    this ordering fix enforcement would never fire on this machine.
    """

    def test_provenance_is_checked_before_the_staleness_decision(self):
        body = inspect.getsource(Orchestrator._load_or_train_hmm)
        assert body.index("hmm.load(") < body.index("st_mtime"), (
            "staleness is still evaluated before provenance"
        )

    # -- the required 6-row matrix -----------------------------------------

    def test_valid_fresh_loads(self, tmp_path):
        h = _Harness(tmp_path, _v1_payload("1Day", TEST_SYMBOL), age_days=1)
        result = h.orc._load_or_train_hmm()
        assert isinstance(result, HMMEngine)
        assert not h.orc._train_hmm.called

    def test_valid_stale_retrains(self, tmp_path):
        """Existing staleness policy is preserved for a VALID artifact."""
        h = _Harness(tmp_path, _v1_payload("1Day", TEST_SYMBOL), age_days=99)
        assert h.orc._load_or_train_hmm() == "RETRAINED"
        assert h.orc._train_hmm.called

    def test_legacy_fresh_refuses_without_retrain(self, tmp_path):
        h = _Harness(tmp_path, _legacy_payload(), age_days=1)
        with pytest.raises(ModelProvenanceError, match="LEGACY"):
            h.orc._load_or_train_hmm()
        h.assert_no_retrain_and_no_fetch()
        h.assert_artifact_unchanged()

    def test_legacy_stale_refuses_without_retrain(self, tmp_path):
        """
        The case that matters most: the real artifact's shape. Staleness must
        NOT become a bypass around the provenance boundary.
        """
        h = _Harness(tmp_path, _legacy_payload(), age_days=99)
        with pytest.raises(ModelProvenanceError, match="LEGACY"):
            h.orc._load_or_train_hmm()
        h.assert_no_retrain_and_no_fetch()
        h.assert_artifact_unchanged()

    def test_mismatched_fresh_refuses_without_retrain(self, tmp_path):
        h = _Harness(tmp_path, _v1_payload("1Hour", TEST_SYMBOL), age_days=1)
        with pytest.raises(ModelProvenanceError):
            h.orc._load_or_train_hmm()
        h.assert_no_retrain_and_no_fetch()
        h.assert_artifact_unchanged()

    def test_mismatched_stale_refuses_without_retrain(self, tmp_path):
        h = _Harness(tmp_path, _v1_payload("1Hour", TEST_SYMBOL), age_days=99)
        with pytest.raises(ModelProvenanceError):
            h.orc._load_or_train_hmm()
        h.assert_no_retrain_and_no_fetch()
        h.assert_artifact_unchanged()


class TestMigrationPathPreserved:
    """
    `--mode train-only` remains the operator-controlled recovery path. Never
    executed against real data here — mocks and tmp_path only.
    """

    def test_train_only_never_loads_the_existing_artifact(self):
        body = inspect.getsource(Orchestrator.run_train_only)
        assert ".load(" not in body
        assert "_load_or_train_hmm" not in body
        assert "_startup" not in body

    def test_train_only_saves_with_daily_provenance(self):
        body = inspect.getsource(Orchestrator.run_train_only)
        assert "timeframe=TRAINING_TIMEFRAME" in body
        assert "symbol=training_symbol" in body
        assert "hmm.save(self._model_path)" in body

    def test_train_only_produces_a_loadable_v1_artifact(
        self, fitted_engine, tmp_path
    ):
        """
        End-to-end on the write/read pair train-only relies on: fit with
        provenance, atomic save, then a load that now enforces it.
        """
        fitted_engine.training_timeframe = canonicalize_timeframe(TRAINING_TIMEFRAME)
        fitted_engine.training_symbol = TEST_SYMBOL
        dest = tmp_path / "hmm_model.pkl"
        fitted_engine.save(str(dest))

        engine = HMMEngine({})
        engine.load(
            str(dest),
            expected_timeframe=TRAINING_TIMEFRAME,
            expected_symbol=TEST_SYMBOL,
            expected_n_features=fitted_engine._n_features,
        )
        assert engine.artifact_schema_version == 1
        assert engine.training_timeframe == "1Day"

    def test_refusal_message_names_the_recovery_command(self, engine, tmp_path):
        for payload in (_legacy_payload(), _v1_payload("1Hour", TEST_SYMBOL)):
            path = _write(tmp_path / "a.pkl", payload)
            with pytest.raises(ModelProvenanceError) as exc:
                _load(engine, path)
            assert "train-only" in str(exc.value)


# ---------------------------------------------------------------------------
# Artifact permissions (umask-independent)
# ---------------------------------------------------------------------------

def _mode(path) -> int:
    return stat.S_IMODE(os.stat(path).st_mode)


class TestSavedArtifactIsOwnerOnly:
    """
    A saved model must end up 0o600 regardless of the process umask.

    The atomic save creates a temporary file with tmp.open("wb"), which honours
    the umask (0o644 under the common 022), and Path.replace() carries that
    mode onto the destination. Without an explicit chmod the artifact silently
    became world-readable — observed on the first real save after atomicity
    was introduced. The chmod must also happen BEFORE the replace, so the
    destination is never briefly visible at a looser mode.
    """

    def test_new_save_is_600(self, fitted_engine, tmp_path):
        dest = tmp_path / "m.pkl"
        fitted_engine.save(str(dest))
        assert _mode(dest) == 0o600, oct(_mode(dest))

    @pytest.mark.parametrize("umask_value", [0o000, 0o022, 0o002, 0o077])
    def test_600_under_any_umask(self, fitted_engine, tmp_path, umask_value):
        """Permissive umasks must not loosen the artifact."""
        dest = tmp_path / "m.pkl"
        previous = os.umask(umask_value)
        try:
            fitted_engine.save(str(dest))
        finally:
            os.umask(previous)
        assert _mode(dest) == 0o600, f"umask {oct(umask_value)} -> {oct(_mode(dest))}"

    def test_replacing_a_600_artifact_stays_600(self, fitted_engine, tmp_path):
        dest = _write(tmp_path / "m.pkl", _v1_payload())
        os.chmod(dest, 0o600)
        fitted_engine.save(str(dest))
        assert _mode(dest) == 0o600

    def test_replacing_a_644_artifact_becomes_600(self, fitted_engine, tmp_path):
        """The exact situation the real artifact was in after migration."""
        dest = _write(tmp_path / "m.pkl", _v1_payload())
        os.chmod(dest, 0o644)
        assert _mode(dest) == 0o644
        fitted_engine.save(str(dest))
        assert _mode(dest) == 0o600, "a loose existing mode was preserved"

    def test_mode_is_declared_not_inherited(self):
        """Static: the implementation must chmod, not rely on umask."""
        src = inspect.getsource(HMMEngine.save)
        assert "os.chmod(tmp" in src, "temp file is not hardened"
        assert src.index("os.chmod(tmp") < src.index("tmp.replace(dest)"), (
            "chmod must precede the replace, or the destination is briefly loose"
        )
        assert HMMEngine.ARTIFACT_MODE == 0o600

    def test_contents_and_provenance_survive_hardening(self, fitted_engine, tmp_path):
        """Permission work must not disturb the payload."""
        fitted_engine.training_timeframe = "1Day"
        fitted_engine.training_symbol = TEST_SYMBOL
        dest = tmp_path / "m.pkl"
        fitted_engine.save(str(dest))

        assert _mode(dest) == 0o600
        engine = HMMEngine({})
        engine.load(
            str(dest),
            expected_timeframe="1Day",
            expected_symbol=TEST_SYMBOL,
            expected_n_features=fitted_engine._n_features,
        )
        assert engine.artifact_schema_version == 1
        assert engine.training_timeframe == "1Day"
        assert engine.n_regimes == fitted_engine.n_regimes


class TestPermissionFailureSemantics:
    """A chmod or replace failure must leave the previous artifact intact."""

    @staticmethod
    def _existing(tmp_path):
        dest = _write(tmp_path / "m.pkl", _v1_payload("1Day", "PREVIOUS"))
        os.chmod(dest, 0o600)
        return dest, dest.read_bytes()

    def test_failed_chmod_preserves_destination(self, fitted_engine, tmp_path):
        dest, before = self._existing(tmp_path)
        with patch("core.hmm_engine.os.chmod", side_effect=PermissionError("nope")):
            with pytest.raises(PermissionError):
                fitted_engine.save(str(dest))

        assert dest.exists(), "previous artifact was destroyed"
        assert dest.read_bytes() == before
        assert _read(dest)["training_symbol"] == "PREVIOUS"
        assert _mode(dest) == 0o600

    def test_failed_chmod_cleans_up_temp(self, fitted_engine, tmp_path):
        dest, _ = self._existing(tmp_path)
        with patch("core.hmm_engine.os.chmod", side_effect=PermissionError("nope")):
            with pytest.raises(PermissionError):
                fitted_engine.save(str(dest))
        assert list(tmp_path.glob("*.tmp")) == [], "temp left behind after chmod failure"

    def test_failed_replace_preserves_destination(self, fitted_engine, tmp_path):
        dest, before = self._existing(tmp_path)
        with patch("pathlib.Path.replace", side_effect=OSError("cross-device")):
            with pytest.raises(OSError):
                fitted_engine.save(str(dest))

        assert dest.exists()
        assert dest.read_bytes() == before
        assert _mode(dest) == 0o600

    def test_failed_replace_cleans_up_temp(self, fitted_engine, tmp_path):
        dest, _ = self._existing(tmp_path)
        with patch("pathlib.Path.replace", side_effect=OSError("cross-device")):
            with pytest.raises(OSError):
                fitted_engine.save(str(dest))
        assert list(tmp_path.glob("*.tmp")) == []

    def test_failed_serialization_preserves_destination_and_mode(
        self, fitted_engine, tmp_path
    ):
        dest, before = self._existing(tmp_path)
        with patch("core.hmm_engine.pickle.dump", side_effect=RuntimeError("boom")):
            with pytest.raises(RuntimeError):
                fitted_engine.save(str(dest))

        assert dest.read_bytes() == before
        assert _mode(dest) == 0o600
        assert list(tmp_path.glob("*.tmp")) == []

    def test_successful_save_leaves_no_temp_and_hardens(self, fitted_engine, tmp_path):
        dest = tmp_path / "m.pkl"
        fitted_engine.save(str(dest))
        assert dest.exists()
        assert _mode(dest) == 0o600
        assert list(tmp_path.glob("*.tmp")) == []
