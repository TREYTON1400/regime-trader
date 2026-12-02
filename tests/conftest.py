"""tests/conftest.py — Shared fixtures and markers for the full test suite."""
import contextlib
import os
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest
from unittest.mock import MagicMock

from core.feature_engineering import FeatureEngineer
from core.hmm_engine import HMMEngine
from core.market_data import Quote
from core.risk_manager import PortfolioState


# ---------------------------------------------------------------------------
# Offline execution-quote fakes (R2-B2b)
#
# RiskManager's quote gate needs an injected `symbol -> Quote` callable for
# every BUY. These build one with no client, no MarketData and no network, so
# the whole suite stays offline. Anything that wants to exercise a REFUSAL
# injects its own failing fetcher instead.
# ---------------------------------------------------------------------------

def make_quote(symbol="SPY", bid=399.50, ask=400.50, age_seconds=1.0,
               now=None):
    """One structurally valid, fresh, narrow Quote.

    Default is ~25 bps on a $400 mid -- comfortably inside the 100 bps equity
    backstop, so it passes the gate without sitting near any boundary.
    """
    base = now if now is not None else datetime.now(timezone.utc)
    mid = (ask + bid) / 2.0
    spread = ask - bid
    return Quote(
        symbol=symbol, bid=bid, ask=ask, mid=mid, spread=spread,
        spread_pct=(spread / mid if mid > 0 else float("nan")),
        quote_asof=pd.Timestamp(base) - pd.Timedelta(seconds=age_seconds),
    )


def quote_fetcher(**overrides):
    """A fetcher returning a good quote for any symbol asked about.

    Crypto symbols get crypto-shaped prices so a caller does not have to
    think about which asset class it is exercising.
    """
    def _fetch(symbol):
        if overrides:
            return make_quote(symbol=symbol, **overrides)
        if "/" in str(symbol):
            return make_quote(symbol=symbol, bid=61_000.0, ask=61_060.0)
        return make_quote(symbol=symbol)
    return _fetch


@pytest.fixture
def good_quote_fetcher():
    return quote_fetcher()


# ---------------------------------------------------------------------------
# Order-identity factories (audit F17-5)
#
# `OrderExecutor.submit_order` requires a caller-supplied ENTRY identity, and
# the two retry helpers require one derived from their parent. These build
# them so no test has to restate the shape, and -- more to the point -- so
# that no test can quietly paper over a MISSING intent. There is deliberately
# NO factory that invents an identity on a caller's behalf inside production:
# that is the defect F17-5 removes, and a convenience helper here must never
# become its test-side equivalent.
# ---------------------------------------------------------------------------

def entry_intent(trade_id=None):
    """
    One valid ENTRY identity, as the orchestrator would mint it.

    Minted through `OrderExecutor.generate_trade_id` rather than a local
    `uuid4` so the suite exercises the SAME single minting implementation
    production uses. Pass *trade_id* when a test needs to pin the value.
    """
    from core.order_executor import OrderExecutor
    from core.order_intent import IntentKind, new_intent

    return new_intent(
        trade_id if trade_id is not None else OrderExecutor.generate_trade_id(),
        IntentKind.ENTRY,
        1,
    )


def canonical_trade_id(seed):
    """
    A CANONICAL uuid derived deterministically from a synthetic label.

    WHY THIS EXISTS (audit F17-7). Several suites hand the retry helpers
    synthetic parent ids such as "t1", which reads well and was harmless
    while the retry send was unprotected. It is no longer harmless: a
    protected retry goes through `SubmissionBoundary`, which derives the
    `client_order_id` via `encode_client_order_id`, which requires canonical
    UUID text and refuses anything else rather than sanitising it. That
    refusal is CORRECT -- production trade ids come from
    `OrderExecutor.generate_trade_id` and are always canonical -- so the
    fixtures move to canonical ids rather than the boundary relaxing.

    Deterministic, so a test that names "t1" twice gets the same trade, and
    idempotent, so a caller that already holds a canonical id keeps it.
    """
    import uuid

    try:
        return str(uuid.UUID(str(seed)))
    except (ValueError, AttributeError, TypeError):
        return str(uuid.uuid5(uuid.NAMESPACE_URL,
                              "regime-trader/test-trade/%s" % seed))


def retry_intent(trade_id, kind):
    """
    A retry identity DERIVED from *trade_id*, as `submit_order` derives it.

    Constructed directly rather than through `new_intent` for one reason:
    these tests hand the retry helpers synthetic parent ids such as "t1",
    which `new_intent` correctly refuses as non-canonical UUID text. The
    executor's own precondition checks type, kind and parent trade_id -- not
    canonicality -- so a direct `OrderIntent` exercises exactly what
    production validates without forcing an unrelated rewrite of every
    fixture's trade_id. Ordinal is 1: a retry is never retried.
    """
    from core.order_intent import OrderIntent

    return OrderIntent(trade_id, kind, 1)


# ---------------------------------------------------------------------------
# Journal-session factory (audit F17-5)
#
# TEST AUTHORITY, NOT PRODUCTION AUTHORITY. `allow_create=True` appears here
# because the test owns the temporary path it is creating under -- a fresh
# `tmp_path` that provably held no journal a moment earlier. Production may
# not reason that way: absence there is equally consistent with a journal
# that was deleted or rotated away, which is why obtaining one is a startup
# decision and why `OrderExecutor` never makes it.
#
# POSITIVE PATHS ONLY. Nothing that proves a MISSING session fails closed may
# route through this helper -- it would supply the very thing those tests
# exist to withhold. Negative cases construct their inputs directly, the same
# discipline `entry_intent`/`retry_intent` follow.
# ---------------------------------------------------------------------------

@contextlib.contextmanager
def journal_session(tmp_path, *, account_id="acct-test-0001"):
    """
    One real, open `JournalSession` under *tmp_path*, closed on exit.

    A context manager rather than a bare factory because the session holds
    an exclusive `flock` for its lifetime: a leaked one would refuse the
    next session in the same process, turning an unrelated later test red
    for a reason that has nothing to do with what it asserts.
    """
    from core.mutation_journal import JournalMode
    from core.mutation_journal_session import open_journal_session

    session = open_journal_session(
        mode=JournalMode.PAPER,
        account_id=account_id,
        base=str(tmp_path),
        path=str(tmp_path / "mj" / "paper" / "journal.jsonl"),
        allow_create=True,
    )
    try:
        yield session
    finally:
        session.close()


# ---------------------------------------------------------------------------
# Protected-submission capabilities (audit F17-6)
#
# `OrderExecutor.submit_order`'s initial send is fail-closed: without a
# submission boundary and a mutation lease manager it refuses before touching
# a journal or a broker. Every suite that drives a real submit therefore needs
# a real pair.
#
# REAL PRIMITIVES, NOT DOUBLES, and over a REAL journal. A stand-in boundary
# would be a thing that writes no durable record and a stand-in lease manager a
# thing that admits everything -- so a suite using them would keep passing if
# the executor stopped consulting either. At ~4ms per construction the honest
# version is affordable, and it means these suites exercise the same objects
# production does.
#
# ONE RUNTIME PER CALL, NOT A SHARED ONE. Authority is process-wide and
# permanently revocable: a single shared runtime would let one test's ambiguous
# outcome revoke authority for every test that ran after it, turning an
# unrelated suite red for a reason it never asserted.
# ---------------------------------------------------------------------------

_OPEN_MUTATION_RUNTIMES = []


def protected_capabilities(*, account_id="acct-test-0001"):
    """
    A real `(submission_boundary, mutation_lease_manager)` pair.

    The journal lives in its own temporary directory and the runtime is closed
    after the requesting test, by the autouse fixture below -- the session
    holds an exclusive `flock`, so a leaked one would refuse the next session
    in the same process.
    """
    import tempfile

    from core.mutation_journal import JournalMode
    from core.mutation_journal_session import open_journal_session
    from core.mutation_runtime import MutationRuntime

    tmp = tempfile.mkdtemp(prefix="rt-f17-caps-")
    session = open_journal_session(
        mode=JournalMode.PAPER,
        account_id=account_id,
        base=tmp,
        path=os.path.join(tmp, "mj", "paper", "journal.jsonl"),
        allow_create=True,
    )
    runtime = MutationRuntime(session=session)
    _OPEN_MUTATION_RUNTIMES.append((runtime, tmp))
    return runtime.submission_boundary, runtime.mutation_lease_manager


def mutation_capabilities(*, account_id="acct-test-0001"):
    """
    All THREE real capabilities from ONE runtime, lifecycle-managed here.

    F17 Slice B gives reconciliation a protected cancellation, so a test
    that drives a limit order to timeout now needs a cancel boundary as
    well as a submission boundary. Both must come from the SAME runtime:
    the lease manager -- and therefore the mutation authority the two
    paths serialise against -- is process-wide by design, and handing a
    test two runtimes would give it two authorities that cannot see each
    other's revocations, which is precisely the condition the lease exists
    to make impossible.

    A SIBLING RATHER THAN A WIDER RETURN. `protected_capabilities` has
    twelve callers and most need only the pair; changing its shape would
    edit twelve files to serve five. Both funnel into the same registry
    below, so the autouse fixture closes whatever either handed out.
    """
    import tempfile

    from core.mutation_journal import JournalMode
    from core.mutation_journal_session import open_journal_session
    from core.mutation_runtime import MutationRuntime

    tmp = tempfile.mkdtemp(prefix="rt-f17-caps-")
    session = open_journal_session(
        mode=JournalMode.PAPER,
        account_id=account_id,
        base=tmp,
        path=os.path.join(tmp, "mj", "paper", "journal.jsonl"),
        allow_create=True,
    )
    runtime = MutationRuntime(session=session)
    _OPEN_MUTATION_RUNTIMES.append((runtime, tmp))
    return (runtime.submission_boundary, runtime.mutation_lease_manager,
            runtime.cancel_boundary)


@pytest.fixture(autouse=True)
def _release_protected_capabilities():
    """Close every runtime `protected_capabilities` handed out for this test."""
    import shutil

    yield
    while _OPEN_MUTATION_RUNTIMES:
        runtime, tmp = _OPEN_MUTATION_RUNTIMES.pop()
        try:
            runtime.close()
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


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
            "crypto_symbols": ["BTC/USD"],
            "crypto_allocation_scale": 0.5,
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
            "low_vol_leverage": 1.0,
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
            "duplicate_window_seconds": 60.0,
            "overnight_gap_multiplier": 3.0,
            "overnight_gap_portfolio_pct": 0.02,
            "correlation_reduce_threshold": 0.70,
            "correlation_reject_threshold": 0.85,
            "correlation_lookback_days": 60,
            "leverage_min_confidence": 0.55,
            "leverage_max_flicker_rate": 0.30,
            # Execution spread policy (R2-B2a). Present so RiskManager's
            # R2-B2b quote gate resolves a usable threshold; without it the
            # gate correctly refuses every BUY as SPREAD_THRESHOLD_MISSING.
            # Every crypto symbol in broker.crypto_symbols needs an entry.
            "equity_max_spread_bps": 100,
            "crypto_max_spread_bps": {"BTC/USD": 15},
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
