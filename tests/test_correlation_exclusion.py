"""
tests/test_correlation_exclusion.py -- R2-B5 correlation self-exclusion.

Offline and deterministic. Every bar series is synthetic and seeded, the
autouse guard hard-fails any socket, and no test touches a broker.

WHAT B5 CLOSES. `validate_signal` step 14 passed
`portfolio.positions.keys()` straight into `check_correlation`, and that
mapping INCLUDES the candidate whenever it is already held. So the loop
computed `corr(SPY, SPY) == 1.0`.

The damage was not a redundant rejection. `max_corr` takes the MAXIMUM over
holdings, so a self term of 1.0 SATURATES the statistic and discards every
other measurement:

    check_correlation("SPY", ["SPY", <holding correlated 0.11>])  ->  reject

Every add-to-position BUY was therefore refused regardless of the
portfolio's real diversification, and the ~1.2 s of bar fetches that
produced the genuine evidence was thrown away. `TestSaturation` pins that
specific mechanism, because it is the part that makes B5 a correctness fix
rather than a tidy-up.

THE FIX: one comprehension inside `check_correlation`, before the existing
empty-set guard, so an excluded candidate costs ZERO bar fetches. Filtering
in the callee rather than the caller keeps the cross-symbol invariant with
the method that owns it -- it is public, and a future caller would otherwise
re-arm the same trap.

SELF MEANS EXACT STRING EQUALITY. No uppercasing, slash stripping, aliasing
or normalization layer. For equities every producer already emits the
canonical uppercase ticker.

SINCE CLOSED BY R2-B6, and this file's pins migrated accordingly (see
TestCryptoBoundaryResolvedByB6):

  1. Alpaca's POSITIONS endpoint names the HELD ASSET slash-free, so a held
     crypto position arrives as "BTCUSD" while the signal names the TRADABLE
     PAIR "BTC/USD". B5's exact-string exclusion did not cover it, and the
     holding was invisible to correlation entirely because
     `_is_crypto("BTCUSD")` is False. B6 canonicalizes at the correlation
     boundary via `core/symbol_policy.py`.
  2. `pd.Series(bars["close"].values)` discarded the DatetimeIndex, so
     `align` joined on POSITION rather than date. B6 builds date-indexed
     closes, samples both series onto their common normalized-date grid, and
     differences only afterwards.

Full coverage of both lives in tests/test_symbol_policy.py and
tests/test_correlation_alignment.py. This file remains the authority on B5's
self-exclusion, which B6 left intact -- it now operates on canonical forms.

STILL OPEN -- R2-B7: `PositionTracker` keys, `PortfolioState` outside
correlation, `current_weights`/crypto rebalance and trailing-stop routing all
still carry the broker form.

NOT TOUCHED, and pinned unchanged below: thresholds (0.85 / 0.70), lookback
(60, requested as +5), `pct_change().dropna()`, positional alignment,
`np.corrcoef`, `abs()`, maximum-over-holdings, the `len < 10` skip, per-pair
and whole-call fail-open behaviour, the dormant "reduce" result, and the
`TOTAL_EXPOSURE` rejection reason.

---------------------------------------------------------------------------
NETWORK ISOLATION -- see the module docstring of
tests/test_initial_buy_pricing.py for the corrected whole-suite instrument
(a file named exactly `sitecustomize.py`, blocking operations rather than
the socket type, validated with positive AND negative controls before any
result is trusted).
"""

import ast
import inspect
import re
import socket
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest

from core.market_data import Quote
from core.risk_manager import (
    CircuitBreakerStatus,
    PortfolioState,
    RejectionReason,
    RiskDecision,
    RiskManager,
    TradeSignal,
)


# ---------------------------------------------------------------------------
# Offline guard
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    def _refuse(*_a, **_k):
        raise AssertionError("network access attempted in an offline test")
    monkeypatch.setattr(socket.socket, "connect", _refuse, raising=True)
    monkeypatch.setattr(socket.socket, "connect_ex", _refuse, raising=True)
    monkeypatch.setattr(time, "sleep", lambda *_a, **_k: None)
    yield


# ---------------------------------------------------------------------------
# Deterministic fixture
# ---------------------------------------------------------------------------

NOW = datetime(2026, 9, 14, 17, 30, 0, tzinfo=timezone.utc)
FRIDAY = pd.Timestamp("2026-09-11 20:00:00+00:00")
CRYPTO_BAR = pd.Timestamp(NOW) - pd.Timedelta(hours=1)

N_BARS = 70
_IDX = pd.date_range("2026-06-01", periods=N_BARS, freq="D", tz="UTC")


def _frame(returns):
    return pd.DataFrame({"close": 100.0 * np.cumprod(1.0 + returns / 200.0)},
                        index=_IDX)


def _rets(frame):
    """Exactly the return series the production arithmetic builds."""
    return pd.Series(frame["close"].values).pct_change().dropna()


def _abs_corr(frame_a, frame_b):
    """Exactly the correlation the production arithmetic computes."""
    x, y = _rets(frame_a).align(_rets(frame_b), join="inner")
    return abs(float(np.corrcoef(x.to_numpy(dtype=float),
                                 y.to_numpy(dtype=float))[0, 1]))


def _mix_to(base, noise, target, sign=1.0):
    """
    A series whose production-computed |corr| against `_frame(base)` is
    within 1e-6 of *target*, found by bisection on the mixing weight.

    Bisected rather than hand-picked because the correlation of a MIXED
    series is not the mixing weight: `0.78 * base + 0.626 * noise` measured
    0.6942, which sits BELOW the 0.70 reduce threshold and silently turned a
    "reduce" test into an "ok" test. Threshold behaviour must be pinned on
    MEASURED correlations.
    """
    anchor = _frame(base)
    lo, hi, out = 0.0, 1.0, None
    for _ in range(200):
        mid = (lo + hi) / 2.0
        out = _frame(sign * (mid * base
                             + np.sqrt(max(1.0 - mid * mid, 0.0)) * noise))
        if _abs_corr(anchor, out) < target:
            lo = mid
        else:
            hi = mid
    return out


def _build_bars():
    """
    Seeded series with MEASURED pairwise |corr| against SPY:

        SPY   1.0000   (identity -- the artifact)
        QQQ   0.9435   above the 0.85 reject threshold
        TLT   0.9524   negative signed; tests abs() is preserved
        MID   0.7800   inside 0.70-0.85 -> "reduce", not "reject"
        IND   0.0084   below both thresholds
    """
    rng = np.random.default_rng(7)
    base = rng.normal(0, 1, N_BARS)
    noise_mid = rng.normal(0, 1, N_BARS)
    bars = {
        "SPY": _frame(base),
        "QQQ": _frame(0.95 * base + 0.312 * rng.normal(0, 1, N_BARS)),
        "TLT": _frame(-0.95 * base + 0.312 * rng.normal(0, 1, N_BARS)),
        "MID": _mix_to(base, noise_mid, 0.78),
        "IND": _frame(rng.normal(0, 1, N_BARS)),
    }
    # Fewer than 10 aligned returns -> the pair must be SKIPPED.
    bars["SHORT"] = pd.DataFrame({"close": [100.0, 101.0, 102.0, 103.0,
                                            104.0, 105.0]},
                                 index=_IDX[:6])
    # Crypto, slash-bearing (the canonical signal/market-data form).
    bars["BTC/USD"] = _frame(0.10 * base + rng.normal(0, 1, N_BARS))
    return bars


BARS = _build_bars()

RISK_CONFIG = {
    "risk": {
        "correlation_reduce_threshold": 0.70,
        "correlation_reject_threshold": 0.85,
        "correlation_lookback_days": 60,
        "min_position_dollars": 100.0,
        "max_single_position": 0.95,
        "max_exposure": 5.0,
        "max_leverage": 5.0,
        "max_sector_exposure": 1.0,
        "max_concurrent": 50,
        "max_daily_trades": 500,
        "duplicate_window_seconds": 0.0,
        "equity_max_spread_bps": 100,
        "crypto_max_spread_bps": {"BTC/USD": 15, "ETH/USD": 15,
                                  "SOL/USD": 25},
        "equity_quote_max_age_seconds": 15,
        "crypto_quote_max_age_seconds": 300,
    },
    "broker": {"crypto_symbols": ["BTC/USD", "ETH/USD", "SOL/USD"]},
}


class MD:
    """Counting, offline bar source. Records every fetch, in order."""

    def __init__(self, bars=None, raises=None):
        self.fetches = []
        self.requested_n = []
        self._bars = BARS if bars is None else bars
        self._raises = raises

    def get_latest_bars(self, symbol, n=300, timeframe="1Day"):
        self.fetches.append(symbol)
        self.requested_n.append(n)
        if self._raises is not None:
            raise self._raises
        if symbol not in self._bars:
            raise KeyError(f"no bars for {symbol}")
        return self._bars[symbol]


def rm(bars=None, raises=None, lock_file_path=None):
    """A RiskManager with a counting market-data source."""
    md = MD(bars=bars, raises=raises)
    return RiskManager(RISK_CONFIG, market_data=md), md


def true_corr(a, b):
    """The correlation the production arithmetic would produce for a pair."""
    ra = pd.Series(BARS[a]["close"].values).pct_change().dropna()
    rb = pd.Series(BARS[b]["close"].values).pct_change().dropna()
    x, y = ra.align(rb, join="inner")
    return float(np.corrcoef(x.to_numpy(dtype=float),
                             y.to_numpy(dtype=float))[0, 1])


_TQ = '"' * 3


def _code_only(src):
    src = (src if isinstance(src, str) else inspect.getsource(src))
    src = re.sub(_TQ + ".*?" + _TQ, "", src, flags=re.S)
    src = re.sub("'''.*?'''", "", src, flags=re.S)
    return "\n".join(
        l for l in src.splitlines() if not l.strip().startswith("#"))


def _read(path):
    import pathlib
    return (pathlib.Path(__file__).resolve().parent.parent / path).read_text()


def _repo_root():
    import pathlib
    return pathlib.Path(__file__).resolve().parent.parent


# ===========================================================================
# 0. THE FIXTURE ITSELF  (a fixture whose correlations are wrong proves
#    nothing, so assert them before relying on them)
# ===========================================================================

class TestFixtureIsSound:

    def test_pairwise_correlations_are_as_intended(self):
        assert true_corr("SPY", "SPY") == pytest.approx(1.0, abs=1e-12)
        assert true_corr("SPY", "QQQ") > 0.85
        assert true_corr("SPY", "TLT") < -0.85
        assert 0.70 < abs(true_corr("SPY", "MID")) < 0.85
        assert abs(true_corr("SPY", "IND")) < 0.70

    def test_short_series_has_fewer_than_ten_returns(self):
        rets = pd.Series(BARS["SHORT"]["close"].values).pct_change().dropna()
        assert len(rets) < 10


# ===========================================================================
# A. SELF EXCLUSION  (required 1-8)
# ===========================================================================

class TestSelfExclusion:

    def test_1_self_only_returns_ok(self):
        """Was 'reject' before B5 -- a pure identity artifact."""
        r, _ = rm()
        assert r.check_correlation("SPY", ["SPY"]) == "ok"

    def test_2_self_only_performs_zero_bar_fetches(self):
        r, md = rm()
        assert r.check_correlation("SPY", ["SPY"]) == "ok"
        assert md.fetches == []

    def test_3_self_plus_other_matches_other_alone(self):
        a, _ = rm()
        b, _ = rm()
        assert (a.check_correlation("SPY", ["SPY", "QQQ"])
                == b.check_correlation("SPY", ["QQQ"]))

    def test_4_fetch_lists_are_identical(self):
        a, md_a = rm()
        b, md_b = rm()
        a.check_correlation("SPY", ["SPY", "QQQ"])
        b.check_correlation("SPY", ["QQQ"])
        assert md_a.fetches == md_b.fetches == ["SPY", "QQQ"]

    def test_4b_equivalence_holds_across_every_outcome(self):
        """Not just the reject case: ok, reduce and reject alike."""
        for other in ("QQQ", "TLT", "MID", "IND"):
            a, md_a = rm()
            b, md_b = rm()
            with_self = a.check_correlation("SPY", ["SPY", other])
            without = b.check_correlation("SPY", [other])
            assert with_self == without, other
            assert md_a.fetches == md_b.fetches, other

    def test_5_repeated_self_matches_other_alone(self):
        a, md_a = rm()
        b, md_b = rm()
        assert (a.check_correlation("SPY", ["SPY", "SPY", "QQQ"])
                == b.check_correlation("SPY", ["QQQ"]))
        assert md_a.fetches == md_b.fetches

    def test_5b_every_occurrence_is_removed_not_just_the_first(self):
        r, md = rm()
        r.check_correlation("SPY", ["SPY", "QQQ", "SPY", "SPY"])
        assert md.fetches.count("SPY") == 1, "only the CANDIDATE fetch"
        assert md.fetches == ["SPY", "QQQ"]

    def test_6_only_self_repeated_returns_ok_with_zero_fetches(self):
        r, md = rm()
        assert r.check_correlation("SPY", ["SPY", "SPY"]) == "ok"
        assert md.fetches == []

    def test_7_empty_list_preserves_existing_ok_and_zero_fetches(self):
        r, md = rm()
        assert r.check_correlation("SPY", []) == "ok"
        assert md.fetches == []

    def test_8_candidate_not_held_is_unchanged(self):
        r, md = rm()
        assert r.check_correlation("SPY", ["QQQ", "IND"]) == "reject"
        assert md.fetches == ["SPY", "QQQ", "IND"]

    def test_8b_no_market_data_still_short_circuits(self):
        assert RiskManager(RISK_CONFIG).check_correlation("SPY", ["QQQ"]) == "ok"

    def test_8c_filter_runs_before_the_empty_set_guard(self):
        """
        Ordering is the whole reason the only-self case costs zero fetches.
        """
        code = _code_only(RiskManager.check_correlation)
        # R2-B6 canonicalizes first, so the self-filter now compares against
        # the canonical `candidate` rather than the raw `symbol`.
        assert (code.index("canonicalize_symbol(")
                < code.index("if s != candidate")
                < code.index("self._market_data is None or not existing_symbols"))

    def test_8d_caller_does_not_filter_redundantly(self):
        """One enforcement point. Step 14 still passes the raw keys."""
        code = _code_only(_read("core/risk_manager.py"))
        assert ("self.check_correlation(signal.symbol, "
                "list(portfolio.positions.keys()))" in code)


# ===========================================================================
# B. THE SATURATION MECHANISM  (why B5 is a correctness fix)
# ===========================================================================

class TestSaturation:

    def test_self_term_used_to_override_genuine_diversification(self):
        """
        The case that proves the defect DISCARDED evidence rather than
        merely duplicating a rejection: the one distinct holding correlates
        at 0.11, far below both thresholds.
        """
        assert abs(true_corr("SPY", "IND")) < 0.70
        r, _ = rm()
        assert r.check_correlation("SPY", ["SPY", "IND"]) == "ok"
        # ...and the pre-B5 arithmetic on the same inputs yielded 1.0:
        assert true_corr("SPY", "SPY") == pytest.approx(1.0, abs=1e-12)

    def test_max_over_holdings_is_still_a_maximum(self):
        """
        Self-exclusion must not weaken the max: one correlated holding among
        many uncorrelated ones must still reject.
        """
        r, _ = rm()
        assert r.check_correlation(
            "SPY", ["SPY", "IND", "QQQ", "IND"]) == "reject"


# ===========================================================================
# C. GENUINE CORRELATION  (required 9-15)
# ===========================================================================

class TestGenuineCorrelation:

    def test_9_high_positive_correlation_still_rejects(self):
        assert true_corr("SPY", "QQQ") > 0.85
        r, _ = rm()
        assert r.check_correlation("SPY", ["QQQ"]) == "reject"
        r2, _ = rm()
        assert r2.check_correlation("SPY", ["SPY", "QQQ"]) == "reject"

    def test_10_low_correlation_returns_ok(self):
        r, _ = rm()
        assert r.check_correlation("SPY", ["IND"]) == "ok"

    def test_11_negative_correlation_still_rejects_because_abs_remains(self):
        assert true_corr("SPY", "TLT") < -0.85
        r, _ = rm()
        assert r.check_correlation("SPY", ["TLT"]) == "reject"
        code = _code_only(RiskManager.check_correlation)
        assert "abs(corr)" in code, "abs() must be preserved"

    @staticmethod
    def _pair_at(target, *, at_least):
        """
        Two synthetic series whose production-computed |corr| brackets
        *target*, returning the endpoint on the requested side.

        Bisection converges to a value within ~1e-9 of the target from
        EITHER side, and `>=` is an inclusive boundary, so returning the
        midpoint makes an at-threshold test a coin flip -- it first returned
        "reduce" instead of "reject" for exactly that reason. So the two
        bracketing endpoints are kept and the requested one is returned,
        with its measured correlation asserted to be on the correct side.

        at_least=True  -> |corr| >= target  (must reject)
        at_least=False -> |corr| <  target  (must not reject)
        """
        rng = np.random.default_rng(11)
        base = rng.normal(0, 1, N_BARS)
        noise = rng.normal(0, 1, N_BARS)
        a = _frame(base)

        def build(w):
            return _frame(w * base
                          + np.sqrt(max(1.0 - w * w, 0.0)) * noise)

        lo, hi = 0.0, 1.0
        for _ in range(200):
            mid = (lo + hi) / 2.0
            if _abs_corr(a, build(mid)) < target:
                lo = mid
            else:
                hi = mid

        w = hi if at_least else lo
        b = build(w)
        achieved = _abs_corr(a, b)
        if at_least:
            assert achieved >= target, (achieved, target)
        else:
            assert achieved < target, (achieved, target)
        return a, b, achieved

    def test_12_exactly_at_threshold_rejects(self):
        """`>=` is inclusive: 0.85 must reject, not pass."""
        a, b, achieved = self._pair_at(0.85, at_least=True)
        assert achieved >= 0.85
        assert achieved == pytest.approx(0.85, abs=1e-6), (
            "must sit ON the boundary, not comfortably above it")
        r, _ = rm(bars={"A": a, "B": b})
        assert r.check_correlation("A", ["B"]) == "reject"

    def test_13_just_below_threshold_does_not_reject(self):
        a, b, achieved = self._pair_at(0.85, at_least=False)
        assert achieved < 0.85
        assert achieved == pytest.approx(0.85, abs=1e-6), (
            "must sit just BELOW the boundary")
        r, _ = rm(bars={"A": a, "B": b})
        assert r.check_correlation("A", ["B"]) != "reject"

    def test_14_reduce_band_is_computed_unchanged(self):
        assert 0.70 < abs(true_corr("SPY", "MID")) < 0.85
        r, _ = rm()
        assert r.check_correlation("SPY", ["MID"]) == "reduce"
        r2, _ = rm()
        assert r2.check_correlation("SPY", ["SPY", "MID"]) == "reduce"

    def test_15_caller_still_acts_only_on_reject(self):
        """
        "reduce" remains DORMANT. B5 must not be mistaken for wiring it up.
        """
        code = _code_only(_read("core/risk_manager.py"))
        assert 'if corr_check == "reject":' in code
        assert 'corr_check == "reduce"' not in code
        assert 'elif corr_check' not in code


# ===========================================================================
# D. DATA / ERROR SEMANTICS  (required 16-21)
# ===========================================================================

class TestDataSemantics:

    def test_16_lookback_remains_sixty(self):
        r, _ = rm()
        assert r._corr_lookback == 60
        assert r._corr_reject == 0.85
        assert r._corr_reduce == 0.70

    def test_17_equity_request_still_resolves_to_lookback_plus_five(self):
        """
        MIGRATED BY R2-B6. The literal `self._corr_lookback + 5` moved into
        `symbol_policy.source_bars_required`, which still returns 65 for the
        configured 60 on the EQUITY branch -- so the equity request is
        unchanged -- while crypto now requests more, because 65 crypto
        calendar bars contain only ~46 equity sessions. Full coverage in
        tests/test_symbol_policy.py and tests/test_correlation_alignment.py.
        """
        from core.symbol_policy import source_bars_required
        r, md = rm()
        r.check_correlation("SPY", ["QQQ"])
        assert md.requested_n == [65, 65]
        assert source_bars_required(60, is_crypto=False) == 65
        assert source_bars_required(60, is_crypto=True) > 65
        helper = _code_only(RiskManager._correlation_closes)
        assert "source_bars_required" in helper
        assert "self._corr_lookback" in helper

    def test_18_insufficient_aligned_returns_still_skipped(self):
        r, md = rm()
        assert r.check_correlation("SPY", ["SHORT"]) == "ok"
        assert md.fetches == ["SPY", "SHORT"], "the pair was still fetched"

    def test_18b_a_skipped_pair_does_not_mask_a_real_one(self):
        r, _ = rm()
        assert r.check_correlation("SPY", ["SHORT", "QQQ"]) == "reject"

    def test_19_per_pair_fetch_failure_still_skipped(self):
        r, _ = rm()
        assert r.check_correlation("SPY", ["MISSING"]) == "ok"
        r2, _ = rm()
        assert r2.check_correlation("SPY", ["MISSING", "QQQ"]) == "reject"

    def test_20_whole_call_failure_still_returns_ok(self):
        """Candidate fetch failure -> outer except -> FAIL-OPEN."""
        r, _ = rm(raises=RuntimeError("data source down"))
        assert r.check_correlation("SPY", ["QQQ"]) == "ok"

    #: The COMPLETE executable body of `check_correlation`, docstring
    #: stripped and normalised through `ast.unparse`. Pinning the whole body
    #: rather than diffing against a commit is deliberate -- the first
    #: version of this test compared against `git show HEAD:...`, which means
    #: "the parent" only until the change is committed, after which HEAD IS
    #: the change and the diff is empty. It passed pre-commit and failed
    #: post-commit. A literal pin cannot rot that way and catches ANY future
    #: edit.
    #:
    #: Lines are attributed to the step that introduced them:
    #:   B5 -- the self-exclusion filter
    #:   B6 -- canonicalization, and the date-aware common-grid evidence
    #:   pre-B5 -- the formula, thresholds and fail-open structure, which
    #:             neither step touched
    EXPECTED_BODY = [
        "def check_correlation(self, symbol: str, "
        "existing_symbols: list[str]) -> str:",
        # --- R2-B6: canonicalize BEFORE identity or evidence ---
        "    candidate = canonicalize_symbol(symbol, self._symbol_map)",
        "    if existing_symbols:",
        "        existing_symbols = [canonicalize_symbol(s, "
        "self._symbol_map) for s in existing_symbols]",
        # --- R2-B5: self-exclusion, now on canonical forms ---
        "    if existing_symbols:",
        "        existing_symbols = [s for s in existing_symbols "
        "if s != candidate]",
        # --- pre-B5: the empty-set guard ---
        "    if self._market_data is None or not existing_symbols:",
        "        return 'ok'",
        "    try:",
        # --- R2-B6: date-indexed closes, common grid, sample then diff ---
        "        cand_close = self._correlation_closes(candidate)",
        "        max_corr = 0.0",
        "        for sym in existing_symbols:",
        "            try:",
        "                other_close = self._correlation_closes(sym)",
        "                grid = cand_close.index.intersection("
        "other_close.index).sort_values()",
        "                r_series = cand_close.reindex(grid)"
        ".pct_change().dropna()",
        "                o_series = other_close.reindex(grid)"
        ".pct_change().dropna()",
        "                r = r_series.to_numpy(dtype=float)",
        "                o = o_series.to_numpy(dtype=float)",
        # --- pre-B5: minimum sample, formula, thresholds, fail-open ---
        "                if len(r) < 10:",
        "                    logger.debug('check_correlation: %s vs %s "
        "skipped -- only %d comparable return(s) on %d common date(s); "
        "minimum is 10.', candidate, sym, len(r), len(grid))",
        "                    continue",
        "                corr = float(np.corrcoef(r, o)[0, 1])",
        "                max_corr = max(max_corr, abs(corr))",
        "            except Exception:",
        "                continue",
        "        if max_corr >= self._corr_reject:",
        "            return 'reject'",
        "        if max_corr >= self._corr_reduce:",
        "            return 'reduce'",
        "        return 'ok'",
        "    except Exception as exc:",
        "        logger.warning('check_correlation failed for %s: %s', "
        "symbol, exc)",
        "        return 'ok'",
    ]

    @staticmethod
    def _executable_body():
        tree = ast.parse(_read("core/risk_manager.py"))
        for node in ast.walk(tree):
            if (isinstance(node, ast.FunctionDef)
                    and node.name == "check_correlation"):
                body = node.body
                if (body and isinstance(body[0], ast.Expr)
                        and isinstance(body[0].value, ast.Constant)
                        and isinstance(body[0].value.value, str)):
                    node.body = body[1:]
                return ast.unparse(node).splitlines()
        raise AssertionError("check_correlation not found")

    def test_21_only_the_input_filter_changed(self):
        """
        The whole method body is pinned, so B5's contribution is provably
        the two-line filter and every pre-existing line is provably intact.
        """
        assert self._executable_body() == self.EXPECTED_BODY

    def test_21a_b5_self_filter_is_still_exactly_two_lines(self):
        """
        MIGRATED BY R2-B6. B5's filter is unchanged, but canonicalization now
        precedes it, so it sits at lines 4-5 instead of 1-2 -- and it now
        compares against the CANONICAL candidate, which is what makes
        "BTCUSD" recognisable as "BTC/USD".
        """
        body = self._executable_body()
        b5_lines = ["    if existing_symbols:",
                    "        existing_symbols = "
                    "[s for s in existing_symbols if s != candidate]"]
        assert body[4:6] == b5_lines, body[:8]
        # ...and B6's canonicalization is what precedes it.
        assert "canonicalize_symbol" in body[1]
        assert "canonicalize_symbol" in body[3]

    def test_21b_formula_tokens_all_still_present(self):
        """
        MIGRATED BY R2-B6. The EVIDENCE tokens changed -- `get_latest_bars`
        moved into `_correlation_closes`, and positional
        `align(other_rets, join="inner")` became an explicit common-date
        grid. The FORMULA tokens did not change and are still pinned here.
        """
        code = _code_only(RiskManager.check_correlation)
        for token in ("pct_change().dropna()", "np.corrcoef",
                      "abs(corr)", "max(max_corr", "len(r) < 10",
                      "self._corr_reject", "self._corr_reduce"):
            assert token in code, token
        # The evidence construction is now date-aware, not positional.
        assert 'align(other_rets, join="inner")' not in code
        assert "index.intersection(" in code
        assert "reindex(grid)" in code
        # ...and the fetch moved to the helper, which still requests bars.
        assert "get_latest_bars" in _code_only(
            RiskManager._correlation_closes)

    def test_21c_no_caching_batching_or_parallelism_added(self):
        code = _code_only(RiskManager.check_correlation)
        for forbidden in ("lru_cache", "_cache", "ThreadPool", "asyncio",
                          "concurrent", "get_bars_multi", "executor"):
            assert forbidden not in code, forbidden


# ===========================================================================
# E. RISKDECISION  (required 22-24)
# ===========================================================================

class TestRiskDecision:

    def _portfolio(self, symbols):
        return PortfolioState(
            equity=100_000.0, buying_power=100_000.0,
            positions={s: 5_000.0 for s in symbols},
            sector_exposure={})

    def _rm_with_quote(self, md):
        return RiskManager(
            RISK_CONFIG, market_data=md, now_fn=lambda: NOW,
            quote_fetcher=lambda s: Quote(
                symbol=s, bid=99.95, ask=100.05, mid=100.0, spread=0.1,
                spread_pct=float("nan"),
                quote_asof=pd.Timestamp(NOW) - pd.Timedelta(seconds=1)))

    def _signal(self, symbol="SPY"):
        return TradeSignal(
            symbol=symbol, side="buy", entry_price=100.0, stop_loss=90.0,
            proposed_weight=0.1, bid=0.0, ask=0.0,
            market_data_asof=(CRYPTO_BAR if "/" in symbol else FRIDAY),
            regime_asof=FRIDAY, regime_name="low_vol")

    def test_22_genuine_correlation_still_rejects_with_total_exposure(self):
        r = self._rm_with_quote(MD())
        dec = r.validate_signal(self._signal("SPY"),
                                self._portfolio(["QQQ"]))
        assert not dec.approved
        assert dec.reason is RejectionReason.TOTAL_EXPOSURE
        assert "correlation" in dec.message

    def test_23_self_only_no_longer_causes_a_rejection(self):
        r = self._rm_with_quote(MD())
        dec = r.validate_signal(self._signal("SPY"),
                                self._portfolio(["SPY"]))
        assert dec.approved, dec.message
        assert dec.reason is RejectionReason.APPROVED

    def test_24_held_symbol_with_uncorrelated_holdings_proceeds(self):
        """
        The end-to-end case B5 exists for: an add-to-position BUY whose
        other holdings are genuinely uncorrelated is APPROVED, where before
        B5 the self term rejected it regardless.
        """
        r = self._rm_with_quote(MD())
        dec = r.validate_signal(self._signal("SPY"),
                                self._portfolio(["SPY", "IND"]))
        assert dec.approved, dec.message

    def test_24b_and_a_correlated_holding_still_blocks_it(self):
        r = self._rm_with_quote(MD())
        dec = r.validate_signal(self._signal("SPY"),
                                self._portfolio(["SPY", "QQQ"]))
        assert not dec.approved
        assert dec.reason is RejectionReason.TOTAL_EXPOSURE

    def test_24c_reduce_band_does_not_reject_end_to_end(self):
        """"reduce" is dormant, so a 0.78 correlation must still approve."""
        r = self._rm_with_quote(MD())
        dec = r.validate_signal(self._signal("SPY"),
                                self._portfolio(["SPY", "MID"]))
        assert dec.approved, dec.message


# ===========================================================================
# F. CROSS-STEP PRESERVATION  (required 25-30)
# ===========================================================================

class TestPreservation:

    def test_25_b2_quote_gate_unchanged(self):
        """One fetch, and the validated bid/ask still attach to the signal."""
        calls = []

        def fetch(sym):
            calls.append(sym)
            return Quote(symbol=sym, bid=99.95, ask=100.05, mid=100.0,
                         spread=0.1, spread_pct=float("nan"),
                         quote_asof=pd.Timestamp(NOW) - pd.Timedelta(
                             seconds=1))

        sig = TradeSignal(symbol="SPY", side="buy", entry_price=100.0,
                          stop_loss=90.0, proposed_weight=0.1,
                          bid=0.0, ask=0.0, market_data_asof=FRIDAY,
                          regime_asof=FRIDAY)
        r = RiskManager(RISK_CONFIG, market_data=MD(), now_fn=lambda: NOW,
                        quote_fetcher=fetch)
        dec = r.validate_signal(
            sig, PortfolioState(equity=100_000.0, buying_power=100_000.0,
                                positions={}, sector_exposure={}))
        assert dec.approved, dec.message
        assert len(calls) == 1
        assert (sig.bid, sig.ask) == (99.95, 100.05)

    def test_26_b4_initial_buy_limit_is_still_the_ask(self):
        from core.order_executor import OrderExecutor
        code = _code_only(OrderExecutor._initial_buy_limit_from_evidence)
        assert "return ask, None" in code
        for forbidden in ("round(", "_offset_pct", "entry_price"):
            assert forbidden not in code

    def test_27_b3a_reconciliation_unchanged(self):
        from core.order_executor import OrderExecutor
        code = _code_only(OrderExecutor._reconcile_for_retry)
        assert "_plan_from_remaining" in code
        assert "already_filled" in code

    def test_28_b3b_retry_still_uses_a_new_verdict_ask(self):
        from core.order_executor import OrderExecutor
        code = _code_only(OrderExecutor._submit_bounded_retry)
        assert "limit_price = verdict.ask" in code
        assert "signal.ask" not in code
        assert code.count("self._quote_fetcher(") == 1

    def test_29_b3c_crypto_minimum_enforcement_unchanged(self):
        from core.order_executor import OrderExecutor
        code = _code_only(OrderExecutor._crypto_quantity_refusal)
        assert "quantity_below_minimum" in code
        assert "assess_quantity" in code

    def test_30_sell_never_enters_the_correlation_step(self):
        code = _code_only(_read("core/risk_manager.py"))
        i = code.index("self.check_correlation(")
        window = code[max(0, i - 200):i]
        assert 'signal.side == "buy"' in window
        # ...and behaviourally: a SELL does not fetch a single bar.
        md = MD()
        r = RiskManager(RISK_CONFIG, market_data=md, now_fn=lambda: NOW)
        sig = TradeSignal(symbol="SPY", side="sell", entry_price=100.0,
                          stop_loss=110.0, proposed_weight=0.1,
                          market_data_asof=FRIDAY, regime_asof=FRIDAY)
        r.validate_signal(
            sig, PortfolioState(equity=100_000.0, buying_power=100_000.0,
                                positions={"SPY": 5_000.0},
                                sector_exposure={}))
        assert md.fetches == []


# ===========================================================================
# G. CRYPTO BOUNDARY -- closed by R2-B6; R2-B7 still open
#    (required 31-33)
# ===========================================================================

class TestCryptoBoundaryResolvedByB6:
    """
    FLIPPED BY R2-B6. This class was written to assert the crypto gaps were
    OPEN, so B5 could not be mistaken for closing them. B6 has now closed
    both:

      * SYMBOL FORM -- holdings are canonicalized at the correlation
        boundary, so a broker-reported "BTCUSD" is recognised as the
        configured "BTC/USD" pair and excluded as self. `test_32` inverts
        from "is NOT treated as the same symbol" to "IS".
      * ALIGNMENT -- closes are date-indexed and sampled onto a common
        normalized-date grid before differencing, so positional alignment is
        gone. `test_33b` inverts from "left defective on purpose" to
        "positional alignment is impossible".

    Full coverage lives in tests/test_symbol_policy.py and
    tests/test_correlation_alignment.py; what remains here is the boundary
    check that B5's own behaviour still holds on canonical forms.

    R2-B7 REMAINS OPEN, and is a DIFFERENT problem: `PositionTracker` keys,
    `PortfolioState` outside correlation, `current_weights`/crypto rebalance
    and trailing-stop routing all still carry the broker form. B6 created
    the authority and applied it at one consumer.
    """

    def test_31_slash_bearing_crypto_self_is_excluded(self):
        r, md = rm()
        assert r.check_correlation("BTC/USD", ["BTC/USD"]) == "ok"
        assert md.fetches == []

    def test_32_slash_free_form_is_now_recognised_as_the_same_symbol(self):
        """
        RESOLVED, R2-B6. "BTCUSD" canonicalizes to "BTC/USD" and is
        therefore excluded as self, with ZERO bar fetches -- where before B6
        it was fetched as a distinct holding and silently skipped.
        """
        r, md = rm()
        assert r.check_correlation("BTC/USD", ["BTCUSD"]) == "ok"
        assert md.fetches == [], (
            "if this fails, canonicalization stopped recognising the broker "
            "form as the configured pair")

    def test_32b_a_different_pair_remains_a_genuine_comparison(self):
        """Exclusion must not become blanket suppression of crypto."""
        r, md = rm()
        r.check_correlation("BTC/USD", ["ETHUSD"])
        assert md.fetches == ["BTC/USD", "ETH/USD"]
        assert "ETHUSD" not in md.fetches

    def test_32c_the_classifier_itself_is_unchanged(self):
        """
        `_is_crypto` was correct all along; the boundary upstream was wrong.
        B6 fixed the boundary and left the classifier alone.
        """
        from core.market_data import MarketData
        assert MarketData._is_crypto("BTC/USD") is True
        assert MarketData._is_crypto("BTCUSD") is False

    def test_33_b7_is_documented_as_the_remaining_work(self):
        arch = _read("docs/ARCHITECTURE.md")
        runbook = _read("docs/RUNBOOK.md")
        assert "R2-B6" in arch
        assert "R2-B7" in arch and "R2-B7" in runbook
        assert "BTCUSD" in arch

    def test_33b_positional_alignment_is_now_impossible(self):
        """
        FLIPPED BY R2-B6. This asserted that `.values` still discarded the
        DatetimeIndex. It no longer does, and the evidence is built on a
        common normalized-date grid.
        """
        code = _code_only(RiskManager.check_correlation)
        helper = _code_only(RiskManager._correlation_closes)
        assert 'pd.Series(bars["close"].values)' not in code + helper
        assert 'pd.Series(other_bars["close"].values)' not in code + helper
        assert 'bars["close"].copy()' in helper
        assert ".normalize()" in helper
        assert "index.intersection(" in code
        assert 'align(other_rets, join="inner")' not in code


# ===========================================================================
# H. NETWORK  (required 34)
# ===========================================================================

class TestNoLiveNetwork:

    def test_34_socket_use_is_refused(self):
        with pytest.raises(AssertionError):
            socket.socket().connect(("127.0.0.1", 9))

    def test_34b_this_module_imports_no_broker_or_client(self):
        """
        Asserted on the module's IMPORT graph rather than on its raw text:
        the previous form scanned its own source and matched the forbidden
        tokens inside its own assertion list -- a test that could only ever
        fail. Over-broad text matching has produced several false failures
        across this series; an AST import check cannot self-match.
        """
        tree = ast.parse(_read("tests/test_correlation_exclusion.py"))
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    imported.add(a.name)
            elif isinstance(node, ast.ImportFrom):
                imported.add(node.module or "")
                for a in node.names:
                    imported.add(f"{node.module or ''}.{a.name}")
        for forbidden in ("core.alpaca_client", "alpaca.trading.client",
                          "dotenv", "core.alpaca_client.AlpacaClient"):
            assert forbidden not in imported, forbidden
        # The only production modules this suite touches:
        assert "core.risk_manager" in imported
