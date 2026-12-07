"""
tests/test_correlation_alignment.py -- R2-B6 correlation evidence correctness.

Offline and deterministic. Every calendar is synthetic, every price series is
seeded, and no test depends on today's market data. The autouse guard
hard-fails any socket.

WHAT B6 CLOSES. Two defects in the EVIDENCE fed to the correlation formula.
The formula itself is untouched.

1. SYMBOL IDENTITY. Alpaca uses two deliberate representations -- `BTCUSD`
   for the HELD ASSET, `BTC/USD` for the TRADABLE PAIR and market data --
   and `PositionTracker` keys on the broker's form. So a held crypto
   position reached correlation as `BTCUSD` while the signal said
   `BTC/USD`: not self-excluded, and routed to the EQUITY bars endpoint
   (`_is_crypto("BTCUSD")` is False), which returns a (0, 0) frame whose
   `["close"]` raises `KeyError` into the per-pair `except`. Crypto
   holdings were therefore invisible to correlation entirely.

2. TIME. `pd.Series(bars["close"].values)` discarded the DatetimeIndex, so
   `align(join="inner")` joined two assets by ROW POSITION. Measured at the
   production lookback, SPY returned 65 bars spanning 95 calendar days and
   BTC/USD 65 spanning 64 -- the same COUNT over windows a month apart.
   BTC/USD vs SPY read **-0.1401** positionally against **+0.3581**
   correctly aligned: the wrong SIGN, not an imprecise estimate.

THE TWO TRAPS THIS SUITE EXISTS TO CATCH, because both produce code that
looks fixed:

  * ALIGNING ON RAW TIMESTAMPS. Equity daily bars are stamped 00:00
    America/New_York expressed in UTC -- 04:00 under EDT, 05:00 under EST --
    and crypto at 00:00 UTC, so the exact-timestamp intersection is ZERO.
    A "date-aware" fix that preserved the index and aligned on timestamps
    would drop every cross-asset pair below the 10-return minimum: the same
    invisibility, reached differently and much harder to notice.
    `TestRawTimestampsWouldFail` pins that.

  * DIFFERENCING BEFORE SAMPLING. An equity Friday->Monday return spans
    three calendar days. Computing crypto daily returns first and then
    selecting equity dates yields the crypto SUNDAY->Monday return -- one
    day -- and silently discards the weekend move. The correct construction
    SAMPLES the closes onto the common grid FIRST and differences SECOND, so
    both sides measure Friday close -> Monday close.
    `TestHoldingPeriods` pins that with a fixture where the two
    constructions disagree.

SAME-CLASS RESULTS MUST NOT MOVE. Equity/equity and crypto/crypto pairs
already share one contiguous grid, so sampling is a no-op for them and the
correlation is bit-identical to pre-B6. `TestSameClassPreservation` asserts
that to 1e-12 -- B6 is a cross-asset fix and must not disturb anything else.

STILL OPEN -- R2-B7: `PositionTracker` keys, `PortfolioState` outside
correlation, `current_weights`/crypto rebalance, trailing-stop routing and
`modify_stop` lookups all still carry the broker form. B6 creates the
canonical authority and applies it at ONE consumer. See
`TestB7BoundaryRemainsOpen`.

Network isolation for whole-suite runs uses the corrected instrument
recorded in tests/test_initial_buy_pricing.py (a file named exactly
`sitecustomize.py`, blocking operations rather than the socket type,
validated with positive AND negative controls).
"""

import inspect
import math
import re
import socket
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest

from core.market_data import MarketData, Quote
from core.risk_manager import (
    CircuitBreakerStatus,
    PortfolioState,
    RejectionReason,
    RiskDecision,
    RiskManager,
    TradeSignal,
)
from core.symbol_policy import source_bars_required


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
# Synthetic calendars
#
# EDT_STAMP / EST_STAMP reproduce Alpaca's real equity daily-bar stamps:
# 00:00 America/New_York expressed in UTC. Verified against 400 live bars --
# 04:00 UTC under EDT, 05:00 UTC under EST, and `.normalize()` recovered the
# ET session date for every one.
# ---------------------------------------------------------------------------

NOW = datetime(2026, 9, 14, 17, 30, 0, tzinfo=timezone.utc)
FRIDAY = pd.Timestamp("2026-09-11 20:00:00+00:00")

EDT_STAMP = 4      # hours UTC
EST_STAMP = 5
CRYPTO_STAMP = 0

#: A deliberate mid-week market holiday inside the equity calendar.
HOLIDAY = pd.Timestamp("2026-07-03").date()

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


def equity_dates(n=140, *, stamp=EDT_STAMP, skip_holiday=True,
                 start="2026-03-02"):
    """Business days, stamped like a real Alpaca equity daily bar."""
    days = pd.bdate_range(start, periods=n, tz="UTC")
    if skip_holiday:
        days = pd.DatetimeIndex([d for d in days if d.date() != HOLIDAY])
    return pd.DatetimeIndex(
        [d.normalize() + pd.Timedelta(hours=stamp) for d in days])


def et_midnight_dates(n, start):
    """
    Business days stamped at the UTC instant that IS 00:00 America/New_York
    for each date -- i.e. exactly how Alpaca stamps equity daily bars, 04:00
    UTC under EDT and 05:00 UTC under EST.
    """
    local = pd.bdate_range(start, periods=n, tz="America/New_York").normalize()
    return pd.DatetimeIndex(local).tz_convert("UTC")


def crypto_dates(n=200, *, stamp=CRYPTO_STAMP):
    """Every calendar day, stamped 00:00 UTC like a real crypto daily bar."""
    days = pd.date_range("2026-03-02", periods=n, freq="D", tz="UTC")
    return pd.DatetimeIndex(
        [d.normalize() + pd.Timedelta(hours=stamp) for d in days])


def _prices(index, returns):
    return pd.DataFrame(
        {"close": 100.0 * np.cumprod(1.0 + np.asarray(returns) / 200.0)},
        index=index)


class Calendar:
    """
    A deterministic world of CONTINUOUS price paths defined on every calendar
    day. An asset's "bars" are its own calendar's OBSERVATIONS of that path.

    Sampling a continuous path is what makes the fixture faithful, and the
    first version of it was not. Defining a per-DATE return instead means an
    equity Friday->Monday return carries only Monday's draw while the crypto
    Friday->Monday return compounds three -- so even a zero-noise
    cross-asset pair correlated at only ~0.58, bounded by 1/sqrt(3) rather
    than by the assets' actual relationship. A shared path makes both sides
    measure the same endpoint-to-endpoint move, which is precisely the
    property B6 exists to restore.
    """

    def __init__(self, seed=5):
        rng = np.random.default_rng(seed)
        # Starts in January so a window straddling the March DST change is
        # inside the path (test_20b).
        self.days = pd.date_range("2026-01-01", periods=330, freq="D",
                                  tz="UTC").normalize()
        self._factor = np.cumsum(rng.normal(0, 1, len(self.days)))
        self._idio = np.cumsum(rng.normal(0, 1, len(self.days)))
        self._pos = {d: i for i, d in enumerate(self.days)}

    def frame(self, index, *, beta=1.0, noise=0.0):
        """Observe the path `beta*factor + noise*idio` on *index*."""
        level = beta * self._factor + noise * self._idio
        closes = [100.0 * np.exp(level[self._pos[t.normalize()]] / 200.0)
                  for t in index]
        return pd.DataFrame({"close": np.asarray(closes, dtype=float)},
                            index=index)


CAL = Calendar()


def build_bars(*, equity_stamp=EDT_STAMP):
    eq = equity_dates(stamp=equity_stamp)
    cr = crypto_dates()
    return {
        "SPY": CAL.frame(eq, beta=1.0, noise=0.0),
        "QQQ": CAL.frame(eq, beta=1.0, noise=0.30),
        "IND": CAL.frame(eq, beta=0.0, noise=1.0),
        "BTC/USD": CAL.frame(cr, beta=1.0, noise=0.30),
        "ETH/USD": CAL.frame(cr, beta=1.0, noise=0.35),
        "SOL/USD": CAL.frame(cr, beta=0.0, noise=1.0),
    }


BARS = build_bars()


class MD:
    """Recording, offline bar source mirroring MarketData's contract."""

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
            # What the real stack does for an unroutable symbol: an empty
            # frame with NO columns, so ["close"] raises KeyError.
            return pd.DataFrame()
        return self._bars[symbol].iloc[-n:]


def rm(bars=None, raises=None, config=None):
    md = MD(bars=bars, raises=raises)
    return RiskManager(config or RISK_CONFIG, market_data=md), md


def verdict(candidate, held, **kw):
    r, md = rm(**kw)
    return r.check_correlation(candidate, held), md


# --- reference implementations, for comparison only -----------------------

def _closes_by_date(frame):
    s = frame["close"].copy()
    s.index = s.index.normalize()
    return s


def positional_corr(a, b):
    """The PRE-B6 construction: index discarded, aligned by row."""
    ra = pd.Series(a["close"].values).pct_change().dropna()
    rb = pd.Series(b["close"].values).pct_change().dropna()
    x, y = ra.align(rb, join="inner")
    if len(x) < 2:
        return float("nan"), 0
    return float(np.corrcoef(x.to_numpy(dtype=float),
                             y.to_numpy(dtype=float))[0, 1]), len(x)


def sample_then_difference(a, b):
    """The B6 construction: common date grid, sample, THEN difference."""
    ca, cb = _closes_by_date(a), _closes_by_date(b)
    grid = ca.index.intersection(cb.index).sort_values()
    ra = ca.reindex(grid).pct_change().dropna()
    rb = cb.reindex(grid).pct_change().dropna()
    if len(ra) < 2:
        return float("nan"), 0
    return float(np.corrcoef(ra.to_numpy(dtype=float),
                             rb.to_numpy(dtype=float))[0, 1]), len(ra)


def difference_then_sample(a, b):
    """The WRONG date-aware construction: difference first, then select."""
    ca, cb = _closes_by_date(a), _closes_by_date(b)
    ra, rb = ca.pct_change().dropna(), cb.pct_change().dropna()
    grid = ra.index.intersection(rb.index).sort_values()
    if len(grid) < 2:
        return float("nan"), 0
    return float(np.corrcoef(ra.reindex(grid).to_numpy(dtype=float),
                             rb.reindex(grid).to_numpy(dtype=float))[0, 1]), \
        len(grid)


def exact_timestamp_corr(a, b):
    """What aligning on RAW timestamps would produce."""
    ra = a["close"].pct_change().dropna()
    rb = b["close"].pct_change().dropna()
    grid = ra.index.intersection(rb.index)
    return len(grid)


def _code_only(src):
    src = (src if isinstance(src, str) else inspect.getsource(src))
    src = re.sub('"' * 3 + ".*?" + '"' * 3, "", src, flags=re.S)
    src = re.sub("'''.*?'''", "", src, flags=re.S)
    return "\n".join(
        l for l in src.splitlines() if not l.strip().startswith("#"))


def _read(path):
    import pathlib
    return (pathlib.Path(__file__).resolve().parent.parent / path).read_text()


# ===========================================================================
# 0. THE FIXTURE ITSELF
# ===========================================================================

class TestFixtureIsSound:

    def test_equity_calendar_has_no_weekends_and_one_holiday(self):
        idx = equity_dates()
        assert not any(t.dayofweek >= 5 for t in idx)
        assert HOLIDAY not in {t.date() for t in idx}
        assert pd.Timestamp(HOLIDAY).dayofweek == 4      # a Friday

    def test_crypto_calendar_covers_every_weekday(self):
        idx = crypto_dates()
        assert {t.dayofweek for t in idx} == set(range(7))

    def test_stamps_match_the_real_feeds(self):
        assert {t.hour for t in equity_dates(stamp=EDT_STAMP)} == {4}
        assert {t.hour for t in equity_dates(stamp=EST_STAMP)} == {5}
        assert {t.hour for t in crypto_dates()} == {0}


# ===========================================================================
# A. INDEX PRESERVED / POSITION ALIGNMENT IMPOSSIBLE  (required 14-16)
# ===========================================================================

class TestIndexPreserved:

    def test_14_datetime_index_preserved_in_the_evidence(self):
        r, _ = rm()
        close = r._correlation_closes("SPY")
        assert isinstance(close, pd.Series)
        assert isinstance(close.index, pd.DatetimeIndex)
        assert close.index.tz is not None
        assert not isinstance(close.index, pd.RangeIndex)

    def test_14b_source_no_longer_discards_the_index(self):
        code = _code_only(RiskManager.check_correlation)
        helper = _code_only(RiskManager._correlation_closes)
        assert 'pd.Series(bars["close"].values)' not in code + helper
        assert '.values)' not in code
        assert 'bars["close"].copy()' in helper
        assert ".normalize()" in helper

    def test_15_equal_length_series_offset_by_a_month_do_not_correlate(self):
        """
        THE DECISIVE TEST. Two series of identical LENGTH whose dates are a
        month apart. Positionally they align perfectly and produce a
        confident number; by date they share nothing and must be skipped.
        """
        early = pd.date_range("2026-03-02", periods=60, freq="D", tz="UTC")
        late = pd.date_range("2026-06-02", periods=60, freq="D", tz="UTC")
        a = CAL.frame(early, beta=1.0)
        b = CAL.frame(late, beta=1.0)
        assert len(a) == len(b) == 60
        assert len(_closes_by_date(a).index.intersection(
            _closes_by_date(b).index)) == 0

        pos_r, pos_n = positional_corr(a, b)
        assert pos_n == 59 and math.isfinite(pos_r), (
            "the pre-B6 construction produced a confident number here")

        v, md = verdict("A", ["B"], bars={"A": a, "B": b})
        assert v == "ok", "no comparable history must not become a rejection"

    def test_16_zero_common_dates_skips_the_pair(self):
        early = pd.date_range("2026-03-02", periods=60, freq="D", tz="UTC")
        late = pd.date_range("2026-06-02", periods=60, freq="D", tz="UTC")
        bars = {"A": CAL.frame(early, beta=1.0),
                "B": CAL.frame(late, beta=1.0),
                "C": CAL.frame(early, beta=1.0, noise=0.30)}
        # B alone -> nothing comparable -> ok
        assert verdict("A", ["B"], bars=bars)[0] == "ok"
        # ...and a non-overlapping pair must not mask a real one
        assert verdict("A", ["B", "C"], bars=bars)[0] == "reject"

    def test_16b_skip_is_logged_at_debug_not_silent(self, caplog):
        early = pd.date_range("2026-03-02", periods=60, freq="D", tz="UTC")
        late = pd.date_range("2026-06-02", periods=60, freq="D", tz="UTC")
        with caplog.at_level("DEBUG", logger="core.risk_manager"):
            verdict("A", ["B"], bars={"A": CAL.frame(early),
                                      "B": CAL.frame(late)})
        assert "comparable return" in caplog.text
        assert "common date" in caplog.text

    def test_16c_no_new_rejection_reason_was_added(self):
        names = {m.name for m in RejectionReason}
        for invented in ("NO_COMPARABLE_HISTORY", "CORRELATION_UNAVAILABLE",
                         "SYMBOL_UNRESOLVED", "ALIGNMENT_FAILED"):
            assert invented not in names


# ===========================================================================
# B. RAW TIMESTAMPS WOULD FAIL  (required 17-20)
# ===========================================================================

class TestRawTimestampsWouldFail:

    def test_17_exact_timestamp_overlap_is_zero_cross_asset(self):
        """
        Equity 04:00 UTC vs crypto 00:00 UTC. This is why the fix cannot be
        "preserve the index and align on timestamps".
        """
        assert exact_timestamp_corr(BARS["SPY"], BARS["BTC/USD"]) == 0

    def test_17b_and_zero_under_the_est_stamp_too(self):
        est = build_bars(equity_stamp=EST_STAMP)
        assert exact_timestamp_corr(est["SPY"], est["BTC/USD"]) == 0

    def test_18_normalized_dates_produce_real_overlap(self):
        common = _closes_by_date(BARS["SPY"]).index.intersection(
            _closes_by_date(BARS["BTC/USD"]).index)
        assert len(common) > 60
        assert all(t.hour == 0 for t in common)

    def test_18b_and_the_verdict_is_reachable_cross_asset(self):
        """Not merely non-zero overlap: the pair actually gets judged."""
        v, md = verdict("BTC/USD", ["SPY"])
        assert v in ("ok", "reduce", "reject")
        assert md.fetches == ["BTC/USD", "SPY"]

    @pytest.mark.parametrize("start,stamp,label", [
        ("2026-06-01", EDT_STAMP, "EDT 04:00 UTC"),
        ("2026-01-05", EST_STAMP, "EST 05:00 UTC"),
    ])
    def test_19_20_dst_stamps_normalize_to_the_session_date(self, start,
                                                            stamp, label):
        """
        Alpaca stamps equity daily bars at 00:00 America/New_York expressed
        in UTC: 04:00 under EDT, 05:00 under EST. Both must normalize to the
        ET session date, or a DST transition would silently split one
        asset's history into two non-overlapping halves.

        The window is chosen INSIDE one DST regime per case, and the stamp
        is asserted to be the expected hour -- so the test proves the
        normalization for that specific real-world stamp rather than for an
        artificial fixed offset.
        """
        idx = et_midnight_dates(30, start)
        assert {t.hour for t in idx} == {stamp}, label
        et = idx.tz_convert("America/New_York")
        assert {t.strftime("%H:%M") for t in et} == {"00:00"}, label
        assert list(idx.normalize().date) == list(et.normalize().date), label

    def test_20b_a_dst_crossing_history_still_aligns_end_to_end(self):
        """
        One asset whose stamp CHANGES mid-history, as a real year does.
        Under raw timestamps this would fracture; normalized it is one
        continuous series.
        """
        mixed = et_midnight_dates(80, "2026-02-02")   # spans the DST change
        assert {t.hour for t in mixed} == {4, 5}, (
            "the window must straddle a DST transition to be meaningful")
        eq = CAL.frame(mixed, beta=1.0)
        other = CAL.frame(equity_dates(n=80), beta=1.0, noise=0.30)
        v, md = verdict("MIXED", ["OTHER"],
                        bars={"MIXED": eq, "OTHER": other})
        assert v == "reject", "same factor -> high correlation must survive"
        _, n = sample_then_difference(eq, other)
        # The two windows only partially overlap, so the exact count is not
        # the point; a large contiguous run is. Under raw-timestamp
        # alignment the pre- and post-DST halves would not join at all.
        assert n >= 50, n


# ===========================================================================
# C. SAME-CLASS PRESERVATION  (required 21-22)
# ===========================================================================

class TestSameClassPreservation:

    def test_21_equity_equity_is_bit_identical_to_pre_b6(self):
        old_r, old_n = positional_corr(BARS["SPY"], BARS["QQQ"])
        new_r, new_n = sample_then_difference(BARS["SPY"], BARS["QQQ"])
        assert old_n == new_n
        assert abs(old_r - new_r) < 1e-12, (old_r, new_r)

    def test_22_crypto_crypto_is_bit_identical_to_pre_b6(self):
        old_r, old_n = positional_corr(BARS["BTC/USD"], BARS["ETH/USD"])
        new_r, new_n = sample_then_difference(BARS["BTC/USD"],
                                              BARS["ETH/USD"])
        assert old_n == new_n
        assert abs(old_r - new_r) < 1e-12, (old_r, new_r)

    def test_22b_same_class_verdicts_unchanged(self):
        assert verdict("SPY", ["QQQ"])[0] == "reject"
        assert verdict("SPY", ["IND"])[0] == "ok"
        assert verdict("BTC/USD", ["ETH/USD"])[0] == "reject"
        assert verdict("BTC/USD", ["SOL/USD"])[0] == "ok"

    def test_22c_holiday_does_not_disturb_equity_equity(self):
        """Both equity series lack the holiday, so the grid is unaffected."""
        _, n = sample_then_difference(BARS["SPY"], BARS["QQQ"])
        assert HOLIDAY not in {t.date() for t in
                               _closes_by_date(BARS["SPY"]).index}
        assert n == len(BARS["SPY"]) - 1


# ===========================================================================
# D. HOLDING PERIODS  (required 23-28)
# ===========================================================================

class TestHoldingPeriods:

    @staticmethod
    def _fri_mon(grid):
        for i in range(1, len(grid)):
            if (grid[i].dayofweek == 0 and grid[i - 1].dayofweek == 4
                    and (grid[i] - grid[i - 1]).days == 3):
                return grid[i - 1], grid[i]
        raise AssertionError("no Friday->Monday pair on the grid")

    def test_23_equity_fri_mon_compares_against_crypto_fri_mon(self):
        eq = _closes_by_date(BARS["SPY"])
        cr = _closes_by_date(BARS["BTC/USD"])
        grid = eq.index.intersection(cr.index).sort_values()
        fri, mon = self._fri_mon(grid)

        sampled = cr.reindex(grid)
        crypto_fri_mon = sampled[mon] / sampled[fri] - 1.0
        direct_fri_mon = cr[mon] / cr[fri] - 1.0
        assert crypto_fri_mon == pytest.approx(direct_fri_mon, rel=1e-12), (
            "sampling must span the SAME endpoints as the equity return")

    def test_24_sunday_monday_is_not_substituted(self):
        eq = _closes_by_date(BARS["SPY"])
        cr = _closes_by_date(BARS["BTC/USD"])
        grid = eq.index.intersection(cr.index).sort_values()
        fri, mon = self._fri_mon(grid)
        sun = mon - pd.Timedelta(days=1)
        assert sun in cr.index and sun not in grid

        sampled = cr.reindex(grid)
        correct = sampled[mon] / sampled[fri] - 1.0
        wrong = cr[mon] / cr[sun] - 1.0
        assert correct != pytest.approx(wrong, rel=1e-9), (
            "Fri->Mon and Sun->Mon must be different numbers in this fixture")

    def test_25_weekend_movement_is_retained(self):
        """
        The Friday->Monday crypto return must contain the weekend move.
        Compounding Fri->Sat->Sun->Mon must reproduce it.
        """
        cr = _closes_by_date(BARS["BTC/USD"])
        eq = _closes_by_date(BARS["SPY"])
        grid = eq.index.intersection(cr.index).sort_values()
        fri, mon = self._fri_mon(grid)
        sampled = cr.reindex(grid)
        spanning = sampled[mon] / sampled[fri]

        compounded = 1.0
        d = fri
        while d < mon:
            nxt = d + pd.Timedelta(days=1)
            compounded *= cr[nxt] / cr[d]
            d = nxt
        assert spanning == pytest.approx(compounded, rel=1e-12)

        # ...and the weekend leg is genuinely non-trivial in this fixture
        sat, sun = fri + pd.Timedelta(days=1), mon - pd.Timedelta(days=1)
        assert abs(cr[sun] / cr[fri] - 1.0) > 1e-6

    def test_26_mid_week_holiday_spans_the_same_endpoints(self):
        """
        A market holiday behaves exactly like a weekend: it is absent from
        the equity index, so it leaves the grid, and both sides then measure
        the return across the longer gap. No exchange calendar is needed --
        the equity bar index IS the session calendar.
        """
        eq = _closes_by_date(BARS["SPY"])
        cr = _closes_by_date(BARS["BTC/USD"])
        grid = eq.index.intersection(cr.index).sort_values()
        hol = pd.Timestamp(HOLIDAY, tz="UTC")
        assert hol in cr.index, "crypto trades on the holiday"
        assert hol not in eq.index, "equity does not"
        assert hol not in grid

        after = min(t for t in grid if t > hol)
        before = max(t for t in grid if t < hol)
        assert before < hol < after
        sampled = cr.reindex(grid)
        assert (sampled[after] / sampled[before] - 1.0) == pytest.approx(
            cr[after] / cr[before] - 1.0, rel=1e-12)
        # the holiday's own price is traversed, not dropped
        assert cr[hol] > 0

    def test_27_closes_are_sampled_before_pct_change(self):
        """Source-level: reindex must precede pct_change."""
        code = _code_only(RiskManager.check_correlation)
        assert code.index("reindex(grid)") < code.index("pct_change")
        assert "cand_close.reindex(grid).pct_change()" in code
        assert "other_close.reindex(grid).pct_change()" in code
        # and never the reverse
        assert "pct_change().dropna().reindex" not in code

    def test_28_difference_then_sample_gives_a_different_answer(self):
        """
        The regression that makes test_27 meaningful: if the order were
        reversed, the cross-asset correlation would change. If this ever
        fails, the fixture stopped distinguishing the two constructions.
        """
        right, n_r = sample_then_difference(BARS["BTC/USD"], BARS["SPY"])
        wrong, n_w = difference_then_sample(BARS["BTC/USD"], BARS["SPY"])
        assert n_r == n_w > 60
        assert abs(right - wrong) > 1e-6, (right, wrong)

    def test_28b_and_positional_differs_from_both(self):
        pos, _ = positional_corr(BARS["BTC/USD"], BARS["SPY"])
        right, _ = sample_then_difference(BARS["BTC/USD"], BARS["SPY"])
        assert abs(pos - right) > 1e-6


# ===========================================================================
# E. GENUINE CROSS-ASSET CORRELATION  (required 29-31)
# ===========================================================================

class TestGenuineCrossAsset:

    def _cross(self, beta, noise, seed_noise=0.0):
        """A crypto series with a known relationship to the equity factor."""
        cr = crypto_dates()
        return {"SPY": BARS["SPY"],
                "X/USD": CAL.frame(cr, beta=beta, noise=noise)}

    def test_29_high_positive_cross_asset_rejects(self):
        bars = self._cross(beta=1.0, noise=0.10)
        cfg = dict(RISK_CONFIG)
        cfg = {**RISK_CONFIG,
               "broker": {"crypto_symbols": ["X/USD"]}}
        r, md = rm(bars=bars, config=cfg)
        rr, n = sample_then_difference(bars["X/USD"], bars["SPY"])
        assert abs(rr) >= 0.85, rr
        assert r.check_correlation("X/USD", ["SPY"]) == "reject"

    def test_30_low_cross_asset_correlation_passes(self):
        bars = self._cross(beta=0.0, noise=1.0)
        cfg = {**RISK_CONFIG, "broker": {"crypto_symbols": ["X/USD"]}}
        r, md = rm(bars=bars, config=cfg)
        rr, n = sample_then_difference(bars["X/USD"], bars["SPY"])
        assert abs(rr) < 0.70, rr
        assert r.check_correlation("X/USD", ["SPY"]) == "ok"

    def test_31_high_negative_cross_asset_correlation_rejects(self):
        bars = self._cross(beta=-1.0, noise=0.10)
        cfg = {**RISK_CONFIG, "broker": {"crypto_symbols": ["X/USD"]}}
        r, md = rm(bars=bars, config=cfg)
        rr, n = sample_then_difference(bars["X/USD"], bars["SPY"])
        assert rr <= -0.85, rr
        assert r.check_correlation("X/USD", ["SPY"]) == "reject"
        assert "abs(corr)" in _code_only(RiskManager.check_correlation)


# ===========================================================================
# F. LOOKBACK / SOURCE HISTORY  (required 32-37)
# ===========================================================================

class TestLookbackAndSourceHistory:

    def test_32_configured_lookback_remains_sixty(self):
        r, _ = rm()
        assert r._corr_lookback == 60
        assert r._corr_reject == 0.85
        assert r._corr_reduce == 0.70
        assert RISK_CONFIG["risk"]["correlation_lookback_days"] == 60

    def test_33_equity_request_remains_sixty_five(self):
        r, md = rm()
        r.check_correlation("SPY", ["QQQ"])
        assert md.requested_n == [65, 65]

    def test_34_crypto_request_is_longer_than_sixty_five(self):
        r, md = rm()
        r.check_correlation("BTC/USD", ["ETH/USD"])
        assert md.requested_n == [93, 93]
        assert all(n > 65 for n in md.requested_n)

    def test_34b_cross_asset_requests_are_per_symbol(self):
        r, md = rm()
        r.check_correlation("BTC/USD", ["SPY"])
        assert md.fetches == ["BTC/USD", "SPY"]
        assert md.requested_n == [93, 65]

    def test_35_enough_history_for_the_configured_observation_count(self):
        """
        The point of the longer crypto window: ~60 comparable
        equity-session returns rather than the ~45 that 65 bars yielded.
        """
        cr = crypto_dates(n=source_bars_required(60, is_crypto=True))
        eq = equity_dates(n=source_bars_required(60, is_crypto=False))
        common = pd.DatetimeIndex(cr).normalize().intersection(
            pd.DatetimeIndex(eq).normalize())
        assert len(common) - 1 >= 60, (len(common) - 1)

        short = crypto_dates(n=65).normalize().intersection(
            pd.DatetimeIndex(eq).normalize())
        assert len(short) - 1 < 60, "the old 65 was genuinely insufficient"

    def test_36_no_universal_literal_65_in_the_correlation_path(self):
        code = _code_only(RiskManager.check_correlation)
        helper = _code_only(RiskManager._correlation_closes)
        assert "self._corr_lookback + 5" not in code + helper
        assert "65" not in code + helper
        assert "source_bars_required" in helper

    def test_36b_request_length_is_derived_not_hardcoded(self):
        helper = _code_only(RiskManager._correlation_closes)
        assert "self._corr_lookback" in helper
        assert "_is_crypto(symbol)" in helper

    def test_37_minimum_ten_return_skip_remains(self):
        code = _code_only(RiskManager.check_correlation)
        assert "len(r) < 10" in code
        # behaviourally: a 6-bar holding yields 5 returns -> skipped
        short_idx = equity_dates(n=6)
        bars = dict(BARS)
        bars["SHORT"] = CAL.frame(short_idx, beta=1.0)
        assert verdict("SPY", ["SHORT"], bars=bars)[0] == "ok"
        assert verdict("SPY", ["SHORT", "QQQ"], bars=bars)[0] == "reject"


# ===========================================================================
# G. CANONICALIZATION AT THE BOUNDARY  (required 38-40)
# ===========================================================================

class TestCanonicalizationBoundary:

    def test_38_btc_usd_excludes_a_btcusd_holding_with_zero_fetches(self):
        v, md = verdict("BTC/USD", ["BTCUSD"])
        assert v == "ok"
        assert md.fetches == [], "an excluded candidate must cost no fetches"

    def test_38b_every_broker_form_occurrence_is_excluded(self):
        v, md = verdict("BTC/USD", ["BTCUSD", "BTC/USD", "BTCUSD"])
        assert v == "ok"
        assert md.fetches == []

    def test_38c_the_reverse_direction_also_matches(self):
        """A broker-form candidate against a canonical holding."""
        v, md = verdict("BTCUSD", ["BTC/USD"])
        assert v == "ok"
        assert md.fetches == []

    def test_39_ethusd_is_compared_as_eth_usd(self):
        v, md = verdict("BTC/USD", ["ETHUSD"])
        assert md.fetches == ["BTC/USD", "ETH/USD"]
        assert v == "reject"          # same factor, both crypto

    def test_40_fetch_list_never_contains_a_broker_form(self):
        for held in (["BTCUSD"], ["ETHUSD"], ["SOLUSD"],
                     ["ETHUSD", "SOLUSD"], ["SPY", "ETHUSD"]):
            _, md = verdict("BTC/USD", held)
            for broker_form in ("BTCUSD", "ETHUSD", "SOLUSD"):
                assert broker_form not in md.fetches, (held, md.fetches)

    def test_40b_slash_free_crypto_would_be_unroutable_which_is_the_point(
            self):
        assert MarketData._is_crypto("BTC/USD") is True
        assert MarketData._is_crypto("BTCUSD") is False

    def test_40c_unconfigured_slash_free_symbol_is_not_guessed(self):
        _, md = verdict("SPY", ["DOGEUSD"])
        assert "DOGEUSD" in md.fetches
        assert "DOGE/USD" not in md.fetches

    def test_40d_an_unusable_symbol_map_degrades_to_exact_string(self, caplog):
        """
        A collision must not make RiskManager unconstructable, and must not
        disable the B2 gate. Correlation degrades to pre-B6 behaviour.
        """
        # The colliding pair must ALSO be present in crypto_max_spread_bps,
        # or spread_policy's own two-way cross-check would refuse the config
        # first and disable the gate for an unrelated reason -- which would
        # make this test pass for the wrong reason. Isolating the symbol-map
        # failure is the whole point.
        risk = {**RISK_CONFIG["risk"],
                "crypto_max_spread_bps": {"BTC/USD": 15, "BTCUSD": 15}}
        cfg = {"risk": risk,
               "broker": {"crypto_symbols": ["BTC/USD", "BTCUSD"]}}
        with caplog.at_level("WARNING", logger="core.risk_manager"):
            r = RiskManager(cfg, market_data=MD())
        assert r._symbol_map_error is not None
        assert len(r._symbol_map) == 0
        assert "exact-string" in caplog.text
        # The B2 gate is NOT collaterally disabled by a symbol-map failure.
        assert r._spread_policy is not None
        assert r.quote_age_bounds() == (15.0, 300.0)
        # ...and correlation still works, on exact strings only.
        assert r.check_correlation("SPY", ["SPY"]) == "ok"
        r2, md2 = rm()
        assert r2.check_correlation("BTC/USD", ["BTCUSD"]) == "ok"   # mapped
        md3 = MD()
        assert RiskManager(cfg, market_data=md3).check_correlation(
            "BTC/USD", ["BTCUSD"]) == "ok"        # unmapped, but fetch fails
        assert "BTCUSD" in md3.fetches, (
            "without the map the broker form is no longer recognised as self")


# ===========================================================================
# H. PRESERVATION  (required 41-54)
# ===========================================================================

class TestPreservation:

    def test_41_b5_self_exclusion_intact(self):
        v, md = verdict("SPY", ["SPY"])
        assert v == "ok" and md.fetches == []
        v, md = verdict("SPY", ["SPY", "SPY", "QQQ"])
        assert md.fetches == ["SPY", "QQQ"]

    def test_42_thresholds_unchanged(self):
        code = _code_only(RiskManager.check_correlation)
        assert "self._corr_reject" in code and "self._corr_reduce" in code
        assert "max_corr >= self._corr_reject" in code
        assert "max(max_corr, abs(corr))" in code
        assert "np.corrcoef" in code

    def test_43_reduce_remains_dormant(self):
        module = _code_only(_read("core/risk_manager.py"))
        assert 'if corr_check == "reject":' in module
        assert 'corr_check == "reduce"' not in module
        assert '"reduce"' in _code_only(RiskManager.check_correlation)

    def test_44_total_exposure_unchanged(self):
        module = _code_only(_read("core/risk_manager.py"))
        assert "RejectionReason.TOTAL_EXPOSURE" in module
        assert "correlation with existing positions" in module

    def test_45_b2_quote_gate_unchanged(self):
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

    def test_46_b4_initial_buy_limit_is_still_the_ask(self):
        from core.order_executor import OrderExecutor
        code = _code_only(OrderExecutor._initial_buy_limit_from_evidence)
        assert "return ask, None" in code
        for forbidden in ("round(", "_offset_pct", "entry_price"):
            assert forbidden not in code

    def test_47_b3a_reconciliation_unchanged(self):
        from core.order_executor import OrderExecutor
        code = _code_only(OrderExecutor._reconcile_for_retry)
        assert "_plan_from_remaining" in code and "already_filled" in code

    def test_48_b3b_retry_uses_a_new_verdict_ask(self):
        from core.order_executor import OrderExecutor
        code = _code_only(OrderExecutor._submit_bounded_retry)
        assert "limit_price = verdict.ask" in code
        assert "signal.ask" not in code
        assert code.count("self._quote_fetcher(") == 1

    def test_49_b3c_minimum_quantity_unchanged(self):
        from core.order_executor import OrderExecutor
        code = _code_only(OrderExecutor._crypto_quantity_refusal)
        assert "quantity_below_minimum" in code and "assess_quantity" in code

    def test_50_sell_never_enters_the_correlation_step(self):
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

    def test_54_no_live_network(self):
        with pytest.raises(AssertionError):
            socket.socket().connect(("127.0.0.1", 9))


# ===========================================================================
# I. B7 BOUNDARY REMAINS OPEN  (required 51-53)
# ===========================================================================

class TestB7BoundaryResolved:
    """
    FLIPPED BY R2-B7. This class was written to assert the broader position
    identity boundary was still OPEN, so B6 could not be mistaken for having
    done B7's work. B7 has now closed it:

      * `PositionTracker` canonicalizes the broker-position view up front in
        both `sync()` and `reconcile()`, so `_positions` is keyed by the
        canonical tradable symbol and `TrackedPosition.broker_symbol`
        retains the held-asset form.
      * `OrderExecutor._clamp_sell_retry_qty` translates back to the
        held-asset identifier before the `/v2/positions/{id}` lookup.

    `symbol_policy` therefore has THREE consumers now -- risk_manager
    (correlation, B6), position_tracker (ingest, B7) and order_executor
    (broker lookup, B7) -- one authority, several boundaries.

    The Orchestrator is still untouched, and deliberately so: it needs no
    canonicalization layer of its own because the tracker now hands it
    canonical symbols. `test_52`/`test_53` assert exactly that.

    Full B7 coverage lives in tests/test_position_identity.py.
    """

    def test_51_position_tracker_keys_on_the_canonical_symbol(self):
        """RESOLVED, R2-B7. The write key comes from the canonical view."""
        code = _code_only(_read("core/position_tracker.py"))
        assert "self._positions[bp.symbol]" not in code
        assert "_canonical_broker_view(broker_positions)" in code
        assert "canonicalize_symbol" in code
        assert "symbol_policy" in _read("core/position_tracker.py")

    def test_52_orchestrator_still_needs_no_canonicalization_layer(self):
        """
        UNCHANGED, and that is the point: the tracker hands the Orchestrator
        canonical symbols, so no second layer was added there.
        """
        code = _code_only(_read("core/orchestrator.py"))
        assert "canonicalize_symbol" not in code
        assert "symbol_policy" not in code
        assert "current_weights.get(symbol, 0.0)" in code

    def test_53_trailing_stops_still_use_the_position_symbol(self):
        """
        UNCHANGED expression, now carrying a canonical value -- which is how
        B7 fixes crypto market-data routing without touching this code.
        """
        code = _code_only(_read("core/orchestrator.py"))
        assert "self.market_data.get_latest_bars(pos.symbol" in code
        assert "modify_stop(pos.symbol" in code

    def test_53b_order_executor_now_translates_at_the_broker_boundary(self):
        """
        FLIPPED BY R2-B7. The executor gained exactly one symbol-policy use:
        the held-asset translation for the position lookup. It must NOT have
        acquired canonicalization of domain symbols.
        """
        code = _code_only(_read("core/order_executor.py"))
        assert "symbol_policy" in _read("core/order_executor.py")
        assert "_broker_symbol(symbol, self._symbol_map)" in code
        # The domain direction must NOT appear in the executor.
        assert "canonicalize_symbol(" not in code

    def test_53d_symbol_policy_has_exactly_four_consumers(self):
        """
        FLIPPED BY R2-B7. One authority, and an exact set of boundaries -- so
        a future consumer is a deliberate decision rather than drift.

        FOUR SINCE F12 S3 (owner-authorised, D5; renamed one-to-one from
        `test_53d_symbol_policy_has_exactly_three_consumers`):
        `portfolio_snapshot` canonicalises broker symbols in open-order and
        position reads through the shared `canonicalize_symbol`, so the
        conversion keeps one authority. No fifth consumer is authorised.
        """
        import pathlib
        root = pathlib.Path(__file__).resolve().parent.parent / "core"
        consumers = sorted(p.name for p in root.glob("*.py")
                           if "symbol_policy" in p.read_text()
                           and p.name != "symbol_policy.py")
        assert consumers == ["order_executor.py", "portfolio_snapshot.py",
                             "position_tracker.py", "risk_manager.py"], consumers

    def test_53c_b7_is_documented_as_complete(self):
        arch = _read("docs/ARCHITECTURE.md")
        runbook = _read("docs/RUNBOOK.md")
        assert "R2-B7" in arch and "R2-B7" in runbook
        assert "R2-B6" in arch
        assert "broker_symbol" in arch
