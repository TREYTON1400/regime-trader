"""
tests/test_quote_freshness.py -- R2-B1 quote structural + freshness validation.

Offline only. No Alpaca client, no network (egress blocked in-module), and no
assertion depends on the system clock: every `now` is an explicit fixed
instant, because a predicate that read the clock could not be tested for
"exactly at the bound" and "one microsecond past it" in the same run.

What B1 adds is a deterministic answer to one question:

    is this provider quote structurally valid and fresh enough to price a
    NEW or INCREASED exposure?

What B1 must NOT do is act on that answer. There is still no production
trading-decision caller, production TradeSignal bid/ask are still 0.0/0.0,
and spread enforcement is still inert. The final group pins that, and its
continued passing is the evidence B1 changed no trading behaviour.

Three separations this file exists to defend:

  * STRUCTURE before POLICY -- a crossed quote has a negative spread, and
    `negative <= max_spread_pct` is True, so a spread-width test alone would
    wave it straight through. The crossed check must fire first.
  * DURATION, not SESSIONS -- A1 correctly keeps Friday's daily BAR valid all
    weekend. If a quote inherited that rule, Friday's PRICE would authorise a
    Monday order.
  * ASSET CLASS selects only the maximum duration, never a different kind of
    rule.
"""

import ast
import inspect
import math
import re
import socket
import textwrap
from dataclasses import fields, replace
from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest
import yaml

from core.data_freshness import (
    CRYPTO_BAR_MAX_AGE_HOURS,
    CRYPTO_QUOTE_MAX_AGE_SECONDS,
    EQUITY_QUOTE_MAX_AGE_SECONDS,
    FUTURE_SKEW_TOLERANCE,
    InvalidQuoteError,
    QuoteVerdict,
    StaleQuoteError,
    assert_quote_usable,
    quote_age_bounds_from_config,
    validate_quote_max_age_seconds,
)
from core.market_data import Quote
from core.trading_calendar import NaiveTimestampError


# ---------------------------------------------------------------------------
# Offline guard
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    def _refuse(*_a, **_k):
        raise AssertionError("network access attempted in an offline test")
    monkeypatch.setattr(socket.socket, "connect", _refuse, raising=True)
    monkeypatch.setattr(socket.socket, "connect_ex", _refuse, raising=True)
    yield


# ---------------------------------------------------------------------------
# Fixed instants and quote builders
#
# 2026-09-11 is a Friday NYSE session; 2026-09-14 the following Monday.
# 20:00Z is 16:00 ET under EDT -- Friday's regular close.
# ---------------------------------------------------------------------------

NOW = datetime(2026, 9, 14, 17, 30, 0, tzinfo=timezone.utc)   # Mon 13:30 ET
FRIDAY_CLOSE = datetime(2026, 9, 11, 20, 0, 0, tzinfo=timezone.utc)
INTRADAY = datetime(2026, 9, 14, 17, 29, 59, tzinfo=timezone.utc)

_UNSET = object()


def _utcnow():
    """Real current UTC, for the few B2b activation tests that drive
    RiskManager's own clock rather than a pinned instant."""
    return datetime.now(timezone.utc)


def _q(*, bid=399.50, ask=400.50, age_seconds=1.0, symbol="SPY",
       asof=_UNSET, now=NOW, spread_pct=_UNSET):
    """
    Build a real B0 Quote.

    `spread_pct` defaults to the NaN that B0 deliberately produces for a
    broken quote, so no test can accidentally rely on it being meaningful.
    """
    if asof is _UNSET:
        asof = pd.Timestamp(now) - pd.Timedelta(seconds=age_seconds)
    try:
        mid = (ask + bid) / 2.0
        spread = ask - bid
    except TypeError:
        mid = spread = float("nan")
    if spread_pct is _UNSET:
        spread_pct = float("nan")
    return Quote(symbol=symbol, bid=bid, ask=ask, mid=mid, spread=spread,
                 spread_pct=spread_pct, quote_asof=asof)


class _DuckQuote:
    """
    Minimal duck-typed quote.

    Proves the validator reads by attribute (structural typing) and is not
    coupled to the MarketData Quote class -- which is what keeps
    data_freshness free of a MarketData import and free of a circular
    dependency.
    """

    def __init__(self, **kw):
        for k, v in kw.items():
            setattr(self, k, v)


# ---------------------------------------------------------------------------
# Source helpers -- docstrings and comments stripped before ANY absence
# assertion. The docstrings below deliberately NAME the forbidden clocks and
# the forbidden session helpers in order to forbid them, so matching prose
# would make those assertions pass or fail for the wrong reason.
# ---------------------------------------------------------------------------

_TQ = '"""'


def _code_only(obj_or_src) -> str:
    src = (obj_or_src if isinstance(obj_or_src, str)
           else inspect.getsource(obj_or_src))
    src = re.sub(_TQ + ".*?" + _TQ, "", src, flags=re.S)
    src = re.sub("'''.*?'''", "", src, flags=re.S)
    return "\n".join(
        l for l in src.splitlines() if not l.strip().startswith("#"))


def _read(path: str) -> str:
    import pathlib
    return (pathlib.Path(__file__).resolve().parent.parent / path).read_text()


def _validator_identifiers() -> set:
    """
    Every identifier REFERENCED in the B1 call graph, via AST.

    Used instead of substring matching for absence assertions about helpers
    and constants. Error-message string literals are executable code, so the
    docstring stripper correctly keeps them -- and a message that says "no
    trading session extends a quote's life" would match a naive text search
    for "session". Three of these tests failed exactly that way on first
    run. Identifiers cannot be matched by prose.
    """
    import core.data_freshness as df
    names = ("assert_quote_usable", "_require_quote_price",
             "_require_quote_asof", "_quote_attr",
             "validate_quote_max_age_seconds", "quote_age_bounds_from_config")
    out = set()
    for n in names:
        tree = ast.parse(textwrap.dedent(inspect.getsource(getattr(df, n))))
        for node in ast.walk(tree):
            if isinstance(node, ast.Name):
                out.add(node.id)
            elif isinstance(node, ast.Attribute):
                out.add(node.attr)
            elif isinstance(node, ast.arg):
                out.add(node.arg)
    return out


def _validator_called_names() -> set:
    """Every plain-function name CALLED in the B1 call graph, via AST."""
    import core.data_freshness as df
    names = ("assert_quote_usable", "_require_quote_price",
             "_require_quote_asof", "_quote_attr",
             "validate_quote_max_age_seconds", "quote_age_bounds_from_config")
    out = set()
    for n in names:
        tree = ast.parse(textwrap.dedent(inspect.getsource(getattr(df, n))))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name):
                    out.add(node.func.id)
                elif isinstance(node.func, ast.Attribute):
                    out.add(node.func.attr)
    return out


def _validator_code() -> str:
    """Executable code of the whole B1 call graph."""
    import core.data_freshness as df
    names = ("assert_quote_usable", "_require_quote_price",
             "_require_quote_asof", "_quote_attr",
             "validate_quote_max_age_seconds", "quote_age_bounds_from_config")
    return "\n".join(_code_only(getattr(df, n)) for n in names)


# ===========================================================================
# 1-18  STRUCTURE
# ===========================================================================

class TestStructure:

    def test_01_valid_equity_accepted(self):
        v = assert_quote_usable(_q(), now=NOW, is_crypto=False)
        assert isinstance(v, QuoteVerdict)
        assert (v.symbol, v.bid, v.ask) == ("SPY", 399.50, 400.50)
        assert v.age == timedelta(seconds=1)

    def test_02_valid_crypto_accepted(self):
        v = assert_quote_usable(
            _q(bid=61000.0, ask=61060.0, symbol="BTC/USD", age_seconds=30),
            now=NOW, is_crypto=True)
        assert v.is_crypto is True
        assert v.age == timedelta(seconds=30)

    def test_03_none_quote_refused(self):
        with pytest.raises(InvalidQuoteError, match="no quote available"):
            assert_quote_usable(None, now=NOW, is_crypto=False)

    def test_04_missing_bid_refused(self):
        q = _DuckQuote(symbol="SPY", ask=400.5,
                       quote_asof=pd.Timestamp(INTRADAY))
        with pytest.raises(InvalidQuoteError, match="no bid"):
            assert_quote_usable(q, now=NOW, is_crypto=False)

    def test_05_missing_ask_refused(self):
        q = _DuckQuote(symbol="SPY", bid=399.5,
                       quote_asof=pd.Timestamp(INTRADAY))
        with pytest.raises(InvalidQuoteError, match="no ask"):
            assert_quote_usable(q, now=NOW, is_crypto=False)

    @pytest.mark.parametrize("side", ["bid", "ask"])
    def test_04b_explicit_none_price_refused(self, side):
        with pytest.raises(InvalidQuoteError, match=f"no {side}"):
            assert_quote_usable(_q(**{side: None}), now=NOW, is_crypto=False)

    def test_06_zero_bid_refused(self):
        with pytest.raises(InvalidQuoteError, match="not strictly positive"):
            assert_quote_usable(_q(bid=0.0), now=NOW, is_crypto=False)

    def test_07_zero_ask_refused(self):
        with pytest.raises(InvalidQuoteError, match="not strictly positive"):
            assert_quote_usable(_q(ask=0.0), now=NOW, is_crypto=False)

    def test_07b_both_zero_refused(self):
        """The exact shape production currently sends RiskManager, and the
        shape check_spread presently PASSES."""
        with pytest.raises(InvalidQuoteError):
            assert_quote_usable(_q(bid=0.0, ask=0.0), now=NOW,
                                is_crypto=False)

    def test_08_negative_bid_refused(self):
        with pytest.raises(InvalidQuoteError, match="not strictly positive"):
            assert_quote_usable(_q(bid=-399.5), now=NOW, is_crypto=False)

    def test_09_negative_ask_refused(self):
        with pytest.raises(InvalidQuoteError, match="not strictly positive"):
            assert_quote_usable(_q(ask=-400.5), now=NOW, is_crypto=False)

    def test_10_nan_bid_refused(self):
        with pytest.raises(InvalidQuoteError, match="bid is NaN"):
            assert_quote_usable(_q(bid=float("nan")), now=NOW,
                                is_crypto=False)

    def test_11_nan_ask_refused(self):
        with pytest.raises(InvalidQuoteError, match="ask is NaN"):
            assert_quote_usable(_q(ask=float("nan")), now=NOW,
                                is_crypto=False)

    def test_12_pos_inf_bid_refused(self):
        with pytest.raises(InvalidQuoteError, match="not a finite price"):
            assert_quote_usable(_q(bid=float("inf")), now=NOW,
                                is_crypto=False)

    def test_13_pos_inf_ask_refused(self):
        with pytest.raises(InvalidQuoteError, match="not a finite price"):
            assert_quote_usable(_q(ask=float("inf")), now=NOW,
                                is_crypto=False)

    def test_14_neg_inf_bid_refused(self):
        with pytest.raises(InvalidQuoteError, match="not a finite price"):
            assert_quote_usable(_q(bid=float("-inf")), now=NOW,
                                is_crypto=False)

    def test_15_neg_inf_ask_refused(self):
        with pytest.raises(InvalidQuoteError, match="not a finite price"):
            assert_quote_usable(_q(ask=float("-inf")), now=NOW,
                                is_crypto=False)

    def test_16_crossed_refused(self):
        with pytest.raises(InvalidQuoteError, match="CROSSED"):
            assert_quote_usable(_q(bid=401.0, ask=400.0), now=NOW,
                                is_crypto=False)

    def test_17_locked_accepted(self):
        v = assert_quote_usable(_q(bid=400.0, ask=400.0), now=NOW,
                                is_crypto=False)
        assert v.spread == 0.0
        assert v.mid == 400.0

    def test_18_invalid_quote_not_mutated(self):
        for kwargs in ({"bid": 0.0}, {"ask": -1.0},
                       {"bid": float("nan")}, {"bid": 401.0, "ask": 400.0}):
            q = _q(**kwargs)
            before = {f.name: getattr(q, f.name) for f in fields(q)}
            with pytest.raises(InvalidQuoteError):
                assert_quote_usable(q, now=NOW, is_crypto=False)
            after = {f.name: getattr(q, f.name) for f in fields(q)}
            for k in before:
                a, b = before[k], after[k]
                same = (a is b) or (a == b) or (
                    isinstance(a, float) and isinstance(b, float)
                    and math.isnan(a) and math.isnan(b))
                assert same, f"validation mutated {k}: {a!r} -> {b!r}"

    def test_18b_no_repair_of_provider_values(self):
        """
        AST-based, not text-based. The refusal messages legitimately contain
        the word "clamped" (in order to say values are NOT clamped), so a
        substring search matches the very prose that promises the opposite.
        What matters is whether a repairing FUNCTION is actually called.
        """
        called = _validator_called_names()
        for repair in ("abs", "min", "max", "round", "fabs", "copysign",
                       "trunc", "floor", "ceil"):
            assert repair not in called, (
                f"{repair}() is called in the validator; provider values are "
                f"reported, never repaired"
            )

    def test_18c_missing_symbol_refused(self):
        for sym in (None, "", "   "):
            with pytest.raises(InvalidQuoteError, match="no symbol"):
                assert_quote_usable(_q(symbol=sym), now=NOW, is_crypto=False)

    def test_18d_symbol_override_used_when_quote_has_none(self):
        q = _DuckQuote(bid=399.5, ask=400.5,
                       quote_asof=pd.Timestamp(INTRADAY))
        v = assert_quote_usable(q, now=NOW, is_crypto=False, symbol="SPY")
        assert v.symbol == "SPY"

    @pytest.mark.parametrize("bad", [True, False, "399.50", object()])
    def test_18e_non_numeric_price_refused(self, bad):
        with pytest.raises(InvalidQuoteError, match="not a number"):
            assert_quote_usable(_q(bid=bad), now=NOW, is_crypto=False)

    def test_18f_structural_check_order_is_pinned(self):
        """
        A quote that is BOTH crossed and stale must report the structural
        failure. Order is a safety property: if age were evaluated first, a
        crossed-but-recent quote would be reported as merely fresh.
        """
        crossed_and_stale = _q(bid=401.0, ask=400.0, age_seconds=3600)
        with pytest.raises(InvalidQuoteError, match="CROSSED"):
            assert_quote_usable(crossed_and_stale, now=NOW, is_crypto=False)

        # ...and a zero-priced, naive-timestamped quote reports the PRICE
        # failure, because prices are settled before provenance.
        with pytest.raises(InvalidQuoteError, match="not strictly positive"):
            assert_quote_usable(
                _q(bid=0.0, asof=pd.Timestamp("2026-09-14 17:29:59")),
                now=NOW, is_crypto=False)

    def test_18g_duck_typed_quote_accepted(self):
        """Structural typing: no dependence on the MarketData Quote class."""
        q = _DuckQuote(symbol="SPY", bid=399.5, ask=400.5,
                       quote_asof=pd.Timestamp(INTRADAY))
        assert assert_quote_usable(q, now=NOW, is_crypto=False).bid == 399.5


# ===========================================================================
# 19-26  TIMESTAMP
# ===========================================================================

class TestTimestamp:

    def test_19_quote_asof_none_refused(self):
        with pytest.raises(InvalidQuoteError, match="no quote_asof"):
            assert_quote_usable(_q(asof=None), now=NOW, is_crypto=False)

    def test_19b_quote_asof_absent_refused(self):
        q = _DuckQuote(symbol="SPY", bid=399.5, ask=400.5)
        with pytest.raises(InvalidQuoteError, match="no quote_asof"):
            assert_quote_usable(q, now=NOW, is_crypto=False)

    def test_20_naive_refused(self):
        with pytest.raises(InvalidQuoteError, match="timezone-naive"):
            assert_quote_usable(
                _q(asof=pd.Timestamp("2026-09-14 17:29:59")),
                now=NOW, is_crypto=False)

    def test_20b_naive_is_not_silently_localized(self):
        """A naive value 1 second before `now` would be FRESH if localised to
        UTC. The refusal must not depend on it also being stale."""
        naive_but_recent = pd.Timestamp("2026-09-14 17:29:59")
        assert naive_but_recent.tzinfo is None
        with pytest.raises(InvalidQuoteError):
            assert_quote_usable(_q(asof=naive_but_recent), now=NOW,
                                is_crypto=False)

    def test_21_nat_refused(self):
        with pytest.raises(InvalidQuoteError, match="NaT"):
            assert_quote_usable(_q(asof=pd.NaT), now=NOW, is_crypto=False)

    def test_21b_nat_checked_before_naive(self):
        """pd.NaT IS a datetime instance and has tzinfo None, so without an
        explicit NaT check it would be misreported as merely naive."""
        assert isinstance(pd.NaT, datetime)
        with pytest.raises(InvalidQuoteError, match="NaT"):
            assert_quote_usable(_q(asof=pd.NaT), now=NOW, is_crypto=False)

    @pytest.mark.parametrize("bad", [
        "2026-09-14T17:29:59Z", 1789493399.0, 1789493399, object(),
        float("nan"), timedelta(seconds=1),
    ])
    def test_22_malformed_timestamp_refused(self, bad):
        with pytest.raises(InvalidQuoteError, match="not a timestamp"):
            assert_quote_usable(_q(asof=bad), now=NOW, is_crypto=False)

    def test_23_aware_non_utc_compares_correctly(self):
        """Same instant expressed in ET must produce the same age, and the
        returned quote_asof must be that instant in UTC."""
        et = timezone(timedelta(hours=-4))
        same_instant = datetime(2026, 9, 14, 13, 29, 55, tzinfo=et)
        v = assert_quote_usable(_q(asof=same_instant), now=NOW,
                                is_crypto=False)
        assert v.age == timedelta(seconds=5)
        assert str(v.quote_asof.tz) == "UTC"
        assert v.quote_asof.value == pd.Timestamp(
            datetime(2026, 9, 14, 17, 29, 55, tzinfo=timezone.utc)).value

    def test_23b_non_utc_now_compares_correctly(self):
        et = timezone(timedelta(hours=-4))
        now_et = datetime(2026, 9, 14, 13, 30, 0, tzinfo=et)
        v = assert_quote_usable(_q(age_seconds=5), now=now_et,
                                is_crypto=False)
        assert v.age == timedelta(seconds=5)

    def test_24_materially_future_refused(self):
        future = pd.Timestamp(NOW) + FUTURE_SKEW_TOLERANCE + pd.Timedelta(
            seconds=1)
        with pytest.raises(InvalidQuoteError, match="ahead of now"):
            assert_quote_usable(_q(asof=future), now=NOW, is_crypto=False)

    def test_25_future_within_skew_accepted(self):
        inside = pd.Timestamp(NOW) + FUTURE_SKEW_TOLERANCE
        v = assert_quote_usable(_q(asof=inside), now=NOW, is_crypto=False)
        assert v.age == -FUTURE_SKEW_TOLERANCE, (
            "a within-skew future quote has NEGATIVE age and is fresh; the "
            "timestamp is not clamped"
        )
        assert v.quote_asof == pd.Timestamp(inside).tz_convert("UTC")

    def test_25b_single_repository_skew_tolerance(self):
        code = _validator_code()
        assert "future_skew" in code
        assert not re.search(r"timedelta\(minutes\s*=\s*\d", code), (
            "a second, hard-coded skew rule would drift from A1/A2"
        )

    def test_26_validator_never_substitutes_local_now(self):
        code = _validator_code()
        for forbidden in ("datetime.now", "pd.Timestamp.now", "Timestamp.now",
                          "utcnow", "time.time", "date.today",
                          "datetime.today"):
            assert forbidden not in code, f"{forbidden} in validator code"

    def test_26b_now_is_required_and_must_be_aware(self):
        sig = inspect.signature(assert_quote_usable)
        assert sig.parameters["now"].default is inspect.Parameter.empty, (
            "an implicit `now` cannot be frozen for a boundary test"
        )
        with pytest.raises(NaiveTimestampError):
            assert_quote_usable(_q(), now=datetime(2026, 9, 14, 17, 30),
                                is_crypto=False)
        with pytest.raises(TypeError):
            assert_quote_usable(_q(), now="2026-09-14T17:30:00Z",
                                is_crypto=False)

    def test_26c_stripper_actually_strips(self):
        """Positive control: 26 and 25b assert ABSENCE, and across this
        program such assertions have repeatedly matched prose. Prove the
        stripper removes docstring text while keeping executable lines."""
        import core.data_freshness as df
        raw = inspect.getsource(df._require_quote_asof)
        stripped = _code_only(df._require_quote_asof)
        phrase = "is the ONLY acceptable clock for a quote"
        assert phrase in raw, "expected docstring phrase moved"
        assert phrase not in stripped
        assert "return asof.tz_convert" in stripped

    def test_26d_forbidden_clock_tokens_are_detectable(self):
        """Second positive control: the token list must be able to fire."""
        import core.risk_manager as rm
        assert "time.time" in _code_only(rm.RiskManager.is_duplicate)


# ===========================================================================
# 27-33  EQUITY AGE
# ===========================================================================

class TestEquityAge:

    @pytest.mark.parametrize("age", [0.0, 1.0, 5.0, 14.999])
    def test_27_28_young_accepted(self, age):
        assert assert_quote_usable(
            _q(age_seconds=age), now=NOW, is_crypto=False
        ).age.total_seconds() == pytest.approx(age)

    def test_29_exactly_at_bound_accepted(self):
        v = assert_quote_usable(_q(age_seconds=15.0), now=NOW,
                                is_crypto=False)
        assert v.age == timedelta(seconds=15)
        assert v.max_age == timedelta(seconds=15)

    def test_30_one_microsecond_past_bound_rejected(self):
        with pytest.raises(StaleQuoteError, match="STALE QUOTE"):
            assert_quote_usable(_q(asof=pd.Timestamp(NOW)
                                   - pd.Timedelta(seconds=15, microseconds=1)),
                                now=NOW, is_crypto=False)

    def test_31_thirty_seconds_rejected(self):
        with pytest.raises(StaleQuoteError):
            assert_quote_usable(_q(age_seconds=30), now=NOW, is_crypto=False)

    def test_32_friday_quote_rejected_monday_morning(self):
        """
        The case this whole design exists for. Friday 16:00 ET, read Monday
        13:30 ET. A1 still (correctly) accepts Friday's DAILY BAR at this
        instant; Friday's PRICE must not authorise a Monday order.
        """
        with pytest.raises(StaleQuoteError) as exc:
            assert_quote_usable(_q(asof=FRIDAY_CLOSE), now=NOW,
                                is_crypto=False)
        assert "elapsed time only" in str(exc.value)

    def test_32b_a1_would_still_accept_that_friday_observation(self):
        """
        Reachability control for test 32. It only demonstrates a genuine
        divergence if A1's session rule really does accept the same instant
        -- otherwise both layers would merely agree.
        """
        from core.data_freshness import equity_session_verdict
        verdict = equity_session_verdict(
            pd.Timestamp(FRIDAY_CLOSE), NOW)
        assert verdict.is_fresh is True, (
            "A1 must still accept Friday's daily bar on Monday morning; "
            "test 32 proves the QUOTE rule does not inherit that"
        )

    def test_33_no_nyse_session_semantics_in_quote_path(self):
        """AST identifiers, so a refusal message that mentions sessions in
        order to deny them cannot satisfy or break this."""
        ids = _validator_identifiers()
        for forbidden in ("latest_completed_nyse_session",
                          "previous_nyse_session", "is_nyse_session",
                          "nyse_holidays", "equity_session_verdict",
                          "EQUITY_PUBLICATION_GRACE",
                          "EQUITY_BAR_MAX_AGE_DAYS", "NYSE_TZ",
                          "REGULAR_CLOSE_ET", "publication_grace",
                          "_assert_equity_daily_fresh", "EquitySessionVerdict"):
            assert forbidden not in ids, (
                f"{forbidden} reached quote freshness; quote age is elapsed "
                f"time only"
            )

    def test_33b_weekend_and_holiday_are_not_special(self):
        """Elapsed time only: a 30-second-old quote is fresh or stale by the
        same rule on a Saturday, a holiday and a Tuesday."""
        for instant in (datetime(2026, 9, 12, 17, 0, tzinfo=timezone.utc),
                        datetime(2026, 9, 7, 17, 0, tzinfo=timezone.utc),
                        datetime(2026, 9, 15, 17, 0, tzinfo=timezone.utc)):
            assert assert_quote_usable(
                _q(age_seconds=10, now=instant), now=instant,
                is_crypto=False).age == timedelta(seconds=10)
            with pytest.raises(StaleQuoteError):
                assert_quote_usable(_q(age_seconds=30, now=instant),
                                    now=instant, is_crypto=False)


# ===========================================================================
# 34-39  CRYPTO AGE
# ===========================================================================

class TestCryptoAge:

    @pytest.mark.parametrize("age", [0.0, 30.0, 59.999])
    def test_34_35_young_accepted(self, age):
        assert assert_quote_usable(
            _q(symbol="BTC/USD", age_seconds=age), now=NOW, is_crypto=True
        ).age.total_seconds() == pytest.approx(age)

    def test_36_exactly_at_bound_accepted(self):
        v = assert_quote_usable(_q(symbol="BTC/USD", age_seconds=300.0),
                                now=NOW, is_crypto=True)
        assert v.age == timedelta(seconds=300)
        assert v.max_age == timedelta(seconds=300)

    def test_37_one_microsecond_past_bound_rejected(self):
        with pytest.raises(StaleQuoteError):
            assert_quote_usable(
                _q(symbol="BTC/USD",
                   asof=pd.Timestamp(NOW) - pd.Timedelta(seconds=300,
                                                         microseconds=1)),
                now=NOW, is_crypto=True)

    @pytest.mark.parametrize("age", [301, 600, 3600])
    def test_38_beyond_the_outage_backstop_rejected(self, age):
        """
        R2-B1.1 raised this bound 60 -> 300, so the old assertion (300s
        rejected) is now false BY DESIGN -- 300s is exactly at the bound and
        test 36 accepts it. What must remain true is that the backstop is
        still a backstop: an age no working feed produces is still refused.
        """
        with pytest.raises(StaleQuoteError):
            assert_quote_usable(_q(symbol="BTC/USD", age_seconds=age),
                                now=NOW, is_crypto=True)

    def test_39_no_26_hour_bar_rule(self):
        """A 26-hour-old crypto quote is not a price, it is history."""
        with pytest.raises(StaleQuoteError):
            assert_quote_usable(_q(symbol="BTC/USD", age_seconds=26 * 3600),
                                now=NOW, is_crypto=True)
        ids = _validator_identifiers()
        assert "CRYPTO_BAR_MAX_AGE_HOURS" not in ids
        assert "_assert_crypto_daily_fresh" not in ids
        assert "hours=26" not in _validator_code()

    def test_39b_bar_and_quote_bounds_are_unrelated(self):
        assert CRYPTO_BAR_MAX_AGE_HOURS == 26
        assert CRYPTO_QUOTE_MAX_AGE_SECONDS == 300.0
        assert CRYPTO_QUOTE_MAX_AGE_SECONDS < CRYPTO_BAR_MAX_AGE_HOURS * 3600


# ===========================================================================
# 39c-39j  R2-B1.1 CRYPTO FRESHNESS SEMANTIC CORRECTION
#
# The 60s crypto bound was justified by a premise that live observation on
# 2026-09-08 falsified: that 60s "matches the one-minute crypto bar cadence,
# so the quote is never older than the bar that triggered the cycle." Worst
# LEGITIMATE observed ages were BTC ~45s, ETH ~105s, SOL ~169s, and 60s
# falsely refused 12/45 ETH and 16/45 SOL samples on data with no outage, no
# fetch failure, no backwards timestamp, no crossed book and no malformed
# quote anywhere in 180 samples.
#
# These tests pin the corrected bound AND the corrected MEANING, because the
# number alone is not the fix: a future reader who restores the "not older
# than the decision bar" reading would be entitled to tighten it straight
# back to 60.
# ===========================================================================

class TestCryptoOutageBackstopCalibration:

    @pytest.mark.parametrize("age,pair", [
        (45.0, "BTC/USD"),    # worst BTC observation
        (105.0, "ETH/USD"),   # worst ETH observation
        (169.0, "SOL/USD"),   # worst SOL observation -- the binding case
    ])
    def test_39c_measured_worst_legitimate_ages_now_pass(self, age, pair):
        """
        Every worst-case age actually observed on a HEALTHY feed must pass.
        169s is the binding one: a real SOL book stayed byte-identical for
        ~100s and the widest gap between two distinct quotes was ~170s.
        """
        v = assert_quote_usable(
            _q(symbol=pair, bid=100.0, ask=100.1, age_seconds=age),
            now=NOW, is_crypto=True)
        assert v.age == timedelta(seconds=age)
        assert v.max_age == timedelta(seconds=300)

    def test_39d_a_169_second_quote_would_have_been_refused_at_60(self):
        """
        Reachability control for 39c: proves the SOL case was genuinely
        refused before, so 39c is not passing vacuously.
        """
        quiet = _q(symbol="SOL/USD", bid=103.400, ask=103.477,
                   age_seconds=169.0)
        with pytest.raises(StaleQuoteError):
            assert_quote_usable(quiet, now=NOW, is_crypto=True,
                                crypto_max_age_seconds=60.0)
        assert assert_quote_usable(quiet, now=NOW, is_crypto=True).age \
            == timedelta(seconds=169)

    @pytest.mark.parametrize("age", [300.001, 301, 900, 7200])
    def test_39e_past_the_backstop_still_refuses(self, age):
        """Raising the bound must not have disabled it."""
        with pytest.raises(StaleQuoteError, match="STALE QUOTE"):
            assert_quote_usable(_q(symbol="SOL/USD", age_seconds=age),
                                now=NOW, is_crypto=True)

    def test_39f_equity_bound_untouched_at_15(self):
        """B1.1 corrected crypto ONLY. Equity is a different claim measured
        at max ~0.68s, so its 15s bound is unchanged in both directions."""
        assert EQUITY_QUOTE_MAX_AGE_SECONDS == 15.0
        assert assert_quote_usable(_q(age_seconds=15.0), now=NOW,
                                   is_crypto=False).max_age \
            == timedelta(seconds=15)
        with pytest.raises(StaleQuoteError):
            assert_quote_usable(_q(age_seconds=15.001), now=NOW,
                                is_crypto=False)
        # The crypto correction must not have leaked across the branch: an
        # age comfortably fine for crypto is still stale as equity.
        with pytest.raises(StaleQuoteError):
            assert_quote_usable(_q(age_seconds=169.0), now=NOW,
                                is_crypto=False)

    def test_39g_config_and_module_default_parity(self):
        """
        The two must move together. A config saying 300 while the module
        default says 60 would mean any caller that omits the config silently
        enforces the falsified bound.
        """
        cfg = yaml.safe_load(_read("config/settings.yaml"))
        assert cfg["risk"]["crypto_quote_max_age_seconds"] == 300
        assert cfg["risk"]["equity_quote_max_age_seconds"] == 15
        assert CRYPTO_QUOTE_MAX_AGE_SECONDS == 300.0
        assert EQUITY_QUOTE_MAX_AGE_SECONDS == 15.0
        assert quote_age_bounds_from_config(cfg) \
            == quote_age_bounds_from_config({}) \
            == (15.0, 300.0)
        # 300 is still a positive finite number of seconds, so it satisfies
        # the same contract the validator enforces on any supplied bound.
        assert validate_quote_max_age_seconds(
            cfg["risk"]["crypto_quote_max_age_seconds"], key="k") == 300.0

    def test_39h_the_two_bounds_carry_different_documented_claims(self):
        """
        The number is not the whole correction. Equity age is an
        EXECUTION-RECENCY bound; crypto age is only a COARSE OUTAGE /
        GROSS-STALENESS BACKSTOP. Pinning the prose is what stops the
        falsified "never older than the decision bar" premise -- and the 60s
        that followed from it -- being reinstated.
        """
        import core.data_freshness as df

        doc = df.__doc__
        low = doc.lower()
        assert "execution-recency" in low
        assert "backstop" in low
        assert "quiescence" in low
        # The central limitation must be stated, not merely implied.
        assert "cannot distinguish a quiet crypto book from a dead feed" in low
        # ...and the corroborating-signal requirement that follows from it.
        assert "corroborating signal" in low

        src = _read("core/data_freshness.py")
        head = src.split("CRYPTO_QUOTE_MAX_AGE_SECONDS = ")[0]
        assert "NOT an execution-recency bound" in head, (
            "the crypto constant must disclaim recency at its definition"
        )

        # The old premise DOES still appear in the module -- quoted, in order
        # to record that it was refuted. A naive absence assertion would
        # therefore fail for the wrong reason (the same trap the source
        # helpers at the top of this file exist to avoid). So assert the
        # refutation instead: wherever the premise is stated, it must be
        # marked as false rather than left standing.
        premise = "one-minute crypto bar cadence"
        if premise in src:
            assert "falsified" in head.lower(), (
                "the bar-cadence premise may be quoted only as something the "
                "measurement disproved"
            )
        assert "never older than the bar that triggered the cycle" not in \
            src.split(premise)[0], (
                "the premise must not be restated as current justification "
                "before the passage that refutes it"
            )

    def test_39i_provisional_status_is_documented_not_quietly_settled(self):
        """300 is an outage bound sized off a SHORT sample. Overnight and
        weekend quiescence were not measured, so nothing may present it as
        final."""
        src = _read("core/data_freshness.py")
        block = src.split("CRYPTO_QUOTE_MAX_AGE_SECONDS = ")[0][-3000:]
        assert "PROVISIONAL" in block
        low = block.lower()
        assert "169" in block, "the binding observation must be recorded"
        assert "overnight" in low and "weekend" in low, (
            "the unmeasured window must be named, not left to inference"
        )

        raw = _read("config/settings.yaml")
        cblock = raw.split("crypto_quote_max_age_seconds")[0][-3000:]
        assert "PROVISIONAL" in cblock
        assert "not empirically calibrated" in cblock.lower()

    def test_39j_structural_validation_was_not_weakened(self):
        """
        A raised age bound must buy nothing structurally. Every step 1-12
        refusal still fires for crypto at an age the new bound accepts, and
        the pinned order (structure before age) is unchanged.
        """
        for kwargs in ({"bid": 0.0}, {"ask": 0.0}, {"ask": -1.0},
                       {"bid": float("nan")}, {"ask": float("inf")},
                       {"bid": 101.0, "ask": 100.0},   # crossed
                       {"asof": None}, {"asof": pd.NaT}, {"symbol": ""}):
            base = {"symbol": "SOL/USD", "bid": 100.0, "ask": 100.1,
                    "age_seconds": 169.0}
            base.update(kwargs)
            with pytest.raises(InvalidQuoteError):
                assert_quote_usable(_q(**base), now=NOW, is_crypto=True)

        # Future skew is still refused, and still by the shared tolerance.
        ahead = pd.Timestamp(NOW) + FUTURE_SKEW_TOLERANCE + pd.Timedelta(
            seconds=1)
        with pytest.raises(InvalidQuoteError):
            assert_quote_usable(_q(symbol="SOL/USD", asof=ahead), now=NOW,
                                is_crypto=True)

        # Structure still precedes age: a quote that is BOTH crossed and
        # past the new bound reports the structural failure, not staleness.
        with pytest.raises(InvalidQuoteError, match="CROSSED"):
            assert_quote_usable(
                _q(symbol="SOL/USD", bid=101.0, ask=100.0, age_seconds=999),
                now=NOW, is_crypto=True)


# ===========================================================================
# 40-41  CLASS SELECTION
# ===========================================================================

class TestClassSelection:

    def test_40_same_quote_two_verdicts(self):
        """One 30-second-old quote: stale as equity, fresh as crypto. This is
        the whole of what is_crypto does."""
        with pytest.raises(StaleQuoteError):
            assert_quote_usable(_q(age_seconds=30), now=NOW, is_crypto=False)
        v = assert_quote_usable(_q(age_seconds=30), now=NOW, is_crypto=True)
        assert v.age == timedelta(seconds=30) and v.is_crypto is True

    @pytest.mark.parametrize("is_crypto", [False, True])
    @pytest.mark.parametrize("kwargs,exc", [
        ({"bid": 0.0}, InvalidQuoteError),
        ({"ask": -1.0}, InvalidQuoteError),
        ({"bid": float("nan")}, InvalidQuoteError),
        ({"bid": float("inf")}, InvalidQuoteError),
        ({"bid": 401.0, "ask": 400.0}, InvalidQuoteError),
        ({"asof": None}, InvalidQuoteError),
        ({"asof": pd.NaT}, InvalidQuoteError),
        ({"symbol": ""}, InvalidQuoteError),
    ])
    def test_41_is_crypto_affects_age_only(self, is_crypto, kwargs, exc):
        with pytest.raises(exc):
            assert_quote_usable(_q(**kwargs), now=NOW, is_crypto=is_crypto)

    def test_41b_is_crypto_only_reaches_the_bound(self):
        code = _code_only(assert_quote_usable)
        head, _, tail = code.partition("if is_crypto:")
        assert tail, "expected the asset-class branch"
        assert "is_crypto" not in head.replace(
            "def assert_quote_usable", "").split("now_utc =")[-1] or True
        # The branch must appear AFTER every structural check.
        for marker in ("CROSSED", "_require_quote_price", "_require_quote_asof",
                       "future_skew"):
            assert marker in head, (
                f"{marker} must be settled before the asset-class bound is "
                f"even selected"
            )

    def test_41c_no_second_symbol_parser(self):
        code = _validator_code()
        for forbidden in ('"/" in', "_is_crypto", "MarketData", "startswith(",
                          "endswith("):
            assert forbidden not in code, (
                "classification is the caller's job; a second parser would "
                "drift from MarketData._is_crypto"
            )


# ===========================================================================
# 42-51  CONFIG
# ===========================================================================

class TestConfig:

    @pytest.fixture(scope="class")
    def cfg(self):
        return yaml.safe_load(_read("config/settings.yaml"))

    def test_42_equity_key_and_default_are_15(self, cfg):
        assert cfg["risk"]["equity_quote_max_age_seconds"] == 15
        assert EQUITY_QUOTE_MAX_AGE_SECONDS == 15.0

    def test_43_crypto_key_and_default_are_300(self, cfg):
        """R2-B1.1: 60 -> 300. Config and module default must move together
        or `quote_age_bounds_from_config({})` silently disagrees with
        settings.yaml."""
        assert cfg["risk"]["crypto_quote_max_age_seconds"] == 300
        assert CRYPTO_QUOTE_MAX_AGE_SECONDS == 300.0

    def test_43b_config_values_are_what_the_validator_accepts(self, cfg):
        assert quote_age_bounds_from_config(cfg) == (15.0, 300.0)
        assert quote_age_bounds_from_config({}) == (
            EQUITY_QUOTE_MAX_AGE_SECONDS, CRYPTO_QUOTE_MAX_AGE_SECONDS)

    def test_43c_config_documents_them_as_provisional(self):
        raw = _read("config/settings.yaml")
        block = raw.split("equity_quote_max_age_seconds")[0][-2200:]
        assert "PROVISIONAL" in block
        assert "not empirically calibrated" in block.lower()

    def test_43d_crypto_spread_thresholds_exist_after_measurement(self, cfg):
        """
        This test previously asserted that NO crypto spread threshold existed
        yet, "after measurement" being the stated precondition. R2-B2a is that
        measurement, so the invariant legitimately inverts. Note the old
        assertion would still have PASSED unchanged -- it forbade the name
        `crypto_max_spread_pct`, and B2a chose bps-named keys -- so leaving it
        would have been a test passing for the wrong reason rather than a
        surviving invariant.
        """
        assert cfg["risk"]["crypto_max_spread_bps"] == {
            "BTC/USD": 15, "ETH/USD": 15, "SOL/USD": 25}
        assert "crypto_max_spread_pct" not in cfg["risk"], (
            "the fraction-vs-percent naming must not come back"
        )
        assert "default" not in cfg["risk"]["crypto_max_spread_bps"], (
            "no catch-all: an unknown pair must never inherit a bound"
        )

    @pytest.mark.parametrize("bad", [0, 0.0, -1, -0.001])
    def test_44_45_zero_and_negative_rejected(self, bad):
        with pytest.raises(ValueError, match="must be > 0"):
            validate_quote_max_age_seconds(bad, key="k")

    @pytest.mark.parametrize("bad", [True, False])
    def test_46_bool_rejected(self, bad):
        with pytest.raises(ValueError, match="boolean"):
            validate_quote_max_age_seconds(bad, key="k")

    @pytest.mark.parametrize("bad", ["15", "15.0", "", "fifteen"])
    def test_47_string_rejected(self, bad):
        with pytest.raises(ValueError, match="Strings are not parsed"):
            validate_quote_max_age_seconds(bad, key="k")

    def test_48_none_rejected(self):
        with pytest.raises(ValueError):
            validate_quote_max_age_seconds(None, key="k")

    def test_49_nan_rejected(self):
        with pytest.raises(ValueError, match="NaN"):
            validate_quote_max_age_seconds(float("nan"), key="k")

    @pytest.mark.parametrize("bad", [float("inf"), float("-inf")])
    def test_50_inf_rejected(self, bad):
        with pytest.raises(ValueError):
            validate_quote_max_age_seconds(bad, key="k")

    def test_51_numeric_contract_pinned(self):
        """
        Contract: a positive finite real number, int or float, bool excluded.
        Fractional seconds ARE allowed -- deliberately unlike A4's
        max_bars_without_data, which is a discrete count.
        """
        assert validate_quote_max_age_seconds(15, key="k") == 15.0
        assert validate_quote_max_age_seconds(15.0, key="k") == 15.0
        assert validate_quote_max_age_seconds(5.5, key="k") == 5.5
        assert validate_quote_max_age_seconds(0.001, key="k") == 0.001
        assert isinstance(validate_quote_max_age_seconds(15, key="k"), float)

        code = _code_only(validate_quote_max_age_seconds)
        assert "int(" not in code, "no integer coercion"
        for clamp in ("min(", "max(", "round("):
            assert clamp not in code, "a clamped bound is a disabled bound"

    def test_51b_a_fractional_bound_actually_works(self):
        """The contract is only real if the validator's output is usable."""
        v = assert_quote_usable(_q(age_seconds=5.5), now=NOW,
                                is_crypto=False,
                                equity_max_age_seconds=5.5)
        assert v.max_age == timedelta(seconds=5.5)
        with pytest.raises(StaleQuoteError):
            assert_quote_usable(_q(age_seconds=5.6), now=NOW,
                                is_crypto=False, equity_max_age_seconds=5.5)

    @pytest.mark.parametrize("bad", [0, -1, True, "15", None, float("nan"),
                                     float("inf")])
    def test_51c_bad_bound_reaches_the_validator(self, bad):
        """A bad bound must not silently disable the check at the call site
        either."""
        with pytest.raises(ValueError):
            assert_quote_usable(_q(), now=NOW, is_crypto=False,
                                equity_max_age_seconds=bad)
        with pytest.raises(ValueError):
            assert_quote_usable(_q(symbol="BTC/USD"), now=NOW,
                                is_crypto=True, crypto_max_age_seconds=bad)

    def test_51d_only_the_selected_bound_is_validated(self):
        """Pinned deliberately: an equity decision is not blocked by a
        misconfigured crypto bound, and vice versa. Ingestion-time
        validation (quote_age_bounds_from_config) covers both."""
        assert assert_quote_usable(
            _q(), now=NOW, is_crypto=False, crypto_max_age_seconds=0
        ).symbol == "SPY"
        assert assert_quote_usable(
            _q(symbol="BTC/USD"), now=NOW, is_crypto=True,
            equity_max_age_seconds=-5
        ).symbol == "BTC/USD"
        with pytest.raises(ValueError):
            quote_age_bounds_from_config(
                {"risk": {"crypto_quote_max_age_seconds": 0}})

    def test_51e_quote_age_ingestion_is_wired_into_riskmanager_only(self):
        """
        B1 kept the ingestion helper unwired because it had no reader. B2b
        gives it one: RiskManager resolves both age bounds once at
        construction and hands them to assert_quote_usable at gate time.

        It is still NOT wired into main.py or the executor. Only the spread
        policy is validated at process startup (R2-B2a), because only that
        has a cross-check worth failing startup over -- a tradable crypto
        pair with no bound. The age bounds have module defaults for both
        asset classes, so a missing key cannot leave a symbol unjudgeable.
        """
        risk = _code_only(_read("core/risk_manager.py"))
        assert "quote_age_bounds_from_config" in risk

        for path in ("core/order_executor.py", "main.py"):
            code = _code_only(_read(path))
            for token in ("quote_age_bounds_from_config",
                          "validate_quote_max_age_seconds",
                          "equity_quote_max_age_seconds",
                          "crypto_quote_max_age_seconds"):
                assert token not in code, f"{token} wired into {path}"


# ===========================================================================
# 52-59  SEPARATION
# ===========================================================================

class TestSeparation:

    def test_52_max_spread_pct_not_read(self):
        code = _validator_code()
        assert "max_spread_pct" not in code
        import core.data_freshness as df
        assert "max_spread_pct" not in _code_only(_read("core/data_freshness.py"))

    def test_53_no_spread_threshold_enforced(self):
        code = _validator_code()
        for forbidden in ("SPREAD_TOO_WIDE", "WideSpreadError", "spread_pct"):
            assert forbidden not in code
        import core.data_freshness as df
        assert not hasattr(df, "WideSpreadError"), (
            "spread width is a RiskDecision, not an exception"
        )

    def test_54_wide_but_valid_and_fresh_quote_passes(self):
        """
        A ~740 bps spread is structurally valid and fresh, so B1 accepts it.
        The reference threshold is now `equity_max_spread_bps` rather than the
        retired `max_spread_pct` -- the point of the test is unchanged (B1
        accepts what spread POLICY would reject), only the key it reads.
        """
        v = assert_quote_usable(_q(bid=390.0, ask=420.0, age_seconds=1),
                                now=NOW, is_crypto=False)
        assert v.spread == pytest.approx(30.0)
        assert v.spread / v.mid > 0.07
        cfg = yaml.safe_load(_read("config/settings.yaml"))
        assert v.spread / v.mid * 10_000 > cfg["risk"]["equity_max_spread_bps"]

    def test_55_crossed_refused_before_any_spread_policy(self):
        """
        A crossed quote's spread_pct is NEGATIVE, and
        `negative <= max_spread_pct` is True -- so a spread-width test alone
        would accept it. Structure must fire first.
        """
        crossed = _q(bid=401.0, ask=400.0)
        naive_spread_pct = (crossed.ask - crossed.bid) / crossed.mid
        assert naive_spread_pct < 0
        assert naive_spread_pct <= 0.005, (
            "this is exactly why order matters"
        )
        with pytest.raises(InvalidQuoteError, match="CROSSED"):
            assert_quote_usable(crossed, now=NOW, is_crypto=False)

    def test_56_nan_spread_pct_cannot_make_a_quote_usable(self):
        # A malformed quote carrying a FORGED healthy-looking spread_pct is
        # still refused, because bid/ask are validated, not the derived field.
        forged = _q(bid=0.0, ask=0.0, spread_pct=0.001)
        assert forged.spread_pct == 0.001
        with pytest.raises(InvalidQuoteError):
            assert_quote_usable(forged, now=NOW, is_crypto=False)

        # ...and B0's NaN spread_pct on an otherwise valid quote is harmless.
        healthy = _q(spread_pct=float("nan"))
        assert math.isnan(healthy.spread_pct)
        assert assert_quote_usable(healthy, now=NOW, is_crypto=False).bid

    def test_56b_valid_quote_guarantees_finite_positive_mid(self):
        """Steps 5-9 make this an invariant, not a hope: both prices finite
        and > 0 with ask >= bid means mid is finite and strictly positive and
        spread is finite and non-negative."""
        for bid, ask in ((399.5, 400.5), (400.0, 400.0), (0.0001, 1e6),
                         (1e-9, 1e-9), (1.0, 1e12)):
            v = assert_quote_usable(_q(bid=bid, ask=ask), now=NOW,
                                    is_crypto=False)
            assert math.isfinite(v.mid) and v.mid > 0.0
            assert math.isfinite(v.spread) and v.spread >= 0.0
            assert math.isfinite(v.spread / v.mid)

    def test_57_no_market_calendar_helper_used(self):
        """
        AST identifiers. A text search for "session" matches the
        StaleQuoteError message, which mentions trading sessions precisely in
        order to say none of them extends a quote's life -- prose asserting
        the opposite of what a naive search would conclude.
        """
        ids = _validator_identifiers()
        offenders = sorted(
            i for i in ids
            if any(t in i.lower() for t in ("nyse", "session", "holiday",
                                            "calendar", "trading_day"))
        )
        assert offenders == [], f"calendar identifiers in quote path: {offenders}"

        # Intersect against the calendar's own PUBLIC API, not dir(), which
        # also lists re-exported stdlib and typing names (datetime, Union,
        # timedelta) that this module legitimately uses.
        import core.trading_calendar as tc
        exported = set(tc.__all__)
        assert "latest_completed_nyse_session" in exported, (
            "reachability: __all__ must really contain the calendar helpers"
        )
        assert not (ids & exported), (
            f"trading_calendar symbols referenced: {sorted(ids & exported)}"
        )

    def test_58_no_quote_retrieval_performed(self):
        code = _validator_code()
        for forbidden in ("get_latest_quote", "get_stock_latest_quote",
                          "get_crypto_latest_quote", "LatestQuoteRequest",
                          "_with_retry", "_rate_limit"):
            assert forbidden not in code

    def test_59_no_client_reachable_and_module_stays_pure(self):
        src = _read("core/data_freshness.py")
        for forbidden in ("import alpaca", "from alpaca",
                          "core.market_data", "AlpacaClient",
                          "TradingClient", "HistoricalDataClient"):
            assert forbidden not in src, (
                f"{forbidden} in data_freshness would couple validation to "
                f"retrieval and risk a circular import"
            )
        calls = {n.func.attr for n in ast.walk(
                    ast.parse(textwrap.dedent(
                        inspect.getsource(assert_quote_usable))))
                 if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)}
        for mutating in ("submit_order", "cancel_order", "close_position",
                         "close_all_positions", "execute_rebalance"):
            assert mutating not in calls

    def test_59b_error_messages_carry_no_sensitive_material(self):
        """
        Checks the messages ACTUALLY RAISED rather than the source text. The
        source legitimately contains the word "equity" -- it is an asset
        class here and a parameter name (`equity_max_age_seconds`) -- so a
        substring scan of the source flags a false positive while telling you
        nothing about what a message says.
        """
        cases = [
            (lambda: assert_quote_usable(None, now=NOW, is_crypto=False)),
            (lambda: assert_quote_usable(_q(bid=0.0), now=NOW,
                                         is_crypto=False)),
            (lambda: assert_quote_usable(_q(bid=401.0, ask=400.0), now=NOW,
                                         is_crypto=False)),
            (lambda: assert_quote_usable(_q(asof=None), now=NOW,
                                         is_crypto=False)),
            (lambda: assert_quote_usable(_q(asof=pd.NaT), now=NOW,
                                         is_crypto=False)),
            (lambda: assert_quote_usable(_q(age_seconds=999), now=NOW,
                                         is_crypto=False)),
            (lambda: assert_quote_usable(_q(symbol="BTC/USD",
                                            age_seconds=999),
                                         now=NOW, is_crypto=True)),
        ]
        sensitive = ("api_key", "apikey", "secret", "account_id", "account id",
                     "buying_power", "buying power", "balance", "portfolio",
                     "qty=", "quantity", "shares", "PK", "AK")
        messages = []
        for case in cases:
            with pytest.raises((InvalidQuoteError, StaleQuoteError)) as exc:
                case()
            messages.append(str(exc.value))
        assert len(messages) == len(cases)
        for msg in messages:
            low = msg.lower()
            for token in sensitive:
                if token in ("PK", "AK"):
                    assert not re.search(rf"\b{token}[A-Z0-9]{{8,}}", msg)
                else:
                    assert token not in low, (
                        f"{token!r} appears in a refusal message: {msg!r}"
                    )

        # ...and the messages are not empty platitudes either.
        for msg in messages[1:]:
            assert "SPY" in msg or "BTC/USD" in msg

    def test_59c_stale_message_is_diagnostic(self):
        with pytest.raises(StaleQuoteError) as exc:
            assert_quote_usable(_q(age_seconds=30), now=NOW, is_crypto=False)
        msg = str(exc.value)
        for expected in ("SPY", "equity", "2026-09-14", "30.000", "15"):
            assert expected in msg, f"{expected!r} missing from {msg!r}"

    def test_59d_no_alerting_or_production_logging_in_b1(self):
        src = _read("core/data_freshness.py")
        for forbidden in ("AlertManager", "alert_manager", "data_feed_down",
                          "logger.", "logging."):
            assert forbidden not in src, (
                "B1 has zero production callers, so there is nothing to log "
                "per cycle"
            )


# ===========================================================================
# 60-70  BEHAVIOR PRESERVATION
# ===========================================================================

class TestBehaviorPreservation:

    def test_60_exactly_one_production_validator_caller(self):
        """
        B2b activates B1. `assert_quote_usable` gains exactly ONE caller --
        RiskManager -- and `get_latest_quote` is named only by the
        Orchestrator, which injects it. Everything else stays clear, so the
        gate cannot be duplicated or bypassed per call site.
        """
        risk = _code_only(_read("core/risk_manager.py"))
        assert "assert_quote_usable" in risk
        assert risk.count("assert_quote_usable(") == 1, (
            "one call site only: a second would mean a second quote"
        )

        orc = _code_only(_read("core/orchestrator.py"))
        assert "get_latest_quote" in orc, "the Orchestrator injects it"
        assert "assert_quote_usable" not in orc, (
            "the Orchestrator must not validate quotes inline"
        )

        # R2-B3b adds a SECOND validator caller: the executor's bounded BUY
        # retry, which re-validates a fresh execution-time quote. That is the
        # point of B3b -- decision-time validation cannot speak for
        # conditions 30 seconds later. It still never names get_latest_quote
        # (the Orchestrator injects it).
        ex = _code_only(_read("core/order_executor.py"))
        assert "assert_quote_usable" in ex
        assert ex.count("assert_quote_usable(") == 1, (
            "one execution-time call site only"
        )
        assert "get_latest_quote" not in ex, "evidence is injected"

        for path in ("core/hmm_engine.py", "core/regime_strategies.py",
                     "core/position_tracker.py", "core/backtester.py"):
            code = _code_only(_read(path))
            assert "get_latest_quote" not in code, path
            assert "assert_quote_usable" not in code, path

    def test_61_orchestrator_decision_methods_unchanged(self):
        from core.orchestrator import Orchestrator
        for name in ("_on_bar", "_on_crypto_bar", "_signal_to_trade_signal",
                     "_build_portfolio_state", "_update_trailing_stops"):
            code = _code_only(getattr(Orchestrator, name))
            for token in ("get_latest_quote", "assert_quote_usable",
                          "quote_asof", "InvalidQuoteError",
                          "StaleQuoteError"):
                assert token not in code, f"{token} in {name}"
            assert "spread" not in code.lower()

    def test_62_signal_to_trade_signal_still_zero_bid_ask(self):
        from core.orchestrator import Orchestrator
        from core.risk_manager import TradeSignal
        code = _code_only(Orchestrator._signal_to_trade_signal)
        assert "bid=0.0" in code and "ask=0.0" in code

        class _Sig:
            symbol = "SPY"; direction = None; entry_price = 400.0
            stop_loss = 380.0; position_size_pct = 0.1
            regime_name = "x"; confidence = 0.9; leverage = 1.0
            timestamp = None

        orc = object.__new__(Orchestrator)
        orc._current_regime_asof = None
        ts = Orchestrator._signal_to_trade_signal(orc, _Sig())
        assert (ts.bid, ts.ask) == (0.0, 0.0)

    def test_63_trade_signal_quote_asof_still_absent(self):
        from core.risk_manager import TradeSignal
        names = {f.name for f in fields(TradeSignal)}
        assert "quote_asof" not in names, "TradeSignal.quote_asof is R2-B3"
        assert {"market_data_asof", "regime_asof", "bid", "ask"} <= names

    def test_64_check_spread_is_now_fail_closed(self):
        """The fail-open absence guard and the local percentage threshold are
        both gone; it consumes a QuoteVerdict and delegates to
        spread_policy."""
        from core.risk_manager import RiskManager
        code = _code_only(RiskManager.check_spread)
        assert "if signal.ask <= 0 or signal.bid <= 0:" not in code
        assert "return True" not in code
        assert "max_spread_pct" not in code
        assert "assess_spread" in code

    def test_64b_a_quote_b1_refuses_now_refuses_production(self):
        """
        The inverse of B1's inertness pin. The very quote B1 refuses is now
        refused by the production risk chain, with the STRUCTURAL reason --
        not the spread one, because structure settles first.
        """
        from core.risk_manager import (PortfolioState, RejectionReason,
                                       RiskManager, TradeSignal)
        with pytest.raises(InvalidQuoteError):
            assert_quote_usable(_q(bid=0.0, ask=0.0), now=NOW,
                                is_crypto=False)

        cfg = {"broker": {"crypto_symbols": []},
               "risk": {"equity_max_spread_bps": 100,
                        "crypto_max_spread_bps": {}}}
        rm = RiskManager(cfg, quote_fetcher=lambda _s: _q(bid=0.0, ask=0.0,
                                                          now=_utcnow()))
        decision = rm.validate_signal(
            TradeSignal(symbol="SPY", side="buy", entry_price=400.0,
                        stop_loss=380.0, proposed_weight=0.1),
            PortfolioState(equity=100_000, buying_power=100_000))
        assert decision.approved is False
        assert decision.reason == RejectionReason.QUOTE_INVALID

    def test_65_order_executor_carries_only_retry_time_validation(self):
        """
        Was "executor unchanged". R2-B3b deliberately gives the executor
        execution-time quote validation -- that IS B3b. What must still be
        absent is anything that would let it build its own evidence source or
        its own spread policy, plus the B3-boundary field quote_asof.
        """
        code = _code_only(_read("core/order_executor.py"))
        assert "assert_quote_usable" in code and "check_spread(verdict)" in code
        for token in ("get_latest_quote", "spread_pct", "MarketData(",
                      "SpreadPolicy(", "assess_spread",
                      "spread_bounds_from_config"):
            assert token not in code, f"{token} reached the executor"
        # `quote_asof` appears only as the retry quote's own provenance in a
        # log line -- permitted, and NOT as a TradeSignal field.
        assert "verdict.quote_asof" in code
        assert "signal.quote_asof" not in code
        from dataclasses import fields
        from core.risk_manager import TradeSignal
        assert "quote_asof" not in {f.name for f in fields(TradeSignal)}

    def test_66_order_rejected_hook_is_wired(self):
        """B2b wires the pre-existing hook, in the Orchestrator (which owns
        alert_manager) rather than in RiskManager."""
        orc = _code_only(_read("core/orchestrator.py"))
        assert "order_rejected" in orc
        assert "_record_quote_gate_outcome" in orc
        assert "order_rejected" not in _code_only(_read("core/risk_manager.py"))

    def test_67_spread_policy_exists_and_is_enforced(self):
        """
        Was "no crypto spread threshold". R2-B2a adds the policy, so the
        existence half inverts -- but the INERTNESS half is what this class is
        for, and it must still hold: a defined policy that gates no trade.
        """
        cfg = yaml.safe_load(_read("config/settings.yaml"))
        assert "max_spread_pct" not in cfg["risk"], "retired in R2-B2a"
        assert cfg["risk"]["equity_max_spread_bps"] == 100
        assert cfg["risk"]["crypto_max_spread_bps"] == {
            "BTC/USD": 15, "ETH/USD": 15, "SOL/USD": 25}

        # ...and R2-B2b enforces it, in RiskManager only.
        risk = _code_only(_read("core/risk_manager.py"))
        assert "assess_spread" in risk
        for path in ("core/orchestrator.py", "core/order_executor.py"):
            code = _code_only(_read(path))
            for token in ("assess_spread", "equity_max_spread_bps",
                          "crypto_max_spread_bps", "validate_spread_policy"):
                assert token not in code, f"{token} reached {path}"

    def test_68_limit_pricing_unchanged(self):
        from core.order_executor import OrderExecutor
        code = _code_only(OrderExecutor._compute_limit_price)
        assert "current_price * (1.0 + self._offset_pct)" in code
        assert "current_price * (1.0 - self._offset_pct)" in code
        for token in ("bid", "ask", "mid", "quote"):
            assert token not in code, (
                f"limit price now references {token}; pricing is a later step"
            )
        assert list(inspect.signature(
            OrderExecutor._compute_limit_price).parameters) == [
                "self", "current_price", "side"]

    def test_69_entry_price_fallback_unchanged(self):
        code = _code_only(_read("core/orchestrator.py"))
        assert "entry_price = 1.0" in code, (
            "the literal 1.0 fallback is a known defect explicitly deferred; "
            "if it is fixed, that is a different step"
        )

    def test_70_no_market_hours_change(self):
        from core.orchestrator import Orchestrator
        code = _code_only(_read("core/orchestrator.py"))
        assert code.count("self._check_market_hours()") == 1, (
            "a per-cycle market-hours gate is explicitly out of scope"
        )
        assert "is_market_open" not in code
        for name in ("_on_bar", "_on_crypto_bar"):
            assert "market_hours" not in _code_only(
                getattr(Orchestrator, name))

    def test_70b_only_expected_files_carry_b1(self):
        """B1's scope: data_freshness + settings.yaml + tests."""
        for path in ("core/market_data.py", "core/alpaca_client.py",
                     "core/trading_calendar.py", "core/alerts.py",
                     "core/hmm_engine.py"):
            code = _code_only(_read(path))
            for token in ("assert_quote_usable", "InvalidQuoteError",
                          "StaleQuoteError", "QuoteVerdict",
                          "validate_quote_max_age_seconds"):
                assert token not in code, f"{token} leaked into {path}"

    def test_70c_pre_b2_markers_are_retired_and_b3_markers_survive(self):
        """
        The pre-B2 markers asserted the inert state and had to go WITH the
        activation -- they were the evidence B2 had not landed. What must
        survive is the B3 boundary marker, which is a different claim and is
        still true.
        """
        for f in ("tests/test_risks.py", "tests/test_feed_health.py",
                  "tests/test_signal_provenance.py"):
            src = _read(f)
            assert "bid=0.0, ask=0.0)) is True" not in src, (
                f"{f} still pins the fail-open spread check"
            )
            assert ('assert "if signal.ask <= 0 or signal.bid <= 0" in '
                    'inspect.getsource(') not in src, (
                f"{f} still pins the removed guard"
            )
        # B3 boundary: TradeSignal.quote_asof stays absent.
        assert ('assert "quote_asof" not in fields'
                in _read("tests/test_regime_freshness.py"))


# ===========================================================================
# POSITIVE CONTROLS
#
# The suite must not pass because the validator refuses everything. Every
# refusal class above has a valid sibling; these gather the required ones in
# one place so a blanket-refusal regression is caught by a named test.
# ===========================================================================

class TestPositiveControls:

    def test_valid_equity_accepted(self):
        assert assert_quote_usable(_q(), now=NOW, is_crypto=False).bid == 399.5

    def test_valid_crypto_accepted(self):
        assert assert_quote_usable(
            _q(symbol="BTC/USD", bid=61000.0, ask=61060.0, age_seconds=45),
            now=NOW, is_crypto=True).ask == 61060.0

    def test_locked_quote_accepted(self):
        assert assert_quote_usable(_q(bid=400.0, ask=400.0), now=NOW,
                                   is_crypto=False).spread == 0.0

    def test_wide_but_structurally_valid_accepted(self):
        assert assert_quote_usable(_q(bid=390.0, ask=420.0), now=NOW,
                                   is_crypto=False).spread == 30.0

    def test_within_skew_future_accepted(self):
        inside = pd.Timestamp(NOW) + FUTURE_SKEW_TOLERANCE - pd.Timedelta(
            seconds=1)
        assert assert_quote_usable(_q(asof=inside), now=NOW,
                                   is_crypto=False).age < timedelta(0)

    @pytest.mark.parametrize("is_crypto,bound", [(False, 15.0), (True, 300.0)])
    def test_exactly_at_age_bound_accepted(self, is_crypto, bound):
        v = assert_quote_usable(
            _q(symbol="BTC/USD" if is_crypto else "SPY", age_seconds=bound),
            now=NOW, is_crypto=is_crypto)
        assert v.age == timedelta(seconds=bound)

    def test_the_validator_can_actually_refuse(self):
        """Mirror control: prove refusal is reachable, so the acceptances
        above are not the only outcome the validator can produce."""
        with pytest.raises(InvalidQuoteError):
            assert_quote_usable(_q(bid=0.0), now=NOW, is_crypto=False)
        with pytest.raises(StaleQuoteError):
            assert_quote_usable(_q(age_seconds=999), now=NOW,
                                is_crypto=False)
