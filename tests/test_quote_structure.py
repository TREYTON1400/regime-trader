"""
tests/test_quote_structure.py -- R2-B0 quote normalization.

Offline only. No Alpaca client is constructed against the network, no socket
is allowed to connect (see the autouse guard below), and every provider quote
is fabricated in-process.

What B0 is, and therefore what these tests pin:

  * `MarketData.get_latest_quote` returns a TRUTHFUL, timestamped Quote.
  * `Quote.timestamp` has become `Quote.quote_asof`, because a generic
    `timestamp` field is exactly what went wrong once several clocks existed
    (R2-A2/A3).
  * provenance comes only from the provider; UNKNOWN stays UNKNOWN and is
    never backfilled from the local clock.
  * normalization computes FACTS. It applies no freshness policy (R2-B1), no
    structural trading policy beyond what cannot be represented, and no
    spread policy (R2-B2).

And what B0 is NOT, which the final group pins just as hard: no trading
behaviour may change. The spread check must still be inert, production
bid/ask must still be 0.0/0.0, and `get_latest_quote` must still have zero
trading-decision callers. Those assertions are the evidence that B0 was
foundational, so they are tests rather than prose.
"""

import ast
import inspect
import math
import re
import socket
import textwrap
from dataclasses import fields
from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest
import yaml

from core.market_data import (
    MarketData,
    Quote,
    _normalize_quote,
    _normalize_quote_asof,
    _normalize_quote_price,
)
from core.trading_calendar import NaiveTimestampError


# ---------------------------------------------------------------------------
# Offline guard
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    """
    Hard-fail any attempt to open a connection from within this module.

    Requirement 37 ("no network required") is only meaningful if it is
    enforced rather than asserted. Patching `connect` rather than
    `socket.socket` leaves object construction alone -- MarketData.__init__
    builds a real CryptoHistoricalDataClient, which creates a session object
    but must never dial out.
    """
    def _refuse(*_a, **_k):
        raise AssertionError("network access attempted in an offline test")

    monkeypatch.setattr(socket.socket, "connect", _refuse, raising=True)
    monkeypatch.setattr(socket.socket, "connect_ex", _refuse, raising=True)
    yield


# ---------------------------------------------------------------------------
# Fabricated provider objects
#
# Shaped after alpaca.data.models.quotes.Quote, which BOTH
# get_stock_latest_quote and get_crypto_latest_quote return. The extra
# provider fields (sizes, exchanges, conditions, tape) are present here on
# purpose: B0 must ignore them, and a fake that omitted them could not prove
# that.
# ---------------------------------------------------------------------------

_SENTINEL = object()


class _ProviderQuote:
    def __init__(self, bid_price=_SENTINEL, ask_price=_SENTINEL,
                 timestamp=_SENTINEL, symbol="?"):
        if bid_price is not _SENTINEL:
            self.bid_price = bid_price
        if ask_price is not _SENTINEL:
            self.ask_price = ask_price
        if timestamp is not _SENTINEL:
            self.timestamp = timestamp
        self.symbol = symbol
        self.bid_size = 12.0
        self.ask_size = 34.0
        self.bid_exchange = "V"
        self.ask_exchange = "P"
        self.conditions = ["R"]
        self.tape = "B"


UTC_TS = datetime(2026, 9, 4, 19, 30, 15, 123456, tzinfo=timezone.utc)


def _stock_quote(bid=399.50, ask=400.50, ts=UTC_TS):
    return _ProviderQuote(bid_price=bid, ask_price=ask, timestamp=ts,
                          symbol="SPY")


def _crypto_quote(bid=61000.00, ask=61060.00, ts=UTC_TS):
    return _ProviderQuote(bid_price=bid, ask_price=ask, timestamp=ts,
                          symbol="BTC/USD")


# ---------------------------------------------------------------------------
# Fake clients + a real MarketData wired to them
# ---------------------------------------------------------------------------

class _FakeTradingClient:
    """Records any attempt to reach a broker-mutating method (req. 36)."""

    def __init__(self):
        self.touched = []

    def __getattr__(self, name):
        def _record(*a, **k):
            self.touched.append(name)
            raise AssertionError(
                f"quote retrieval reached trading client method {name!r}")
        return _record


class _FakeStockData:
    def __init__(self, response):
        self._response = response
        self.calls = []

    def get_stock_latest_quote(self, req):
        self.calls.append(req)
        return self._response


class _FakeCryptoData:
    def __init__(self, response):
        self._response = response
        self.calls = []

    def get_crypto_latest_quote(self, req):
        self.calls.append(req)
        return self._response


class _FakeAlpacaClient:
    def __init__(self, stock_response=None, crypto_response=None):
        self._api_key = "PKTESTONLYNOTREAL"
        self._secret_key = "secret-not-real"
        self._data = _FakeStockData(stock_response or {})
        self._data_client = self._data
        self._crypto_data = _FakeCryptoData(crypto_response or {})
        self._crypto_data_client = self._crypto_data
        self._trading = _FakeTradingClient()
        self.rate_limit_calls = 0

    def _rate_limit(self):
        self.rate_limit_calls += 1

    def _with_retry(self, fn, *a, **k):
        return fn(*a, **k)


def _market_data(tmp_path, *, stock_response=None, crypto_response=None):
    client = _FakeAlpacaClient(stock_response, crypto_response)
    md = MarketData(client, config={}, cache_dir=str(tmp_path / "cache"))
    # __init__ builds its own CryptoHistoricalDataClient; the quote path reads
    # self._crypto_data_client, so point it at the fake.
    md._crypto_data_client = client._crypto_data
    return md, client


# ---------------------------------------------------------------------------
# Source helpers
#
# Docstrings and comments are stripped before ANY absence assertion. Across
# R2-A, prose repeatedly matched the very predicate a test was asserting the
# absence of -- `pd.Timestamp.now()`, `time.time`, `_last_bar_time` -- and the
# docstrings written for B0 mention `datetime.now()` explicitly in order to
# forbid it. Matching them would make requirement 23 pass or fail for the
# wrong reason.
# ---------------------------------------------------------------------------

_TQ = '"""'


def _code_only(obj_or_src) -> str:
    src = (obj_or_src if isinstance(obj_or_src, str)
           else inspect.getsource(obj_or_src))
    src = re.sub(_TQ + ".*?" + _TQ, "", src, flags=re.S)
    src = re.sub("'''.*?'''", "", src, flags=re.S)
    return "\n".join(
        line for line in src.splitlines() if not line.strip().startswith("#")
    )


def _read(path: str) -> str:
    import pathlib
    root = pathlib.Path(__file__).resolve().parent.parent
    return (root / path).read_text(encoding="utf-8")


def _method_calls(src: str) -> set:
    """Every attribute-call name appearing in *src*, via AST."""
    tree = ast.parse(textwrap.dedent(src))
    return {
        n.func.attr for n in ast.walk(tree)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
    }


# ===========================================================================
# 1-4  SCHEMA
# ===========================================================================

class TestSchema:

    def test_01_quote_has_intended_fields(self):
        assert [f.name for f in fields(Quote)] == [
            "symbol", "bid", "ask", "mid", "spread", "spread_pct", "quote_asof",
        ]

    def test_02_timestamp_renamed_to_quote_asof(self):
        names = {f.name for f in fields(Quote)}
        assert "quote_asof" in names
        assert "timestamp" not in names, (
            "a generic `timestamp` on a quote is the ambiguity R2-A2/A3 "
            "removed elsewhere; it must not survive here"
        )

    def test_03_no_duplicate_generic_timestamp(self):
        names = [f.name for f in fields(Quote)]
        assert sum(1 for n in names if "asof" in n or n == "timestamp") == 1, (
            "exactly one provenance field, so there is no second clock to "
            "disagree with it"
        )

    def test_04_no_extra_provider_fields_added(self):
        names = {f.name for f in fields(Quote)}
        for forbidden in ("bid_size", "ask_size", "exchange", "bid_exchange",
                          "ask_exchange", "conditions", "tape"):
            assert forbidden not in names, (
                f"{forbidden} added with no safety policy consuming it"
            )

    def test_04b_provider_fields_exist_on_the_fake(self):
        """Reachability control: test 04 is only meaningful if the fabricated
        provider object actually carries those fields for B0 to drop."""
        q = _stock_quote()
        for present in ("bid_size", "ask_size", "bid_exchange",
                        "ask_exchange", "conditions", "tape"):
            assert hasattr(q, present)

    def test_04c_quote_asof_annotation_allows_unknown(self):
        ann = str(Quote.__annotations__["quote_asof"])
        assert "Optional" in ann or "None" in ann, (
            "UNKNOWN must be representable; it is never a substituted clock"
        )


# ===========================================================================
# 5-11  STOCK NORMALIZATION
# ===========================================================================

class TestStockNormalization:

    @pytest.fixture
    def q(self, tmp_path):
        md, client = _market_data(
            tmp_path, stock_response={"SPY": _stock_quote()})
        return md.get_latest_quote("SPY")

    def test_05_symbol(self, q):
        assert q.symbol == "SPY"

    def test_06_bid(self, q):
        assert q.bid == 399.50
        assert isinstance(q.bid, float)

    def test_07_ask(self, q):
        assert q.ask == 400.50
        assert isinstance(q.ask, float)

    def test_08_quote_asof(self, q):
        assert q.quote_asof == pd.Timestamp(UTC_TS)
        assert q.quote_asof.tzinfo is not None
        assert str(q.quote_asof.tz) == "UTC"

    def test_09_mid(self, q):
        assert q.mid == 400.00

    def test_10_spread(self, q):
        assert q.spread == pytest.approx(1.00)

    def test_11_spread_pct(self, q):
        assert q.spread_pct == pytest.approx(1.00 / 400.00)


# ===========================================================================
# 12-17  CRYPTO NORMALIZATION
# ===========================================================================

class TestCryptoNormalization:

    @pytest.fixture
    def q(self, tmp_path):
        md, client = _market_data(
            tmp_path, crypto_response={"BTC/USD": _crypto_quote()})
        return md.get_latest_quote("BTC/USD")

    def test_12_same_quote_model(self, q):
        assert isinstance(q, Quote), (
            "both provider classes return the same model, so one normalizer "
            "is truthful rather than merely convenient"
        )

    def test_13_slash_bearing_symbol_preserved(self, q):
        assert q.symbol == "BTC/USD", (
            "the REQUESTED symbol is preserved verbatim -- no heuristic "
            "rewrite to BTCUSD or BTC-USD"
        )

    def test_14_bid(self, q):
        assert q.bid == 61000.00

    def test_15_ask(self, q):
        assert q.ask == 61060.00

    def test_16_quote_asof(self, q):
        assert q.quote_asof == pd.Timestamp(UTC_TS)
        assert str(q.quote_asof.tz) == "UTC"

    def test_17_derived_values(self, q):
        assert q.mid == 61030.00
        assert q.spread == pytest.approx(60.00)
        assert q.spread_pct == pytest.approx(60.00 / 61030.00)

    def test_17b_both_classes_use_one_constructor(self, tmp_path):
        """The stock and crypto paths must produce the same type with the
        same field set -- the structural claim behind 'one abstraction'."""
        md_s, _ = _market_data(tmp_path,
                               stock_response={"SPY": _stock_quote()})
        md_c, _ = _market_data(tmp_path,
                               crypto_response={"BTC/USD": _crypto_quote()})
        a = md_s.get_latest_quote("SPY")
        b = md_c.get_latest_quote("BTC/USD")
        assert type(a) is type(b) is Quote
        assert {f.name for f in fields(a)} == {f.name for f in fields(b)}


# ===========================================================================
# 18-23  PROVENANCE
# ===========================================================================

class TestProvenance:

    def test_18_instant_preserved_exactly(self):
        q = _normalize_quote("SPY", _stock_quote(ts=UTC_TS))
        assert q.quote_asof.value == pd.Timestamp(UTC_TS).value, (
            "nanosecond-exact instant, not a rounded or re-derived one"
        )
        assert q.quote_asof.microsecond == 123456

    def test_19_non_utc_aware_normalizes_to_utc(self):
        ny = timezone(timedelta(hours=-4))
        aware_ny = datetime(2026, 9, 4, 15, 30, 15, 123456, tzinfo=ny)
        q = _normalize_quote("SPY", _stock_quote(ts=aware_ny))
        assert str(q.quote_asof.tz) == "UTC"
        assert q.quote_asof == pd.Timestamp(UTC_TS), (
            "conversion must preserve the instant, not shift the wall clock"
        )

    def test_20_naive_is_not_silently_localized(self):
        naive = datetime(2026, 9, 4, 19, 30, 15, 123456)
        with pytest.raises(NaiveTimestampError):
            _normalize_quote("SPY", _stock_quote(ts=naive))

    def test_20b_naive_error_is_a_valueerror(self):
        """Reusing the repository's existing name keeps `except ValueError`
        handlers working, which is why no new error type was introduced."""
        assert issubclass(NaiveTimestampError, ValueError)

    @pytest.mark.parametrize("absent", [None, _SENTINEL])
    def test_21_missing_timestamp_is_unknown_not_now(self, absent):
        before = pd.Timestamp.now(tz="UTC")
        q = _normalize_quote("SPY", _ProviderQuote(
            bid_price=399.5, ask_price=400.5, timestamp=absent))
        assert q.quote_asof is None, (
            "absent provenance stays UNKNOWN; B1 decides whether UNKNOWN is "
            "tradeable, B0 must not decide it by fabricating a clock"
        )
        after = pd.Timestamp.now(tz="UTC")
        assert not (before <= pd.Timestamp("1970-01-01", tz="UTC") <= after)

    def test_22_nat_fails_normalization(self):
        with pytest.raises(ValueError, match="NaT"):
            _normalize_quote("SPY", _stock_quote(ts=pd.NaT))

    def test_22b_nat_is_distinguished_from_absent(self):
        """NaT must NOT be quietly folded into UNKNOWN. It is a corrupt value
        wearing a timestamp's type: every comparison against it is False, so
        an age check that accepted it would silently fail OPEN."""
        assert isinstance(pd.NaT, datetime), (
            "this is exactly why the NaT check must precede the naive check"
        )
        assert _normalize_quote(
            "SPY", _ProviderQuote(bid_price=1.0, ask_price=2.0,
                                  timestamp=None)).quote_asof is None
        with pytest.raises(ValueError):
            _normalize_quote("SPY", _stock_quote(ts=pd.NaT))

    @pytest.mark.parametrize("bad", [
        "2026-09-04T19:30:15Z", 1788576615.0, 1788576615, object(),
        float("nan"),
    ])
    def test_22c_non_datetime_timestamp_fails(self, bad):
        with pytest.raises(ValueError):
            _normalize_quote("SPY", _stock_quote(ts=bad))

    def test_23_no_local_clock_in_normalization_path(self):
        for fn in (_normalize_quote, _normalize_quote_asof,
                   _normalize_quote_price, MarketData.get_latest_quote):
            code = _code_only(fn)
            for forbidden in ("datetime.now", "pd.Timestamp.now",
                              "Timestamp.now", "time.time", "utcnow",
                              "date.today", "datetime.today"):
                assert forbidden not in code, (
                    f"{forbidden} appears in executable code of "
                    f"{getattr(fn, '__name__', fn)}"
                )

    def test_23b_the_docstring_stripper_actually_strips(self):
        """Positive control for the stripper. Test 23 asserts the ABSENCE of
        tokens, and across R2-A such assertions repeatedly passed against
        prose instead of code. So prove, on this very function, that text
        present in the raw source is genuinely removed: a docstring phrase
        and a comment line, both of which must vanish, while an executable
        line must survive."""
        raw = inspect.getsource(_normalize_quote_asof)
        stripped = _code_only(_normalize_quote_asof)

        docstring_phrase = "corrupt value wearing a timestamp"
        comment_phrase = "pd.NaT IS an instance of datetime"
        assert docstring_phrase in raw and comment_phrase in raw
        assert docstring_phrase not in stripped
        assert comment_phrase not in stripped
        assert "return ts.tz_convert" in stripped, (
            "the stripper must remove prose only, never executable code"
        )

    def test_23c_forbidden_clock_tokens_are_detectable(self):
        """Second positive control: test 23's token list must be capable of
        firing at all. Run the same check against a function that DOES use a
        local clock and confirm it is caught."""
        import core.risk_manager as rm
        code = _code_only(rm.RiskManager.is_duplicate)
        assert "time.time" in code, (
            "is_duplicate legitimately uses the local clock; if this stopped "
            "matching, test 23 would be incapable of failing"
        )


# ===========================================================================
# 24-28  NUMERIC TRUTHFULNESS
# ===========================================================================

class TestNumericTruthfulness:

    def test_24_deterministic_float_conversion(self):
        from decimal import Decimal
        q = _normalize_quote("SPY", _stock_quote(
            bid=Decimal("399.50"), ask=Decimal("400.50")))
        assert isinstance(q.bid, float) and isinstance(q.ask, float)
        assert (q.bid, q.ask) == (399.50, 400.50)

        again = _normalize_quote("SPY", _stock_quote(
            bid=Decimal("399.50"), ask=Decimal("400.50")))
        assert (again.bid, again.ask) == (q.bid, q.ask)

    def test_25_crossed_not_swapped(self):
        q = _normalize_quote("SPY", _stock_quote(bid=401.00, ask=400.00))
        assert q.bid == 401.00 and q.ask == 400.00, (
            "reordering would erase the evidence that the feed is crossed"
        )
        assert q.spread == pytest.approx(-1.00), (
            "spread stays negative; B1 declares it unusable, B0 reports it"
        )
        assert q.spread_pct < 0

    def test_26_negative_not_absolute_valued(self):
        q = _normalize_quote("SPY", _stock_quote(bid=-5.0, ask=-1.0))
        assert q.bid == -5.0 and q.ask == -1.0
        assert q.mid == -3.0
        assert math.isnan(q.spread_pct), (
            "a negative mid is not a usable denominator, and must not be "
            "reported as a real percentage"
        )

    @pytest.mark.parametrize("bad", [float("nan"), float("inf"),
                                     float("-inf")])
    def test_27_nan_inf_not_replaced(self, bad):
        q = _normalize_quote("SPY", _stock_quote(bid=bad, ask=400.50))
        if math.isnan(bad):
            assert math.isnan(q.bid)
        else:
            assert q.bid == bad
        assert not math.isfinite(q.mid) or math.isnan(q.spread_pct)

    def test_27b_nan_spread_pct_is_not_a_tight_spread(self):
        """The reason NaN was chosen over 0.0: whatever threshold a later
        policy layer applies, an unanswerable question must not answer
        'yes'."""
        q = _normalize_quote("SPY", _stock_quote(bid=0.0, ask=0.0))
        assert math.isnan(q.spread_pct)
        assert not (q.spread_pct <= 0.005), (
            "NaN <= threshold is False, so an invalid quote cannot pass a "
            "spread test by arithmetic accident"
        )

    @pytest.mark.parametrize("field,kwargs", [
        ("bid_price", dict(ask_price=400.50, timestamp=UTC_TS)),
        ("ask_price", dict(bid_price=399.50, timestamp=UTC_TS)),
    ])
    def test_28_missing_numeric_not_fabricated(self, field, kwargs):
        with pytest.raises(ValueError, match=field):
            _normalize_quote("SPY", _ProviderQuote(**kwargs))

    @pytest.mark.parametrize("field", ["bid_price", "ask_price"])
    def test_28b_explicit_none_numeric_not_fabricated(self, field):
        kwargs = dict(bid_price=399.50, ask_price=400.50, timestamp=UTC_TS)
        kwargs[field] = None
        with pytest.raises(ValueError, match=field):
            _normalize_quote("SPY", _ProviderQuote(**kwargs))

    def test_28c_zero_is_reported_as_zero_not_as_absent(self):
        """A genuinely-reported 0.0 and a missing field must not collapse into
        the same value, because downstream a zero bid/ask currently reads as
        'no quote provided' and PASSES the spread check."""
        q = _normalize_quote("SPY", _stock_quote(bid=0.0, ask=0.0))
        assert q.bid == 0.0 and q.ask == 0.0
        with pytest.raises(ValueError):
            _normalize_quote("SPY", _ProviderQuote(
                ask_price=400.5, timestamp=UTC_TS))

    @pytest.mark.parametrize("bad", [True, False])
    def test_28d_bool_is_not_a_price(self, bad):
        with pytest.raises(ValueError, match="bool"):
            _normalize_quote("SPY", _stock_quote(bid=bad))

    def test_28e_unparseable_string_is_not_a_price(self):
        with pytest.raises(ValueError):
            _normalize_quote("SPY", _stock_quote(bid="not-a-number"))

    def test_28f_price_helper_reachability(self):
        """Positive control: the refusals above must not be the ONLY outcome
        the helper can produce."""
        assert _normalize_quote_price(
            "399.50", symbol="SPY", field="bid_price") == 399.50
        assert _normalize_quote_price(
            7, symbol="SPY", field="bid_price") == 7.0


# ===========================================================================
# 29-33  DERIVED FORMULA
# ===========================================================================

class TestDerivedFormula:

    @pytest.mark.parametrize("bid,ask", [
        (399.50, 400.50), (10.0, 10.02), (61000.0, 61060.0), (1.0, 1000.0),
    ])
    def test_29_spread_is_ask_minus_bid(self, bid, ask):
        q = _normalize_quote("SPY", _stock_quote(bid=bid, ask=ask))
        assert q.spread == ask - bid

    @pytest.mark.parametrize("bid,ask", [
        (399.50, 400.50), (10.0, 10.02), (61000.0, 61060.0), (1.0, 1000.0),
    ])
    def test_30_mid_is_average(self, bid, ask):
        q = _normalize_quote("SPY", _stock_quote(bid=bid, ask=ask))
        assert q.mid == (ask + bid) / 2.0

    @pytest.mark.parametrize("bid,ask", [
        (399.50, 400.50), (10.0, 10.02), (61000.0, 61060.0),
    ])
    def test_31_spread_pct_uses_spread_over_mid(self, bid, ask):
        q = _normalize_quote("SPY", _stock_quote(bid=bid, ask=ask))
        assert q.spread_pct == q.spread / q.mid
        assert q.spread_pct != pytest.approx((ask - bid) / bid), (
            "the canonical denominator is mid, not bid"
        )

    def test_32_locked_quote_is_zero_spread(self):
        q = _normalize_quote("SPY", _stock_quote(bid=400.00, ask=400.00))
        assert q.spread == 0.0
        assert q.spread_pct == 0.0, (
            "a locked book is a real, valid 0% spread -- distinct from the "
            "NaN produced by an unusable denominator"
        )
        assert not math.isnan(q.spread_pct)

    def test_33_hand_computed_example(self):
        # bid 100.00 / ask 100.10
        #   mid        = 100.05
        #   spread     = 0.10
        #   spread_pct = 0.10 / 100.05 = 0.00099950024987506...
        q = _normalize_quote("SPY", _stock_quote(bid=100.00, ask=100.10))
        assert q.mid == pytest.approx(100.05, abs=1e-12)
        assert q.spread == pytest.approx(0.10, abs=1e-12)
        assert q.spread_pct == pytest.approx(0.0009995002498750, abs=1e-15)

    def test_33b_formula_source_is_unchanged(self):
        code = _code_only(_normalize_quote)
        assert "(ask + bid) / 2.0" in code
        assert "ask - bid" in code
        assert "spread / mid" in code
        assert "spread / bid" not in code


# ===========================================================================
# 34-37  ROUTING
# ===========================================================================

class TestRouting:

    def test_34_stock_symbol_uses_stock_client(self, tmp_path):
        md, client = _market_data(
            tmp_path, stock_response={"SPY": _stock_quote()})
        md.get_latest_quote("SPY")
        assert len(client._data.calls) == 1
        assert len(client._crypto_data.calls) == 0
        from alpaca.data.requests import StockLatestQuoteRequest
        assert isinstance(client._data.calls[0], StockLatestQuoteRequest)

    def test_35_crypto_symbol_uses_crypto_client(self, tmp_path):
        md, client = _market_data(
            tmp_path, crypto_response={"BTC/USD": _crypto_quote()})
        md.get_latest_quote("BTC/USD")
        assert len(client._crypto_data.calls) == 1
        assert len(client._data.calls) == 0
        from alpaca.data.requests import CryptoLatestQuoteRequest
        assert isinstance(client._crypto_data.calls[0],
                          CryptoLatestQuoteRequest)

    def test_35b_classifier_is_the_repository_s_own(self, tmp_path):
        assert MarketData._is_crypto("BTC/USD") is True
        assert MarketData._is_crypto("SPY") is False
        code = _code_only(MarketData.get_latest_quote)
        assert "self._is_crypto(symbol)" in code, (
            "B0 must not introduce a second asset classifier"
        )

    @pytest.mark.parametrize("symbol,response_kw", [
        ("SPY", "stock_response"),
        ("BTC/USD", "crypto_response"),
    ])
    def test_36_no_trading_mutation_reachable(self, tmp_path, symbol,
                                              response_kw):
        payload = ({symbol: _stock_quote()} if symbol == "SPY"
                   else {symbol: _crypto_quote()})
        md, client = _market_data(tmp_path, **{response_kw: payload})
        md.get_latest_quote(symbol)
        assert client._trading.touched == [], (
            f"quote retrieval touched trading methods: "
            f"{client._trading.touched}"
        )

    def test_36b_quote_path_calls_no_mutating_method(self):
        calls = _method_calls(inspect.getsource(MarketData.get_latest_quote))
        for mutating in ("submit_order", "cancel_order", "close_position",
                         "close_all_positions", "replace_order",
                         "cancel_orders"):
            assert mutating not in calls

    def test_37_no_network_required(self, tmp_path):
        """The autouse guard makes any connect() an error, so simply
        completing both paths is the proof."""
        md_s, _ = _market_data(tmp_path,
                               stock_response={"SPY": _stock_quote()})
        md_c, _ = _market_data(tmp_path,
                               crypto_response={"BTC/USD": _crypto_quote()})
        assert md_s.get_latest_quote("SPY").symbol == "SPY"
        assert md_c.get_latest_quote("BTC/USD").symbol == "BTC/USD"

    def test_37b_offline_guard_actually_bites(self):
        """Reachability control for the guard itself: if the monkeypatch ever
        stopped applying, test 37 would prove nothing."""
        with pytest.raises(AssertionError, match="network access"):
            socket.socket().connect(("127.0.0.1", 9))

    def test_37c_rate_limiter_still_consulted(self, tmp_path):
        md, client = _market_data(
            tmp_path, stock_response={"SPY": _stock_quote()})
        md.get_latest_quote("SPY")
        assert client.rate_limit_calls == 1


# ===========================================================================
# SYMBOL-KEY SEMANTICS
# ===========================================================================

class TestSymbolKey:
    """
    Pins what the code EXPECTS of the provider response key, without
    guessing what the venue actually sends. `raw[symbol]` is an exact-key
    lookup; the live read-only verification will confirm the real key.
    """

    def test_exact_key_expected_for_crypto(self, tmp_path):
        md, _ = _market_data(
            tmp_path, crypto_response={"BTC/USD": _crypto_quote()})
        assert md.get_latest_quote("BTC/USD").symbol == "BTC/USD"

    @pytest.mark.parametrize("wrong_key", ["BTCUSD", "BTC-USD", "btc/usd"])
    def test_non_exact_key_raises_rather_than_guessing(self, tmp_path,
                                                       wrong_key):
        md, _ = _market_data(
            tmp_path, crypto_response={wrong_key: _crypto_quote()})
        with pytest.raises(KeyError):
            md.get_latest_quote("BTC/USD")

    def test_no_heuristic_symbol_rewrite_in_quote_path(self):
        code = _code_only(MarketData.get_latest_quote)
        for heuristic in ('.replace("/"', ".replace('/'", ".upper()",
                          ".lower()", "strip('/')"):
            assert heuristic not in code, (
                "a symbol rewrite could silently return a different "
                "instrument's quote"
            )
        assert "raw[symbol]" in code

    def test_requested_symbol_wins_over_provider_symbol(self):
        """The Quote is addressed by the identifier the caller asked about,
        so a provider echoing a different form cannot rename it mid-flight."""
        q = _normalize_quote("BTC/USD", _ProviderQuote(
            bid_price=1.0, ask_price=2.0, timestamp=UTC_TS, symbol="BTCUSD"))
        assert q.symbol == "BTC/USD"


# ===========================================================================
# 38-46  BEHAVIOR PRESERVATION  (B0 changed no trading behaviour)
# ===========================================================================

class TestBehaviorPreservation:

    def test_38_zero_production_trading_decision_callers(self):
        for path in ("core/orchestrator.py", "core/risk_manager.py",
                     "core/order_executor.py", "core/hmm_engine.py",
                     "core/regime_strategies.py", "core/position_tracker.py",
                     "core/backtester.py"):
            code = _code_only(_read(path))
            assert "get_latest_quote" not in code, (
                f"{path} gained a quote caller in B0; wiring belongs to "
                f"R2-B2/B3"
            )

    def test_38b_only_market_data_internals_call_it(self):
        """Positive control: the method is not dead-lettered either -- the
        one internal caller (get_snapshot) is expected and still present."""
        code = _code_only(_read("core/market_data.py"))
        assert "self.get_latest_quote(symbol)" in code

    def test_39_signal_to_trade_signal_unchanged(self):
        from core.orchestrator import Orchestrator
        code = _code_only(Orchestrator._signal_to_trade_signal)
        assert "bid=0.0" in code
        assert "ask=0.0" in code
        assert "quote_asof" not in code
        assert "get_latest_quote" not in code

    def test_40_check_spread_unchanged(self):
        """
        The pre-B2 rule must be intact in BOTH halves: the guard condition
        AND the fail-open `return True` beneath it. Asserting only the guard
        text is not enough -- a control that keeps the `if` and changes just
        the return inverts the semantics while leaving the guard line
        matching, which is exactly the kind of near-miss that made earlier
        source-text assertions pass for the wrong reason.
        """
        from core.risk_manager import RiskManager
        code = _code_only(RiskManager.check_spread)
        assert "if signal.ask <= 0 or signal.bid <= 0:" in code, (
            "the pre-B2 absence-passes guard must still be in place; "
            "inverting it is R2-B2's job, not B0's"
        )
        guard = code.split("if signal.ask <= 0 or signal.bid <= 0:", 1)[1]
        assert guard.lstrip().startswith("return True"), (
            "absence must still PASS unconditionally; the returned value is "
            "the semantics, not the guard"
        )
        assert "(signal.ask - signal.bid) / mid" in code
        assert "quote" not in code.lower()
        assert "side" not in code, (
            "side-awareness in check_spread is R2-B2's change"
        )

    def test_40b_check_spread_is_behaviourally_inert(self):
        """Behavioural companion to test 40. Absence must pass for BOTH
        sides -- a control that made only BUY refuse would leave every
        source-text assertion satisfied."""
        from core.risk_manager import RiskManager, TradeSignal
        rm = RiskManager({"risk": {"max_spread_pct": 0.005}})

        for side in ("buy", "sell"):
            sig = TradeSignal(symbol="SPY", side=side, entry_price=400.0,
                              stop_loss=380.0, proposed_weight=0.1)
            assert sig.bid == 0.0 and sig.ask == 0.0
            assert rm.check_spread(sig) is True, (
                f"absence must still pass for side={side} until R2-B2"
            )

    def test_40c_check_spread_still_rejects_a_genuinely_wide_spread(self):
        """Reachability control: 40 and 40b assert that a check PASSES, and a
        check that could never reject would satisfy them vacuously."""
        from core.risk_manager import RiskManager, TradeSignal
        rm = RiskManager({"risk": {"max_spread_pct": 0.005}})
        wide = TradeSignal(symbol="SPY", side="buy", entry_price=400.0,
                           stop_loss=380.0, proposed_weight=0.1,
                           bid=390.0, ask=420.0)
        assert rm.check_spread(wide) is False
        tight = TradeSignal(symbol="SPY", side="buy", entry_price=400.0,
                            stop_loss=380.0, proposed_weight=0.1,
                            bid=399.5, ask=400.5)
        assert rm.check_spread(tight) is True

    def test_41_production_bid_ask_still_zero(self):
        from core.risk_manager import RiskManager, TradeSignal
        from core.orchestrator import Orchestrator

        captured = {}

        class _Probe(RiskManager):
            def check_spread(self, signal):
                captured["bid"] = signal.bid
                captured["ask"] = signal.ask
                return RiskManager.check_spread(self, signal)

        class _Sig:
            symbol = "SPY"
            direction = None
            entry_price = 400.0
            stop_loss = 380.0
            position_size_pct = 0.1
            regime_name = "low_vol"
            confidence = 0.9
            leverage = 1.0
            timestamp = pd.Timestamp("2026-09-04 20:00:00+00:00")

        orc = object.__new__(Orchestrator)
        orc._current_regime_asof = pd.Timestamp("2026-09-04 20:00:00+00:00")
        ts = Orchestrator._signal_to_trade_signal(orc, _Sig())

        assert ts.bid == 0.0 and ts.ask == 0.0, (
            "RiskManager must still receive exactly the values it received "
            "before B0"
        )
        rm = _Probe({"risk": {}})
        assert rm.check_spread(ts) is True
        assert captured == {"bid": 0.0, "ask": 0.0}

        # Same values, BUY side, through the real validate_signal entry
        # point: the production pair must still pass step 5 regardless of
        # side until R2-B2 changes the rule.
        buy = TradeSignal(symbol="SPY", side="buy", entry_price=ts.entry_price,
                          stop_loss=ts.stop_loss, proposed_weight=0.1,
                          bid=ts.bid, ask=ts.ask)
        assert RiskManager({"risk": {}}).check_spread(buy) is True

    def test_42_order_executor_unchanged(self):
        code = _code_only(_read("core/order_executor.py"))
        for token in ("get_latest_quote", "quote_asof", "Quote",
                      "spread_pct", "StaleQuoteError", "InvalidQuoteError"):
            assert token not in code, (
                f"{token} reached the executor in B0; the quote backstop is "
                f"R2-B3"
            )

    def test_43_orchestrator_decision_methods_unchanged(self):
        from core.orchestrator import Orchestrator
        for name in ("_on_bar", "_on_crypto_bar", "_signal_to_trade_signal",
                     "_build_portfolio_state", "_update_trailing_stops"):
            code = _code_only(getattr(Orchestrator, name))
            assert "get_latest_quote" not in code
            assert "quote_asof" not in code
            assert "spread" not in code.lower()

    def test_44_quote_config_is_only_the_b1_age_bounds(self):
        """
        Superseded scope, deliberately. In B0 this asserted that NO quote
        config existed at all. R2-B1 legitimately adds the two age bounds, so
        the assertion narrows to what still must not exist: any OTHER
        quote-related key, and in particular a spread threshold, which
        belongs to R2-B2 after measurement.
        """
        cfg = yaml.safe_load(_read("config/settings.yaml"))
        flat = []

        def _walk(node, prefix=""):
            if isinstance(node, dict):
                for k, v in node.items():
                    flat.append(f"{prefix}{k}")
                    _walk(v, f"{prefix}{k}.")

        _walk(cfg)
        quote_keys = sorted(k for k in flat if "quote" in k.lower())
        assert quote_keys == ["risk.crypto_quote_max_age_seconds",
                              "risk.equity_quote_max_age_seconds"], quote_keys
        # R2-B2a supplied the measurement this test was waiting for, so the
        # spread threshold it forbade now legitimately exists -- under
        # bps-named keys, not the `_pct` name that was only ever a guess at
        # what B2 would call it.
        assert "crypto_max_spread_pct" not in cfg["risk"], (
            "the retired fraction-vs-percent naming must not come back"
        )
        assert cfg["risk"]["equity_max_spread_bps"] == 100
        assert cfg["risk"]["crypto_max_spread_bps"] == {
            "BTC/USD": 15, "ETH/USD": 15, "SOL/USD": 25}
        assert "max_spread_pct" not in cfg["risk"], (
            "max_spread_pct is RETIRED, not deprecated: leaving it would be "
            "a second source of truth for one threshold"
        )

    def test_45_no_trade_signal_quote_asof(self):
        from core.risk_manager import TradeSignal
        names = {f.name for f in fields(TradeSignal)}
        assert "quote_asof" not in names, "TradeSignal.quote_asof is R2-B3"
        assert {"market_data_asof", "regime_asof", "bid", "ask"} <= names, (
            "the A3 provenance fields and the pre-existing bid/ask must all "
            "survive B0 untouched"
        )

    def test_46_max_spread_pct_retired_from_config_but_vestigial_in_code(self):
        """
        R2-B2a retires the config key. It deliberately does NOT delete
        `RiskManager._max_spread_pct`, because that attribute is read by
        `check_spread`, and touching either would change the live check --
        which is R2-B2b's job and is pinned inert by test_40/test_64.

        So the attribute survives on its own hardcoded 0.005 fallback. That
        is behaviour-IDENTICAL to before (the key it read carried the same
        0.005), and it is not a competing source of truth because it is
        unreachable in production: `_signal_to_trade_signal` still passes
        bid=0.0/ask=0.0, so `check_spread`'s fail-open guard returns True
        before the threshold is ever compared. test_46c proves that.
        """
        cfg = yaml.safe_load(_read("config/settings.yaml"))
        assert "max_spread_pct" not in cfg["risk"], "retired in R2-B2a"

        from core.risk_manager import RiskManager
        # Absent from config, the hardcoded fallback keeps the pre-B2a value.
        assert RiskManager({"risk": {}})._max_spread_pct == 0.005
        assert RiskManager(cfg)._max_spread_pct == 0.005

    def test_46c_vestigial_threshold_is_unreachable_in_production(self):
        """
        Companion to test_46: proves the surviving `_max_spread_pct` is not a
        second live spread policy. The production bid/ask pair short-circuits
        `check_spread` before the threshold matters, so its value cannot
        affect any trade -- even set absurdly, it approves.
        """
        from core.risk_manager import RiskManager, TradeSignal
        from core.orchestrator import Orchestrator

        class _Sig:
            symbol = "SPY"; direction = None; entry_price = 400.0
            stop_loss = 380.0; position_size_pct = 0.1
            regime_name = "x"; confidence = 0.9; leverage = 1.0
            timestamp = None

        orc = object.__new__(Orchestrator)
        orc._current_regime_asof = None
        ts = Orchestrator._signal_to_trade_signal(orc, _Sig())
        assert (ts.bid, ts.ask) == (0.0, 0.0)

        for absurd in (1e-9, 0.005, 1e9):
            rm = RiskManager({"risk": {"max_spread_pct": absurd}})
            assert rm.check_spread(ts) is True, (
                "the vestigial threshold changed a production verdict; it "
                "must remain unreachable until R2-B2b rewires check_spread"
            )

    def test_46b_quote_error_types_stay_out_of_the_retrieval_layer(self):
        """
        Superseded scope, deliberately. In B0 this asserted the quote error
        types existed nowhere. R2-B1 adds InvalidQuoteError and
        StaleQuoteError to core/data_freshness.py, which is the correct home:
        that module already owns provenance policy.

        What must NOT change is the boundary B0 drew -- normalization holds no
        policy -- so the retrieval layer stays free of them. And
        WideSpreadError must not exist at all: spread width is a
        RiskDecision, not an exception.
        """
        import core.market_data as md
        import core.data_freshness as df

        for forbidden in ("InvalidQuoteError", "StaleQuoteError",
                          "WideSpreadError"):
            assert forbidden not in dir(md), (
                f"{forbidden} reached the retrieval layer; normalization "
                f"must hold no decision policy"
            )
        assert "WideSpreadError" not in dir(df)
        # Positive control: the types really do exist where B1 put them, so
        # this test cannot pass because they were never created.
        assert hasattr(df, "InvalidQuoteError")
        assert hasattr(df, "StaleQuoteError")

    def test_46c_quote_logic_stays_out_of_the_other_layers(self):
        """
        Superseded scope, deliberately. core/data_freshness.py is where
        R2-B1's quote validation belongs and now legitimately mentions
        quotes; it is therefore dropped from this list. The remaining three
        must still carry none, and none of them may reference B1's validator.
        """
        for path in ("core/trading_calendar.py", "core/alerts.py",
                     "core/hmm_engine.py"):
            code = _code_only(_read(path))
            assert "quote" not in code.lower(), (
                f"{path} gained quote logic"
            )
            for token in ("assert_quote_usable", "InvalidQuoteError",
                          "StaleQuoteError", "QuoteVerdict"):
                assert token not in code, f"{token} leaked into {path}"


# ===========================================================================
# INERT-SPREAD TRIPWIRES  (must still hold -- evidence B2 has not landed)
# ===========================================================================

class TestPreB2Tripwires:

    def test_test_risks_still_pins_absence_passes(self):
        src = _read("tests/test_risks.py")
        assert "def test_check_spread_no_bid_ask" in src
        assert "bid=0.0, ask=0.0)) is True" in src, (
            "this assertion IS the pre-B2 marker; B0 must not invert it"
        )

    def test_feed_health_still_marks_b2_not_landed(self):
        src = _read("tests/test_feed_health.py")
        assert 'assert "if signal.ask <= 0 or signal.bid <= 0" in inspect.getsource(' in src

    def test_signal_provenance_still_marks_b2_not_landed(self):
        src = _read("tests/test_signal_provenance.py")
        assert 'assert "if signal.ask <= 0 or signal.bid <= 0" in inspect.getsource(' in src

    def test_regime_freshness_still_marks_quote_asof_absent(self):
        src = _read("tests/test_regime_freshness.py")
        assert 'assert "quote_asof" not in fields' in src, (
            "the R2-B marker in the A2 suite must survive B0 unflipped"
        )
