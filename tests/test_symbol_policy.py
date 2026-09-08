"""
tests/test_symbol_policy.py -- R2-B6 canonical symbol authority.

Pure and offline. `core/symbol_policy.py` imports nothing from the
repository, so nothing here needs a client, a fake, or a network.

WHAT THIS PINS. Alpaca uses TWO deliberate representations, and B6 makes
the distinction explicit rather than treating one as malformed:

    HELD ASSET      (positions)             BTCUSD, ETHUSD, SOLUSD
    TRADABLE PAIR   (orders, market data)   BTC/USD, ETH/USD, SOL/USD

Alpaca's own documentation states the positions list shows `BTCUSD` "to
denote you hold BTC asset", while an order for `BTC/USD` expresses
"exchanging USD with BTC". The SDK translates neither direction --
`Position.symbol` is a bare `str` with no alias and no validator.

Neither form works at both boundaries, which is why a canonical form has to
be chosen rather than inferred:

    GET /v2/positions/BTCUSD   -> {"code":40410000,"message":"position does not exist"}
    GET /v2/positions/BTC/USD  -> bare 404 (the slash adds a path segment)
    crypto bars "BTCUSD"       -> invalid symbol: does not match ^[A-Z]+x?/[A-Z]+$
    crypto bars "BTC/USD"      -> data

THE MAPPING IS DERIVED FROM CONFIG, NEVER GUESSED. Canonical -> broker is
mechanical (drop the slash). Broker -> canonical is NOT: recovering
`BTC/USD` from `BTCUSD` means deciding where the slash belongs, and
`B/TCUSD` is just as consistent with the characters. So the inverse is built
by inverting `broker.crypto_symbols`, making it exact over the tradable
universe and undefined outside it. `test_12` pins that no slash is ever
inserted into an unconfigured symbol.
"""

import ast
import inspect
import re
import socket

import pytest

from core.symbol_policy import (
    CALENDAR_DAYS_PER_WEEK,
    broker_symbol,
    EQUITY_SESSIONS_PER_WEEK,
    EQUITY_SOURCE_MARGIN_BARS,
    HOLIDAY_MARGIN_DAYS,
    SymbolPolicyError,
    canonical_symbol_map,
    canonicalize_symbol,
    source_bars_required,
)

CONFIGURED = ["BTC/USD", "ETH/USD", "SOL/USD"]


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    def _refuse(*_a, **_k):
        raise AssertionError("network access attempted in an offline test")
    monkeypatch.setattr(socket.socket, "connect", _refuse, raising=True)
    monkeypatch.setattr(socket.socket, "connect_ex", _refuse, raising=True)
    yield


@pytest.fixture
def mapping():
    return canonical_symbol_map(CONFIGURED)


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
# A. BROKER FORM -> CANONICAL  (required 1-3)
# ===========================================================================

class TestBrokerToCanonical:

    def test_1_btcusd_becomes_btc_usd(self, mapping):
        assert canonicalize_symbol("BTCUSD", mapping) == "BTC/USD"

    def test_2_ethusd_becomes_eth_usd(self, mapping):
        assert canonicalize_symbol("ETHUSD", mapping) == "ETH/USD"

    def test_3_solusd_becomes_sol_usd(self, mapping):
        assert canonicalize_symbol("SOLUSD", mapping) == "SOL/USD"

    def test_3b_every_configured_pair_round_trips(self, mapping):
        for pair in CONFIGURED:
            assert canonicalize_symbol(pair.replace("/", ""),
                                       mapping) == pair


# ===========================================================================
# B. CANONICAL IS IDENTITY  (required 4-6)
# ===========================================================================

class TestCanonicalIdentity:

    @pytest.mark.parametrize("pair", CONFIGURED)
    def test_4_5_6_canonical_forms_are_unchanged(self, pair, mapping):
        assert canonicalize_symbol(pair, mapping) == pair

    def test_6b_identity_entries_are_present_in_the_map(self, mapping):
        """
        The identity half matters as much as the translation: it makes the
        lookup a no-op for a symbol that already arrives canonical, so the
        same call is correct for a position symbol, a signal symbol or a
        config symbol -- and it stays correct if Alpaca ever starts
        reporting positions slash-bearing.
        """
        for pair in CONFIGURED:
            assert mapping[pair] == pair
            assert mapping[pair.replace("/", "")] == pair
        assert len(mapping) == 2 * len(CONFIGURED)


# ===========================================================================
# C. UNKNOWN SYMBOLS PASS THROUGH  (required 7-9, 12)
# ===========================================================================

class TestUnknownPassThrough:

    def test_7_equity_symbol_unchanged(self, mapping):
        for sym in ("AAPL", "SPY", "QQQ", "BRK.B"):
            assert canonicalize_symbol(sym, mapping) == sym

    def test_8_dogeusd_unchanged_when_doge_usd_not_configured(self, mapping):
        """
        The central refusal-to-guess test. DOGEUSD *looks* like a crypto
        broker form, and a `replace`-based rule could not tell the
        difference -- but DOGE/USD is not configured, so this bot cannot
        trade it and the mapping must not invent it.
        """
        assert "DOGE/USD" not in CONFIGURED
        assert canonicalize_symbol("DOGEUSD", mapping) == "DOGEUSD"

    def test_8b_configuring_the_pair_is_what_enables_the_mapping(self):
        extended = canonical_symbol_map(CONFIGURED + ["DOGE/USD"])
        assert canonicalize_symbol("DOGEUSD", extended) == "DOGE/USD"

    def test_9_unknown_slash_bearing_symbol_unchanged(self, mapping):
        for sym in ("FOO/BAR", "BTC/EUR", "ETH/BTC"):
            assert canonicalize_symbol(sym, mapping) == sym

    def test_12_no_arbitrary_slash_insertion(self, mapping):
        """
        Every possible output is either a configured pair or the caller's
        own input. The function can never emit a string it invented.
        """
        allowed = set(CONFIGURED)
        for sym in ("BTCUSD", "ETHUSD", "SOLUSD", "AAPL", "DOGEUSD",
                    "XRPUSD", "BTCUSDT", "BTC", "USD", "BTCUSDX", "",
                    "btcusd", "Btc/Usd"):
            out = canonicalize_symbol(sym, mapping)
            assert out in allowed or out == sym, (sym, out)

    def test_12b_case_is_not_folded(self, mapping):
        """
        No uppercasing layer. Every producer already emits canonical case,
        and folding would imply a variance that does not exist while
        risking a collision with a genuinely different symbol.
        """
        assert canonicalize_symbol("btcusd", mapping) == "btcusd"
        assert canonicalize_symbol("btc/usd", mapping) == "btc/usd"

    def test_12c_separator_variants_are_not_recognised(self, mapping):
        """`BTC-USD` is a third representation nobody configured."""
        assert canonicalize_symbol("BTC-USD", mapping) == "BTC-USD"
        assert canonicalize_symbol("BTC_USD", mapping) == "BTC_USD"

    def test_12d_non_string_input_is_returned_unchanged(self, mapping):
        for bad in (None, 42, 3.5, ["BTCUSD"], object()):
            assert canonicalize_symbol(bad, mapping) is bad


# ===========================================================================
# D. COLLISION SAFETY  (required 10)
# ===========================================================================

class TestCollisionSafety:

    def test_10_ambiguous_configured_mapping_refuses(self):
        """
        Two pairs collapsing to one broker key make the inverse genuinely
        ambiguous. Refusing is the only honest outcome.
        """
        with pytest.raises(SymbolPolicyError) as exc:
            canonical_symbol_map(["BTC/USD", "BTCUSD"])
        assert "BTCUSD" in str(exc.value)

    def test_10b_no_last_write_wins(self):
        """Order must not decide the winner -- both orderings refuse."""
        for order in (["BTC/USD", "BTCUSD"], ["BTCUSD", "BTC/USD"]):
            with pytest.raises(SymbolPolicyError):
                canonical_symbol_map(order)

    def test_10c_a_subtler_collision_also_refuses(self):
        """`BTCU/SD` and `BTC/USD` both reduce to `BTCUSD`."""
        with pytest.raises(SymbolPolicyError):
            canonical_symbol_map(["BTC/USD", "BTCU/SD"])

    def test_10d_exact_duplicates_are_not_a_collision(self):
        """The same pair listed twice is redundant config, not ambiguity."""
        m = canonical_symbol_map(["BTC/USD", "BTC/USD"])
        assert canonicalize_symbol("BTCUSD", m) == "BTC/USD"

    def test_10e_malformed_entries_refuse(self):
        for bad in ([None], [42], [""], ["  "], [["BTC/USD"]]):
            with pytest.raises(SymbolPolicyError):
                canonical_symbol_map(bad)

    def test_10f_whitespace_is_stripped_not_guessed(self):
        m = canonical_symbol_map([" BTC/USD "])
        assert canonicalize_symbol("BTCUSD", m) == "BTC/USD"
        assert canonicalize_symbol("BTC/USD", m) == "BTC/USD"


# ===========================================================================
# E. MAPPING IS DERIVED FROM CONFIG  (required 11)
# ===========================================================================

class TestDerivedFromConfig:

    def test_11_mapping_contains_only_configured_pairs(self, mapping):
        assert set(mapping.values()) == set(CONFIGURED)

    def test_11b_empty_or_absent_config_yields_an_empty_no_op_map(self):
        for arg in (None, [], ()):
            m = canonical_symbol_map(arg)
            assert len(m) == 0
            assert canonicalize_symbol("BTCUSD", m) == "BTCUSD"
            assert canonicalize_symbol("SPY", m) == "SPY"

    def test_11c_mapping_is_read_only(self, mapping):
        with pytest.raises(TypeError):
            mapping["FOO"] = "BAR"

    def test_11d_a_different_configured_universe_gives_a_different_map(self):
        m = canonical_symbol_map(["LTC/USD"])
        assert canonicalize_symbol("LTCUSD", m) == "LTC/USD"
        assert canonicalize_symbol("BTCUSD", m) == "BTCUSD"


# ===========================================================================
# F. SOURCE-BAR SIZING  (supports required 32-36)
# ===========================================================================

class TestSourceBarsRequired:

    def test_equity_reproduces_the_pre_b6_value_exactly(self):
        assert source_bars_required(60, is_crypto=False) == 65
        assert EQUITY_SOURCE_MARGIN_BARS == 5

    def test_crypto_is_longer_and_matches_the_documented_formula(self):
        import math
        L = 60
        required_dates = L + 1
        expected = math.ceil(
            required_dates * CALENDAR_DAYS_PER_WEEK / EQUITY_SESSIONS_PER_WEEK
        ) + HOLIDAY_MARGIN_DAYS
        assert source_bars_required(L, is_crypto=True) == expected == 93

    def test_crypto_lands_in_the_measured_target_band(self):
        """
        Measured 2026-09-08: crypto n=90 gave 60 comparable equity-session
        returns, n=95 gave 63. The audit target was 90-96.
        """
        n = source_bars_required(60, is_crypto=True)
        assert 90 <= n <= 96

    def test_no_magic_constant_detached_from_the_formula(self):
        """
        The returned value must be *computed*. A literal 93 in the source
        would decouple it from the lookback.
        """
        code = _code_only(source_bars_required)
        assert "93" not in code
        assert "CALENDAR_DAYS_PER_WEEK" in code
        assert "EQUITY_SESSIONS_PER_WEEK" in code
        assert "HOLIDAY_MARGIN_DAYS" in code
        assert "EQUITY_SOURCE_MARGIN_BARS" in code

    def test_it_scales_with_the_configured_lookback(self):
        """Not a constant: change L and both branches move."""
        assert source_bars_required(30, is_crypto=False) == 35
        assert source_bars_required(120, is_crypto=False) == 125
        assert (source_bars_required(120, is_crypto=True)
                > source_bars_required(60, is_crypto=True)
                > source_bars_required(30, is_crypto=True))

    def test_crypto_always_exceeds_equity_for_the_same_lookback(self):
        for L in (10, 30, 60, 90, 120, 250):
            assert (source_bars_required(L, is_crypto=True)
                    > source_bars_required(L, is_crypto=False)), L

    def test_calendar_ratio_reflects_the_nyse_week(self):
        assert (EQUITY_SESSIONS_PER_WEEK, CALENDAR_DAYS_PER_WEEK) == (5, 7)

    def test_holiday_margin_is_documented_and_positive(self):
        assert HOLIDAY_MARGIN_DAYS > 0
        doc = inspect.getsource(__import__(
            "core.symbol_policy", fromlist=["x"]))
        assert "holiday" in doc.lower()

    def test_minimum_is_two_bars(self):
        assert source_bars_required(1, is_crypto=False) >= 2
        assert source_bars_required(1, is_crypto=True) >= 2

    @pytest.mark.parametrize("bad", [0, -1, -60, 1.5, "60", True, None])
    def test_invalid_lookback_refuses(self, bad):
        with pytest.raises(SymbolPolicyError):
            source_bars_required(bad, is_crypto=False)


# ===========================================================================
# G. CANONICAL -> BROKER HELD-ASSET FORM  (R2-B7, required 1-8)
# ===========================================================================

class TestBrokerSymbol:
    """
    The inverse direction, needed at exactly one boundary:
    `/v2/positions/{id}` addresses a position by the HELD ASSET, and a
    slash-bearing pair is invalid there because the SDK interpolates the
    identifier raw into the URL path.
    """

    def test_1_btc_usd_to_btcusd(self, mapping):
        assert broker_symbol("BTC/USD", mapping) == "BTCUSD"

    def test_2_eth_usd_to_ethusd(self, mapping):
        assert broker_symbol("ETH/USD", mapping) == "ETHUSD"

    def test_3_sol_usd_to_solusd(self, mapping):
        assert broker_symbol("SOL/USD", mapping) == "SOLUSD"

    def test_4_equity_is_identity(self, mapping):
        for sym in ("SPY", "QQQ", "AAPL", "BRK.B"):
            assert broker_symbol(sym, mapping) == sym

    def test_5_unknown_symbol_unchanged(self, mapping):
        """
        Critically including a slash-bearing pair that is NOT configured: a
        `replace("/", "")` implementation would strip the slash and invent a
        broker identifier for an instrument this bot cannot trade.
        """
        for sym in ("DOGEUSD", "FOO/BAR", "BTC/EUR", "ETH/BTC", "btc/usd"):
            assert broker_symbol(sym, mapping) == sym
        assert broker_symbol("BTC/EUR", mapping) != "BTCEUR"

    def test_6_derives_from_the_same_configured_authority(self, mapping):
        """
        Configuring the pair is what enables the translation -- the helper
        has no independent knowledge of how to split a ticker.
        """
        assert broker_symbol("DOGEUSD", mapping) == "DOGEUSD"
        extended = canonical_symbol_map(CONFIGURED + ["DOGE/USD"])
        assert broker_symbol("DOGE/USD", extended) == "DOGEUSD"
        narrowed = canonical_symbol_map(["LTC/USD"])
        assert broker_symbol("BTC/USD", narrowed) == "BTC/USD"

    def test_7_no_second_mapping_table(self):
        """
        Source-level: the helper must INVERT the mapping, not recompute the
        broker form with its own string surgery. An independent algorithm
        could drift from `canonical_symbol_map` and would happily strip a
        slash from an unconfigured pair.
        """
        code = _code_only(broker_symbol)
        assert 'replace("/"' not in code and "replace('/'" not in code
        assert "split" not in code
        assert "mapping.items()" in code

    def test_7b_round_trips_with_canonicalize_symbol(self, mapping):
        for pair in CONFIGURED + ["SPY", "AAPL"]:
            assert canonicalize_symbol(
                broker_symbol(pair, mapping), mapping) == pair

    def test_7c_broker_form_input_is_already_a_broker_form(self, mapping):
        """Idempotent: feeding it a held-asset form returns it unchanged."""
        for bf in ("BTCUSD", "ETHUSD", "SOLUSD"):
            assert broker_symbol(bf, mapping) == bf

    def test_8_pure_offline_and_non_string_safe(self, mapping):
        for bad in (None, 42, 3.5, ["BTC/USD"]):
            assert broker_symbol(bad, mapping) is bad
        assert broker_symbol("BTC/USD", canonical_symbol_map(None)) == "BTC/USD"
        # deterministic
        for _ in range(3):
            assert broker_symbol("SOL/USD", mapping) == "SOLUSD"


# ===========================================================================
# G. PURITY  (required 13)
# ===========================================================================

class TestPurity:

    def test_13_module_imports_no_repository_component(self):
        tree = ast.parse(_read("core/symbol_policy.py"))
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(a.name for a in node.names)
            elif isinstance(node, ast.ImportFrom):
                imported.add(node.module or "")
        assert not any(m.startswith("core") for m in imported), imported
        assert imported <= {"__future__", "math", "types", "typing"}, imported

    def test_13b_no_io_no_network_no_clock(self):
        code = _code_only(_read("core/symbol_policy.py"))
        for forbidden in ("open(", "requests", "socket", "urllib",
                          "datetime", "time.", "os.", "pathlib",
                          "get_latest_bars", "AlpacaClient", "MarketData"):
            assert forbidden not in code, forbidden

    def test_13c_no_pandas_or_numpy_dependency(self):
        code = _code_only(_read("core/symbol_policy.py"))
        assert "pandas" not in code and "numpy" not in code
        assert "pd." not in code and "np." not in code

    def test_13d_functions_are_deterministic(self, mapping):
        for _ in range(3):
            assert canonicalize_symbol("BTCUSD", mapping) == "BTC/USD"
            assert source_bars_required(60, is_crypto=True) == 93
        assert dict(canonical_symbol_map(CONFIGURED)) == dict(mapping)

    def test_13e_measured_values_appear_only_as_documentation(self):
        """
        The measured overlap figures (46/58/61/64 common dates) belong in
        prose, never in executable policy.
        """
        code = _code_only(_read("core/symbol_policy.py"))
        for measured in ("0.1401", "0.3581", "46", "58", "61", "64"):
            assert measured not in code, measured
