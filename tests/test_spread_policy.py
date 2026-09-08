"""
tests/test_spread_policy.py -- R2-B2a execution spread policy.

Offline only. No Alpaca client, no network (egress blocked in-module), no
clock dependency: spread is a property of a quote, not of time, so nothing
here needs a fixed `now`.

What B2a adds is a DEFINED and VALIDATED spread policy that refuses startup
when it is malformed. What B2a must NOT do is gate a trade. The last class in
this file pins that inertness, and its continued passing is the evidence B2a
changed no trading behaviour.

Three separations this file defends:

  * POLICY SHAPE vs MARKET WIDTH -- a missing or malformed threshold RAISES
    (a config fault, fail closed at startup), while a merely too-wide quote
    is RETURNED as an unacceptable assessment (a RiskDecision input). B1
    committed to that distinction; collapsing the two would leave a caller
    unable to react differently to "you configured me wrongly" and "this
    market is expensive right now".
  * NO SILENT INHERITANCE -- an unconfigured crypto pair must never receive
    another pair's bound, the equity bound, or a catch-all default. There is
    deliberately no crypto module default and no `default` key.
  * SYMMETRY -- the threshold applies to the FULL bid/ask spread and is the
    same for both sides. Side will matter in B2b for WHETHER the gate
    applies, never for what the threshold IS.
"""

import ast
import inspect
import math
import re
import socket
from types import MappingProxyType

import pytest
import yaml

from core.spread_policy import (
    EQUITY_MAX_SPREAD_BPS,
    SpreadAssessment,
    SpreadPolicy,
    SpreadPolicyError,
    assess_spread,
    mid_price,
    spread_bounds_from_config,
    spread_bps,
    spread_usd,
    validate_spread_max_bps,
    validate_spread_policy,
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
    yield


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_TQ = '"""'


def _code_only(obj_or_src) -> str:
    """Source with docstrings and comments stripped, so an absence assertion
    cannot be satisfied or broken by prose that merely mentions a name."""
    src = (obj_or_src if isinstance(obj_or_src, str)
           else inspect.getsource(obj_or_src))
    src = re.sub(_TQ + ".*?" + _TQ, "", src, flags=re.S)
    src = re.sub("'''.*?'''", "", src, flags=re.S)
    return "\n".join(
        l for l in src.splitlines() if not l.strip().startswith("#"))


def _read(path: str) -> str:
    import pathlib
    return (pathlib.Path(__file__).resolve().parent.parent / path).read_text()


@pytest.fixture(scope="module")
def settings():
    return yaml.safe_load(_read("config/settings.yaml"))


#: The shipped policy, as a bare dict, for tests that need a valid baseline
#: to mutate. Kept in sync with settings.yaml by test_15/test_shipped_parity.
VALID = {
    "broker": {"crypto_symbols": ["BTC/USD", "ETH/USD", "SOL/USD"]},
    "risk": {
        "equity_max_spread_bps": 100,
        "crypto_max_spread_bps": {"BTC/USD": 15, "ETH/USD": 15,
                                  "SOL/USD": 25},
    },
}


def _cfg(**risk_overrides):
    """A valid config with `risk` keys replaced/removed.

    A value of `...` DELETES the key, which is how the "absent" cases are
    expressed without hand-building a whole config each time.
    """
    import copy
    c = copy.deepcopy(VALID)
    for k, v in risk_overrides.items():
        if v is ...:
            c["risk"].pop(k, None)
        else:
            c["risk"][k] = v
    return c


POLICY = spread_bounds_from_config(VALID, VALID["broker"]["crypto_symbols"])


# ===========================================================================
# 1-6  ARITHMETIC
#
# Pinned because three layers derive these quantities (R2-B0's Quote, B1's
# QuoteVerdict, and this module) and they must never disagree.
# ===========================================================================

class TestArithmetic:

    def test_01_canonical_formulas(self):
        assert mid_price(99.5, 100.5) == 100.0
        assert spread_usd(99.5, 100.5) == 1.0
        assert spread_bps(99.5, 100.5) == 100.0

    def test_02_bps_is_spread_over_mid_times_10000(self):
        for bid, ask in ((399.5, 400.5), (999.25, 1000.75),
                         (99.875, 100.125), (61000.0, 61060.0)):
            expected = (ask - bid) / ((ask + bid) / 2.0) * 10_000.0
            assert spread_bps(bid, ask) == pytest.approx(expected, rel=1e-12)

    def test_03_locked_book_is_zero_bps(self):
        assert spread_bps(100.0, 100.0) == 0.0
        assert spread_usd(100.0, 100.0) == 0.0

    def test_04_crossed_book_keeps_its_negative_sign(self):
        """abs() here is how a crossed quote passes a width test. B1 refuses
        crossed books before this is reached, but the sign must survive so a
        bypass cannot be laundered into a narrow spread."""
        assert spread_usd(101.0, 100.0) == -1.0
        assert spread_bps(101.0, 100.0) < 0

    @pytest.mark.parametrize("bid,ask", [
        (0.0, 0.0),            # mid 0
        (-1.0, 1.0),           # mid 0
        (float("nan"), 1.0),   # mid NaN
        (1.0, float("inf")),   # mid inf
    ])
    def test_05_unusable_mid_yields_nan_not_zero(self, bid, ask):
        """Matches R2-B0's choice for Quote.spread_pct. A 0.0 here would be
        the most permissive possible answer to an unanswerable question."""
        assert math.isnan(spread_bps(bid, ask))

    def test_06_threshold_is_symmetric_not_side_aware(self):
        """
        Slippage from mid is exactly spread_bps/2 on BOTH sides, by the
        definition of mid. So a "side-aware" half-spread threshold is this
        rule with every number halved, not a different rule. Pinned so a
        later reader cannot 'fix' it into a half-spread and silently double
        strictness.
        """
        bid, ask = 99.5, 100.5
        mid = mid_price(bid, ask)
        buy_slip = (ask - mid) / mid
        sell_slip = (mid - bid) / mid
        assert buy_slip == sell_slip
        assert buy_slip * 10_000 == pytest.approx(spread_bps(bid, ask) / 2)

        # And the module takes no side argument anywhere.
        for fn in (assess_spread, spread_bps, spread_usd, mid_price):
            assert "side" not in inspect.signature(fn).parameters
        assert "side" not in _code_only(assess_spread)


# ===========================================================================
# 7-14  THRESHOLD VALIDATION CONTRACT
# ===========================================================================

class TestValidateSpreadMaxBps:

    @pytest.mark.parametrize("good,expected", [
        (100, 100.0), (15, 15.0), (25, 25.0),
        (2.5, 2.5), (0.5, 0.5), (1e-6, 1e-6), (1e6, 1e6),
    ])
    def test_07_positive_finite_accepted_including_fractional(self, good,
                                                              expected):
        assert validate_spread_max_bps(good, key="k") == expected
        assert isinstance(validate_spread_max_bps(good, key="k"), float)

    @pytest.mark.parametrize("bad", [0, 0.0, -1, -0.001, -1e9])
    def test_08_zero_and_negative_rejected(self, bad):
        with pytest.raises(SpreadPolicyError, match="must be > 0"):
            validate_spread_max_bps(bad, key="k")

    @pytest.mark.parametrize("bad", [True, False])
    def test_09_bool_rejected(self, bad):
        """bool is an int subclass, so True would become a 1 bps bound and
        False a 0 bps bound -- both catastrophic and both looking configured."""
        with pytest.raises(SpreadPolicyError, match="boolean"):
            validate_spread_max_bps(bad, key="k")

    @pytest.mark.parametrize("bad", ["100", "15.0", "", "wide", b"100"])
    def test_10_strings_and_bytes_rejected_not_parsed(self, bad):
        with pytest.raises(SpreadPolicyError):
            validate_spread_max_bps(bad, key="k")

    def test_11_none_rejected(self):
        with pytest.raises(SpreadPolicyError):
            validate_spread_max_bps(None, key="k")

    def test_12_nan_rejected(self):
        with pytest.raises(SpreadPolicyError, match="NaN"):
            validate_spread_max_bps(float("nan"), key="k")

    @pytest.mark.parametrize("bad", [float("inf"), float("-inf")])
    def test_13_inf_rejected(self, bad):
        with pytest.raises(SpreadPolicyError):
            validate_spread_max_bps(bad, key="k")

    def test_14_nothing_coerced_or_clamped(self):
        """A misconfigured safety bound must be refused, never silently
        become a number nobody chose."""
        code = _code_only(validate_spread_max_bps)
        for forbidden in ("min(", "max(", "abs(", "round(", "int("):
            assert forbidden not in code, f"{forbidden} coerces the bound"
        # And the returned value is the input, exactly.
        assert validate_spread_max_bps(37.125, key="k") == 37.125

    def test_14b_message_names_the_key(self):
        """An operator must be told WHICH key is wrong."""
        with pytest.raises(SpreadPolicyError) as exc:
            validate_spread_max_bps(-1, key="risk.crypto_max_spread_bps['X']")
        assert "risk.crypto_max_spread_bps['X']" in str(exc.value)

    def test_14c_messages_carry_no_sensitive_material(self):
        msgs = []
        for bad in (0, True, "x", None, float("nan"), float("inf")):
            with pytest.raises(SpreadPolicyError) as exc:
                validate_spread_max_bps(bad, key="risk.equity_max_spread_bps")
            msgs.append(str(exc.value).lower())
        for m in msgs:
            for token in ("api_key", "secret", "account", "buying_power",
                          "balance", "portfolio", "qty="):
                assert token not in m


# ===========================================================================
# 15-22  BOUNDARY ACCEPTANCE / REJECTION
#
# The bound is INCLUSIVE: it is the widest permitted book, not the narrowest
# refused one, matching how B1 treats its age bounds.
# ===========================================================================

class TestBoundaries:

    def test_15_equity_exactly_at_100_bps_accepted(self):
        a = assess_spread(99.5, 100.5, symbol="SPY", is_crypto=False,
                          policy=POLICY)
        assert a.spread_bps == 100.0
        assert a.max_bps == 100.0
        assert a.acceptable is True

    def test_16_equity_one_small_unit_over_rejected(self):
        """Just past the bound must refuse. Uses the smallest representable
        step rather than a round number, so an off-by-one in the comparison
        cannot hide."""
        base = assess_spread(99.5, 100.5, symbol="SPY", is_crypto=False,
                             policy=POLICY)
        assert base.acceptable is True
        over = assess_spread(99.5, math.nextafter(100.5, math.inf),
                             symbol="SPY", is_crypto=False, policy=POLICY)
        assert over.spread_bps > 100.0
        assert over.acceptable is False
        # ...and a plainly wider book too.
        assert assess_spread(99.0, 101.0, symbol="SPY", is_crypto=False,
                             policy=POLICY).acceptable is False

    @pytest.mark.parametrize("pair", ["BTC/USD", "ETH/USD"])
    def test_17_18_btc_and_eth_exactly_at_15_bps_accepted(self, pair):
        a = assess_spread(999.25, 1000.75, symbol=pair, is_crypto=True,
                          policy=POLICY)
        assert a.spread_bps == 15.0
        assert a.max_bps == 15.0
        assert a.acceptable is True

    @pytest.mark.parametrize("pair", ["BTC/USD", "ETH/USD"])
    def test_17b_18b_btc_and_eth_one_unit_over_15_rejected(self, pair):
        over = assess_spread(999.25, math.nextafter(1000.75, math.inf),
                             symbol=pair, is_crypto=True, policy=POLICY)
        assert over.spread_bps > 15.0
        assert over.acceptable is False

    def test_19_sol_exactly_at_25_bps_accepted(self):
        a = assess_spread(99.875, 100.125, symbol="SOL/USD", is_crypto=True,
                          policy=POLICY)
        assert a.spread_bps == 25.0
        assert a.max_bps == 25.0
        assert a.acceptable is True

    def test_19b_sol_one_unit_over_25_rejected(self):
        over = assess_spread(99.875, math.nextafter(100.125, math.inf),
                             symbol="SOL/USD", is_crypto=True, policy=POLICY)
        assert over.spread_bps > 25.0
        assert over.acceptable is False

    def test_20_per_symbol_distinction_is_real(self):
        """
        THE test for per-symbol thresholds: one identical 20 bps book, two
        different verdicts, from the same policy. If the thresholds ever
        collapse into one shared number this fails whichever number wins.
        """
        bid, ask = 499.5, 500.5          # exactly 20 bps
        assert spread_bps(bid, ask) == 20.0

        sol = assess_spread(bid, ask, symbol="SOL/USD", is_crypto=True,
                            policy=POLICY)
        btc = assess_spread(bid, ask, symbol="BTC/USD", is_crypto=True,
                            policy=POLICY)
        assert sol.spread_bps == btc.spread_bps == 20.0
        assert sol.max_bps == 25.0 and btc.max_bps == 15.0
        assert sol.acceptable is True, "20 bps is inside SOL's 25"
        assert btc.acceptable is False, "20 bps is outside BTC's 15"

    def test_21_locked_book_acceptable_under_any_bound(self):
        for sym, crypto in (("SPY", False), ("BTC/USD", True),
                            ("SOL/USD", True)):
            a = assess_spread(100.0, 100.0, symbol=sym, is_crypto=crypto,
                              policy=POLICY)
            assert a.spread_bps == 0.0 and a.acceptable is True

    def test_22_nan_bps_fails_closed(self):
        """Reachable only on input B1 would have refused. Every comparison
        against NaN is False, and the phrasing must turn that into a
        REFUSAL rather than an acceptance."""
        a = assess_spread(0.0, 0.0, symbol="SPY", is_crypto=False,
                          policy=POLICY)
        assert math.isnan(a.spread_bps)
        assert a.acceptable is False

    def test_22b_assessment_carries_the_evidence(self):
        a = assess_spread(99.5, 100.5, symbol="SPY", is_crypto=False,
                          policy=POLICY)
        assert isinstance(a, SpreadAssessment)
        assert (a.symbol, a.bid, a.ask, a.mid) == ("SPY", 99.5, 100.5, 100.0)
        assert a.spread_usd == 1.0
        assert a.is_crypto is False

    def test_22c_too_wide_returns_it_does_not_raise(self):
        """Spread width is a RiskDecision input, not an exception. B1 made
        this argument for itself ('no WideSpreadError in this module')."""
        a = assess_spread(50.0, 150.0, symbol="SPY", is_crypto=False,
                          policy=POLICY)
        assert a.acceptable is False       # returned, not raised


# ===========================================================================
# 23-32  CONFIG INGESTION -- FAIL CLOSED
# ===========================================================================

class TestConfigIngestion:

    def test_23_valid_policy_loads(self):
        p = spread_bounds_from_config(VALID, VALID["broker"]["crypto_symbols"])
        assert isinstance(p, SpreadPolicy)
        assert p.equity_max_bps == 100.0
        assert dict(p.crypto_max_bps) == {"BTC/USD": 15.0, "ETH/USD": 15.0,
                                          "SOL/USD": 25.0}

    def test_24_missing_crypto_mapping_refuses(self):
        with pytest.raises(SpreadPolicyError, match="required and has no default"):
            spread_bounds_from_config(_cfg(crypto_max_spread_bps=...),
                                      ["BTC/USD"])

    @pytest.mark.parametrize("malformed", [
        15, 15.0, "15", ["BTC/USD", 15], ("BTC/USD", 15), None, True,
    ])
    def test_25_malformed_crypto_mapping_refuses(self, malformed):
        """A scalar must NOT be read as a shared bound -- that is exactly the
        silent inheritance this policy exists to refuse."""
        with pytest.raises(SpreadPolicyError, match="must be a mapping"):
            spread_bounds_from_config(
                _cfg(crypto_max_spread_bps=malformed), ["BTC/USD"])

    def test_26_missing_configured_symbol_refuses(self):
        with pytest.raises(SpreadPolicyError, match="no spread threshold"):
            spread_bounds_from_config(
                _cfg(crypto_max_spread_bps={"BTC/USD": 15, "ETH/USD": 15}),
                ["BTC/USD", "ETH/USD", "SOL/USD"])

    def test_26b_missing_symbol_message_names_it(self):
        with pytest.raises(SpreadPolicyError) as exc:
            spread_bounds_from_config(
                _cfg(crypto_max_spread_bps={"BTC/USD": 15}),
                ["BTC/USD", "SOL/USD"])
        assert "SOL/USD" in str(exc.value)

    def test_27_extra_unconfigured_symbol_refuses_as_drift(self):
        """
        Chosen contract: refuse. Typically a pair removed from trading whose
        bound was left behind, or a symbol-format typo that would leave the
        REAL pair unconfigured while the file looks complete.
        """
        with pytest.raises(SpreadPolicyError, match="not in broker.crypto_symbols"):
            spread_bounds_from_config(
                _cfg(crypto_max_spread_bps={"BTC/USD": 15, "ETH/USD": 15,
                                            "SOL/USD": 25, "DOGE/USD": 30}),
                ["BTC/USD", "ETH/USD", "SOL/USD"])

    def test_27b_the_typo_case_is_caught_from_both_directions(self):
        """'BTCUSD' for 'BTC/USD' trips BOTH checks: the real pair is
        unconfigured AND the typo is extra. Either alone would catch it; the
        two-way check means neither can be silently satisfied."""
        with pytest.raises(SpreadPolicyError):
            spread_bounds_from_config(
                _cfg(crypto_max_spread_bps={"BTCUSD": 15}), ["BTC/USD"])

    def test_28_default_key_refused_explicitly(self):
        with pytest.raises(SpreadPolicyError, match="must not contain a 'default' key"):
            spread_bounds_from_config(
                _cfg(crypto_max_spread_bps={"BTC/USD": 15, "ETH/USD": 15,
                                            "SOL/USD": 25, "default": 25}),
                ["BTC/USD", "ETH/USD", "SOL/USD"])

    def test_28b_default_refused_even_when_it_would_be_the_extra_check(self):
        """The `default` refusal must be its OWN rule, not an accident of the
        drift check -- otherwise adding 'default' to broker.crypto_symbols
        would legitimise it."""
        with pytest.raises(SpreadPolicyError, match="'default' key"):
            spread_bounds_from_config(
                _cfg(crypto_max_spread_bps={"default": 25}), ["default"])

    @pytest.mark.parametrize("bad", [0, -1, True, False, "15", None,
                                     float("nan"), float("inf")])
    def test_29_bad_per_symbol_threshold_refuses(self, bad):
        with pytest.raises(SpreadPolicyError):
            spread_bounds_from_config(
                _cfg(crypto_max_spread_bps={"BTC/USD": bad, "ETH/USD": 15,
                                            "SOL/USD": 25}),
                ["BTC/USD", "ETH/USD", "SOL/USD"])

    @pytest.mark.parametrize("bad", [0, -1, True, "100", None,
                                     float("nan"), float("inf")])
    def test_30_bad_equity_threshold_refuses(self, bad):
        with pytest.raises(SpreadPolicyError):
            spread_bounds_from_config(_cfg(equity_max_spread_bps=bad),
                                      ["BTC/USD", "ETH/USD", "SOL/USD"])

    def test_31_absent_equity_key_uses_the_module_default(self):
        """
        Equity may be omitted -- unlike crypto -- and this is safe only
        because settings.yaml carries the SAME value, so an omitted key
        enforces the documented bound rather than a hidden different one.
        test_33 pins that parity.
        """
        p = spread_bounds_from_config(_cfg(equity_max_spread_bps=...),
                                      ["BTC/USD", "ETH/USD", "SOL/USD"])
        assert p.equity_max_bps == EQUITY_MAX_SPREAD_BPS == 100.0

    def test_32_empty_symbol_key_refuses(self):
        with pytest.raises(SpreadPolicyError, match="empty symbol key"):
            spread_bounds_from_config(
                _cfg(crypto_max_spread_bps={"  ": 15}), None)

    def test_32b_none_crypto_symbols_skips_only_the_cross_check(self):
        """A caller validating a bare `risk` section is not forced to invent
        a universe -- but every other rule still applies."""
        p = spread_bounds_from_config(VALID, None)
        assert dict(p.crypto_max_bps)["BTC/USD"] == 15.0
        with pytest.raises(SpreadPolicyError):
            spread_bounds_from_config(_cfg(crypto_max_spread_bps=...), None)

    def test_32c_accepts_a_bare_risk_subdict(self):
        p = spread_bounds_from_config(VALID["risk"], None)
        assert p.equity_max_bps == 100.0


# ===========================================================================
# 33-36  SHIPPED CONFIG + SINGLE SOURCE OF TRUTH
# ===========================================================================

class TestShippedConfig:

    def test_33_shipped_config_is_valid_and_matches_the_defaults(self, settings):
        p = validate_spread_policy(settings)
        assert p.equity_max_bps == EQUITY_MAX_SPREAD_BPS == 100.0
        assert dict(p.crypto_max_bps) == {"BTC/USD": 15.0, "ETH/USD": 15.0,
                                          "SOL/USD": 25.0}
        assert settings["risk"]["equity_max_spread_bps"] == 100
        assert settings["risk"]["crypto_max_spread_bps"] == {
            "BTC/USD": 15, "ETH/USD": 15, "SOL/USD": 25}

    def test_33b_every_tradable_crypto_pair_has_a_bound(self, settings):
        """The invariant the whole no-default design rests on."""
        assert (set(settings["broker"]["crypto_symbols"])
                == set(settings["risk"]["crypto_max_spread_bps"]))

    def test_34_old_max_spread_pct_is_gone_from_settings(self, settings):
        assert "max_spread_pct" not in settings["risk"], (
            "retired in R2-B2a, not deprecated: two sources of truth for one "
            "threshold is how the previous inert check survived unnoticed"
        )
        raw = _read("config/settings.yaml")
        active = [l for l in raw.splitlines()
                  if not l.strip().startswith("#")]
        assert not any("max_spread_pct:" in l for l in active), (
            "the key must not survive as an active line anywhere"
        )

    def test_35_no_second_spread_policy_source_of_truth(self):
        """
        Exactly one module defines spread thresholds. In particular
        data_freshness must not acquire one -- it owns temporal validity, and
        B1's own tests already forbid it reading a spread threshold.
        """
        import core.spread_policy as sp
        assert sp.EQUITY_MAX_SPREAD_BPS == 100.0

        for path in ("core/data_freshness.py", "core/market_data.py",
                     "core/alerts.py", "core/trading_calendar.py"):
            code = _code_only(_read(path))
            for token in ("equity_max_spread_bps", "crypto_max_spread_bps",
                          "EQUITY_MAX_SPREAD_BPS", "SpreadPolicy",
                          "assess_spread"):
                assert token not in code, f"{token} leaked into {path}"
        # R2-B3b: the executor consumes the policy as BEHAVIOUR, via
        # RiskManager.check_spread -- it never defines or ingests a threshold.
        ex = _code_only(_read("core/order_executor.py"))
        assert "check_spread(verdict)" in ex
        for token in ("equity_max_spread_bps", "crypto_max_spread_bps",
                      "EQUITY_MAX_SPREAD_BPS", "assess_spread",
                      "spread_bounds_from_config", "SpreadPolicy("):
            assert token not in ex, f"{token} leaked into the executor"

        # settings.yaml carries exactly one equity and one crypto spread
        # policy, under bps-named keys.
        cfg = yaml.safe_load(_read("config/settings.yaml"))
        spread_keys = sorted(k for k in cfg["risk"] if "spread" in k.lower())
        assert spread_keys == ["crypto_max_spread_bps",
                              "equity_max_spread_bps"], spread_keys

    def test_36_no_crypto_module_default_exists(self):
        """
        The deliberate asymmetry with the equity bound. A crypto default
        would silently grant every future pair an allowance derived from
        three of the venue's most liquid pairs.
        """
        import core.spread_policy as sp
        for name in dir(sp):
            if "CRYPTO" in name.upper() and "SPREAD" in name.upper():
                pytest.fail(f"crypto spread default exists: {name}")
        assert not hasattr(sp, "CRYPTO_MAX_SPREAD_BPS")

    def test_36b_unknown_pair_never_inherits_a_bound(self):
        """Neither another pair's bound nor the equity backstop."""
        with pytest.raises(SpreadPolicyError, match="no crypto spread threshold"):
            POLICY.max_bps_for("DOGE/USD", is_crypto=True)
        with pytest.raises(SpreadPolicyError):
            assess_spread(1.0, 1.001, symbol="DOGE/USD", is_crypto=True,
                          policy=POLICY)
        # Reachability: a CONFIGURED pair resolves fine, so 36b is not
        # passing because the lookup refuses everything.
        assert POLICY.max_bps_for("BTC/USD", is_crypto=True) == 15.0
        assert POLICY.max_bps_for("SPY", is_crypto=False) == 100.0

    def test_36c_policy_is_immutable(self):
        """A caller must not be able to acquire a bound for an unconfigured
        pair by mutating the policy it was handed."""
        assert isinstance(POLICY.crypto_max_bps, MappingProxyType)
        with pytest.raises(TypeError):
            POLICY.crypto_max_bps["DOGE/USD"] = 30
        with pytest.raises(AttributeError):
            POLICY.equity_max_bps = 999


# ===========================================================================
# 37-40  STARTUP WIRING
# ===========================================================================

class TestStartupWiring:

    def test_37_load_config_validates_the_policy(self):
        """B2a's one behavioural change: a malformed policy stops startup."""
        code = _code_only(_read("main.py"))
        assert "validate_spread_policy(config)" in code
        import main
        assert "validate_spread_policy" in inspect.getsource(main.load_config)

    def test_38_valid_config_loads_exactly_as_before(self):
        """The other half: for a VALID config, load_config still returns the
        parsed file and nothing else changed."""
        import main
        cfg = main.load_config("config/settings.yaml")
        raw = yaml.safe_load(_read("config/settings.yaml"))
        assert cfg == raw, "load_config must not mutate or enrich the config"

    def test_39_invalid_policy_refuses_startup(self, tmp_path):
        """Through the REAL entry point, not the helper: a config whose
        policy is broken must fail at load_config."""
        import main
        raw = yaml.safe_load(_read("config/settings.yaml"))

        for mutate in (
            lambda c: c["risk"].pop("crypto_max_spread_bps"),
            lambda c: c["risk"].__setitem__("crypto_max_spread_bps", 25),
            lambda c: c["risk"]["crypto_max_spread_bps"].__setitem__(
                "default", 25),
            lambda c: c["risk"]["crypto_max_spread_bps"].pop("SOL/USD"),
            lambda c: c["risk"].__setitem__("equity_max_spread_bps", 0),
            lambda c: c["risk"].__setitem__("equity_max_spread_bps", "wide"),
        ):
            import copy
            bad = copy.deepcopy(raw)
            mutate(bad)
            p = tmp_path / "bad.yaml"
            p.write_text(yaml.safe_dump(bad))
            with pytest.raises(SpreadPolicyError):
                main.load_config(str(p))

    def test_39b_a_missing_section_still_fails_first(self, tmp_path):
        """Policy validation must not displace the pre-existing required-
        section check."""
        import main
        raw = yaml.safe_load(_read("config/settings.yaml"))
        raw.pop("risk")
        p = tmp_path / "nosection.yaml"
        p.write_text(yaml.safe_dump(raw))
        with pytest.raises(ValueError, match="missing required sections"):
            main.load_config(str(p))

    def test_40_non_list_crypto_symbols_refuses(self):
        """The cross-check must not be silently skipped by a malformed
        universe -- that would defeat the point of having no default."""
        import copy
        for bad in ("BTC/USD", 5, None, {"BTC/USD": 1}):
            c = copy.deepcopy(VALID)
            c["broker"]["crypto_symbols"] = bad
            if isinstance(bad, dict):
                # a dict IS iterable; it must still cross-check, and here it
                # happens to contain only BTC/USD, so ETH+SOL are extra.
                with pytest.raises(SpreadPolicyError):
                    validate_spread_policy(c)
            else:
                with pytest.raises(SpreadPolicyError, match="must be a list"):
                    validate_spread_policy(c)

    def test_40b_startup_validation_performs_no_io(self):
        """Offline: the autouse fixture would already fail on a socket, but
        pin the absence of any client symbol too."""
        src = _read("core/spread_policy.py")
        for forbidden in ("import alpaca", "from alpaca", "AlpacaClient",
                          "TradingClient", "HistoricalDataClient",
                          "get_latest_quote", "requests", "urllib"):
            assert forbidden not in src, f"{forbidden} in spread_policy"
        calls = {n.func.attr for n in ast.walk(
                    ast.parse(inspect.getsource(spread_bounds_from_config)))
                 if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)}
        for mutating in ("submit_order", "cancel_order", "close_position",
                         "close_all_positions", "execute_rebalance"):
            assert mutating not in calls


# ===========================================================================
# 41-47  ACTIVATION (R2-B2b)
#
# B2a defined and validated the policy and gated nothing. B2b activates it
# for BUY / new exposure. These were the inertness pins; they now pin the
# activation instead -- except 44 and 47, whose invariants did NOT change and
# which stay exactly as they were.
# ===========================================================================

class TestB2Activated:

    def test_41_the_policy_has_exactly_one_production_caller(self):
        """
        RiskManager consumes the policy; nothing else does. In particular the
        ORCHESTRATOR must not evaluate spread inline -- it supplies the
        evidence source and reads the decision, and that separation is what
        keeps the gate in one place instead of duplicated across the equity
        and crypto bar handlers.
        """
        risk = _code_only(_read("core/risk_manager.py"))
        assert "assess_spread" in risk
        assert "spread_bounds_from_config" in risk

        for path in ("core/orchestrator.py", "core/order_executor.py",
                     "core/hmm_engine.py", "core/regime_strategies.py",
                     "core/position_tracker.py", "core/backtester.py",
                     "core/market_data.py", "core/data_freshness.py"):
            code = _code_only(_read(path))
            for token in ("assess_spread", "SpreadAssessment",
                          "spread_bounds_from_config",
                          "validate_spread_max_bps"):
                assert token not in code, f"{token} leaked into {path}"

    def test_42_quote_retrieval_is_injected_not_constructed(self):
        """
        RiskManager must never build its own MarketData or broker client. It
        receives a narrow `symbol -> Quote` callable. The Orchestrator is the
        only place that names `get_latest_quote`.
        """
        risk = _code_only(_read("core/risk_manager.py"))
        assert "assert_quote_usable" in risk, "B2b activates B1's validator"
        assert "_quote_fetcher" in risk
        for forbidden in ("MarketData(", "AlpacaClient", "TradingClient",
                          "HistoricalDataClient", "get_stock_latest_quote",
                          "get_crypto_latest_quote"):
            assert forbidden not in risk, (
                f"{forbidden} in risk_manager: evidence acquisition must be "
                f"injected, not constructed"
            )
        orc = _code_only(_read("core/orchestrator.py"))
        assert "quote_fetcher=self.market_data.get_latest_quote" in orc
        assert "get_latest_quote" not in _code_only(
            _read("core/order_executor.py"))

    def test_43_check_spread_is_fail_closed_and_takes_a_verdict(self):
        """
        Both halves of the pre-B2b rule are gone: the fail-open guard and the
        second copy of the spread arithmetic. It now takes a QuoteVerdict, so
        it cannot be called with an unvalidated quote at all.
        """
        from core.risk_manager import RiskManager
        code = _code_only(RiskManager.check_spread)
        assert "if signal.ask <= 0 or signal.bid <= 0:" not in code, (
            "the fail-open absence guard must be gone"
        )
        assert "return True" not in code, "no unconditional pass remains"
        assert "assess_spread" in code, "one spread formula, in spread_policy"
        assert "max_spread_pct" not in code
        assert list(inspect.signature(
            RiskManager.check_spread).parameters) == ["self", "verdict"]

    def test_44_production_bid_ask_still_zero(self):
        from core.orchestrator import Orchestrator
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

    def test_45_the_four_gate_rejection_reasons_exist_and_are_distinct(self):
        """
        B2b adds them. Four rather than one because they demand different
        operator actions -- "no quote arrived", "the feed sent something
        impossible", "the feed works but I read it too late", "no threshold
        is configured". Distinct VALUES too, since the alert counter keys on
        reason.value.
        """
        from core.risk_manager import RejectionReason
        names = {r.name for r in RejectionReason}
        for added in ("QUOTE_UNAVAILABLE", "QUOTE_INVALID", "QUOTE_STALE",
                      "SPREAD_THRESHOLD_MISSING"):
            assert added in names, f"{added} is required by R2-B2b"
        assert "SPREAD_TOO_WIDE" in names, "the pre-existing reason survives"
        values = [RejectionReason.QUOTE_UNAVAILABLE.value,
                  RejectionReason.QUOTE_INVALID.value,
                  RejectionReason.QUOTE_STALE.value,
                  RejectionReason.SPREAD_THRESHOLD_MISSING.value,
                  RejectionReason.SPREAD_TOO_WIDE.value]
        assert len(set(values)) == 5, "reasons must not share a value"

    def test_46_a_quote_the_policy_refuses_now_refuses_production(self):
        """
        The inverse of B2a's inertness pin, and the clearest single statement
        that B2b landed: a book the policy calls unacceptable is now refused
        by the production risk chain.
        """
        from core.risk_manager import (PortfolioState, RejectionReason,
                                       RiskManager, TradeSignal)
        from tests.conftest import quote_fetcher

        wide = assess_spread(50.0, 150.0, symbol="SPY", is_crypto=False,
                             policy=POLICY)
        assert wide.acceptable is False

        rm = RiskManager(VALID, quote_fetcher=quote_fetcher(bid=50.0,
                                                            ask=150.0))
        decision = rm.validate_signal(
            TradeSignal(symbol="SPY", side="buy", entry_price=100.0,
                        stop_loss=90.0, proposed_weight=0.1),
            PortfolioState(equity=100_000, buying_power=100_000))
        assert decision.approved is False
        assert decision.reason == RejectionReason.SPREAD_TOO_WIDE

    def test_47_executor_reuses_the_policy_and_never_redefines_it(self):
        """
        Was "executor untouched" (true of B2a). R2-B3b's bounded retry
        consults the policy through RiskManager, so there is still exactly
        one spread-policy authority.
        """
        code = _code_only(_read("core/order_executor.py"))
        assert "check_spread(verdict)" in code
        for token in ("assess_spread", "SpreadPolicy(",
                      "spread_bounds_from_config", "get_latest_quote"):
            assert token not in code, f"{token} reached the executor"


# ===========================================================================
# POSITIVE CONTROLS
#
# The suite must not pass because the policy refuses everything.
# ===========================================================================

class TestPositiveControls:

    def test_typical_live_books_are_all_acceptable(self):
        """Real measurements from 2026-09-08. Every one is legitimate market
        data and must pass, or the policy is a false-refusal machine."""
        cases = [
            # symbol, bid, ask, is_crypto  -- measured live
            ("SPY",     767.83,   767.85,    False),   # 0.26 bps
            ("TSLA",    366.60,   369.37,    False),   # 75.6 bps, worst IEX
            ("META",    616.40,   619.06,    False),   # 43.1 bps
            ("BTC/USD", 78436.69, 78449.10,  True),    # 1.58 bps
            ("ETH/USD", 2481.17,  2482.00,   True),    # 3.34 bps
            ("SOL/USD", 103.400,  103.477,   True),    # 7.44 bps
        ]
        for sym, bid, ask, crypto in cases:
            a = assess_spread(bid, ask, symbol=sym, is_crypto=crypto,
                              policy=POLICY)
            assert a.acceptable is True, (
                f"{sym} at {a.spread_bps:.2f} bps was refused against a "
                f"{a.max_bps:g} bps bound; this is real live market data"
            )

    def test_the_policy_can_actually_refuse(self):
        """Mirror control: refusal is reachable, so the acceptances above are
        not the only outcome the policy can produce."""
        assert assess_spread(90.0, 110.0, symbol="SPY", is_crypto=False,
                             policy=POLICY).acceptable is False
        assert assess_spread(99.0, 101.0, symbol="BTC/USD", is_crypto=True,
                             policy=POLICY).acceptable is False
        with pytest.raises(SpreadPolicyError):
            spread_bounds_from_config({"risk": {}}, None)
