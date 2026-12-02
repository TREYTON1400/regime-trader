"""
tests/test_f12_decision_parity.py -- F12 slice S2: backtest adapter over S1.

These tests drive the real backtest adapter path in core/backtester.py
(`_simulate_oos`, `_regime_tier`, `_fill_and_reconcile`, `run`) with
deterministic synthetic bars. Expected quantities are hand-derived constants
from the shipped config/settings.yaml policy (low 0.85, mid 0.60, high 0.40,
uncertainty 0.50, W_cap 0.06, hysteresis 0.03, min $100, max_concurrent 5,
max_exposure 0.80, slippage 0.0005) -- they are not recomputed by calling S1.

Scope: PROPOSED-CONTRACT BACKTEST, NOT PRODUCTION PARITY. Production is not
wired to S1 (S6), live gates are not simulated, crypto is excluded and fees
are unmodelled. Intentionally not covered here (left to S6/integration):
quote gate, breaker, lock file, duplicate window, daily trade cap, retries
and budgets, partial/uncertain/absent orders, restart and external activity.
"""
import copy
import dataclasses
import logging
import pathlib
from decimal import Decimal as D

import numpy as np
import pandas as pd
import pytest
import yaml

from core import portfolio_decision as pdc
from core.backtester import (
    ASSET_SCOPE,
    EVALUATION_LABEL,
    SIMULATOR_ASSUMPTIONS,
    BacktestResult,
    WalkForwardBacktester,
)
from core.hmm_engine import RegimeInfo, RegimeState

REPO = pathlib.Path(__file__).resolve().parents[1]
LOW, MID, HIGH = pdc.Tier.LOW, pdc.Tier.MID, pdc.Tier.HIGH


@pytest.fixture(scope="module")
def shipped():
    with open(REPO / "config" / "settings.yaml") as fh:
        return yaml.safe_load(fh)


def _bt(cfg, **kw):
    return WalkForwardBacktester(copy.deepcopy(cfg), **kw)


def _dates(n, start="2024-01-02"):
    return pd.date_range(start, periods=n, freq="B", tz="UTC")


def _bars(close, opens=None, start="2024-01-02"):
    close = [float(c) for c in close]
    opens = close if opens is None else [float(o) for o in opens]
    idx = _dates(len(close), start)
    return pd.DataFrame(
        {"open": opens, "high": [c + 1 for c in close], "low": [c - 1 for c in close],
         "close": close, "volume": [1e6] * len(close)},
        index=idx,
    )


def _sim(bt, data, symbols, regimes, start_equity=100_000.0, dates=None, state=None):
    """Run the adapter on `regimes` = [(tier, uncertain), ...], one per date,
    on a fresh ledger or on a carried `state` (the walk-forward fold chain)."""
    if dates is None:
        dates = list(data[symbols[0]].index[: len(regimes)])
    inputs = [(f"r{i}", t, u) for i, (t, u) in enumerate(regimes)]
    if state is None:
        state = bt._new_simulation_state(start_equity)
    out = bt._simulate_oos(data, symbols, dates, inputs, state, bt._decision_policy())
    out.update(state=state, cash=state.cash, cash_baseline=state.cash_baseline,
               holdings=state.holdings)
    return out


def _rows(sim, date_pos, dates):
    d = sim["decisions"]
    return d[d["date"] == dates[date_pos]].set_index("symbol")


def _info(name, vol):
    return RegimeInfo(
        regime_id=0, regime_name=name, expected_return=0.0,
        expected_volatility=vol, recommended_strategy_type="x",
        max_leverage_allowed=1.0, max_position_size_pct=0.1, min_confidence_to_act=0.5)


def _state(label):
    return RegimeState(label=label, state_id=0, probability=0.9,
                       state_probabilities=np.array([1.0]),
                       timestamp=pd.Timestamp("2024-01-02", tz="UTC"),
                       is_confirmed=True, consecutive_bars=5)


# ===========================================================================
# 1. Labels, scope and policy construction
# ===========================================================================

class TestLabelsScopeAndPolicy:

    def test_result_labels_default_to_proposed_contract(self):
        r = BacktestResult(folds=[], equity_curve=pd.Series(dtype=float),
                           benchmark_curve=pd.Series(dtype=float), metrics={},
                           regime_series=pd.Series(dtype=object))
        assert r.evaluation_label == "proposed-contract backtest — not production parity"
        assert EVALUATION_LABEL == r.evaluation_label
        assert r.asset_scope == ASSET_SCOPE == "equity-only"
        assert r.assumptions == SIMULATOR_ASSUMPTIONS
        assert "not account evidence" in r.assumptions["synthetic_evidence"]
        assert "fees" in r.assumptions["not_simulated"]

    def test_crypto_symbol_refused_equity_only(self, shipped):
        bt = _bt(shipped)
        data = {"SPY": _bars([100] * 3), "BTC/USD": _bars([100] * 3)}
        with pytest.raises(ValueError, match="crypto symbols are not supported"):
            _sim(bt, data, ["SPY", "BTC/USD"], [(LOW, False)] * 3)
        with pytest.raises(ValueError, match="crypto"):
            bt.run(data, ["SPY", "BTC/USD"])

    def test_positive_control_equity_universe_accepted(self, shipped):
        bt = _bt(shipped)
        sim = _sim(bt, {"SPY": _bars([100] * 2)}, ["SPY"], [(LOW, False)] * 2)
        assert len(sim["equity_curve"]) == 2

    def test_strategy_leverage_other_than_one_refused(self, shipped):
        cfg = copy.deepcopy(shipped)
        cfg["strategy"]["low_vol_leverage"] = 1.25
        bt = _bt(cfg)
        with pytest.raises(pdc.DecisionInputError, match="low_vol_leverage"):
            bt._decision_policy()
        with pytest.raises(pdc.DecisionInputError, match="low_vol_leverage"):
            bt.run({"SPY": _bars([100] * 3)}, ["SPY"])

    def test_missing_policy_key_refused_not_defaulted(self, shipped):
        cfg = copy.deepcopy(shipped)
        del cfg["broker"]["crypto_allocation_scale"]
        with pytest.raises(pdc.DecisionInputError, match="crypto_allocation_scale"):
            _bt(cfg)._decision_policy()

    def test_backtest_subsection_constructor_still_supported(self, shipped):
        bt = WalkForwardBacktester(copy.deepcopy(shipped["backtest"]))
        assert bt.slippage_pct == 0.0005
        with pytest.raises(pdc.DecisionInputError):
            bt._decision_policy()                  # running needs the full settings

    def test_reductions_flag_must_be_bool(self, shipped):
        with pytest.raises(TypeError):
            WalkForwardBacktester(copy.deepcopy(shipped), f12_reductions_enabled="yes")


# ===========================================================================
# 2. Regime -> tier mapping (adapter)
# ===========================================================================

class TestRegimeTier:

    INFOS = [_info("calm", 0.10), _info("mid", 0.20), _info("wild", 0.30)]

    @pytest.mark.parametrize("label,expected", [
        ("calm", LOW), ("mid", MID), ("wild", HIGH)])
    def test_three_regimes(self, label, expected):
        assert WalkForwardBacktester._regime_tier(_state(label), self.INFOS) is expected

    def test_two_regimes_low_and_high(self):
        infos = [_info("a", 0.3), _info("b", 0.1)]
        assert WalkForwardBacktester._regime_tier(_state("b"), infos) is LOW
        assert WalkForwardBacktester._regime_tier(_state("a"), infos) is HIGH

    def test_unknown_label_or_no_metadata_is_unmapped(self):
        assert WalkForwardBacktester._regime_tier(_state("other"), self.INFOS) is None
        assert WalkForwardBacktester._regime_tier(_state("calm"), []) is None


# ===========================================================================
# 3. Targets by regime through the adapter (15 equities, E $100,000, p $100)
#    T = A x u / 15 (below the 0.06 cap), q = floor(T x E / p)
# ===========================================================================

SYMS15 = [f"S{i:02d}" for i in range(1, 16)]


def _flat15(n=1, price=100):
    return {s: _bars([price] * n) for s in SYMS15}


class TestTargetsByRegime:

    @pytest.mark.parametrize("tier,uncertain,qty", [
        (LOW, False, 56),      # 0.85/15 = 0.05667 -> 56.67 -> 56
        (MID, False, 40),      # 0.60/15 (no-trend; legacy 0.775 average gave 51)
        (HIGH, False, 26),     # 0.40/15 = 0.02667 -> 26
        (LOW, True, 28),       # x 0.50
        (HIGH, True, 13),
        (None, False, 26),     # unmapped -> high
    ])
    def test_first_cycle_quantities_and_slots(self, shipped, tier, uncertain, qty):
        data = _flat15()
        sim = _sim(_bt(shipped), data, SYMS15, [(tier, uncertain)])
        rows = _rows(sim, 0, list(data["S01"].index))
        for s in SYMS15[:5]:
            assert rows.loc[s, "action"] == "buy" and rows.loc[s, "quantity"] == qty
            assert rows.loc[s, "binding"] == "target_gap"
        for s in SYMS15[5:]:                    # pending BUYs occupy the 5 slots
            assert rows.loc[s, "action"] == "refuse" and rows.loc[s, "reason"] == "max_concurrent"
        assert rows.loc["S01", "tier"] == (tier.value if tier else "unmapped")
        assert sim["trades"].empty                # decided on the last bar: not yet filled
        assert len(sim["end_pending"]) == 5       # carried out of this window, not dropped


# ===========================================================================
# 4. Single symbol: W_cap, fills, slippage, cash, reconciliation, repeat cycle
# ===========================================================================

class TestSingleSymbolCycle:

    def test_cap_bounds_unlevered_low_tier_and_repeat_cycle_is_quiet(self, shipped):
        data = {"A": _bars([100, 100, 100])}
        dates = list(data["A"].index)
        sim = _sim(_bt(shipped), data, ["A"], [(LOW, False)] * 3)
        r0 = _rows(sim, 0, dates)
        assert r0.loc["A", "action"] == "buy" and r0.loc["A", "quantity"] == 60   # 0.06 cap, not 0.85
        t = sim["trades"]
        assert len(t) == 1
        assert t.iloc[0]["date"] == dates[1] and t.iloc[0]["decision_date"] == dates[0]
        assert t.iloc[0]["qty"] == 60 and t.iloc[0]["price"] == pytest.approx(100.05)
        assert t.iloc[0]["limit_price"] == pytest.approx(100.05)
        assert not t.iloc[0]["fill_above_reservation"]
        assert sim["cash"] == D("93997.0000")          # 100000 - 60 x 100.05, slippage once
        assert sim["holdings"]["A"] == 60
        assert sim["equity_curve"].iloc[1] == pytest.approx(99997.0)
        for pos in (1, 2):                              # repeated cycles: no re-buy
            r = _rows(sim, pos, dates)
            assert r.loc["A", "action"] == "none" and r.loc["A", "reason"] == "within_threshold"

    def test_cash_baseline_rebased_through_s1_after_fill(self, shipped):
        data = {"A": _bars([100, 100])}
        sim = _sim(_bt(shipped), data, ["A"], [(LOW, False)] * 2)
        assert sim["cash_baseline"] == D("93997.00")  # min(C, C0 - ceil_cent(6003))

    def test_gap_up_fill_above_reservation_is_flagged(self, shipped):
        data = {"A": _bars([100, 101], opens=[100, 101])}
        sim = _sim(_bt(shipped), data, ["A"], [(LOW, False)] * 2)
        t = sim["trades"].iloc[0]
        assert t["price"] == pytest.approx(101.0505) and t["limit_price"] == pytest.approx(100.05)
        assert t["fill_above_reservation"]
        assert sim["cash"] == D("100000") - 60 * D("101.0505")

    def test_reconciliation_failure_fails_closed(self, shipped, monkeypatch):
        import core.backtester as bmod
        monkeypatch.setattr(bmod.pdc, "symbol_reconciles", lambda position: False)
        data = {"A": _bars([100, 100])}
        with pytest.raises(RuntimeError, match="did not reconcile"):
            _sim(_bt(shipped), data, ["A"], [(LOW, False)] * 2)


# ===========================================================================
# 5. Hysteresis boundaries, reductions and the O11-literal mode
#    A: 60 sh bought at 100.05 (cash 93,997); then the close moves.
# ===========================================================================

def _held_then(price, opens=None, reductions=True, shipped_cfg=None):
    closes = [100, 100, price, price]
    data = {"A": _bars(closes, opens=opens)}
    bt = _bt(shipped_cfg, f12_reductions_enabled=reductions)
    sim = _sim(bt, data, ["A"], [(LOW, False)] * 4)
    return sim, list(data["A"].index)


class TestHysteresisAndReductions:

    def test_reduction_just_inside_threshold_none(self, shipped):
        sim, dates = _held_then(150, shipped_cfg=shipped)      # w 0.0874, w - t 0.0274
        assert _rows(sim, 2, dates).loc["A", "action"] == "none"
        assert _rows(sim, 2, dates).loc["A", "reduction_reason"] == "within_threshold"

    def test_reduction_beyond_threshold_sells_residual_excess(self, shipped):
        sim, dates = _held_then(160, shipped_cfg=shipped)      # w 0.0927 -> SELL 21
        r = _rows(sim, 2, dates).loc["A"]
        assert r["action"] == "sell" and r["quantity"] == 21 and r["reason"] == "approved"
        sell = sim["trades"].iloc[1]
        assert sell["side"] == "sell" and sell["qty"] == 21
        assert sell["price"] == pytest.approx(159.92)            # 160 x (1 - 0.0005)
        assert sim["holdings"]["A"] == 39
        assert sim["cash"] == D("93997.0000") + 21 * D("159.9200")

    def test_buy_beyond_threshold_and_just_inside(self, shipped):
        sim, dates = _held_then(40, shipped_cfg=shipped)       # w 0.0249 -> BUY 84
        r = _rows(sim, 2, dates).loc["A"]
        assert r["action"] == "buy" and r["quantity"] == 84 and r["binding"] == "target_gap"
        sim, dates = _held_then(50, shipped_cfg=shipped)       # w 0.0309 -> inside
        r = _rows(sim, 2, dates).loc["A"]
        assert r["action"] == "none" and r["reason"] == "within_threshold"

    def test_o11_literal_mode_never_reduces(self, shipped):
        sim, dates = _held_then(160, reductions=False, shipped_cfg=shipped)
        r = _rows(sim, 2, dates).loc["A"]
        assert r["reduction_reason"] == "gate:O11_reductions_inactive"
        assert r["action"] == "none" and r["reason"] == "at_or_above_target"
        assert (sim["trades"]["side"] == "sell").sum() == 0
        assert sim["holdings"]["A"] == 60

    def test_zero_target_full_close(self, shipped):
        cfg = copy.deepcopy(shipped)
        cfg["strategy"]["high_vol_allocation"] = 0.0    # test-only route to T' = 0
        data = {"A": _bars([100] * 4)}
        dates = list(data["A"].index)
        sim = _sim(_bt(cfg), data, ["A"], [(LOW, False), (LOW, False), (HIGH, False),
                                           (HIGH, False)])
        r = _rows(sim, 2, dates).loc["A"]
        assert r["action"] == "sell" and r["quantity"] == 60
        assert r["reason"] == "zero_target" and bool(r["full_close_order"])
        assert sim["holdings"]["A"] == 0
        assert _rows(sim, 3, dates).loc["A", "reduction_reason"] == "nothing_available"


# ===========================================================================
# 6. Repeated cycles across tiers with five held positions (15-symbol universe)
# ===========================================================================

class TestRepeatedCyclesAcrossTiers:

    def test_low_hold_high_within_threshold_uncertain_high_reduces(self, shipped):
        data = _flat15(n=4)
        dates = list(data["S01"].index)
        regimes = [(LOW, False), (LOW, False), (HIGH, False), (HIGH, True)]
        sim = _sim(_bt(shipped), data, SYMS15, regimes)
        assert [sim["holdings"][s] for s in SYMS15[:5]] == [56] * 5
        r1 = _rows(sim, 1, dates)
        assert (r1.loc[SYMS15[:5], "reason"] == "within_threshold").all()
        r2 = _rows(sim, 2, dates)                # high 0.0267 vs held 0.0560: 0.0294 <= 3 pp
        assert (r2.loc[SYMS15[:5], "action"] == "none").all()
        r3 = _rows(sim, 3, dates)                # uncertain high 0.0133: SELL 42 each
        assert (r3.loc[SYMS15[:5], "action"] == "sell").all()
        assert (r3.loc[SYMS15[:5], "quantity"] == 42).all()
        assert (r3.loc[SYMS15[5:], "reason"] == "max_concurrent").all()   # SELL frees no slot


# ===========================================================================
# 7. Exposure and minimum gates through the adapter
# ===========================================================================

class TestCapsAndMinimums:

    def test_exposure_binds_for_new_symbol(self, shipped):
        # A: 60 sh at 100, then 6,000 (reductions off so A stays); B appears.
        a = _bars([100, 100, 6000])
        b = _bars([100], start=str(a.index[2].date()))
        data = {"A": a, "B": b}
        dates = list(a.index)
        sim = _sim(_bt(shipped, f12_reductions_enabled=False), data, ["A", "B"],
                   [(LOW, False)] * 3, dates=dates)
        r0 = _rows(sim, 0, dates)
        assert "B" not in r0.index                         # no price yet: not decided
        r = _rows(sim, 2, dates).loc["B"]                  # E 453,997; room 3,197.6
        assert r["action"] == "buy" and r["quantity"] == 31 and r["binding"] == "exposure"

    def test_cash_headroom_below_minimum(self, shipped):
        sim = _sim(_bt(shipped), {"A": _bars([100])}, ["A"], [(LOW, False)], start_equity=99.0)
        r = sim["decisions"].iloc[0]
        assert r["action"] == "refuse" and r["reason"] == "cash_headroom_below_minimum"

    def test_below_min_position_dollars_and_positive_control(self, shipped):
        sim = _sim(_bt(shipped), {"A": _bars([60])}, ["A"], [(LOW, False)], start_equity=1500.0)
        r = sim["decisions"].iloc[0]                     # 1 share x $60 < $100
        assert r["action"] == "refuse" and r["reason"] == "below_min_position_dollars"
        sim = _sim(_bt(shipped), {"A": _bars([100])}, ["A"], [(LOW, False)], start_equity=2000.0)
        r = sim["decisions"].iloc[0]                     # 1 share x $100
        assert r["action"] == "buy" and r["quantity"] == 1


# ===========================================================================
# 8. End-to-end run(): labels, logging and causal (no look-ahead) OOS
# ===========================================================================

def _run_cfg(shipped, train, test, step, min_train):
    cfg = copy.deepcopy(shipped)
    cfg["hmm"].update({"n_candidates": [3], "n_init": 1, "covariance_type": "diag",
                       "min_train_bars": min_train, "stability_bars": 3,
                       "flicker_window": 20, "flicker_threshold": 4,
                       "min_confidence": 0.55})
    cfg["backtest"].update({"train_window": train, "test_window": test, "step_size": step})
    return cfg


class TestEndToEndRun:

    def test_run_labels_and_decision_log(self, shipped, synthetic_bars_600, caplog):
        bt = _bt(_run_cfg(shipped, 100, 50, 50, 100))
        with caplog.at_level(logging.WARNING, logger="core.backtester"):
            result = bt.run({"SPY": synthetic_bars_600}, ["SPY"])
        assert result.evaluation_label == EVALUATION_LABEL
        assert result.asset_scope == "equity-only"
        assert any(EVALUATION_LABEL in rec.getMessage() for rec in caplog.records)
        assert len(result.equity_curve) > 0 and (result.equity_curve > 0).all()
        assert len(result.folds) == 1             # run() logs and skips failed folds
        fold = result.folds[0]
        assert set(fold.decisions["action"]) <= {"buy", "sell", "none", "refuse"}
        assert "buy" in set(fold.decisions["action"])
        assert (fold.trades["side"] == "buy").any()
        assert list(fold.trades.columns)[:6] == ["date", "symbol", "side", "qty", "price", "pnl"]

    def test_oos_curve_independent_of_future_bars(self, shipped, synthetic_bars_600):
        bt = _bt(_run_cfg(shipped, 30, 20, 20, 30))
        r500 = bt.run({"SPY": synthetic_bars_600.iloc[:500]}, ["SPY"])
        r600 = bt.run({"SPY": synthetic_bars_600}, ["SPY"])
        assert len(r500.folds) >= 1 and len(r600.folds) > len(r500.folds)
        for f in r500.folds + r600.folds:
            assert not f.decisions.empty
        common = r500.equity_curve.index.intersection(r600.equity_curve.index)
        assert len(common) > 0
        pd.testing.assert_series_equal(r500.equity_curve.loc[common],
                                       r600.equity_curve.loc[common])


# ===========================================================================
# 9. B2: continuous walk-forward ledger across adjacent folds
#    Real run() fold loop with offline fakes for features/HMM so regimes and
#    folds are deterministic: train 2, test 3, step 3 on 8 bars ->
#    fold 1 OOS = bars 2-4, fold 2 OOS = bars 5-7 (adjacent).
#    A: close/open 100,100,100,100,40,40,40,40. Bar 2: BUY 60 (fills bar 3 at
#    100.05). Bar 4 (fold 1's last bar): price 40 -> BUY 84, fills at bar 5's
#    open (fold 2's first bar) at 40.02. Continuous equity:
#    bar2 100,000.00 | bar3 99,997.00 | bar4 96,397.00 | bars5-7 96,395.32.
#    The pre-correction scalar carry restarted fold 2 all-cash at 96,397.00 and
#    dropped the pending BUY (holdings and fill lost).
# ===========================================================================

_CONT_CLOSES = [100, 100, 100, 100, 40, 40, 40, 40]
_CONT_EXPECTED = [100000.0, 99997.0, 96397.0, 96395.32, 96395.32, 96395.32]


def _fake_engines(monkeypatch, schedule=None, fail_on_fit=None):
    import core.backtester as bmod

    class FakeFE:
        def __init__(self, cfg):
            pass

        def compute_features(self, bars):
            return pd.DataFrame({"f": np.arange(len(bars), dtype=float)}, index=bars.index)

    class FakeEngine:
        fits = 0

        def __init__(self, cfg):
            self.n_regimes, self.bic = 3, 0.0
            self.regime_info = {i: _info(n, v) for i, (n, v) in
                                enumerate([("calm", 0.1), ("mid", 0.2), ("wild", 0.3)])}

        def fit(self, features):
            FakeEngine.fits += 1
            if fail_on_fit is not None and FakeEngine.fits == fail_on_fit:
                raise ValueError("synthetic fit failure")

        def batch_predict(self, combined):
            out = []
            for ts in combined.index:
                label, prob = (schedule or {}).get(ts, ("calm", 0.9))
                st = _state(label)
                st.probability = prob
                st.timestamp = ts
                out.append(st)
            return out

    monkeypatch.setattr(bmod, "FeatureEngineer", FakeFE)
    monkeypatch.setattr(bmod, "HMMEngine", FakeEngine)
    return FakeEngine


def _cont_cfg(shipped, step=3):
    cfg = copy.deepcopy(shipped)
    cfg["hmm"]["min_train_bars"] = 2
    cfg["backtest"].update({"train_window": 2, "test_window": 3, "step_size": step})
    return cfg


class TestFoldContinuity:

    def test_two_fold_run_carries_holdings_and_boundary_pending_fill(self, shipped,
                                                                     monkeypatch):
        _fake_engines(monkeypatch)
        data = {"A": _bars(_CONT_CLOSES)}
        idx = data["A"].index
        result = _bt(_cont_cfg(shipped)).run(data, ["A"])
        assert len(result.folds) == 2
        assert list(result.equity_curve.index) == list(idx[2:8])
        assert list(result.equity_curve.round(2)) == _CONT_EXPECTED
        f1, f2 = result.folds
        assert [o["qty"] for o in f1.end_pending] == [84.0]      # carried, not dropped
        boundary = f2.trades.iloc[0]
        assert boundary["date"] == idx[5] and boundary["decision_date"] == idx[4]
        assert boundary["side"] == "buy" and boundary["qty"] == 84
        assert boundary["price"] == pytest.approx(40.02)
        assert (f2.trades["side"] == "sell").sum() == 0           # no synthetic liquidation
        assert result.final_unfilled_orders == []
        # Pre-correction scalar carry would show 96,397.00 (all cash) at bar 5.
        assert result.equity_curve.loc[idx[5]] != pytest.approx(96397.0)

    def test_positive_control_single_window_gives_identical_ledger(self, shipped):
        data = {"A": _bars(_CONT_CLOSES)}
        idx = data["A"].index
        sim = _sim(_bt(shipped), data, ["A"], [(LOW, False)] * 6, dates=list(idx[2:8]))
        assert list(sim["equity_curve"].round(2)) == _CONT_EXPECTED
        assert sim["holdings"]["A"] == 144 and sim["cash"] == D("90635.32")

    def test_two_simulate_windows_share_one_ledger(self, shipped):
        bt = _bt(shipped)
        data = {"A": _bars(_CONT_CLOSES)}
        idx = data["A"].index
        first = _sim(bt, data, ["A"], [(LOW, False)] * 3, dates=list(idx[2:5]))
        assert len(first["end_pending"]) == 1 and first["holdings"]["A"] == 60
        second = _sim(bt, data, ["A"], [(HIGH, True)] * 3, dates=list(idx[5:8]),
                      state=first["state"])
        t = second["trades"].iloc[0]
        assert t["decision_date"] == idx[4] and t["qty"] == 84   # fold-1 decision kept
        assert second["holdings"]["A"] == 144
        assert list(second["equity_curve"].round(2)) == _CONT_EXPECTED[3:]

    def test_later_bars_and_models_do_not_change_earlier_decisions(self, shipped,
                                                                    monkeypatch):
        data8 = {"A": _bars(_CONT_CLOSES)}
        idx = data8["A"].index
        later = {ts: ("wild", 0.30) for ts in idx[5:8]}        # fold-2 model differs
        _fake_engines(monkeypatch, schedule=later)
        r8 = _bt(_cont_cfg(shipped)).run(data8, ["A"])
        _fake_engines(monkeypatch)
        r5 = _bt(_cont_cfg(shipped)).run({"A": data8["A"].iloc[:5]}, ["A"])
        cols = ["date", "symbol", "action", "quantity", "reason"]
        pd.testing.assert_frame_equal(r8.folds[0].decisions[cols].reset_index(drop=True),
                                      r5.folds[0].decisions[cols].reset_index(drop=True))
        pd.testing.assert_series_equal(r8.equity_curve.iloc[:3], r5.equity_curve)
        assert [o["qty"] for o in r5.final_unfilled_orders] == [84.0]   # final horizon
        assert r8.folds[1].trades.iloc[0]["qty"] == 84                  # filled unchanged

    @pytest.mark.parametrize("step,bars,kind", [(2, 8, "overlap"), (4, 9, "gap")])
    def test_non_adjacent_schedules_refused(self, shipped, monkeypatch, step, bars, kind):
        _fake_engines(monkeypatch)
        data = {"A": _bars([100] * bars)}
        with pytest.raises(ValueError, match=f"not adjacent \\({kind}"):
            _bt(_cont_cfg(shipped, step=step)).run(data, ["A"])

    def test_failed_fold_stops_the_continuous_run(self, shipped, monkeypatch):
        _fake_engines(monkeypatch, fail_on_fit=2)
        with pytest.raises(RuntimeError, match="cannot skip it"):
            _bt(_cont_cfg(shipped)).run({"A": _bars(_CONT_CLOSES)}, ["A"])

    def test_fill_requires_the_next_price_bar(self, shipped):
        data = {"A": _bars(_CONT_CLOSES)}
        idx = data["A"].index
        with pytest.raises(RuntimeError, match="not the next price bar"):
            _sim(_bt(shipped), data, ["A"], [(LOW, False)] * 2, dates=[idx[2], idx[4]])


# ===========================================================================
# 10. B3: breach diagnostics are measured, and kept distinct
# ===========================================================================

class TestBreachDiagnostics:

    def test_gap_up_five_positions_breaches_every_limit(self, shipped):
        data = {s: _bars([100, 400], opens=[100, 400]) for s in SYMS15}
        sim = _sim(_bt(shipped), data, SYMS15, [(LOW, False)] * 2)
        d = sim["diagnostics"]
        assert sim["cash"] == D("-12056.0000")               # 100,000 - 5 x 56 x 400.20
        assert d["reservation_overruns"] == 5
        assert d["reservation_overrun_dollars"] == pytest.approx(84042.0)
        assert d["position_limit_breaches"] == 5
        assert d["max_position_excess_weight"] == pytest.approx(22400 / 99944 - 0.06)
        assert d["exposure_limit_breaches"] == 1
        assert d["max_exposure_excess_weight"] == pytest.approx(112000 / 99944 - 0.80)
        assert d["cash_breaches"] == 1 and d["min_cash_after_fill"] == pytest.approx(-12056.0)

    def test_capped_buy_without_gap_counts_slippage_only_position_breach(self, shipped):
        sim = _sim(_bt(shipped), {"A": _bars([100, 100])}, ["A"], [(LOW, False)] * 2)
        d = sim["diagnostics"]
        assert d["reservation_overruns"] == 0                # not a reservation overrun
        assert d["position_limit_breaches"] == 1             # 6,000 > 0.06 x 99,997
        assert d["max_position_excess_weight"] == pytest.approx(6000 / 99997 - 0.06)
        assert d["exposure_limit_breaches"] == 0 and d["cash_breaches"] == 0

    def test_positive_control_below_cap_no_breach(self, shipped):
        data = {s: _bars([100, 100]) for s in SYMS15}
        sim = _sim(_bt(shipped), data, SYMS15, [(HIGH, False)] * 2)
        d = sim["diagnostics"]
        assert (d["reservation_overruns"], d["position_limit_breaches"],
                d["exposure_limit_breaches"], d["cash_breaches"]) == (0, 0, 0, 0)

    def test_diagnostics_accumulate_across_folds_into_result(self, shipped, monkeypatch):
        _fake_engines(monkeypatch)
        result = _bt(_cont_cfg(shipped)).run({"A": _bars(_CONT_CLOSES)}, ["A"])
        # bar-3 fill: 60 at cap (slippage-only breach); bar-5 fill: 144 x 40 =
        # 5,760 / 96,395.32 = 5.98% <= 6% (no breach); no overruns, no cash breach.
        assert result.diagnostics["position_limit_breaches"] == 1
        assert result.folds[0].diagnostics["position_limit_breaches"] == 1
        assert result.folds[1].diagnostics["position_limit_breaches"] == 0
        assert result.diagnostics["reservation_overruns"] == 0
        assert result.reduction_mode.startswith("enabled (simulator-only")
        assert result.assumptions["reduction_mode"] == result.reduction_mode
        assert set(result.breach_definitions) == {
            "reservation_overrun", "position_limit_breach", "exposure_limit_breach",
            "cash_breach", "final_horizon_unfilled"}

    def test_o11_literal_mode_recorded(self, shipped, monkeypatch):
        _fake_engines(monkeypatch)
        result = _bt(_cont_cfg(shipped), f12_reductions_enabled=False).run(
            {"A": _bars(_CONT_CLOSES)}, ["A"])
        assert result.reduction_mode.startswith("disabled (O11-literal")


# ===========================================================================
# 11. B3: user-facing output paths (console tables, disclosures, HTML)
# ===========================================================================

def _synthetic_result(diag=None, mode="enabled (simulator-only; the live O11 "
                                      "reduction gate is unchanged)", unfilled=1):
    from core.performance import PerformanceAnalyzer
    idx = _dates(40)
    eq = pd.Series(100000 * (1 + 0.001 * np.arange(40)), index=idx, name="equity")
    bench = pd.Series(100000.0, index=idx)
    report = PerformanceAnalyzer(0.045).compute(
        eq, bench, pd.DataFrame(columns=["date", "symbol", "side", "qty", "price", "pnl"]),
        pd.Series(["calm"] * 40, index=idx))
    base = {"reservation_overruns": 2, "reservation_overrun_dollars": 12.5,
            "position_limit_breaches": 1, "max_position_excess_weight": 0.001,
            "exposure_limit_breaches": 0, "max_exposure_excess_weight": 0.0,
            "cash_breaches": 1, "min_cash_after_fill": -50.0}
    return BacktestResult(
        folds=[], equity_curve=eq, benchmark_curve=bench,
        metrics=dataclasses.asdict(report), regime_series=pd.Series(dtype=object),
        reduction_mode=mode, diagnostics=base if diag is None else diag,
        final_unfilled_orders=[{"symbol": "AAA"}] * unfilled)


def _render(*renderables_and_results):
    from rich.console import Console
    from core.orchestrator import _f12_print_disclosures
    console = Console(record=True, width=400)
    for item in renderables_and_results:
        if isinstance(item, BacktestResult):
            _f12_print_disclosures(console, item)
        else:
            console.print(item)
    return console.export_text()


class TestOutputPaths:

    def test_backtest_table_and_disclosures(self):
        from core.orchestrator import _f12_backtest_table
        r = _synthetic_result()
        text = _render(_f12_backtest_table(r), r)
        assert f"Walk-Forward Backtest Results — {EVALUATION_LABEL}" in text
        assert "PROPOSED-CONTRACT BACKTEST — NOT PRODUCTION PARITY" in text
        assert "equity-only" in text and "enabled (simulator-only" in text
        assert "next open, full quantity (no LIMIT model)" in text
        assert "Fees: excluded" in text
        assert "Reservation overruns: 2 (total $12.50)" in text
        assert "pos 1 / exp 0 / cash 1" in text
        assert "Limit-breach status: BREACHES OBSERVED" in text
        assert "Final-horizon unfilled orders (no next open): 1" in text
        assert "position_limit_breach:" in text and "reservation_overrun:" in text
        assert "risk-constrained, production, after-cost or profitable" in text

    def test_overruns_are_not_reported_as_breaches(self):
        diag = {"reservation_overruns": 3, "reservation_overrun_dollars": 9.0,
                "position_limit_breaches": 0, "max_position_excess_weight": 0.0,
                "exposure_limit_breaches": 0, "max_exposure_excess_weight": 0.0,
                "cash_breaches": 0, "min_cash_after_fill": 10.0}
        text = _render(_synthetic_result(diag=diag, unfilled=0))
        assert "Reservation overruns: 3" in text
        assert "Limit-breach status: NONE OBSERVED" in text

    def test_html_report_is_labelled_and_atomic(self, tmp_path):
        from core.orchestrator import _f12_write_labelled_html_report
        from core.performance import PerformanceAnalyzer, PerformanceReport
        r = _synthetic_result(mode="disabled (O11-literal: no reductions are approved)")
        fields = {f.name for f in dataclasses.fields(PerformanceReport)}
        rp = PerformanceReport(**{k: v for k, v in r.metrics.items() if k in fields})
        out = tmp_path / "report.html"
        _f12_write_labelled_html_report(PerformanceAnalyzer(0.045), rp, r, str(out))
        html_text = out.read_text(encoding="utf-8")
        assert f"<title>{EVALUATION_LABEL} — Regime Trader" in html_text
        assert 'class="f12-disclosure"' in html_text
        assert html_text.index('class="f12-disclosure"') < html_text.index("<h1>")
        assert "disabled (O11-literal" in html_text and "Fees: excluded" in html_text
        assert "BREACHES OBSERVED" in html_text and "position_limit_breach" in html_text
        assert not (tmp_path / "report.html.partial").exists()

    def test_html_template_change_fails_closed(self, tmp_path):
        from core.orchestrator import _f12_write_labelled_html_report

        class NoTitle:
            def generate_html_report(self, report, path):
                pathlib.Path(path).write_text("<html><body>x</body></html>")

        out = tmp_path / "report.html"
        with pytest.raises(RuntimeError, match="cannot place the F12 label"):
            _f12_write_labelled_html_report(NoTitle(), None, _synthetic_result(), str(out))
        assert not out.exists() and not (tmp_path / "report.html.partial").exists()


def _offline_orchestrator(monkeypatch, shipped, symbol, results=None):
    """Orchestrator for output-path tests only: no __init__, fake broker client
    and market data classes, fake backtester returning a synthetic result
    (or, when `results` is given, the next one per run() call)."""
    import core.alpaca_client as ac
    import core.backtester as bmod
    import core.market_data as md
    from core.orchestrator import Orchestrator

    bars = _bars([100.0 + i for i in range(40)])

    class FakeClient:
        def __init__(self, *a, **k):
            pass

    class FakeMarketData:
        def __init__(self, *a, **k):
            pass

        def get_latest_bars(self, sym, n, *a):
            return bars

        def get_multi_historical(self, syms, tf, start=None, end=None):
            return {s: bars for s in syms}

    queue = list(results) if results is not None else None

    class FakeBacktester:
        def __init__(self, config, **kw):
            pass

        def run(self, data, symbols):
            return queue.pop(0) if queue is not None else _synthetic_result()

    monkeypatch.setattr(ac, "AlpacaClient", FakeClient)
    monkeypatch.setattr(md, "MarketData", FakeMarketData)
    monkeypatch.setattr(bmod, "WalkForwardBacktester", FakeBacktester)
    monkeypatch.setenv("COLUMNS", "400")
    orc = Orchestrator.__new__(Orchestrator)
    orc.config = copy.deepcopy(shipped)
    orc._trade_logger = None
    orc._symbols = [symbol]
    orc._primary = symbol
    return orc


class TestOrchestratorModes:

    def test_backtest_mode_prints_label_and_writes_labelled_html(self, shipped,
                                                                 monkeypatch, tmp_path,
                                                                 capsys):
        orc = _offline_orchestrator(monkeypatch, shipped, "AAA")
        monkeypatch.chdir(tmp_path)
        orc.run_backtest()
        text = capsys.readouterr().out
        assert f"Walk-Forward Backtest Results — {EVALUATION_LABEL}" in text
        assert "Limit-breach status: BREACHES OBSERVED" in text
        reports = list(tmp_path.glob("backtest_report_*.html"))
        assert len(reports) == 1 and not list(tmp_path.glob("*.partial"))
        assert 'class="f12-disclosure"' in reports[0].read_text(encoding="utf-8")

    def test_stress_mode_prints_label_and_breaches(self, shipped, monkeypatch, capsys):
        orc = _offline_orchestrator(monkeypatch, shipped, "AAA")
        orc.run_stress_test()
        text = capsys.readouterr().out
        assert f"Stress-Test Results Across Crisis Periods — {EVALUATION_LABEL}" in text
        assert text.count("pos 1 / exp 0 / cash 1") == 3
        assert text.count("PROPOSED-CONTRACT BACKTEST — NOT PRODUCTION PARITY") == 3

    def test_compare_mode_prints_label_and_breaches(self, shipped, monkeypatch, capsys):
        orc = _offline_orchestrator(monkeypatch, shipped, "AAA")
        orc.run_compare()
        text = capsys.readouterr().out
        assert f"Strategy vs Benchmarks — {EVALUATION_LABEL}" in text
        assert "pos 1 / exp 0 / cash 1" in text
        assert "Reduction mode: enabled (simulator-only" in text


# ===========================================================================
# 12. Output blockers: SPY-present compare; final unfilled-order details
# ===========================================================================

def _detailed_result(orders, symbol_tag="AAA"):
    """Synthetic result whose final_unfilled_orders use the exact backtester
    metadata fields (decision_date, symbol, side, qty, limit_price)."""
    r = _synthetic_result(unfilled=0)
    r.final_unfilled_orders = list(orders)
    return r


_D_ORDER = {"decision_date": pd.Timestamp("2024-02-27", tz="UTC"), "symbol": "AAA",
            "side": "buy", "qty": 84.0, "limit_price": 40.02}
_D_SELL = {"decision_date": pd.Timestamp("2024-02-27", tz="UTC"), "symbol": "BBB",
           "side": "sell", "qty": 21.0, "limit_price": None}
_D_BUY_LINE = "- decided 2024-02-27 00:00:00+00:00: BUY 84 AAA (decision reservation limit $40.02)"
_D_SELL_LINE = "- decided 2024-02-27 00:00:00+00:00: SELL 21 BBB (decision reservation limit n/a)"
_NOT_EXECUTED = "NOT executed -- no next open exists; not filled, not cancelled, no realized P&L"


class TestCompareSpyFallback:

    def test_compare_mode_with_spy_present(self, shipped, monkeypatch, capsys):
        orc = _offline_orchestrator(monkeypatch, shipped, "SPY")
        orc.run_compare()
        text = capsys.readouterr().out
        assert f"Strategy vs Benchmarks — {EVALUATION_LABEL}" in text
        assert "PROPOSED-CONTRACT BACKTEST — NOT PRODUCTION PARITY" in text
        assert "pos 1 / exp 0 / cash 1" in text
        assert "Reduction mode: enabled (simulator-only" in text

    def test_compare_mode_no_spy_uses_primary_fallback(self, shipped, monkeypatch, capsys):
        orc = _offline_orchestrator(monkeypatch, shipped, "AAA")
        orc.run_compare()
        text = capsys.readouterr().out
        assert f"Strategy vs Benchmarks — {EVALUATION_LABEL}" in text
        assert "SPY B&H" in text and "Fees: excluded" in text
        row = next(line for line in text.splitlines() if "Total Return" in line)
        # Without the fallback the SPY and 60/40 columns would print +0.00%.
        assert "+0.00%" not in row


class TestUnfilledOrderDetails:

    def test_shared_lines_details_and_none(self):
        from core.orchestrator import _f12_unfilled_order_lines
        lines = _f12_unfilled_order_lines(_detailed_result([_D_ORDER, _D_SELL]))
        assert lines[0].startswith("Final-horizon unfilled orders: 2 (")
        assert _NOT_EXECUTED in lines[0]
        assert lines[1].strip() == _D_BUY_LINE and lines[2].strip() == _D_SELL_LINE
        assert _f12_unfilled_order_lines(_detailed_result([])) == [
            "Final-horizon unfilled orders: none"]

    def test_backtest_console_and_html_details(self, shipped, monkeypatch, tmp_path, capsys):
        orc = _offline_orchestrator(monkeypatch, shipped, "AAA",
                                    results=[_detailed_result([_D_ORDER, _D_SELL])])
        monkeypatch.chdir(tmp_path)
        orc.run_backtest()
        text = capsys.readouterr().out
        assert _D_BUY_LINE in text and _D_SELL_LINE in text and _NOT_EXECUTED in text
        (report,) = tmp_path.glob("backtest_report_*.html")
        h = report.read_text(encoding="utf-8")
        assert "<li>decided 2024-02-27 00:00:00+00:00: BUY 84 AAA (decision reservation " \
               "limit $40.02)</li>" in h
        assert "SELL 21 BBB" in h and "not filled, not cancelled" in h
        assert h.index("Final-horizon unfilled orders: 2") < h.index("<h1>")

    def test_backtest_console_and_html_none(self, shipped, monkeypatch, tmp_path, capsys):
        orc = _offline_orchestrator(monkeypatch, shipped, "AAA",
                                    results=[_detailed_result([])])
        monkeypatch.chdir(tmp_path)
        orc.run_backtest()
        assert "Final-horizon unfilled orders: none" in capsys.readouterr().out
        (report,) = tmp_path.glob("backtest_report_*.html")
        assert "<h3>Final-horizon unfilled orders: none</h3>" in report.read_text(
            encoding="utf-8")

    def test_html_escapes_order_metadata(self, tmp_path):
        from core.orchestrator import _f12_write_labelled_html_report
        from core.performance import PerformanceAnalyzer, PerformanceReport
        bad = dict(_D_ORDER, symbol="<X&Y>")
        r = _detailed_result([bad])
        fields = {f.name for f in dataclasses.fields(PerformanceReport)}
        rp = PerformanceReport(**{k: v for k, v in r.metrics.items() if k in fields})
        out = tmp_path / "r.html"
        _f12_write_labelled_html_report(PerformanceAnalyzer(0.045), rp, r, str(out))
        h = out.read_text(encoding="utf-8")
        assert "BUY 84 &lt;X&amp;Y&gt;" in h and "<X&Y>" not in h
        assert not (tmp_path / "r.html.partial").exists()

    def test_stress_details_stay_with_their_period(self, shipped, monkeypatch, capsys):
        p1 = dict(_D_ORDER, symbol="P1SYM")
        p3 = dict(_D_SELL, symbol="P3SYM")
        orc = _offline_orchestrator(monkeypatch, shipped, "AAA", results=[
            _detailed_result([p1]), _detailed_result([]), _detailed_result([p3])])
        orc.run_stress_test()
        text = capsys.readouterr().out
        a = text.index("\n2020 COVID:")
        b = text.index("\n2022 Rate Hike:")
        c = text.index("\n2018-2024 Drawdowns:")
        assert a < b < c
        assert "BUY 84 P1SYM" in text[a:b] and "P3SYM" not in text[a:b]
        assert "Final-horizon unfilled orders: none" in text[b:c]
        assert "P1SYM" not in text[b:c] and "P3SYM" not in text[b:c]
        assert "SELL 21 P3SYM" in text[c:] and "P1SYM" not in text[c:]

    def test_compare_details_and_none(self, shipped, monkeypatch, capsys):
        orc = _offline_orchestrator(monkeypatch, shipped, "SPY",
                                    results=[_detailed_result([_D_ORDER])])
        orc.run_compare()
        text = capsys.readouterr().out
        assert _D_BUY_LINE in text and _NOT_EXECUTED in text
        orc = _offline_orchestrator(monkeypatch, shipped, "AAA",
                                    results=[_detailed_result([])])
        orc.run_compare()
        assert "Final-horizon unfilled orders: none" in capsys.readouterr().out

    def test_compare_details_without_spy(self, shipped, monkeypatch, capsys):
        # Isolates compare-path detail rendering from the SPY fallback fix.
        orc = _offline_orchestrator(monkeypatch, shipped, "AAA",
                                    results=[_detailed_result([_D_ORDER, _D_SELL])])
        orc.run_compare()
        text = capsys.readouterr().out
        assert _D_BUY_LINE in text and _D_SELL_LINE in text and _NOT_EXECUTED in text


# ===========================================================================
# 13. Empty-SPY compare regression, promoted from
#     F12-S2-independent-execution-20261202-01/independent_tests/
#     test_s2_independent.py (SHA-256 f5179a6c...). Helpers _result,
#     _patch_compare and _run_compare are ported verbatim under their source
#     names (none existed in this module), plus a local import of
#     core.backtester (the source imported it at module level). The source's
#     _bars is not ported: this module's _bars is equivalent here (opens equal
#     closes; the test overwrites the index).
# ===========================================================================

def _result(final_orders=None):
    index = pd.date_range("2024-01-01", periods=2, freq="D")
    curve = pd.Series([100_000.0, 105_000.0], index=index, name="equity")
    return BacktestResult(
        folds=[],
        equity_curve=curve,
        benchmark_curve=curve.copy(),
        metrics={
            "total_return": 0.05,
            "sharpe_ratio": 1.0,
            "max_drawdown": -0.02,
        },
        regime_series=pd.Series(["calm", "calm"], index=index),
        reduction_mode="enabled",
        diagnostics={},
        final_unfilled_orders=[] if final_orders is None else final_orders,
    )


def _patch_compare(monkeypatch, bars_by_symbol, result):
    import core.alpaca_client as alpaca_module
    import core.backtester as backtester_module   # source imported this at module level
    import core.market_data as market_module

    calls = []

    class Client:
        def __init__(self, config, logger):
            assert config is not None
            assert logger is None

    class MarketData:
        def __init__(self, client, config, logger):
            assert isinstance(client, Client)
            assert config is not None
            assert logger is None

        def get_latest_bars(self, symbol, limit):
            assert limit == 2000
            assert symbol in bars_by_symbol
            calls.append(symbol)
            return bars_by_symbol[symbol]

    class Backtester:
        def __init__(self, config):
            assert config is not None

        def run(self, data, symbols):
            assert set(data) == set(symbols)
            assert set(symbols) == set(bars_by_symbol)
            return result

    monkeypatch.setattr(alpaca_module, "AlpacaClient", Client)
    monkeypatch.setattr(market_module, "MarketData", MarketData)
    monkeypatch.setattr(backtester_module, "WalkForwardBacktester", Backtester)
    return calls


def _run_compare(monkeypatch, bars_by_symbol, result=None):
    from core.orchestrator import Orchestrator

    config = {"backtest": {"initial_capital": 100_000, "risk_free_rate": 0.0}}
    orchestrator = Orchestrator.__new__(Orchestrator)
    orchestrator.config = config
    orchestrator._trade_logger = None
    orchestrator._symbols = list(bars_by_symbol)
    orchestrator._primary = orchestrator._symbols[0]
    calls = _patch_compare(
        monkeypatch, bars_by_symbol, _result() if result is None else result
    )
    return orchestrator, calls


def _table_row_cells(raw, first_cell):
    """Cells of the single rendered table row whose first cell is `first_cell`
    (cell borders: Rich box characters or ASCII '|'; whitespace stripped)."""
    import re
    rows = []
    for line in raw.splitlines():
        cells = [c.strip() for c in re.split(r"[\u2502\u2503|]", line)]
        cells = [c for c in cells if c]
        if cells and cells[0] == first_cell:
            rows.append(cells)
    assert len(rows) == 1, (first_cell, rows)
    return rows[0]


def _assert_compare_total_return(raw, strategy, spy):
    """Tie the expected values to the compare table's Total Return row and its
    Strategy and SPY B&H columns (columns: Metric, Strategy, SPY B&H, 60/40,
    Equal-Weight), so a +0.00% elsewhere (e.g. Max Drawdown) cannot satisfy it."""
    header = _table_row_cells(raw, "Metric")
    assert header[:3] == ["Metric", "Strategy", "SPY B&H"], header
    total = _table_row_cells(raw, "Total Return")
    assert " ".join(total[:3]) == f"Total Return {strategy} {spy}", total


def test_compare_does_not_replace_empty_spy_with_primary(monkeypatch, capsys):
    primary = _bars([100, 110])
    primary.index = pd.date_range("2024-01-01", periods=2, freq="D")
    empty_spy = pd.DataFrame(
        columns=["open", "high", "low", "close", "volume"],
        index=pd.DatetimeIndex([]),
        dtype=float,
    )
    order = {
        "symbol": "EMPTY-SPY",
        "side": "buy",
        "qty": 3.0,
        "limit_price": 100.0,
        "decision_date": primary.index[-1],
    }
    orchestrator, calls = _run_compare(
        monkeypatch, {"AAA": primary, "SPY": empty_spy}, _result([order])
    )
    orchestrator.run_compare()

    raw = capsys.readouterr().out
    output = " ".join(raw.split())
    assert calls == ["AAA", "SPY"]
    # Strategy +5.00% (fixture total_return 0.05); SPY B&H +0.00% because the
    # empty SPY frame is kept, not replaced by AAA (which would show +10.00%).
    _assert_compare_total_return(raw, strategy="+5.00%", spy="+0.00%")
    assert "BUY 3 EMPTY-SPY" in output and "NOT executed" in output
