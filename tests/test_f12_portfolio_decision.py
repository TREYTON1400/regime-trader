"""
tests/test_f12_portfolio_decision.py -- F12 slice S1 pure decision core.

Offline and deterministic: the module under test performs no I/O, and these
tests build every input in memory (the shipped config/settings.yaml is read
only to pin the selected policy values). Expected numbers come from the
reviewed F12 contract chain (v3 -> v7) and its worked examples; each
distinguishing case is paired with a positive control so that a pass cannot
come from an unrelated refusal.

These are behavioral unit tests of S1 arithmetic only. They are not evidence
of production integration: S1 has no caller.
"""
import ast
import copy
import dataclasses
import pathlib
from dataclasses import replace
from decimal import Decimal as D

import pytest
import yaml

import core.portfolio_decision as pd
from core.portfolio_decision import (
    ActivationEvidence,
    AllocationPolicy,
    BaselineClass,
    BudgetHold,
    BudgetStatus,
    DecisionInputError,
    MemberState,
    OrderSide,
    OrderState,
    PortfolioAction,
    PortfolioSnapshot,
    QuantityRule,
    SymbolPosition,
    TERMINAL_DEAD_STATUSES,
    Tier,
    TrackedOrder,
    UnpriceableCommitment,
    budget_status,
    buy_consumed_notional,
    cash_headroom,
    decide_buy,
    decide_reduction,
    held_bounds,
    notional_regression,
    order_resolved_for_portfolio,
    projected_gross,
    rebased_cash_baseline,
    slots_used,
    symbol_commitments,
    symbol_reconciles,
    target_weights,
    to_decimal,
)

REPO = pathlib.Path(__file__).resolve().parents[1]
E = D(100000)
ALL = ActivationEvidence(inventory_complete=True, restart_inclusion_proven=True,
                         external_activity_controlled=True, reductions_enabled=True)
BUY_ONLY = ActivationEvidence(inventory_complete=True, restart_inclusion_proven=True,
                              external_activity_controlled=True, reductions_enabled=False)


@pytest.fixture(scope="module")
def shipped_config():
    with open(REPO / "config" / "settings.yaml") as fh:
        return yaml.safe_load(fh)


@pytest.fixture(scope="module")
def policy(shipped_config):
    return AllocationPolicy.from_config(shipped_config)


def pos(sym, h0, hc=None, mark=100, orders=()):
    return SymbolPosition(sym, D(h0), D(h0 if hc is None else hc), D(mark), tuple(orders))


def order(oid, side, state, filled, rem, cls=BaselineClass.P, base=0, limit=100,
          avg=None, budget=None):
    return TrackedOrder(oid, side, cls, state, D(filled), D(rem), D(base),
                        None if limit is None else D(limit),
                        None if avg is None else D(avg), budget)


def snap(positions, cash=E, cash0=None, budgets=(), evidence=ALL, equity=E):
    return PortfolioSnapshot(D(equity), D(cash), D(cash if cash0 is None else cash0),
                             tuple(positions), tuple(budgets), evidence)


def buy(policy, s, sym, t="0.06", atr=2, limit="100.05", cb=1, rule=QuantityRule()):
    return decide_buy(policy, s, sym, D(t), D(atr), D(limit), D(cb), rule)


# ===========================================================================
# 1. Policy mapping and targets
# ===========================================================================

class TestPolicy:

    def test_shipped_config_maps_to_selected_policy(self, policy):
        assert (policy.low_allocation, policy.mid_allocation, policy.high_allocation) == \
            (D("0.85"), D("0.60"), D("0.40"))
        assert policy.uncertainty_mult == D("0.50")
        assert policy.crypto_allocation_scale == D("0.5")
        assert policy.rebalance_threshold == D("0.03")
        assert policy.max_risk_per_trade == D("0.01")
        assert policy.max_exposure == D("0.80")
        assert policy.max_concurrent == 5
        assert policy.min_position_dollars == D(100)
        assert policy.gap_adjustment == D("0.4")
        assert policy.position_cap(1) == D("0.06")

    def test_strategy_leverage_other_than_one_is_refused(self, shipped_config):
        cfg = copy.deepcopy(shipped_config)
        cfg["strategy"]["low_vol_leverage"] = 1.25
        with pytest.raises(DecisionInputError, match="low_vol_leverage"):
            AllocationPolicy.from_config(cfg)

    def test_missing_config_key_is_refused_not_defaulted(self, shipped_config):
        cfg = copy.deepcopy(shipped_config)
        del cfg["risk"]["max_exposure"]
        with pytest.raises(DecisionInputError, match="risk.max_exposure"):
            AllocationPolicy.from_config(cfg)

    @pytest.mark.parametrize("tier,uncertain,raw", [
        (Tier.LOW, False, D("0.085")), (Tier.MID, False, D("0.06")),
        (Tier.HIGH, False, D("0.04")), (None, False, D("0.04")),
        (Tier.LOW, True, D("0.0425")),
    ])
    def test_equity_targets_are_tier_over_n_capped(self, policy, tier, uncertain, raw):
        syms = [f"S{i:02d}" for i in range(1, 11)]
        t = target_weights(policy, tier, uncertain, syms, [], 1)
        assert all(v == min(raw, D("0.06")) for v in t.values())

    def test_crypto_target_and_breaker_multiplier(self, policy):
        eq = [f"S{i:02d}" for i in range(1, 11)]
        t = target_weights(policy, Tier.HIGH, False, eq, ["BTC/USD", "ETH/USD", "SOL/USD"], 1)
        assert t["BTC/USD"] == min(D("0.40") * D("0.5") / 3, D("0.06"))
        half = target_weights(policy, Tier.LOW, False, eq, [], D("0.5"))
        assert half["S01"] == D("0.03")
        assert target_weights(policy, Tier.LOW, False, eq, [], 0)["S01"] == 0

    def test_duplicate_universe_symbol_refused(self, policy):
        with pytest.raises(DecisionInputError):
            target_weights(policy, Tier.LOW, False, ["SPY", "SPY"], [], 1)


# ===========================================================================
# 2. BUY admission and repeated cycles (EX1)
# ===========================================================================

def flat10():
    return [pos(f"S{i:02d}", 0) for i in range(1, 11)]


def budget(bid, sym, q=60, n="6003.00", status=BudgetStatus.ACTIVE, side=OrderSide.BUY,
           members=None):
    args = (bid, sym, side, D(q), status, D(n) if side is OrderSide.BUY else D(0))
    if members is None:
        return BudgetHold(*args)
    return BudgetHold(*args, members=tuple(pd.BudgetMember(oid, st) for oid, st in members))


class TestBuyCycle:

    def test_flat_start_buys_target_gap(self, policy):
        d = buy(policy, snap(flat10()), "S01")
        assert d.action is PortfolioAction.BUY and d.quantity == 60

    def test_sixth_new_position_refused_by_cumulative_slots(self, policy):
        bs = [budget(f"T{i}", f"S{i:02d}") for i in range(1, 6)]
        d = buy(policy, snap(flat10(), budgets=bs), "S06")
        assert d.action is PortfolioAction.REFUSE and d.reason == "max_concurrent"

    def test_positive_control_fifth_slot_still_admits(self, policy):
        bs = [budget(f"T{i}", f"S{i:02d}") for i in range(1, 5)]
        d = buy(policy, snap(flat10(), budgets=bs), "S06")
        assert d.action is PortfolioAction.BUY and d.quantity == 60

    def test_repeated_cycle_does_not_rebuy_against_active_budget(self, policy):
        bs = [budget("T1", "S01")]
        d = buy(policy, snap(flat10(), budgets=bs), "S01")
        assert d.action is PortfolioAction.NONE

    def test_near_target_within_threshold_and_beyond(self, policy):
        near = buy(policy, snap([pos("S01", 55)] + flat10()[1:], cash=D(94500)), "S01")
        assert near.action is PortfolioAction.NONE
        far = buy(policy, snap([pos("S01", 25)] + flat10()[1:], cash=D(97500)), "S01")
        assert far.action is PortfolioAction.BUY and far.quantity == 35

    def test_high_tier_target(self, policy):
        d = buy(policy, snap(flat10()), "S01", t="0.04")
        assert d.quantity == 40


# ===========================================================================
# 3. Confirmed-but-unreconciled fills and delayed snapshots (DF1 / v5 A)
# ===========================================================================

def inherited(extra):
    base = [pos("I1", 300), pos("I2", 200), pos("I3", 200)]
    return base + extra


class TestFillCarry:

    def test_post_baseline_partial_fill_with_lagging_holdings(self, policy):
        a = pos("A", 0, 0, orders=[order("a1", OrderSide.BUY, OrderState.OPEN, 30, 30,
                                         avg=100)])
        s = snap(inherited([a, pos("B", 0)]), cash=D(30000))
        assert projected_gross(s) == D(76000)
        assert cash_headroom(s) == D(24000)
        d = buy(policy, s, "B", limit="100")
        assert d.action is PortfolioAction.BUY and d.quantity == 40
        assert d.binding == "exposure"

    def test_positive_control_holdings_already_reflect_fill(self, policy):
        a = pos("A", 0, 30, orders=[order("a1", OrderSide.BUY, OrderState.OPEN, 30, 30,
                                          avg=100)])
        s = snap(inherited([a, pos("B", 0)]), cash=D(30000))
        assert projected_gross(s) == D(76000)
        assert buy(policy, s, "B", limit="100").quantity == 40

    def test_changing_average_uses_cumulative_notional(self, policy):
        x = pos("X", 0, 0, orders=[order("x1", OrderSide.BUY, OrderState.RESOLVED, 20, 0,
                                         limit=125, avg=110)])
        s = snap([x, pos("Y", 0)], cash=D(8000))
        assert cash_headroom(s) == D(5800)
        d = buy(policy, s, "Y")
        assert d.action is PortfolioAction.BUY and d.quantity == 57 and d.binding == "cash"

    def test_positive_control_single_price_fills(self, policy):
        x = pos("X", 0, 0, orders=[order("x1", OrderSide.BUY, OrderState.RESOLVED, 20, 0,
                                         limit=125, avg=100)])
        assert cash_headroom(snap([x], cash=D(8000))) == D(6000)

    def test_zero_average_falls_back_to_limit_bound(self):
        o = order("x", OrderSide.BUY, OrderState.OPEN, 20, 0, limit=125, avg=0)
        assert buy_consumed_notional(o) == D(2500)
        valid = order("y", OrderSide.BUY, OrderState.OPEN, 20, 0, limit=125, avg=110)
        assert buy_consumed_notional(valid) == D(2200)

    def test_unpriceable_open_buy_refuses_new_buys(self, policy):
        x = pos("X", 0, 0, orders=[order("x", OrderSide.BUY, OrderState.OPEN, 0, 5,
                                         limit=None)])
        d = buy(policy, snap([x, pos("Y", 0)]), "Y")
        assert d.action is PortfolioAction.REFUSE and d.reason == "O9_unpriceable_buy_present"
        with pytest.raises(UnpriceableCommitment):
            cash_headroom(snap([x]))

    def test_unpriceable_buy_does_not_block_reduction_on_other_symbol(self, policy):
        x = pos("X", 0, 0, orders=[order("x", OrderSide.BUY, OrderState.OPEN, 0, 5,
                                         limit=None)])
        d = decide_reduction(policy, snap([x, pos("R", 150)]), "R", D("0.06"))
        assert d.action is PortfolioAction.SELL and d.quantity == 90


# ===========================================================================
# 4. Class U (v6 4.1)
# ===========================================================================

class TestClassU:

    @pytest.mark.parametrize("h0,hc,hhi,hlo,qty", [
        (0, 30, 30, 0, 40),     # B-1: fills cannot be in H0
        (0, 0, 30, 0, 40),      # B-2: holdings lag
        (30, 30, 60, 30, 10),   # B-3: fills may be in H0 -> conservative double reservation
    ])
    def test_example_b(self, policy, h0, hc, hhi, hlo, qty):
        a = pos("A", h0, hc, orders=[order("u", OrderSide.BUY, OrderState.OPEN, 30, 30,
                                           cls=BaselineClass.U, base=30, avg=100)])
        b = held_bounds(a)
        assert (b.upper, b.lower) == (D(hhi), D(hlo))
        s = snap(inherited([a, pos("B", 0)]), cash=D(50000))
        assert buy(policy, s, "B", limit="100").quantity == qty

    def test_later_fills_b4(self):
        a = pos("A", 0, 30, orders=[order("u", OrderSide.BUY, OrderState.OPEN, 50, 10,
                                          cls=BaselineClass.U, base=30)])
        b = held_bounds(a)
        assert (b.upper, b.lower) == (D(50), D(20))

    def test_sell_class_u_available(self):
        r = pos("R", 100, 100, orders=[order("u", OrderSide.SELL, OrderState.OPEN, 20, 20,
                                             cls=BaselineClass.U, base=20)])
        b = held_bounds(r)
        assert (b.upper, b.lower) == (D(100), D(80))

    def test_positive_control_class_p_same_numbers_allows_reduction_bound(self):
        a = pos("A", 0, 30, orders=[order("p", OrderSide.BUY, OrderState.OPEN, 30, 30)])
        b = held_bounds(a)
        assert (b.upper, b.lower) == (D(30), D(30))

    def test_class_u_with_baseline_fill_never_reconciles(self):
        for hc in (60, 90):
            a = pos("A", 30, hc, orders=[order("u", OrderSide.BUY, OrderState.RESOLVED, 60, 0,
                                               cls=BaselineClass.U, base=30, avg=100)])
            assert symbol_reconciles(a) is False


# ===========================================================================
# 5. Reductions and pending SELLs (B1, EX3, M17')
# ===========================================================================

def sell_open(oid, rem, filled=0):
    return order(oid, OrderSide.SELL, OrderState.OPEN, filled, rem)


class TestReductions:

    def test_partial_pending_beyond_threshold(self, policy):            # B1-viii
        d = decide_reduction(policy, snap([pos("R", 150, orders=[sell_open("s", 30)])]),
                             "R", D("0.06"))
        assert d.action is PortfolioAction.SELL and d.quantity == 60 and not d.full_close_order

    def test_pending_already_sufficient(self, policy):                   # B1-ix
        d = decide_reduction(policy, snap([pos("R", 150, orders=[sell_open("s", 90)])]),
                             "R", D("0.06"))
        assert d.action is PortfolioAction.NONE

    def test_positive_control_no_pending(self, policy):                  # B1-x
        d = decide_reduction(policy, snap([pos("R", 150)]), "R", D("0.06"))
        assert d.action is PortfolioAction.SELL and d.quantity == 90

    def test_remainder_not_original_quantity_m17(self, policy):
        r = pos("R", 200, 150, orders=[sell_open("s", 30, filled=50)])
        d = decide_reduction(policy, snap([r]), "R", D("0.06"))
        assert d.action is PortfolioAction.SELL and d.quantity == 60

    def test_over_entry_limits_reduction_proceeds_buy_refused(self, policy):   # EX3
        ps = [pos(f"S{i:02d}", 120) for i in range(1, 6)] + \
             [pos(f"S{i:02d}", 80) for i in range(6, 9)] + [pos("S09", 0)]
        s = snap(ps, cash=D(16000))
        assert projected_gross(s) == D(84000) and slots_used(s) == 8
        r = decide_reduction(policy, s, "S01", D("0.06"))
        assert r.action is PortfolioAction.SELL and r.quantity == 60
        assert buy(policy, s, "S09").action is PortfolioAction.REFUSE

    def test_outstanding_buy_blocks_reduction(self, policy):
        r = pos("R", 150, orders=[order("b", OrderSide.BUY, OrderState.OPEN, 0, 10)])
        assert decide_reduction(policy, snap([r]), "R", D("0.06")).action is PortfolioAction.NONE

    def test_outstanding_sell_blocks_buy(self, policy):
        r = pos("R", 10, orders=[sell_open("s", 5)])
        d = buy(policy, snap([r]), "R")
        assert d.action is PortfolioAction.REFUSE and "sell_outstanding" in d.reason

    def test_disappearing_sell_assumed_filled_for_lower_bound(self, policy):
        absent = pos("R", 100, orders=[order("s", OrderSide.SELL, OrderState.ABSENT_UNRESOLVED,
                                             0, 40)])
        listed = pos("R", 100, orders=[sell_open("s", 40)])
        assert held_bounds(absent).lower == D(60)
        c_abs = symbol_commitments(snap([absent]), "R")
        c_lst = symbol_commitments(snap([listed]), "R")
        assert c_abs.lower_held - c_abs.open_sell == D(60)
        assert c_lst.lower_held - c_lst.open_sell == D(60)

    def test_zero_target_full_close_and_dust(self, policy):
        z = decide_reduction(policy, snap([pos("R", 50, orders=[sell_open("s", 20)])]),
                             "R", D(0))
        assert z.action is PortfolioAction.SELL and z.quantity == 30 and z.full_close_order
        dust = pos("C", D("0.005"), mark=60000)
        d = decide_reduction(policy, snap([dust]), "C", D(0),
                             QuantityRule(D("0.001"), D("0.01")))
        assert d.action is PortfolioAction.NONE and d.reason == "zero_target_residual"

    def test_inconsistent_pending_sells_refused(self, policy):
        r = pos("R", 10, orders=[sell_open("s", 20)])
        d = decide_reduction(policy, snap([r]), "R", D("0.06"))
        assert d.action is PortfolioAction.REFUSE and d.reason.startswith("inconsistent_state")


# ===========================================================================
# 6. Budgets, ledger coverage (AC20) and lifecycle
# ===========================================================================

class TestBudgets:

    def test_ledger_order_absent_from_both_reads_still_counted(self, policy):
        s = snap(inherited([pos("S", 0), pos("C", 0)]), cash=D(30000),
                 budgets=[budget("TB", "S")])
        assert projected_gross(s) == D(76000)
        assert cash_headroom(s) == D("23997.00")
        assert buy(policy, s, "C", limit="100").quantity == 40

    def test_conservative_double_count_before_result_applied(self, policy):
        s = snap(inherited([pos("S", 0, 60), pos("C", 0)]), cash=D(30000),
                 budgets=[budget("TB", "S")])
        assert projected_gross(s) == D(82000)
        d = buy(policy, s, "C", limit="100")
        assert d.action is PortfolioAction.REFUSE and d.binding == "exposure"

    def test_positive_control_result_applied_fill_carried(self, policy):
        member = order("m", OrderSide.BUY, OrderState.RESOLVED, 60, 0, limit="100.05",
                       avg="100.05", budget="TB")
        s = snap(inherited([pos("S", 0, 60, orders=[member]), pos("C", 0)]), cash=D(30000),
                 budgets=[budget("TB", "S", status=BudgetStatus.RELEASED,
                                 members=[("m", MemberState.TERMINAL_PROVEN)])])
        assert projected_gross(s) == D(76000)
        assert cash_headroom(s) == D("23997.00")
        assert buy(policy, s, "C", limit="100").quantity == 40

    def test_uncertain_budget_holds_full_reservation(self):
        member = order("m", OrderSide.BUY, OrderState.OPEN, 20, 40, limit="100.05",
                       avg="100.05", budget="TB")
        active = snap([pos("S", 0, 0, orders=[member])],
                      budgets=[budget("TB", "S", status=BudgetStatus.ACTIVE)])
        uncertain = snap([pos("S", 0, 0, orders=[member])],
                         budgets=[budget("TB", "S", status=BudgetStatus.UNCERTAIN)])
        assert symbol_commitments(active, "S").open_buy == D(40)
        assert symbol_commitments(uncertain, "S").open_buy == D(60)
        assert cash_headroom(active) == E - D("6003.00")
        assert cash_headroom(uncertain) == E - D("2001.00") - D("6003.00")

    @pytest.mark.parametrize("states,expected", [
        ([MemberState.TERMINAL_PROVEN], BudgetStatus.RELEASED),
        ([MemberState.TERMINAL_PROVEN, MemberState.TERMINAL_PROVEN], BudgetStatus.RELEASED),
        ([MemberState.TERMINAL_PROVEN, MemberState.PREPARED], BudgetStatus.ACTIVE),
        ([MemberState.CANCEL_REQUESTED], BudgetStatus.ACTIVE),
        ([MemberState.PARTIAL], BudgetStatus.ACTIVE),
        ([MemberState.NO_SEND_PROVEN], BudgetStatus.RELEASED),
        ([MemberState.REJECTED], BudgetStatus.RELEASED),
        ([MemberState.TERMINAL_PROVEN, MemberState.UNCERTAIN], BudgetStatus.UNCERTAIN),
    ])
    def test_budget_status_table(self, states, expected):
        assert budget_status(states) is expected

    def test_budget_fills_exceeding_reservation_refused(self):
        member = order("m", OrderSide.BUY, OrderState.OPEN, 70, 0, budget="TB")
        s = snap([pos("S", 0, orders=[member])], budgets=[budget("TB", "S")])
        with pytest.raises(DecisionInputError):
            symbol_commitments(s, "S")


# ===========================================================================
# 7. Resolution, reconciliation, cash rebase, notional regression
# ===========================================================================

class TestResolution:

    def test_dead_status_set_matches_executor(self):
        from core.order_executor import _TERMINAL_DEAD_STATUSES
        assert TERMINAL_DEAD_STATUSES == frozenset(_TERMINAL_DEAD_STATUSES)

    @pytest.mark.parametrize("status,qty,f,avg,succ,expected", [
        ("filled", 60, 60, "100.05", False, True),
        ("filled", 60, 50, "100.05", False, False),
        ("filled", 60, 60, 0, False, False),
        ("filled", 60, 60, None, False, False),
        ("canceled", 60, 50, None, False, True),
        ("partially_filled", 60, 50, "100", False, False),
        ("replaced", 60, 20, "100", False, False),
        ("replaced", 60, 20, "100", True, True),
        ("pending_cancel", 60, 0, None, False, False),
    ])
    def test_portfolio_resolution(self, status, qty, f, avg, succ, expected):
        assert order_resolved_for_portfolio(status, qty, f, avg, succ) is expected

    def test_full_fill_with_lag_then_reconciliation(self):
        member = order("m", OrderSide.BUY, OrderState.RESOLVED, 60, 0, limit="100.05",
                       avg="100.05")
        assert symbol_reconciles(pos("A", 0, 30, orders=[member])) is False
        assert symbol_reconciles(pos("A", 0, 60, orders=[member])) is True
        open_member = order("m", OrderSide.BUY, OrderState.OPEN, 60, 0)
        assert symbol_reconciles(pos("A", 0, 60, orders=[open_member])) is False
        assert rebased_cash_baseline(D(30000), D("23997.00"), D(0), True, D(30000)) == \
            D("23997.00")
        assert rebased_cash_baseline(D(30000), D("23997.00"), D(0), False, D(30000)) == \
            D(30000)

    def test_notional_regression(self):
        assert notional_regression((20, None), (20, "110")) is False
        assert notional_regression((20, "110"), (20, "109")) is True
        assert notional_regression((20, "110"), (18, "110")) is True
        assert notional_regression((10, "100"), (20, "110")) is False


# ===========================================================================
# 7a. Review blocker B1: fallback cash is retained until resolution (v6 4.3)
# ===========================================================================

def _fallback_sequence():
    """Unresolved non-budget BUY on X: 20 of 100 filled at a $125 limit, the
    average first reported as missing (fallback 20 x 125 = 2500), then a
    lower valid cumulative average of 110 (20 x 110 = 2200) while the order
    is still OPEN. The second observation is the first one carried forward."""
    first = order("x1", OrderSide.BUY, OrderState.OPEN, 20, 80, limit=125, avg=None)
    later = dataclasses.replace(first, avg_fill_price=D(110))
    return first, later


def _x_y(o, cash):
    return snap([pos("X", 0, 0, orders=[o]), pos("Y", 0)], cash=cash)


class TestB1FallbackRetention:
    CASH = D(12550)          # CH = 12550 - 2500 consumed - 80 x 125 open = 50 < $100

    def test_lower_valid_average_does_not_release_cash_while_unresolved(self):
        first, later = _fallback_sequence()
        assert buy_consumed_notional(first) == D(2500)
        assert cash_headroom(_x_y(first, self.CASH)) == D(50)
        # Original defect: 2200 consumed -> headroom 350 (300 released early).
        assert buy_consumed_notional(later) == D(2500)
        assert cash_headroom(_x_y(later, self.CASH)) == D(50)

    def test_lower_valid_average_does_not_admit_a_buy_while_unresolved(self, policy):
        first, later = _fallback_sequence()
        for o in (first, later):
            d = buy(policy, _x_y(o, self.CASH), "Y")
            assert d.action is PortfolioAction.REFUSE
            assert d.reason == "cash_headroom_below_minimum"

    def test_positive_control_valid_average_without_prior_fallback(self, policy):
        fresh = order("x1", OrderSide.BUY, OrderState.OPEN, 20, 80, limit=125, avg=110)
        assert cash_headroom(_x_y(fresh, self.CASH)) == D(350)
        d = buy(policy, _x_y(fresh, self.CASH), "Y")
        assert d.action is PortfolioAction.BUY and d.binding == "cash" and d.quantity == 3

    def test_fallback_to_first_valid_is_not_a_regression(self):
        assert notional_regression((20, None), (20, "110")) is False
        assert notional_regression((20, "0"), (20, "110")) is False

    def test_retention_across_observation_sequence(self):
        first, later = _fallback_sequence()
        more = dataclasses.replace(later, filled_qty=D(40), remaining_qty=D(60),
                                   avg_fill_price=D(112))
        assert buy_consumed_notional(more) == D(4480)       # valid bound now above 2500
        placeholder = dataclasses.replace(more, avg_fill_price=D(0))
        assert buy_consumed_notional(placeholder) == D(5000)  # 40 x 125 fallback
        valid_again = dataclasses.replace(placeholder, avg_fill_price=D(111))
        assert buy_consumed_notional(valid_again) == D(5000)  # still retained
        absent = dataclasses.replace(later, state=OrderState.ABSENT_UNRESOLVED)
        assert buy_consumed_notional(absent) == D(12500)    # (20 + 80) x 125

    def test_resolution_releases_to_final_valid_notional_then_rebase(self):
        _, later = _fallback_sequence()
        resolved = dataclasses.replace(later, state=OrderState.RESOLVED,
                                       remaining_qty=D(0))
        assert order_resolved_for_portfolio("canceled", 100, 20, "110") is True
        assert buy_consumed_notional(resolved) == D(2200)
        s = _x_y(resolved, self.CASH)
        assert cash_headroom(s) == self.CASH - D(2200)      # retained 300 + open 10000 freed
        # The 20-share fill is still carried until symbol reconciliation.
        assert held_bounds(s.position("X")) == pd.HeldBounds(D(20), D(0))
        assert symbol_reconciles(s.position("X")) is False
        reconciled = pos("X", 0, 20, orders=[resolved])
        assert symbol_reconciles(reconciled) is True
        assert rebased_cash_baseline(self.CASH - D(2200), self.CASH - D(2200), D(0), True,
                                     self.CASH) == self.CASH - D(2200)

    def test_resolution_without_valid_average_keeps_retained_bound(self):
        _, later = _fallback_sequence()
        resolved = dataclasses.replace(later, state=OrderState.RESOLVED,
                                       remaining_qty=D(0), avg_fill_price=None)
        assert buy_consumed_notional(resolved) == D(2500)

    def test_retained_notional_input_validation(self):
        with pytest.raises(DecisionInputError):
            TrackedOrder("s", OrderSide.SELL, BaselineClass.P, OrderState.OPEN, D(1), D(1),
                         D(0), D(100), None, None, D(5))
        with pytest.raises(DecisionInputError):
            TrackedOrder("b", OrderSide.BUY, BaselineClass.P, OrderState.OPEN, D(1), D(1),
                         D(0), D(100), None, None, D(-1))


# ===========================================================================
# 7b. Review blocker B2: RELEASED budgets must be lifecycle-consistent (v4 4.8)
# ===========================================================================

class TestB2BudgetLifecycleConsistency:

    def _snap(self, orders, b, extra=()):
        return snap([pos(b.symbol, 100 if b.side is OrderSide.SELL else 0, orders=orders),
                     pos("C", 0)] + list(extra), budgets=[b])

    @pytest.mark.parametrize("side,orders,bad", [
        (OrderSide.BUY, [("e", OrderState.OPEN, 0, 60)], "e"),
        (OrderSide.SELL, [("e", OrderState.OPEN, 0, 60)], "e"),
        (OrderSide.BUY, [("e", OrderState.OPEN, 30, 30)], "e"),               # partial fill
        (OrderSide.BUY, [("e", OrderState.RESOLVED, 20, 0),
                         ("r", OrderState.OPEN, 0, 40)], "r"),                # retry linked
        (OrderSide.BUY, [("e", OrderState.ABSENT_UNRESOLVED, 0, 60)], "e"),
    ], ids=["open-buy", "open-sell", "partial", "retry-open", "absent"])
    def test_released_budget_with_unresolved_member_refused(self, side, orders, bad):
        tracked = [order(oid, side, st, f, r, limit="100.05", avg=None, budget="TB")
                   for oid, st, f, r in orders]
        b = budget("TB", "S", side=side, status=BudgetStatus.RELEASED)
        with pytest.raises(DecisionInputError, match=f"unresolved linked order {bad}$"):
            self._snap(tracked, b)

    def test_unresolved_member_keeps_commitment_under_active_status(self, policy):
        # Positive control for the cases above: the honest ACTIVE status keeps
        # the open BUY counted and blocks a same-symbol BUY.
        e = order("e", OrderSide.BUY, OrderState.OPEN, 0, 60, limit="100.05", budget="TB")
        s = self._snap([e], budget("TB", "S"))
        assert symbol_commitments(s, "S").open_buy == D(60)
        assert buy(policy, s, "S").action is PortfolioAction.NONE

    def test_released_budget_must_declare_members(self):
        e = order("e", OrderSide.BUY, OrderState.RESOLVED, 60, 0, avg="100.05", budget="TB")
        with pytest.raises(DecisionInputError, match="complete member set"):
            self._snap([e], budget("TB", "S", status=BudgetStatus.RELEASED))

    @pytest.mark.parametrize("status,states", [
        (BudgetStatus.RELEASED, [MemberState.PARTIAL]),
        (BudgetStatus.RELEASED, [MemberState.TERMINAL_PROVEN, MemberState.PREPARED]),
        (BudgetStatus.ACTIVE, [MemberState.TERMINAL_PROVEN, MemberState.UNCERTAIN]),
        (BudgetStatus.RELEASED, [MemberState.UNCERTAIN]),
    ])
    def test_status_contradicting_members_refused(self, status, states):
        with pytest.raises(DecisionInputError, match="contradicts its members"):
            budget("TB", "S", status=status,
                   members=[(f"m{i}", st) for i, st in enumerate(states)])

    @pytest.mark.parametrize("status,states", [
        (BudgetStatus.ACTIVE, [MemberState.TERMINAL_PROVEN]),      # L5 before L6/L10
        (BudgetStatus.UNCERTAIN, [MemberState.PARTIAL]),
        (BudgetStatus.RELEASED, [MemberState.TERMINAL_PROVEN, MemberState.REJECTED]),
    ])
    def test_positive_control_status_at_least_as_conservative(self, status, states):
        b = budget("TB", "S", status=status,
                   members=[(f"m{i}", st) for i, st in enumerate(states)])
        assert b.status is status

    def test_undeclared_linked_retry_refused(self):
        e = order("e", OrderSide.BUY, OrderState.RESOLVED, 20, 0, avg="100", budget="TB")
        r = order("r", OrderSide.BUY, OrderState.RESOLVED, 40, 0, avg="100", budget="TB")
        b = budget("TB", "S", status=BudgetStatus.RELEASED,
                   members=[("e", MemberState.TERMINAL_PROVEN)])
        with pytest.raises(DecisionInputError, match="not declared as a member"):
            self._snap([e, r], b)

    def test_sent_member_missing_from_tracked_orders_refused(self):
        b = budget("TB", "S", status=BudgetStatus.RELEASED,
                   members=[("e", MemberState.TERMINAL_PROVEN)])
        with pytest.raises(DecisionInputError, match="not tracked"):
            self._snap([], b)

    def test_terminal_proven_member_with_live_order_refused(self):
        e = order("e", OrderSide.BUY, OrderState.OPEN, 20, 40, budget="TB")
        b = budget("TB", "S", members=[("e", MemberState.TERMINAL_PROVEN),
                                       ("r", MemberState.PREPARED)])
        with pytest.raises(DecisionInputError, match="terminal-proven"):
            self._snap([e], b)

    def test_no_send_member_with_filled_order_refused(self):
        e = order("e", OrderSide.BUY, OrderState.RESOLVED, 20, 0, avg="100", budget="TB")
        r = order("r", OrderSide.BUY, OrderState.RESOLVED, 5, 0, avg="100", budget="TB")
        b = budget("TB", "S", status=BudgetStatus.RELEASED,
                   members=[("e", MemberState.TERMINAL_PROVEN),
                            ("r", MemberState.NO_SEND_PROVEN)])
        with pytest.raises(DecisionInputError, match="no_send_proven"):
            self._snap([e, r], b)

    def test_member_in_two_budgets_refused(self):
        e = order("e", OrderSide.BUY, OrderState.RESOLVED, 20, 0, avg="100", budget="T1")
        b1 = budget("T1", "S", status=BudgetStatus.RELEASED,
                    members=[("e", MemberState.TERMINAL_PROVEN)])
        b2 = budget("T2", "C", members=[("e", MemberState.PREPARED)])
        with pytest.raises(DecisionInputError, match="two budgets"):
            snap([pos("S", 0, orders=[e]), pos("C", 0)], budgets=[b1, b2])

    def test_positive_control_completed_partial_lifecycle_keeps_fill_carry(self):
        # Entry canceled after 20 of 60 (terminal-proven), retry proven not sent:
        # the budget releases its unused 40 shares / cash, the 20-share fill
        # stays carried until symbol reconciliation.
        e = order("e", OrderSide.BUY, OrderState.RESOLVED, 20, 0, limit="100.05",
                  avg="100", budget="TB")
        b = budget("TB", "S", status=BudgetStatus.RELEASED,
                   members=[("e", MemberState.TERMINAL_PROVEN),
                            ("r", MemberState.NO_SEND_PROVEN)])
        s = self._snap([e], b)
        c = symbol_commitments(s, "S")
        assert (c.upper_held, c.lower_held, c.open_buy) == (D(20), D(0), D(0))
        assert cash_headroom(s) == E - D(2000)
        assert slots_used(s) == 1
        assert symbol_reconciles(s.position("S")) is False
        assert symbol_reconciles(pos("S", 0, 20, orders=[e])) is True

    def test_positive_control_completed_retry_lifecycle(self):
        e = order("e", OrderSide.BUY, OrderState.RESOLVED, 20, 0, avg="100", budget="TB")
        r = order("r", OrderSide.BUY, OrderState.RESOLVED, 40, 0, avg="100", budget="TB")
        b = budget("TB", "S", status=BudgetStatus.RELEASED,
                   members=[("e", MemberState.TERMINAL_PROVEN),
                            ("r", MemberState.TERMINAL_PROVEN)])
        c = symbol_commitments(self._snap([e, r], b), "S")
        assert (c.upper_held, c.open_buy) == (D(60), D(0))

    def test_positive_control_declared_active_members_hold_remainder(self):
        e = order("e", OrderSide.BUY, OrderState.RESOLVED, 20, 0, avg="100", budget="TB")
        b = budget("TB", "S", members=[("e", MemberState.TERMINAL_PROVEN),
                                       ("r", MemberState.PREPARED)])
        c = symbol_commitments(self._snap([e], b), "S")
        assert (c.upper_held, c.open_buy) == (D(20), D(40))


# ===========================================================================
# 7c. Review blocker B3: fills validated before any resolution (v6 4.2)
# ===========================================================================

class TestB3ResolutionInputValidation:

    @pytest.mark.parametrize("status,qty,f,avg,succ", [
        ("canceled", 60, float("nan"), None, False),
        ("canceled", 60, -1, None, False),
        ("canceled", 60, None, None, False),
        ("canceled", 60, 70, None, False),
        ("canceled", 60, float("inf"), None, False),
        ("canceled", 0, 0, None, False),
        ("canceled", -5, 0, None, False),
        ("canceled", float("nan"), 0, None, False),
        ("canceled", 60, 30, float("nan"), False),
        ("canceled", 60, 30, -1, False),
        ("expired", 60, 61, None, False),
        ("rejected", 60, "x", None, False),
        ("replaced", 60, float("nan"), "100", True),
        ("replaced", 60, 70, "100", True),
        ("replaced", 60, -1, "100", True),
        ("replaced", 60, None, "100", True),
        ("replaced", 60, 20, "100", "yes"),
        ("filled", 60, 70, "100", False),
    ])
    def test_malformed_fill_fields_refused(self, status, qty, f, avg, succ):
        with pytest.raises(DecisionInputError):
            order_resolved_for_portfolio(status, qty, f, avg, succ)

    @pytest.mark.parametrize("status,qty,f,avg,succ,expected", [
        ("canceled", 60, 0, None, False, True),
        ("canceled", 60, 30, None, False, True),
        ("canceled", 60, 30, 0, False, True),
        ("canceled", 60, 30, "101", False, True),
        ("replaced", 60, 20, "100", True, True),
        ("replaced", 60, 20, None, True, True),
        ("replaced", 60, 20, "100", False, False),
        ("replaced", 60, 0, None, False, False),
    ])
    def test_valid_dead_and_replacement_cases(self, status, qty, f, avg, succ, expected):
        assert order_resolved_for_portfolio(status, qty, f, avg, succ) is expected

    def test_canceled_partial_fill_carry_remains_accounted(self):
        assert order_resolved_for_portfolio("canceled", 60, 30, None) is True
        o = order("c", OrderSide.BUY, OrderState.RESOLVED, 30, 0, limit=125, avg=None)
        s = snap([pos("A", 0, 0, orders=[o])])
        assert held_bounds(s.position("A")) == pd.HeldBounds(D(30), D(0))
        assert buy_consumed_notional(o) == D(3750)          # no valid average: limit bound
        assert cash_headroom(s) == E - D(3750)
        assert symbol_reconciles(s.position("A")) is False
        assert symbol_reconciles(pos("A", 0, 30, orders=[o])) is True


# ===========================================================================
# 8. Gates and invalid inputs
# ===========================================================================

class TestGatesAndValidation:

    def test_default_evidence_refuses_buys(self, policy):
        d = buy(policy, snap(flat10(), evidence=ActivationEvidence()), "S01")
        assert d.action is PortfolioAction.REFUSE
        assert "D2_inventory_unproven" in d.reason and "G_RESTART_unproven" in d.reason

    def test_positive_control_established_evidence_admits(self, policy):
        assert buy(policy, snap(flat10()), "S01").action is PortfolioAction.BUY

    def test_reductions_inactive_by_default(self, policy):
        d = decide_reduction(policy, snap([pos("R", 150)], evidence=BUY_ONLY), "R", D("0.06"))
        assert d.action is PortfolioAction.REFUSE and "O11" in d.reason

    @pytest.mark.parametrize("bad", [float("nan"), float("inf"), True, None, "x", -1])
    def test_non_finite_or_invalid_numbers_refused(self, bad):
        with pytest.raises(DecisionInputError):
            to_decimal(bad, "v", minimum=D(0))

    def test_invalid_orders_and_snapshots_refused(self):
        with pytest.raises(DecisionInputError):
            order("p", OrderSide.BUY, OrderState.OPEN, 30, 0, base=10)        # class P base
        with pytest.raises(DecisionInputError):
            order("r", OrderSide.BUY, OrderState.RESOLVED, 30, 5)             # resolved remainder
        with pytest.raises(DecisionInputError):
            pos("X", 0, mark=0)
        with pytest.raises(DecisionInputError):
            snap([pos("X", 0), pos("X", 0)])
        with pytest.raises(DecisionInputError):
            snap([pos("X", 0)], equity=0)
        with pytest.raises(DecisionInputError):
            snap([pos("X", 0)], budgets=[budget("T", "MISSING")])


# ===========================================================================
# 9. Module purity
# ===========================================================================

def test_module_imports_only_pure_standard_library():
    src = (REPO / "core" / "portfolio_decision.py").read_text()
    tree = ast.parse(src)
    allowed = {"__future__", "dataclasses", "decimal", "enum", "typing"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            assert {a.name.split(".")[0] for a in node.names} <= allowed
        elif isinstance(node, ast.ImportFrom):
            assert (node.module or "").split(".")[0] in allowed
    for forbidden in ("open(", "os.environ", "getenv", "socket", "requests", "load_dotenv"):
        assert forbidden not in src


# ===========================================================================
# 10. Independent lifecycle interactions (promoted verbatim from
#     F12-S1-independent-execution-20261201-01/independent-tests/
#     test_f12_s1_lifecycle_interactions.py, SHA-256 06f3ca9e...; its
#     imports are provided by this module)
# ===========================================================================

def _order(order_id, state, filled, remaining, average=None, limit="125",
           budget_id="trade"):
    return pd.TrackedOrder(
        order_id=order_id,
        side=pd.OrderSide.BUY,
        baseline_class=pd.BaselineClass.P,
        state=state,
        filled_qty=D(filled),
        remaining_qty=D(remaining),
        limit_price=None if limit is None else D(limit),
        avg_fill_price=None if average is None else D(average),
        budget_id=budget_id,
    )


def _budget(status, members):
    return pd.BudgetHold(
        budget_id="trade",
        symbol="X",
        side=pd.OrderSide.BUY,
        reserved_qty=D(60),
        reserved_notional=D(6003),
        status=status,
        members=tuple(pd.BudgetMember(order_id, state) for order_id, state in members),
    )


def _snapshot(orders, budget, current=0, cash=10000, cash_baseline=10000):
    position = pd.SymbolPosition(
        "X", D(0), D(current), D(100), tuple(orders)
    )
    return pd.PortfolioSnapshot(
        equity=D(100000),
        cash=D(cash),
        cash_baseline=D(cash_baseline),
        positions=(position,),
        budgets=(budget,),
        evidence=pd.ActivationEvidence(
            inventory_complete=True,
            restart_inclusion_proven=True,
            external_activity_controlled=True,
        ),
    )


def test_original_resolution_keeps_retry_hold_and_fill_carry_until_reconciliation():
    entry = _order("entry", pd.OrderState.OPEN, "20", "40", limit="125")
    active_before = _snapshot(
        (entry,),
        _budget(pd.BudgetStatus.ACTIVE, (
            ("entry", pd.MemberState.PARTIAL),
            ("retry", pd.MemberState.PREPARED),
        )),
    )
    assert pd.buy_consumed_notional(entry) == D(2500)
    assert pd.cash_headroom(active_before) == D(3997)
    assert pd.symbol_commitments(active_before, "X").open_buy == D(40)

    entry = replace(
        entry,
        state=pd.OrderState.RESOLVED,
        remaining_qty=D(0),
        avg_fill_price=D(100),
    )
    after_entry = _snapshot(
        (entry,),
        _budget(pd.BudgetStatus.ACTIVE, (
            ("entry", pd.MemberState.TERMINAL_PROVEN),
            ("retry", pd.MemberState.PREPARED),
        )),
    )
    assert pd.buy_consumed_notional(entry) == D(2000)
    assert pd.cash_headroom(after_entry) == D(3997)
    assert pd.symbol_commitments(after_entry, "X").open_buy == D(40)

    retry = _order("retry", pd.OrderState.OPEN, "0", "40", limit="100.05")
    retry_open = _snapshot(
        (entry, retry),
        _budget(pd.BudgetStatus.ACTIVE, (
            ("entry", pd.MemberState.TERMINAL_PROVEN),
            ("retry", pd.MemberState.ACCEPTED),
        )),
    )
    assert pd.symbol_commitments(retry_open, "X").open_buy == D(40)
    assert pd.cash_headroom(retry_open) == D(3997)

    retry = replace(
        retry,
        state=pd.OrderState.RESOLVED,
        filled_qty=D(40),
        remaining_qty=D(0),
        avg_fill_price=D(100),
    )
    released = _snapshot(
        (entry, retry),
        _budget(pd.BudgetStatus.RELEASED, (
            ("entry", pd.MemberState.TERMINAL_PROVEN),
            ("retry", pd.MemberState.TERMINAL_PROVEN),
        )),
        current=0,
    )
    commitments = pd.symbol_commitments(released, "X")
    assert (commitments.upper_held, commitments.lower_held, commitments.open_buy) == (
        D(60), D(0), D(0)
    )
    assert pd.cash_headroom(released) == D(4000)
    assert pd.slots_used(released) == 1
    assert not pd.symbol_reconciles(released.position("X"))

    reconciled = pd.SymbolPosition("X", D(0), D(60), D(100), (entry, retry))
    assert pd.symbol_reconciles(reconciled)
    rebased = pd.rebased_cash_baseline(D(4000), D(4000), D(0), True, D(10000))
    after_rebase = pd.PortfolioSnapshot(
        equity=D(100000),
        cash=D(4000),
        cash_baseline=rebased,
        positions=(pd.SymbolPosition("X", D(60), D(60), D(100)),),
    )
    assert rebased == D(4000)
    assert pd.cash_headroom(after_rebase) == D(4000)


def test_released_budget_cannot_discard_a_live_retry_member():
    entry = _order("entry", pd.OrderState.RESOLVED, "20", "0", average="100")
    retry = _order("retry", pd.OrderState.OPEN, "0", "40", limit="100.05")
    members = (
        ("entry", pd.MemberState.TERMINAL_PROVEN),
        ("retry", pd.MemberState.ACCEPTED),
    )
    active = _snapshot((entry, retry), _budget(pd.BudgetStatus.ACTIVE, members))
    assert pd.symbol_commitments(active, "X").open_buy == D(40)
    assert pd.cash_headroom(active) == D(3997)
    with pytest.raises(pd.DecisionInputError, match="contradicts its members"):
        _budget(pd.BudgetStatus.RELEASED, members)


def test_replaced_terminal_order_keeps_fill_carry_until_symbol_reconciliation():
    assert pd.order_resolved_for_portfolio("replaced", 60, 20, 100, True)
    old = _order(
        "old", pd.OrderState.RESOLVED, "20", "0", average="100", budget_id=None
    )
    snapshot = pd.PortfolioSnapshot(
        equity=D(100000),
        cash=D(10000),
        cash_baseline=D(10000),
        positions=(pd.SymbolPosition("X", D(0), D(0), D(100), (old,)),),
    )
    assert pd.held_bounds(snapshot.position("X")).upper == D(20)
    assert pd.buy_consumed_notional(old) == D(2000)
    assert pd.cash_headroom(snapshot) == D(8000)
    assert not pd.symbol_reconciles(snapshot.position("X"))
    assert pd.symbol_reconciles(
        pd.SymbolPosition("X", D(0), D(20), D(100), (old,))
    )
    with pytest.raises(pd.DecisionInputError, match="filled_qty exceeds qty"):
        pd.order_resolved_for_portfolio("replaced", 60, 61, 100, True)


def test_absent_local_buy_uses_full_upper_bound_and_occupies_a_slot():
    absent = _order(
        "absent", pd.OrderState.ABSENT_UNRESOLVED, "10", "5", limit="100",
        budget_id=None,
    )
    snapshot = pd.PortfolioSnapshot(
        equity=D(100000),
        cash=D(10000),
        cash_baseline=D(10000),
        positions=(pd.SymbolPosition("X", D(0), D(0), D(100), (absent,)),),
    )
    commitments = pd.symbol_commitments(snapshot, "X")
    assert (commitments.upper_held, commitments.lower_held, commitments.open_buy) == (
        D(15), D(0), D(0)
    )
    assert pd.slots_used(snapshot) == 1
    assert pd.cash_headroom(snapshot) == D(8500)


def test_cumulative_notional_can_increase_while_latest_average_decreases():
    assert pd.notional_regression((10, "110"), (20, "100")) is False


def test_buy_consumption_rounds_conservatively_up_to_a_cent():
    order = _order(
        "fractional-cent", pd.OrderState.OPEN, "1", "0", limit="100.001",
        budget_id=None,
    )
    assert pd.buy_consumed_notional(order) == D("100.01")


def test_accepted_budget_member_cannot_be_missing_from_tracked_orders():
    budget = _budget(pd.BudgetStatus.ACTIVE, (
        ("accepted-entry", pd.MemberState.ACCEPTED),
    ))
    with pytest.raises(pd.DecisionInputError, match="not tracked"):
        pd.PortfolioSnapshot(
            equity=D(100000),
            cash=D(10000),
            cash_baseline=D(10000),
            positions=(pd.SymbolPosition("X", D(0), D(0), D(100)),),
            budgets=(budget,),
        )


def test_quantity_rounding_never_exceeds_available_amount():
    assert pd.floor_increment(D("2.001"), D("1")) == D(2)


def test_class_u_sell_preserves_baseline_uncertainty_when_inventory_lags():
    class_u = pd.TrackedOrder(
        order_id="class-u",
        side=pd.OrderSide.SELL,
        baseline_class=pd.BaselineClass.U,
        state=pd.OrderState.OPEN,
        filled_qty=D(20),
        remaining_qty=D(20),
        baseline_fill=D(20),
    )
    class_p = pd.TrackedOrder(
        order_id="class-p",
        side=pd.OrderSide.SELL,
        baseline_class=pd.BaselineClass.P,
        state=pd.OrderState.OPEN,
        filled_qty=D(20),
        remaining_qty=D(20),
    )
    assert pd.held_bounds(
        pd.SymbolPosition("R", D(100), D(80), D(100), (class_u,))
    ) == pd.HeldBounds(D(100), D(80))
    assert pd.held_bounds(
        pd.SymbolPosition("R", D(100), D(80), D(100), (class_p,))
    ) == pd.HeldBounds(D(80), D(80))
