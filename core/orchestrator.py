"""
orchestrator.py
Central coordinator for the HMM-based trading bot.

Owns the live trading loop, startup/shutdown sequence, state persistence,
and all CLI mode implementations.  main.py stays thin and delegates here.
"""
from __future__ import annotations

import json
import logging
import os
import pickle
import stat as stat_module
import sys
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from enum import Enum
from typing import Callable, NamedTuple, Optional

import pandas as pd
from rich.console import Console
from rich.table import Table

from core.data_freshness import (
    CRYPTO_BAR_MAX_AGE_HOURS,
    EQUITY_BAR_MAX_AGE_DAYS,
    StaleMarketDataError,
    StaleRegimeError,
    assert_bars_fresh,
    assert_regime_fresh,
    latest_bar_timestamp,
    regime_asof_from_state,
)
from core.acknowledged_restart_assessment import (
    assess_acknowledged_orders,
    assessment_limits_from_settings,
)
from core.cancel_reconciler import reconcile_cancellation_debt
from core.liquidation_boundary import LiquidationRuntimeBusyError
from core.mutation_bootstrap import bootstrap_mutation_runtime
from core.mutation_replay_gate import ReplayEligibility, d8_startup_refusal
from core.d8_shutdown import (
    D8_MAX_TARGETS,
    D8CancelState,
    D8CloseReason,
    D8CloseResult,
    D8NotRunReason,
    D8PassBusyError,
    D8PassPhase,
    D8SendUnresolvedError,
    D8ShutdownCoordinator,
    D8SkipDisposition,
    attempt_stop,
    d8_complete_qualifies,
    d8_epochs_without_activity,
    R34_EPOCH_NO_ACTIVITY,
    is_pass_abort,
    not_run_outcome,
    D8PassStage,
    pass_abort_detail,
    pass_close_outcome,
    pass_failure_outcome,
    selection_refusal_reason,
)
from core.order_intent import IntentKind, new_intent
from core.regime_strategies import _compute_atr, Direction

logger = logging.getLogger(__name__)

# Timeframe of the bars every PERSISTED model is trained on.
#
# Explicit rather than relying on MarketData.get_latest_bars' "1Day" default,
# so the one value supplies both the data request and the artifact provenance
# and the two cannot drift. Deliberately NOT system.bar_timeframe: coupling
# training to that key would silently change what gets trained. The daily
# choice matches the feature windows (252-bar rolling z-score, 200-bar SMA)
# and the sqrt(252) annualization in core/performance.py.
TRAINING_TIMEFRAME: str = "1Day"

# Permission every persisted state snapshot must end up with, independent of
# the process umask. state_snapshot.json holds equity, peak equity, weekly PnL,
# and every open position with quantity, entry price and stop level, so it is
# owner-only like the other durable runtime artifacts.
SNAPSHOT_MODE: int = stat_module.S_IRUSR | stat_module.S_IWUSR   # 0o600


#: Consecutive execution-quote-gate BUY refusals for one (symbol, reason)
#: before a single ORDER_REJECTED WARNING fires (R2-B2b).
#:
#: Not configurable, and 3 is not an arbitrary choice: it is
#: `AlertManager.order_rejected`'s own documented floor, which returns early
#: below 3. Introducing a config key here that disagreed with that floor
#: would produce a threshold the operator set and the alert layer ignored.
#:
#: Like `max_bars_without_data`, this is NOT the point at which new exposure
#: stops -- the gate refuses the very first bad quote. It is only the
#: persistence threshold that separates one transient refusal from a feed
#: that has stopped being usable.
QUOTE_GATE_ALERT_THRESHOLD = 3


def _quote_gate_rejection_reasons() -> frozenset:
    """
    The rejection reasons the quote gate owns, resolved lazily.

    Imported inside a function because `core.risk_manager` imports nothing
    from this module today and a top-level import would create a cycle the
    moment that changes.
    """
    from core.risk_manager import RejectionReason
    return frozenset({
        RejectionReason.QUOTE_UNAVAILABLE,
        RejectionReason.QUOTE_INVALID,
        RejectionReason.QUOTE_STALE,
        RejectionReason.SPREAD_TOO_WIDE,
        RejectionReason.SPREAD_THRESHOLD_MISSING,
    })


class _LazyReasonSet:
    """`in` support without importing risk_manager at module import time."""

    def __contains__(self, item) -> bool:
        return item in _quote_gate_rejection_reasons()


#: Only these reasons feed the quote-gate counter. A duplicate signal, an
#: exposure cap or a circuit-breaker halt says nothing about quote health.
QUOTE_GATE_REJECTION_REASONS = _LazyReasonSet()


def _validate_max_bars_without_data(value: object) -> int:
    """
    Validate `system.max_bars_without_data` (R2-A4).

    It is the number of CONSECUTIVE R2-A1 equity market-data freshness
    failures before the equity feed is declared persistently degraded. It is
    not a count of missing WebSocket bars, not a regime-staleness counter and
    not a crypto counter.

    Must be a positive integer. A 0 would declare the feed degraded before
    any failure had occurred; a float or a string would silently coerce into
    a threshold nobody chose. Nothing is clamped or coerced -- a
    misconfigured safety threshold should stop startup, not quietly become a
    different number. Follows the repository's existing config-validation
    style (`ValueError` at ingestion, see main.py load_config).

    Args:
        value: Raw config value.

    Returns:
        The validated threshold.

    Raises:
        ValueError: Not a positive integer.
    """
    # bool is a subclass of int in Python, so it must be rejected explicitly
    # or `True` would silently become a threshold of 1.
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(
            f"system.max_bars_without_data must be a positive integer, got "
            f"{value!r} of type {type(value).__name__}. It is the number of "
            f"consecutive equity market-data freshness failures before the "
            f"feed is declared degraded."
        )
    if value < 1:
        raise ValueError(
            f"system.max_bars_without_data must be >= 1, got {value}. A "
            f"threshold below 1 would declare the feed degraded before any "
            f"failure had been observed."
        )
    return value



# ---------------------------------------------------------------------------
# Circuit-breaker L1: narrow capabilities handed to the risk-off worker and
# the position tracker. Module-level on purpose: a closure built here captures
# ONLY what it names, never the Orchestrator.
# ---------------------------------------------------------------------------

#: How long teardown waits for the risk-off worker before refusing to close
#: the mutation runtime under it.
RISK_WORKER_STOP_TIMEOUT_SECONDS: float = 5.0

#: F12 S3 / owner P1: failed-start tracker cleanup is BOUNDED. At most this
#: many `tracker.stop(timeout)` confirmation attempts, each waiting at most
#: the per-attempt bound, all inside ONE budget fixed at the first attempt
#: (never reset). Each attempt blocks on the tracker's own confirmation
#: wait -- there is no sleep and no busy loop. Unconfirmed after the last
#: attempt -> terminal OPERATOR_HOLD with the runtime and journal retained.
STARTUP_TRACKER_STOP_ATTEMPTS: int = 3
STARTUP_TRACKER_STOP_ATTEMPT_SECONDS: float = 10.0
STARTUP_TRACKER_STOP_BUDGET_SECONDS: float = 30.0


class WorkerNotQuiescentError(RuntimeError):
    """
    The risk-off worker could not be confirmed stopped, so the mutation
    runtime (journal session and writer) it may still use was NOT closed.
    """


class ShutdownIncompleteError(RuntimeError):
    """
    A shutdown component (dashboard, market data, tracker) did not confirm
    its stop. The mutation runtime was NOT released and nothing was
    finalized; the component is retried by the next attempt (D8-A).
    """


# --- D8 lifecycle: shutdown admission closure, shared drain, hold ----------
#: The ORIGINAL shutdown budget (30 s cooperative budget,
#: deadline set ONCE at step 1). Admitted flows may drain within it; expiry
#: with flows still active enters the operator hold. Module constant so a
#: test may shorten it.
SHUTDOWN_DRAIN_BUDGET_SECONDS: float = 30.0
#: How often a process in OPERATOR HOLD re-logs its status (blocking wait;
#: never a busy loop).
SHUTDOWN_HOLD_STATUS_LOG_INTERVAL_SECONDS: float = 60.0


#: Revoke reason for an unproven step-1 closure (defence in depth; the
#: admission closure itself does not depend on revocation).
REVOKE_REASON_SHUTDOWN_CLOSURE_UNPROVEN = (
    "shutdown could not prove that ordinary mutation admission is closed; "
    "no further protected mutation may be made by this process")


#: C-5 R-32 (owner-marked M). Trigger (DR-18): `D8SendUnresolvedError`
#: observed at close -> terminal OPERATOR_HOLD, never retried.
D8_SEND_UNRESOLVED_REPORT = (
    "shutdown cannot complete: a D8 cancellation outcome is unresolved; "
    "process termination requires operator approval and cancels nothing; "
    "the next start's replay decides")
#: C-5 R-31 (DR-20), diagnostic only; asserts no zero-mutation property.
D8_LEASE_RELEASE_REPORT = (
    "Mutation lease release did not complete; mutation serialization may be "
    "wedged; mutation safety is unproven.")


class ShutdownState(Enum):
    """
    Where shutdown stands. OBSERVABLE, and never a statement about the
    broker: COMPLETE means local cleanup finished, not that any order or
    position was dealt with (D8-A: shutdown cancels nothing).
    """

    #: No shutdown has been requested; work is admitted.
    RUNNING = "running"
    #: Requested (admission closed); no cleanup attempt has run yet.
    REQUESTED = "requested"
    #: A cleanup attempt is running right now in some call.
    IN_PROGRESS = "in_progress"
    #: An attempt ran and was refused or failed; cleanup is NOT done and a
    #: retry is required. The runtime is retained.
    INCOMPLETE = "incomplete"
    #: Every step finished, including finalization. Idempotent from here.
    COMPLETE = "complete"
    #: TERMINAL NON-TRADING OPERATOR HOLD:
    #: closure unproven, or the drain budget expired with admitted flows
    #: still active. The runtime and journal stay owned by this process; no
    #: automatic restart, retry or repeated close; only process termination
    #: ends it. Never a statement about broker state.
    OPERATOR_HOLD = "operator_hold"


#: Pause between shutdown attempts while cleanup is refused or incomplete.
#: A PACING interval, not a deadline: `complete_shutdown` keeps retrying for
#: as long as the refusal lasts, because an account read in flight has no
#: proven wall-clock bound.
SHUTDOWN_RETRY_INTERVAL_SECONDS: float = 5.0

#: While the refusal reason is unchanged, re-log the status at most this
#: often, so a long wait stays visible without flooding the log.
SHUTDOWN_STATUS_LOG_INTERVAL_SECONDS: float = 60.0


class _AccountEquity(NamedTuple):
    """The one account fact the risk-off worker needs."""

    equity: object


def _exact_equity_reader(client) -> "Callable[[], _AccountEquity]":
    """
    A zero-argument, READ-ONLY exact account-equity reader for the worker.

    The worker refuses bound methods, so `client.get_account` is never
    handed over. This closure performs the read and returns only the
    equity, unvalidated -- the worker validates it and refuses anything
    that is not finite and positive. It performs no mutation.
    """
    read_account = client.get_account

    def read_account_equity() -> _AccountEquity:
        return _AccountEquity(equity=getattr(read_account(), "equity", None))

    return read_account_equity


def _trip_acceptor_for(coordinator) -> "Callable[[], object]":
    """
    The worker's only trip capability: "durably accept the pending trip".

    A plain function rather than the coordinator's bound method, so the
    worker is never handed the coordinator -- and through it the journal
    writer -- as a receiver.
    """
    accept = coordinator.accept_pending_trip

    def accept_pending_trip():
        return accept()

    return accept_pending_trip


def _risk_nudge_for(worker) -> "Callable[[], None]":
    """
    The tracker's only risk capability: "please evaluate soon".

    A plain function rather than `worker.nudge` itself, so the tracker is
    not handed the worker object as a bound receiver.
    """
    def risk_nudge() -> None:
        worker.nudge()

    return risk_nudge


# ---------------------------------------------------------------------------
# F12 S2 offline backtest output labelling (formatting/reporting only)
# ---------------------------------------------------------------------------

def _f12_breach_summary(result) -> str:
    """Compact limit-breach counts (position / exposure / cash) for tables;
    reservation overruns are reported separately, never as a breach."""
    d = result.diagnostics or {}
    return (f"pos {d.get('position_limit_breaches', 0)} / "
            f"exp {d.get('exposure_limit_breaches', 0)} / "
            f"cash {d.get('cash_breaches', 0)}")


def _f12_unfilled_order_lines(result) -> list:
    """Final-horizon unfilled orders from result.final_unfilled_orders, one
    line each, or an explicit 'none'. These were decided on the last evaluated
    bar and never executed: no fill, no cancellation, no realized P&L."""
    orders = list(result.final_unfilled_orders or [])
    if not orders:
        return ["Final-horizon unfilled orders: none"]
    lines = [
        f"Final-horizon unfilled orders: {len(orders)} (decided on the last "
        "evaluated bar; NOT executed -- no next open exists; not filled, not "
        "cancelled, no realized P&L; not included in trades)"
    ]
    for o in orders:
        qty = o.get("qty")
        limit = o.get("limit_price")
        lines.append(
            f"  - decided {o.get('decision_date', 'n/a')}: "
            f"{str(o.get('side', 'n/a')).upper()} "
            f"{format(qty, 'g') if isinstance(qty, (int, float)) else 'n/a'} "
            f"{o.get('symbol', 'n/a')} "
            f"(decision reservation limit "
            f"{'$' + format(limit, ',.2f') if isinstance(limit, (int, float)) else 'n/a'})"
        )
    return lines


def _f12_print_disclosures(console: Console, result) -> None:
    """Print the proposed-contract label, assumptions, breach status and the
    breach definitions. Printed without Rich markup so text is verbatim."""
    from core.backtester import result_disclosures
    for line in result_disclosures(result):
        console.print(line, markup=False, highlight=False)
    for line in _f12_unfilled_order_lines(result):
        console.print(line, markup=False, highlight=False)
    console.print("Definitions:", markup=False, highlight=False)
    for name, text in result.breach_definitions.items():
        console.print(f"  {name}: {text}", markup=False, highlight=False)


def _f12_backtest_table(result) -> Table:
    """Ordinary backtest results table, titled with the evaluation label."""
    m = result.metrics
    d = result.diagnostics or {}
    table = Table(title=f"Walk-Forward Backtest Results — {result.evaluation_label}")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="white")
    table.add_row("Total Return", f"{m.get('total_return', 0):+.2%}")
    table.add_row("CAGR", f"{m.get('cagr', 0):+.2%}")
    table.add_row("Benchmark Return", f"{m.get('benchmark_return', 0):+.2%}")
    table.add_row("Sharpe Ratio", f"{m.get('sharpe_ratio', 0):.3f}")
    table.add_row("Sortino Ratio", f"{m.get('sortino_ratio', 0):.3f}")
    table.add_row("Max Drawdown", f"{m.get('max_drawdown', 0):.2%}")
    table.add_row("Calmar Ratio", f"{m.get('calmar_ratio', 0):.3f}")
    table.add_row("Win Rate", f"{m.get('win_rate', 0):.1%}")
    table.add_row("Folds", str(len(result.folds)))
    table.add_row("Universe", result.asset_scope)
    table.add_row("Reduction mode", result.reduction_mode)
    table.add_row("Fills", "next open, full quantity (no LIMIT model)")
    table.add_row("Fees", "excluded")
    table.add_row("Reservation overruns", str(d.get("reservation_overruns", 0)))
    table.add_row("Limit breaches (pos/exp/cash)", _f12_breach_summary(result))
    table.add_row("Final-horizon unfilled orders", str(len(result.final_unfilled_orders)))
    return table


def _f12_write_labelled_html_report(analyzer, report, result, report_path: str) -> None:
    """Write the PerformanceAnalyzer HTML report with the F12 label in its
    <title> and a visible disclosure block after <body>. The report is built
    in a sibling '.partial' file and only moved into place once labelled, so
    an unlabelled report is never left at report_path."""
    import html as html_mod
    from core.backtester import result_disclosures
    partial = f"{report_path}.partial"
    analyzer.generate_html_report(report, partial)
    try:
        text = Path(partial).read_text(encoding="utf-8")
        if text.count("<title>") != 1 or text.count("<body>") != 1:
            raise RuntimeError(
                "HTML report template changed: cannot place the F12 label safely"
            )
        label = html_mod.escape(result.evaluation_label)
        text = text.replace("<title>", f"<title>{label} — ", 1)
        items = "".join(
            f"<li>{html_mod.escape(line)}</li>" for line in result_disclosures(result)
        )
        defs = "".join(
            f"<li><b>{html_mod.escape(k)}</b>: {html_mod.escape(v)}</li>"
            for k, v in result.breach_definitions.items()
        )
        unfilled = _f12_unfilled_order_lines(result)
        unfilled_html = (
            f"<h3>{html_mod.escape(unfilled[0])}</h3>"
            + ("<ul>" + "".join(
                f"<li>{html_mod.escape(line.strip().lstrip('- '))}</li>"
                for line in unfilled[1:]) + "</ul>" if len(unfilled) > 1 else "")
        )
        block = (
            '<div class="f12-disclosure" style="border:2px solid #f80; '
            'padding:1em; margin-bottom:1.5em; color:#fc8;">'
            f"<h2>{label}</h2><ul>{items}</ul>{unfilled_html}"
            f"<h3>Definitions</h3><ul>{defs}</ul></div>"
        )
        text = text.replace("<body>", "<body>\n" + block, 1)
        Path(partial).write_text(text, encoding="utf-8")
        os.replace(partial, report_path)
    except Exception:
        Path(partial).unlink(missing_ok=True)
        raise


class Orchestrator:
    """
    Wires every subsystem together and drives the live trading loop.

    Construction is cheap — no network calls.  Call the appropriate run_*
    method or _startup() to initialise subsystems.
    """

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    def __init__(self, config: dict, logger_instance=None, session_id: str = "") -> None:
        """
        Store config and session metadata.  No broker connections here.

        Args:
            config:          Full settings dict (loaded from settings.yaml).
            logger_instance: Optional TradeLogger; stdlib logger used if None.
            session_id:      Unique identifier for this session (used in snapshots).
        """
        self.config = config
        self._trade_logger = logger_instance
        self.session_id = session_id or datetime.now().strftime("%Y%m%d_%H%M%S")

        # Config shortcuts
        sc = config.get("system", {})
        bc = config.get("broker", {})
        self._dry_run: bool = bool(sc.get("dry_run", False))
        self._symbols: list[str] = bc.get("symbols", ["SPY"])
        self._crypto_symbols: list[str] = bc.get("crypto_symbols", [])
        self._crypto_allocation_scale: float = float(bc.get("crypto_allocation_scale", 0.5))
        self._primary: str = self._symbols[0] if self._symbols else "SPY"
        self._bar_timeframe: str = sc.get("bar_timeframe", "1Day")
        self._snapshot_path: str = sc.get("state_snapshot_path", "state_snapshot.json")
        self._model_path: str = sc.get("model_save_path", "models/hmm_model.pkl")
        self._model_max_age_days: int = int(sc.get("model_max_age_days", 7))
        self._retrain_day: str = sc.get("retrain_day", "Monday")
        self._max_missed_bars: int = _validate_max_bars_without_data(
            sc.get("max_bars_without_data", 3)
        )
        # Equity feed-health state (R2-A4). Session-scoped by design: it is
        # NOT persisted and NOT part of the snapshot schema, so a restart
        # starts from a clean slate and re-earns degraded status from
        # observation rather than inheriting a stale verdict.
        #
        # Wall-clock instant when the current consecutive-refusal run began.
        # Local time is correct here and only here: it measures how long WE
        # have been refusing, not how old the data is. Using a venue
        # timestamp for it would be the mirror of the mistake R2-A1 exists to
        # prevent.
        self._stale_since: Optional[pd.Timestamp] = None
        #: Whether the persistent-degradation transition has already fired,
        #: so the CRITICAL and the DATA_FEED_DOWN alert happen exactly once
        #: per outage rather than on every subsequent failure.
        self._feed_degraded: bool = False

        # Execution-quote gate rejection state (R2-B2b). Deliberately built
        # on the same pattern as the A4 feed-health state above: keyed
        # counters, session-scoped, NOT persisted and NOT part of the
        # snapshot schema, so a restart re-earns degraded status from
        # observation rather than inheriting a stale verdict.
        #
        # Keyed (symbol, reason.value) so symbols and reasons are
        # independent. A wide SOL book must not silence a stale BTC feed, and
        # a stale BTC feed must not be counted together with a wide BTC book:
        # they are different faults needing different operator actions. This
        # is the same argument A4 makes for not counting crypto cycles and
        # equity cycles in one counter.
        # Venue quantity rules per crypto symbol (R2-B3c). Process-lifetime
        # cache: listing metadata changes on a venue cadence, not a market
        # one, so there is no evidence for a refresh interval and inventing
        # one would repeat the R2-B1.1 error. A restart re-resolves.
        #
        # ONLY SUCCESSES ARE CACHED. A transient resolution failure is not
        # remembered, because a later cycle may resolve it -- caching the
        # failure would disable crypto BUYs for the whole process over one
        # bad network moment.
        self._quantity_rules_cache: dict = {}
        self._quote_gate_rejections: dict[tuple[str, str], int] = {}
        #: Keys already alerted on, so the WARNING fires exactly once per run
        #: of consecutive rejections instead of on every subsequent cycle.
        #: Mirrors `_feed_degraded`. The crypto path evaluates per symbol per
        #: MINUTE, so without this latch three symbols could emit ~180
        #: rejection alerts an hour.
        self._quote_gate_alerted: set[tuple[str, str]] = set()

        # Market-data freshness bounds (R2-A1). Equity freshness is
        # session-based; these are the bounds layered on top of that rule.
        self._equity_bar_max_age_days: int = int(
            sc.get("equity_bar_max_age_days", EQUITY_BAR_MAX_AGE_DAYS)
        )
        self._crypto_bar_max_age: timedelta = timedelta(
            hours=float(sc.get("crypto_bar_max_age_hours", CRYPTO_BAR_MAX_AGE_HOURS))
        )

        # Runtime state
        # Shutdown: ADMISSION (`_shutdown_requested`, never reset) is kept
        # separate from COMPLETION, so a refused release can be retried.
        self._shutdown_requested: bool = False
        # Shutdown-request admission closure (OD-PS1): pre-created before any
        # thread exists; shared with the executor built in _startup_components.
        from core.order_executor import OrdinaryAdmissionSignal
        self._ordinary_admission_signal = OrdinaryAdmissionSignal()
        # Names of components whose stop SUCCEEDED -- per component, so a
        # failed stop is retried and a successful one is never repeated.
        self._shutdown_stopped_components: set = set()
        self._shutdown_last_refusal: Optional[str] = None
        self._shutdown_complete: bool = False
        self._shutdown_lock = threading.Lock()
        self._components_initialized: bool = False

        # F17 mutation-runtime ownership.
        #
        # THE ORCHESTRATOR IS THE PROCESS-LIFECYCLE OWNER. The runtime holds
        # an exclusive `flock` on the mutation journal for as long as it
        # lives, so exactly one object must be responsible for closing it,
        # and that object must outlive every component that could produce a
        # broker mutation. `OrderExecutor` is deliberately NOT that owner:
        # it is execution logic, and the journal is process lifetime.
        self._mutation_runtime = None

        # ONE AUTHORITY EPOCH PER PROCESS, AND THIS IS THE WHOLE POINT OF
        # THE FLAG. Once a bootstrap has been ATTEMPTED -- whether it
        # succeeded, refused LIVE, found no journal, or classified the
        # journal as owing reconciliation -- this process may never try
        # again. Re-attempting would let a failed start silently reclassify
        # a journal it has already been refused, and "restart and see" is
        # exactly the loop that turns an unresolved mutation into a
        # forgotten one. The restart boundary is a fresh process.
        #
        # It is deliberately set BEFORE the helper is called, not after a
        # success: a bootstrap that raised still consumed the epoch.
        self._mutation_bootstrap_attempted: bool = False
        self._last_bar_time: Optional[pd.Timestamp] = None
        self._missed_bars: int = 0
        self._current_regime_label: str = ""
        self._current_regime_confidence: float = 0.0
        # Newest market observation behind the currently stored regime,
        # timezone-aware UTC, or None when provenance is unknown (R2-A2).
        #
        # This is NOT snapshot_time, NOT last_bar_time, NOT the restore time
        # and NOT the local clock. Step 27 observed a live snapshot whose
        # snapshot_time was 2026-09-06 while the regime it carried had been
        # computed in June -- the two move independently, so only the
        # observation timestamp can say how old a regime is. None means
        # unknown, and unknown fails closed for new exposure.
        self._current_regime_asof: Optional[pd.Timestamp] = None
        self._session_start_equity: float = 0.0
        self._session_start_time: datetime = datetime.now()
        self._trades_this_session: int = 0
        self._cb_events_this_session: int = 0
        # Circuit-breaker L1. The ONE risk-off worker (sole breaker
        # evaluator), the bar-thread halt-observation latch, and a one-slot
        # cell through which the worker reads the regime label for the
        # breaker's diagnostic `was_hmm_wrong` without holding this object.
        self._risk_worker = None
        self._risk_trip_coordinator = None
        self._cb_halt_alerted: bool = False
        self._regime_label_cell: list = [""]
        self._regime_distribution: dict[str, int] = {}
        self._last_retrain_date: Optional[datetime.date] = None  # type: ignore[valid-type]

        # Thread lock for HMM model swap during background retrain
        self._hmm_lock = threading.Lock()

        # Subsystem handles (set by _startup)
        self.client = None
        self.market_data = None
        self.feature_engineer = None
        self.hmm: Optional[object] = None  # HMMEngine
        self.strategy = None
        self.risk_manager = None
        self.circuit_breaker = None
        self.order_executor = None
        self.tracker = None
        self.alert_manager = None
        self.dashboard = None

    # ------------------------------------------------------------------
    # Startup
    # ------------------------------------------------------------------

    def _startup(self) -> None:
        """
        Initialise every subsystem in dependency order.

        Raises RuntimeError if the lock file is present or a health check fails.
        """

        # ONE BOOTSTRAP ATTEMPT PER ORCHESTRATOR, CHECKED FIRST. A second
        # `_startup` on the same instance must not reach the helper, open a
        # journal, or build a second runtime -- the first attempt already
        # consumed this process's authority epoch, whatever its outcome.
        # Recovery is a restart, whose fresh replay either clears or does
        # not.
        if getattr(self, "_mutation_bootstrap_attempted", False):
            raise RuntimeError(
                "refusing to start: this Orchestrator has already attempted "
                "mutation-runtime bootstrap. One process gets one mutation "
                "authority epoch; re-attempting would reclassify a journal "
                "this process has already been answered about. Restart to "
                "obtain a fresh one."
            )

        from core.alpaca_client import AlpacaClient

        logger.warning(
            "Orchestrator._startup | session=%s dry_run=%s symbols=%s",
            self.session_id, self._dry_run, self._symbols,
        )

        # 1. Broker client — raises on health check failure
        self.client = AlpacaClient(self.config, self._trade_logger)

        # 2. Lock-file check — refuse to start if a halt is pending
        lock_path = Path("trading_halted.lock")
        if lock_path.exists():
            raise RuntimeError(
                "trading_halted.lock exists — delete it manually to resume trading."
            )

        # 3. Market hours
        if not self._dry_run:
            self._check_market_hours()

        # 4. F17 MUTATION RUNTIME -- BEFORE ANY MUTATION-CAPABLE COMPONENT.
        #
        # Placed here, after the broker client exists and after the two
        # gates that can refuse a start outright, and BEFORE `OrderExecutor`
        # is constructed. That ordering is the safety property: a process
        # whose journal owes reconciliation never builds the object that
        # could submit an order, rather than building it and then
        # remembering not to use it.
        #
        # THE EPOCH IS CONSUMED BEFORE THE CALL, NOT AFTER IT. A bootstrap
        # that raises has still asked the question, and asking twice is how
        # a refused journal gets reclassified by a retry loop.
        self._mutation_bootstrap_attempted = True

        # 5. THE VERDICT IS STARTUP POLICY, AND IT LIVES HERE. The helper
        # deliberately returns a runtime for either eligibility; deciding
        # what a reconciliation-owing journal means for startup is the
        # lifecycle owner's call, not the helper's.
        #
        # `is not SAFE_TO_MUTATE` rather than `is RECONCILIATION_REQUIRED`:
        # a future third state must fail closed, not fall through the gap
        # between two named ones.
        #
        # THE LOOP RUNS AT MOST TWICE, AND `reconciled` IS WHAT BOUNDS IT.
        # A journal owing CANCELLATION debt gets exactly one read-only
        # recovery pass, after which the session is released and the
        # journal is replayed FROM DISK. The second verdict is computed
        # from bytes, not from an edited in-memory result, and it is the
        # ONLY thing that may let startup continue -- the reconciler's
        # return value is never consulted here, deliberately, because a
        # boolean from the component that just wrote the journal must not
        # be able to authorise mutation over the gate that reads it.
        #
        # ONE CALL SITE, EXECUTED TWICE, rather than two call sites. The
        # single site is what keeps "there is exactly one way this process
        # obtains a mutation runtime" true and checkable.
        reconciled = False
        while True:
            runtime = bootstrap_mutation_runtime(client=self.client)
            self._mutation_runtime = runtime
            verdict = runtime.replay_verdict

            if verdict.eligibility is ReplayEligibility.SAFE_TO_MUTATE:
                break

            # FULL D8: D8 cancellation debt refuses startup FIRST, with the
            # exact R-33 text, and never reaches the legacy cancellation
            # reconciler. The field is read directly (fail closed).
            d8_refusal = d8_startup_refusal(verdict)
            if d8_refusal is not None:
                self._release_mutation_runtime()
                raise RuntimeError(d8_refusal)

            # Only CANCELLATION debt is recoverable here. Unresolved
            # SUBMISSION debt is a different obligation with no read that
            # can discharge it, so a journal owing one is refused exactly
            # as before -- and a journal owing BOTH is still refused after
            # the cancel pass, because the gate reads both families.
            if reconciled or not verdict.blocking_cancel_ids:
                self._release_mutation_runtime()
                raise RuntimeError(self._reconciliation_refusal(verdict))

            # RELEASED BEFORE THE RE-BOOTSTRAP, NOT AFTER. Closing the
            # session drops the exclusive `flock` and forces the next
            # replay to re-read the file; holding two sessions over one
            # journal would deadlock the second open.
            try:
                reconcile_cancellation_debt(
                    replay=runtime.session.replay,
                    writer=runtime.session.writer,
                    client=self.client,
                )
            except BaseException:
                self._release_mutation_runtime()
                raise
            self._release_mutation_runtime()
            reconciled = True

        # 6. EVERYTHING BELOW OWNS A LIVE JOURNAL LOCK. From here until
        # `_startup` returns, a failure must release it inside this process
        # -- `run_live` re-raises a startup failure WITHOUT calling
        # `shutdown()`, so nothing else would. `BaseException` rather than
        # `Exception` because a Ctrl-C between here and the end of startup
        # would otherwise hold the flock for the life of the process and
        # make the next start refuse with a lock conflict that describes
        # nothing about what actually went wrong.
        #
        # F17 K1 IS THE FIRST STATEMENT. The read-only acknowledged-order
        # assessment runs on the FINAL SAFE replay (after any cancel pass
        # and its fresh replay) and before the liquidation policy is
        # declared or any mutation-capable component exists. Its refusal
        # leaves through this same boundary, so the runtime -- and the
        # authority object it already holds, never handed to a consumer --
        # is released unused.
        try:
            self._assess_acknowledged_orders()
            # FULL D8 STEP 7a: the durable process epoch, after K1 and
            # before any mutation-capable component exists (D-8/D-10).
            self._open_process_epoch()
            self._declare_liquidation_policy()
            self._startup_components()
        except BaseException:
            # F12 S3: stop the position tracker (and any WebSocket thread it
            # started) BEFORE the runtime is released -- the same order as
            # shutdown's teardown (tracker, then worker, then runtime).
            # `run_live` does not call `shutdown()` on a startup failure, so
            # nothing else would stop it. Never raises.
            #
            # OWNER P1: the runtime is released ONLY when the tracker's
            # termination is CONFIRMED. Otherwise cleanup stays incomplete:
            # a terminal OPERATOR_HOLD is latched with the runtime, journal
            # and (via `run_live` / `main.run_live_process`) the PID marker
            # retained, and `cleanup_confirmed()` stays False. The original
            # exception is re-raised either way.
            tracker_stop = self._stop_tracker_on_failed_start()
            if not tracker_stop["confirmed"]:
                # Latches the hold before any interruptible call and never
                # raises deliberately: an interruption of the hold
                # transition is recorded in the hold (H-5), and the ORIGINAL
                # failure is re-raised so `run_live` parks in the terminal
                # hold wait with runtime, journal and PID still owned.
                self._hold_failed_start(tracker_stop)
                raise
            self._release_mutation_runtime()
            raise

    def _stop_tracker_on_failed_start(self) -> dict:
        """
        F12 S3 / owner P1: stop a tracker built during a FAILED startup and
        report whether its termination is CONFIRMED.

        `PositionTracker.stop(timeout)` records the stop (no SDK run can be
        admitted and no in-progress `start()` can launch a worker after
        it), cancels an admitted run, then WAITS -- bounded -- for the
        worker's final STOPPED transition and JOINS the thread. It returns
        only when termination is confirmed and raises otherwise
        (`TrackerStopError`). It is called up to
        `STARTUP_TRACKER_STOP_ATTEMPTS` times, each bounded by
        `STARTUP_TRACKER_STOP_ATTEMPT_SECONDS` and all within ONE
        `STARTUP_TRACKER_STOP_BUDGET_SECONDS` budget fixed at the first
        attempt; a repeated `stop()` re-checks. No broker action is taken.

        Returns `{"confirmed": bool, "attempts": [...], "budget_seconds":
        float}`, each attempt recording the timeout requested and the
        outcome. No tracker (never built) is confirmed. Never raises: an
        exception is already in flight and must stay the reported cause. An
        interrupt during an attempt is recorded and ends the attempts,
        unconfirmed.
        """
        tracker = getattr(self, "tracker", None)
        result = {"confirmed": tracker is None, "attempts": [],
                  "budget_seconds": float(STARTUP_TRACKER_STOP_BUDGET_SECONDS)}
        if tracker is None:
            return result
        deadline = time.monotonic() + float(STARTUP_TRACKER_STOP_BUDGET_SECONDS)
        for _ in range(max(1, int(STARTUP_TRACKER_STOP_ATTEMPTS))):
            remaining = deadline - time.monotonic()
            if result["attempts"] and remaining <= 0:
                break
            timeout = max(0.0, min(float(STARTUP_TRACKER_STOP_ATTEMPT_SECONDS),
                                   remaining))
            attempt = {"timeout_seconds": timeout}
            result["attempts"].append(attempt)
            try:
                tracker.stop(timeout=timeout)
            except Exception as exc:
                attempt["outcome"] = "%s: %s" % (type(exc).__name__, exc)
                logger.error(
                    "startup failed; position tracker stop attempt %d/%d "
                    "(timeout %.1fs) not confirmed (%s: %s)",
                    len(result["attempts"]), STARTUP_TRACKER_STOP_ATTEMPTS,
                    timeout, type(exc).__name__, exc)
                continue
            except BaseException as interrupt:
                attempt["outcome"] = "interrupted: %s" % type(
                    interrupt).__name__
                break
            attempt["outcome"] = "confirmed"
            result["confirmed"] = True
            break
        return result

    def _hold_failed_start(self, tracker_stop: dict) -> None:
        """
        OWNER P1: a FAILED startup whose position tracker could not be
        confirmed terminated. Cleanup is INCOMPLETE and stays so.

        LATCH FIRST, THEN THE INTERRUPTIBLE WORK. The refusal/hold state is
        established by plain attribute stores BEFORE any call that can be
        interrupted -- no logging, no locks, no method call:
          * the hold record, with `runtime_retained`, as `_shutdown_hold`,
            and `_shutdown_last_refusal = "OperatorHold"`;
          * the pre-created ordinary admission signal's `closing = True`
            (the same one-way store `request_shutdown()` and the step-1
            closure make; every admission of the executor refuses from
            here on).
        `_shutdown_requested` itself is NOT written here: by established
        invariant it is set only by `request_shutdown()` and `shutdown()`
        (pinned by test_d8a_shutdown_retry.py::test_c2), so it is set by
        obligation 1 below. If that call is the interrupted one the flag
        may stay False; nothing on this path consults it for admission
        (startup failed before any trading loop or bar subscription), and
        the hold, the closed signal and the step-1 closure still refuse.
        From that point `shutdown_state` is OPERATOR_HOLD, `shutdown()`
        returns OPERATOR_HOLD without tearing anything down,
        `cleanup_confirmed()` is False, and nothing on this path releases
        the runtime -- whatever happens next. The mutation runtime and
        journal stay owned, so `main.run_live_process` keeps the PID marker.

        THEN EVERY CONTAINMENT OBLIGATION RUNS, EACH GUARDED, NONE SKIPPED
        because an earlier one was interrupted. Each outcome is recorded in
        `hold["obligations"]` ("done" / "interrupted:<type>" / the result):
          1. `request_shutdown()` (sets the admission flag; idempotent);
          2. admission closure: the existing step-1 closure (ordinary
             signal, liquidation admission, executor gate; an unproven
             closure revokes). If it is interrupted, the latched closure
             record is marked unproven and -- exactly as shutdown's step-1
             interrupt path does -- the revoke-independent closures and
             the revocation are attempted, each guarded;
          3. risk-off worker containment: the existing `_stop_risk_worker()`
             quiescence barrier; an interruption records it NOT quiescent;
          4. `_enter_operator_hold(hold)` (re-latches the same record and
             logs it); if interrupted, the hold stays latched and the
             report is logged here instead.
        A terminal hold is therefore never marked while an obligation is
        silently skipped: every obligation is attempted and its outcome --
        including an interruption -- is recorded and visible in
        `operator_hold_report()`. An obligation that could not be completed
        is ENFORCED by the hold itself: the runtime is never released, so a
        not-quiescent worker or an unproven closure keeps the journal owned,
        exactly like the existing release refusals.

        AN INTERRUPTION DURING THIS TRANSITION IS RECORDED, NOT PROPAGATED
        (H-5: on the terminal-hold path the hold takes priority over
        re-raising). Under P1 the PROCESS itself must stay up: an exception
        escaping `run_live_process` would end it, and the OS would then
        drop the journal's exclusive `flock` -- a retained PID marker naming
        a dead process is stale, not owned. So each interruption is recorded
        (`transition_interrupts`, and the interrupted obligation as
        "interrupted:<type>"), every remaining obligation is still
        attempted, and this returns normally; the caller re-raises the
        ORIGINAL startup failure and `run_live` enters the terminal hold
        wait (`_operator_hold_wait`, which never returns and absorbs every
        later interruption, D-2). No obligation is retried: the hold is a
        terminal ownership hold, not a cleanup retry loop.
        `incomplete_obligations` lists every obligation not completed --
        interrupted, still pending, an admission closure whose result is
        not "closed", or a worker not proven quiescent -- so the record
        never claims closure or quiescence merely because the hold latched.

        The position tracker holds no broker-mutation capability (a
        read-only feed whose fill nudge only wakes the risk-off worker). The
        hold is the P1 ownership boundary -- a live thread this process
        cannot confirm stopped -- not a claim that the tracker can mutate.
        No protection is claimed against an asynchronous interruption
        landing between the latch stores themselves, before this method is
        entered, or a second interruption landing inside one of the
        recording handlers below (it would leave this method early with the
        hold latched and the remaining obligations recorded "pending";
        `run_live` still parks on any exception once a hold is latched).
        """
        # --- 1. LATCH: plain stores only; nothing here can be patched out.
        hold = {"reason": "startup_tracker_stop_unconfirmed",
                "phase": "startup", "tracker_stop": tracker_stop,
                "closure": {"result": "pending", "phase": "startup_hold"},
                "obligations": {"request_shutdown": "pending",
                                "admission_closure": "pending",
                                "risk_worker_containment": "pending",
                                "hold_entry_report": "pending"},
                "risk_worker_quiescent": None,
                "transition_interrupts": [],
                "secondary_interrupts": [],
                "runtime_retained": (
                    self.__dict__.get("_mutation_runtime") is not None)}
        self._shutdown_hold = hold
        self._shutdown_last_refusal = "OperatorHold"
        sig = self.__dict__.get("_ordinary_admission_signal")
        if sig is not None:
            sig.closing = True
        obligations = hold["obligations"]

        def interrupted(name, exc):
            obligations[name] = "interrupted:%s" % type(exc).__name__
            hold["transition_interrupts"].append(
                "%s:%s" % (name, type(exc).__name__))

        # --- 2. OBLIGATIONS, each guarded; none skipped.
        try:
            self.request_shutdown()
            obligations["request_shutdown"] = "done"
        except BaseException as exc:
            interrupted("request_shutdown", exc)

        try:
            hold["closure"] = self._close_ordinary_admission_step1()
            obligations["admission_closure"] = hold["closure"].get("result")
        except BaseException as exc:
            interrupted("admission_closure", exc)
            record = self.__dict__.get("_shutdown_admission_closure")
            if record is None:
                record = {"result": "unproven", "phase": "before_record",
                          "exception": None, "authority": None}
                self._shutdown_admission_closure = record
            record["result"] = "unproven"
            if record.get("exception") is None:
                record["exception"] = type(exc).__name__
            hold["closure"] = record
            try:
                self._ensure_admission_closed(record)
            except BaseException as second:
                hold["secondary_interrupts"].append(type(second).__name__)
            try:
                self._ensure_revoked(record)
            except BaseException as second:
                record["authority"] = "revoke_interrupted:%s" % type(
                    second).__name__
                hold["secondary_interrupts"].append(type(second).__name__)

        try:
            quiescent = self._stop_risk_worker()
            hold["risk_worker_quiescent"] = quiescent
            obligations["risk_worker_containment"] = (
                "quiescent" if quiescent else "not_quiescent")
        except BaseException as exc:
            hold["risk_worker_quiescent"] = False
            interrupted("risk_worker_containment", exc)

        try:
            self._enter_operator_hold(hold)
            obligations["hold_entry_report"] = "done"
        except BaseException as exc:
            interrupted("hold_entry_report", exc)
            # The latch above still stands; re-assert it and report it.
            self._shutdown_hold = hold
            self._shutdown_last_refusal = "OperatorHold"
            try:
                self._log_hold(hold)
            except BaseException as second:
                hold["secondary_interrupts"].append(type(second).__name__)

        # --- 3. RECORD what is incomplete; never propagate (H-5).
        hold["incomplete_obligations"] = [
            name for name, outcome in obligations.items()
            if outcome not in ("done", "closed", "quiescent")]

    def _assess_acknowledged_orders(self) -> None:
        """
        F17 K1: refuse startup unless every journal-ACKNOWLEDGED order reads
        as dead with an explicitly reported zero fill.

        THE ONLY CALLER IS `_startup`, as the first statement of its guarded
        block. K1 receives the held session's in-memory replay and the
        broker client -- never the runtime, writer, lease manager or
        authority -- so it can neither write the journal nor reach a
        mutation. It runs in EVERY mode, dry run included (KD-6 (a)): a dry
        run therefore makes these broker reads too, and can refuse.

        COOPERATIVE STOP ONLY. `_shutdown_requested` and the deadline are
        checked before each lookup. A lookup in flight is not interrupted
        by either, and with the process signal handlers installed Ctrl-C
        only sets that flag. No startup time limit is promised.

        Settings: `broker.acknowledged_assessment_cap` and
        `broker.acknowledged_assessment_deadline_seconds`. An ABSENT key
        means the owner value (100; 300 s); a present but invalid value
        refuses startup. No setting disables the assessment.

        Raises:
            ValueError: a configured limit is invalid (before any read).
            AcknowledgedOrderAssessmentRefused: K1 refused startup.
        """
        cap, deadline = assessment_limits_from_settings(
            self.config.get("broker", {}))
        report = assess_acknowledged_orders(
            replay=self._mutation_runtime.session.replay,
            client=self.client,
            cap=cap,
            deadline_seconds=deadline,
            monotonic=time.monotonic,
            stop_requested=lambda: self._shutdown_requested is not False,
        )
        logger.warning("%s (dry_run=%s)", report.describe(), self._dry_run)

    def _open_process_epoch(self) -> None:
        """
        Startup step 7a. Dry run writes nothing (D-9). Otherwise the
        runtime appends `process_epoch_opened_v1` at exactly the startup
        replay's next sequence; any failure leaves FAILED, revokes and
        re-raises, so `_startup_components` is never reached.
        """
        runtime = self._mutation_runtime
        if self._dry_run:
            logger.warning("epoch write skipped (dry-run); D8 local-only")
            return
        replay = runtime.session.replay
        try:
            idle = d8_epochs_without_activity(replay.d8_state)
            if idle:
                logger.warning("%s: %d (log only; OD-B3)",
                               R34_EPOCH_NO_ACTIVITY, idle)
        except Exception:
            pass
        runtime.open_process_epoch(expected_next_seq=replay.next_seq)

    def _declare_liquidation_policy(self) -> None:
        """
        CIRCUIT-BREAKER L2-C: declare, once, whether this process may ever
        authorise liquidation. A dry run may not -- not even for a durably
        accepted trip replayed from the journal.

        The runtime has no dry-run notion (bootstrap takes only the client),
        so the lifecycle owner, which holds `_dry_run`, declares it here,
        before any component exists and before anything else can reach the
        authoriser. The authoriser refuses everything until this call, and
        refuses a second declaration, so the decision can be neither skipped
        nor overridden later. No broker is contacted and nothing is written.

        Raises:
            RuntimeError: a SAFE runtime exposes no liquidation authoriser.
        """
        runtime = self._mutation_runtime
        authorizer = runtime.liquidation_authorizer
        if authorizer is None:
            raise RuntimeError(
                "refusing to start: the mutation runtime reported "
                "SAFE_TO_MUTATE but exposes no liquidation authoriser, so "
                "its dry-run policy cannot be declared.")
        authorizer.declare_execution_policy(dry_run=self._dry_run)

    def _startup_components(self) -> None:
        """
        Construct every subsystem after the mutation runtime is SAFE.

        SPLIT OUT SO THE CLEANUP BOUNDARY IS A SINGLE STATEMENT. Every line
        here runs while this process holds the journal's exclusive lock, and
        `_startup` wraps the one call that reaches them. Inlining this back
        into `_startup` would mean an eighty-line `try` whose scope a
        reviewer has to measure by eye, and a future step appended in the
        wrong place would silently fall outside the guard.

        Nothing here is otherwise changed: the order, the objects and the
        arguments are exactly what `_startup` built before F17 wiring.
        """
        from core.market_data import MarketData
        from core.feature_engineering import FeatureEngineer
        from core.hmm_engine import HMMEngine
        from core.regime_strategies import RegimeStrategy
        from core.risk_manager import RiskManager, CircuitBreaker
        from core.order_executor import OrderExecutor
        from core.position_tracker import PositionTracker
        from core.alerts import AlertManager
        from core.risk_off_worker import RiskOffWorker, baseline_store_for
        from core.risk_trip_coordinator import (
            RiskTripCoordinator,
            trip_store_for,
        )
        from core.dashboard import TerminalDashboard

        # 4. Remaining subsystems (order matters — circuit_breaker first)
        self.circuit_breaker = CircuitBreaker(self.config)

        # CIRCUIT-BREAKER L2-B: THE ONE TRIP OWNER, AND THE DURABLE HALT.
        # Built on the SAME breaker and the SAME verified journal session, and
        # built FIRST: a replayed accepted trip restores the breaker to HALTED
        # here, before the worker, the risk manager or any thread exists, so
        # nothing can admit new exposure against a durably halted account.
        self._risk_trip_coordinator = self._build_risk_trip_coordinator(
            RiskTripCoordinator, trip_store_for)

        # CIRCUIT-BREAKER L1: THE SOLE EVALUATOR, BUILT BEFORE ANY THREAD.
        # Constructed here -- after the breaker exists and the journal was
        # verified SAFE, before the tracker's stream starts -- so a
        # construction failure refuses startup with nothing running. It is
        # STARTED only at the end of this method, once every dependency it
        # reads is in place. There is no fallback evaluator: a worker that
        # cannot be built is a startup failure.
        self._risk_worker = self._build_risk_worker(RiskOffWorker,
                                                    baseline_store_for)

        self.market_data = MarketData(
            self.client,
            config=self.config,
            logger=self._trade_logger,
        )
        self.feature_engineer = FeatureEngineer(self.config)

        self.risk_manager = RiskManager(
            self.config,
            market_data=self.market_data,
            logger=self._trade_logger,
            # Execution-quote gate evidence source (R2-B2b). Injected
            # EXPLICITLY as a narrow callable rather than left for
            # RiskManager to find on `market_data`: the risk layer is an
            # evaluator, and the one thing it needs from the retrieval layer
            # is "symbol -> normalized Quote". Passing the bound method keeps
            # that contract visible here, and lets a test inject a plain
            # offline function with no client and no network.
            quote_fetcher=self.market_data.get_latest_quote,
        )
        # Share the same CircuitBreaker instance
        self.risk_manager.circuit_breaker = self.circuit_breaker

        self.strategy = RegimeStrategy(self.config, self._symbols)

        self.tracker = PositionTracker(
            self.client,
            # L1: the tracker no longer evaluates the breaker; a fill only
            # nudges the risk-off worker to evaluate promptly.
            risk_nudge=_risk_nudge_for(self._risk_worker),
            config=self.config,
            logger=self._trade_logger,
        )

        # Constructed BEFORE the executor so it can be injected there.
        # AlertManager takes only config and has no dependency on any
        # subsystem, so the earlier position is free.
        self.alert_manager = AlertManager(self.config)

        # F17-6 MUTATION CAPABILITIES FOR THE PROTECTED INITIAL SUBMIT.
        # Re-read from the retained runtime rather than from anything cached,
        # and checked here rather than trusted: `_startup` only reaches this
        # method after the verdict was SAFE_TO_MUTATE, and a SAFE runtime
        # always carries both, so absence means an invariant broke upstream
        # rather than that this process may trade without protection.
        #
        # THE EXECUTOR IS NEVER BUILT HALF-PROTECTED. Constructing it with one
        # capability, or with neither, would produce an object that refuses
        # every protected mutation at the moment a signal arrives -- a live
        # session that cannot trade and does not say why until it tries.
        runtime = getattr(self, "_mutation_runtime", None)
        if runtime is None:
            raise RuntimeError(
                "refusing to build the order executor: startup reached "
                "component construction with no mutation runtime retained. "
                "The bootstrap and the SAFE_TO_MUTATE gate both ran, so this "
                "is an internal invariant failure, not a configuration one.")
        submission_boundary = runtime.submission_boundary
        mutation_lease_manager = runtime.mutation_lease_manager
        # F17 SLICE B. The cancellation boundary joins the pre-check for the
        # same reason the other two are in it: an executor missing it would
        # build without complaint and then refuse the first reconciliation
        # cancellation at signal time, which is the worst moment to discover
        # a composition fault. Checked here, it is a startup failure.
        cancel_boundary = runtime.cancel_boundary
        if (submission_boundary is None or mutation_lease_manager is None
                or cancel_boundary is None):
            raise RuntimeError(
                "refusing to build the order executor: the mutation runtime "
                "reported SAFE_TO_MUTATE but exposes no %s. A runtime without "
                "all three cannot protect a broker mutation, and an executor "
                "built from it would refuse every mutation at signal time."
                % (" or ".join(
                    name for name, value in (
                        ("submission boundary", submission_boundary),
                        ("mutation lease manager", mutation_lease_manager),
                        ("cancellation boundary", cancel_boundary),
                    ) if value is None)))

        self.order_executor = OrderExecutor(
            self.client,
            self.risk_manager,
            config=self.config,
            logger=self._trade_logger,
            # Second safety ring. The caller-side guards at every mutation
            # call site below remain the primary mechanism; this makes the
            # executor itself refuse a mutation if one of them is ever missed.
            dry_run=self._dry_run,
            # Execution-state incidents only (R2-B3a): an unconfirmed
            # cancellation, an impossible broker quantity, or an abandoned
            # partial-fill remainder, where the broker position may no longer
            # match intent. Not used for ordinary rejections.
            alert_manager=self.alert_manager,
            # Execution-time evidence for the bounded BUY retry (R2-B3b).
            # Same narrow contract RiskManager receives -- symbol -> Quote --
            # so the executor can re-validate a FRESH quote when the initial
            # limit times out, rather than crossing the book unpriced. The
            # executor holds an opaque callable and never names
            # get_latest_quote itself.
            quote_fetcher=self.market_data.get_latest_quote,
            # Venue quantity rules for the crypto admissibility check
            # (R2-B3c). Narrow resolver, cached, best-effort: an unresolved
            # symbol refuses that crypto BUY and nothing else.
            quantity_rules_resolver=self._resolve_quantity_rules,
            # F17-6. The two NARROWEST capabilities that can protect a broker
            # send, passed by identity. The runtime itself is deliberately not
            # passed: the executor must not be able to close the journal, read
            # the replay verdict, re-bootstrap or reach the session. Nor is
            # `journal_session` -- that parameter predates this slice and stays
            # dormant, because raw writer authority is exactly what the
            # boundary exists to keep out of broker-facing code.
            submission_boundary=submission_boundary,
            mutation_lease_manager=mutation_lease_manager,
            # F17 SLICE B. The THIRD narrow capability, passed by identity
            # like the other two. Reconciliation's cancellation is the first
            # production consumer of it; every other cancellation surface in
            # this codebase remains unprotected and is deferred.
            cancel_boundary=cancel_boundary,
            # The shared shutdown-request admission signal (OD-PS1).
            ordinary_admission_signal=self._ordinary_admission_signal,
        )

        self.dashboard = TerminalDashboard(self.config)

        # Warm the crypto quantity-rules cache (R2-B3c). Best effort only.
        self._prefetch_quantity_rules()

        # 5. Load or train HMM
        self.hmm = self._load_or_train_hmm()

        # 6. Wire strategy to current HMM regime map
        self.strategy.initialize(self.hmm.regime_info)

        # 7. Position tracker: REQUIRED REST reads FIRST, then the stream
        # (F12 S3). `sync()` and `reconcile()` raise `PositionReadError` on a
        # failed or malformed account/position read and publish nothing, so
        # startup refuses here -- through `_startup`'s guard, which stops the
        # tracker and releases the runtime -- instead of continuing over an
        # empty or partial view. A genuine empty account is success. Read
        # success is NOT trading permission: it grants no authority and the
        # gates below and in `_startup` are unchanged. `start()` repeats its
        # own required sync and only then launches the WebSocket; it raises
        # `TrackerStartError` -- refusing startup through the same guard --
        # when the supported stream mechanism is unavailable (owner P2: no
        # REST-only success) or no worker could be launched.
        self.tracker.sync()
        self.tracker.reconcile()
        self.tracker.start()

        # 8. Restore last session snapshot (populates live counters)
        self._restore_snapshot()

        # 9. Record starting equity for session summary
        self._session_start_equity = self.tracker.get_portfolio_value()
        self._session_start_time = datetime.now()

        # 10. START THE RISK-OFF WORKER, LAST. Every dependency it reads --
        # the verified journal session, the breaker, the account reader --
        # exists now. A start failure is a startup safety failure: it
        # propagates, `_startup` releases the runtime (stopping the worker
        # first), and no trading loop begins.
        try:
            self._risk_worker.start()
        except Exception as exc:
            raise RuntimeError(
                f"refusing to start: the risk-off worker failed to start "
                f"({type(exc).__name__}). There is no fallback breaker "
                f"evaluator.") from exc

        self._components_initialized = True
        logger.warning(
            "System online | session=%s equity=%.2f",
            self.session_id, self._session_start_equity,
        )

    def _build_risk_trip_coordinator(self, coordinator_cls, store_factory):
        """
        Construct the ONE trip coordinator and restore any durable halt.

        The store is the mutation runtime's own session writer and replay --
        no second journal, no side file -- or, in dry-run, an ephemeral store
        seeded from that replay. A replayed accepted trip is applied to the
        shared breaker before this returns.

        Raises:
            RuntimeError: no runtime, or construction or restore failed.
                Startup refuses.
        """
        runtime = getattr(self, "_mutation_runtime", None)
        if runtime is None:
            raise RuntimeError(
                "refusing to start: no mutation runtime is retained, so the "
                "risk trip coordinator has no verified journal.")
        try:
            coordinator = coordinator_cls(
                circuit_breaker=self.circuit_breaker,
                store=store_factory(runtime.session, dry_run=self._dry_run))
            coordinator.restore_durable_halt()
        except Exception as exc:
            raise RuntimeError(
                f"refusing to start: the risk trip coordinator could not be "
                f"built or could not restore the durable halt "
                f"({type(exc).__name__}).") from exc
        return coordinator

    def _build_risk_worker(self, worker_cls, store_factory):
        """
        Construct the ONE risk-off worker over the SAME verified journal.

        The baseline store comes from the mutation runtime's own session --
        the replay that was just verified and the writer that owns the
        journal's sequence -- never from a second journal or a side file.
        In dry-run the store is ephemeral and seeded read-only, per the
        worker's own contract.

        The worker receives narrow callables only: an exact-equity reader
        closing over the client's read method, a clock, and a regime-label
        reader closing over a one-slot cell. Never the client, the executor
        or this Orchestrator.

        Raises:
            RuntimeError: no runtime, or construction failed. Startup
                refuses; nothing was started.
        """
        runtime = getattr(self, "_mutation_runtime", None)
        if runtime is None:
            raise RuntimeError(
                "refusing to start: no mutation runtime is retained, so the "
                "risk-off worker has no verified journal for its baselines.")
        coordinator = getattr(self, "_risk_trip_coordinator", None)
        if coordinator is None:
            raise RuntimeError(
                "refusing to start: no risk trip coordinator exists, so a "
                "breaker trip could not be durably accepted.")
        label_cell = self._regime_label_cell
        try:
            store = store_factory(runtime.session, dry_run=self._dry_run)
            return worker_cls(
                account_reader=_exact_equity_reader(self.client),
                baseline_store=store,
                circuit_breaker=self.circuit_breaker,
                trip_acceptor=_trip_acceptor_for(coordinator),
                clock=lambda: datetime.now(timezone.utc),
                regime_label=lambda: label_cell[0] or "",
            )
        except Exception as exc:
            raise RuntimeError(
                f"refusing to start: the risk-off worker could not be "
                f"constructed ({type(exc).__name__}). There is no fallback "
                f"breaker evaluator.") from exc

    def _stop_risk_worker(self) -> bool:
        """
        Stop the risk-off worker and report whether it is QUIESCENT.

        True when there is no worker, or the worker confirmed QUIESCENT
        (never started, or thread dead with nothing in flight). False for
        anything else -- still alive after the timeout, a failing stop, or
        an answer that is not QUIESCENT -- because only a confirmed stop may
        let the runtime close. Safe to call repeatedly: the worker's
        admission stays closed, so a late fill nudge is refused.
        """
        from core.risk_off_worker import WorkerStopResult
        worker = getattr(self, "_risk_worker", None)
        if worker is None:
            return True
        try:
            result = worker.stop(RISK_WORKER_STOP_TIMEOUT_SECONDS)
        except Exception as exc:
            logger.critical("risk-off worker stop failed (%s); treating it "
                            "as NOT quiescent.", type(exc).__name__)
            return False
        if result is not WorkerStopResult.QUIESCENT:
            logger.critical(
                "risk-off worker is NOT quiescent after %.1fs (%s); the "
                "mutation runtime will not be closed under it.",
                RISK_WORKER_STOP_TIMEOUT_SECONDS, result)
            return False
        return True

    def _release_mutation_runtime(self) -> None:
        """
        Close the mutation runtime and forget it. Safe to call repeatedly.

        BOTH HALVES MATTER, AND IN THIS ORDER. Closing without clearing
        leaves a dead runtime reachable from the orchestrator; clearing
        without closing leaks the journal's `flock` until the process dies,
        which blocks the NEXT start with a lock conflict. The field is
        cleared in a `finally` so a failing close cannot leave a stale
        reference behind.

        IT DOES NOT RE-RAISE A CLEANUP FAILURE. This runs on the startup
        failure path, where an original exception is already in flight, and
        a cleanup error must not replace the reason startup actually failed
        -- the operator needs the first one. It is logged instead, at
        error level, because a journal that would not close is worth
        knowing about even when it is not the headline.

        THE ONE EXCEPTION IS A LIVE RISK WORKER: `WorkerNotQuiescentError`
        is raised, the runtime is neither closed nor forgotten, and on the
        startup path the original failure rides along as `__context__`.

        AND THE SAME FOR AN ACTIVE LIQUIDATION (circuit-breaker L2-D2B):
        `MutationRuntime.close()` raises `LiquidationRuntimeBusyError` and
        closes NOTHING while a protected liquidation is in flight. That
        refusal is re-raised and the EXACT runtime is kept -- forgetting it
        would leak a journal that is still open under an active broker
        mutation. A later release, once the liquidation has finished, closes
        that same runtime. Every other close failure is handled as before.

        `MutationRuntime.close()` is itself idempotent, so a second call
        here is a no-op rather than something to guard against.

        READ DEFENSIVELY, because teardown must work on a half-built
        object. `shutdown()` is reachable from a signal handler and from
        `run_live`'s `finally` at any point, including on an Orchestrator
        whose `__init__` never completed -- and an `AttributeError` raised
        HERE would abort the rest of shutdown. The same reason
        `AlpacaClient.account_identity` reads `_account_id` this way.
        """
        # THE WORKER STOPS FIRST: it appends risk baselines through this
        # runtime's writer. A worker not confirmed QUIESCENT keeps the
        # runtime open and fails the release -- this is the one close site,
        # so every teardown path inherits the barrier.
        if not self._stop_risk_worker():
            raise WorkerNotQuiescentError(
                "refusing to close the mutation runtime: the risk-off worker "
                "is still running (an account read may be in flight). The "
                "journal stays open; shutdown did NOT complete.")
        runtime = getattr(self, "_mutation_runtime", None)
        if runtime is None:
            self._mutation_runtime = None
            return
        busy = False
        try:
            runtime.close()
        except (D8SendUnresolvedError, D8PassBusyError) as exc:
            # FULL D8 (R-09, U-1): NOTHING WAS CLOSED; keep the exact
            # runtime and re-raise. The shutdown maps these to a terminal
            # hold; they are never retried.
            busy = True
            logger.critical(
                "refusing to release the mutation runtime: %s. The journal "
                "stays open; release did NOT complete.", type(exc).__name__)
            raise
        except LiquidationRuntimeBusyError:
            # NOTHING WAS CLOSED, so nothing is forgotten: keep the runtime,
            # refuse loudly, and let the caller retry once it is quiescent.
            busy = True
            logger.critical(
                "refusing to release the mutation runtime: a protected "
                "liquidation is in progress. The journal stays open; "
                "release did NOT complete.")
            raise
        except Exception as exc:          # pragma: no cover - defensive
            logger.error(
                "Failed to close the mutation runtime during cleanup: %s. "
                "The journal lock may remain held until this process exits.",
                exc,
            )
        finally:
            if not busy:
                self._mutation_runtime = None

    @staticmethod
    def _reconciliation_refusal(verdict) -> str:
        """
        The operator-facing reason a reconciliation-owing journal refuses.

        BOUNDED ON PURPOSE. An unresolved journal can name many intents, and
        a start that dumps all of them buries the one fact the operator
        needs -- that this is not a crash, it is unfinished business. The
        count is exact, the sample is small, and the omission is stated
        rather than silent.

        TWO FAMILIES, REPORTED SEPARATELY. The journal records unresolved
        SUBMISSIONS and unresolved CANCELLATIONS, and this message used to
        read only the first. A cancel-only refusal therefore announced "0
        unfinished broker mutation(s): (none reported)" while refusing to
        start, and a mixed one undercounted. That is worse than unhelpful:
        an operator told there is nothing unfinished, by a process that
        will not start, has been pointed straight at the one action the
        last sentence here forbids.

        THE IDENTITIES ARE NOT INTERCHANGEABLE, so they are never pooled
        into one list. A `client_order_id` addresses a real broker order; a
        `cancel_id` is journal-local and the venue has never seen it.
        Printing one under the other's heading would hand an operator a
        string that looks like an order handle and resolves to nothing.

        NO IDENTIFIER HERE IS A CREDENTIAL. A client order id is a
        deterministic per-intent name derived from a trade id; a cancel id
        is a local correlation id; the account is never printed, and
        nothing in this message is a secret.

        IT SUGGESTS NOTHING DESTRUCTIVE, AND NOTHING MANUAL. The only
        automatic reconciliation is the single startup CANCELLATION pass
        in `_startup`: it runs at most once, only when cancellation debt
        exists, reads each target order from the broker (read-only -- no
        cancel is resent) and appends cancellation transitions to the
        LOCAL journal, after which a fresh replay decides. Nothing clears
        SUBMISSION debt: there is no supported procedure for it, and
        recorded submission observations or determinations are evidence
        only -- they discharge nothing and restore no authority. Deleting
        or re-provisioning the journal would discard exactly the evidence
        that makes the next decision safe, so neither is offered.
        """
        submits = tuple(verdict.blocking_client_order_ids)
        cancels = tuple(verdict.blocking_cancel_ids)
        # CIRCUIT-BREAKER L2-D1: THE THIRD FAMILY, read directly like the
        # other two -- a verdict that cannot answer raises here rather than
        # being reported as "none". A liquidation-only refusal used to read
        # "0 unfinished broker mutation(s)", the exact failure described
        # above. An attempt id is journal-local correlation, like a
        # cancel_id, so it gets its own heading and is never pooled.
        liquidations = tuple(verdict.blocking_liquidation_attempt_ids)

        def _family(identities):
            """One family's bounded sample, with its own omission notice."""
            if not identities:
                return "(none reported)"
            text = ", ".join(identities[:5])
            if len(identities) > 5:
                text += " (+%d more not shown)" % (len(identities) - 5)
            return text

        # EACH FAMILY GETS ITS OWN BUDGET. Sharing one five-item sample
        # between them would let a long list of submissions crowd out the
        # cancellations entirely, and the operator would never learn that a
        # second KIND of obligation exists.
        #
        # THE COUNT ADDS, AND DOES NOT DEDUPLICATE ACROSS THE TWO. A
        # `cancel_id` is journal-local and a `client_order_id` addresses a
        # broker order, so two equal strings in different families are two
        # different obligations, not one seen twice.
        total = len(submits) + len(cancels) + len(liquidations)
        return (
            "refusing to start: the mutation journal reports %s and owes "
            "reconciliation for %d unfinished broker mutation(s). "
            "submission identities: %s. cancellation identities: %s. "
            "liquidation attempt identities: %s. "
            "This debt keeps the process from trading while any of it "
            "remains. Apart from the single startup cancellation "
            "reconciliation pass, automatic reconciliation is not "
            "implemented, and no supported procedure clears outstanding "
            "submission debt. Recorded submission observations or "
            "determinations do not clear it or restore mutation authority. "
            "The journal was left untouched -- do not delete or "
            "re-provision it, it is the only record of what is unfinished."
            # `getattr(..., "name", ...)` because this branch exists to
            # handle an eligibility this code does NOT know about. A future
            # state that is not an enum member would otherwise crash the
            # message builder, and the operator would see an AttributeError
            # instead of the reason their start was refused. Startup still
            # fails closed either way; this is about saying why.
            % (getattr(verdict.eligibility, "name", verdict.eligibility),
               total, _family(submits), _family(cancels),
               _family(liquidations))
        )


    # ------------------------------------------------------------------
    # Market-hours gate
    # ------------------------------------------------------------------

    def _check_market_hours(self) -> None:
        """
        Block until the market opens, polling every 60 seconds.
        Exits immediately if _shutdown_requested becomes True.
        """
        while not self._shutdown_requested:
            try:
                clock = self.client.get_clock()
            except Exception as exc:
                logger.warning("_check_market_hours: clock fetch failed: %s", exc)
                time.sleep(60)
                continue

            if clock["is_open"]:
                logger.info("Market is open — continuing startup.")
                return

            next_open = clock.get("next_open")
            if next_open is not None:
                try:
                    if hasattr(next_open, "timestamp"):
                        secs = (next_open - datetime.now(next_open.tzinfo)).total_seconds()
                    else:
                        secs = (next_open - datetime.now()).total_seconds()
                    mins = max(int(secs / 60), 0)
                    logger.info(
                        "Market is closed. Next open in ~%d min (%s). Waiting…",
                        mins, next_open,
                    )
                except Exception:
                    logger.info("Market is closed. Waiting for open…")
            else:
                logger.info("Market is closed. Waiting…")

            time.sleep(60)

    # ------------------------------------------------------------------
    # HMM persistence
    # ------------------------------------------------------------------

    def _load_or_train_hmm(self):
        """
        Return a fitted HMMEngine.

        Order matters, and differs from the obvious one:

          1. No model file            → train from scratch.
          2. A model file exists      → validate its PROVENANCE first.
             a. provenance refused    → abort. No retrain, no market-data
                                        fetch, no overwrite of the artifact.
             b. ordinary load failure → retrain (existing recovery).
          3. Provenance valid, stale  → retrain (existing staleness policy).
          4. Provenance valid, fresh  → use the loaded model.

        Provenance is checked BEFORE the staleness decision deliberately. The
        previous order checked file age first and retrained a stale artifact
        without ever reading it, so a legacy or mismatched model was silently
        replaced — fetching data and overwriting the file — rather than being
        reported. An artifact that exists must have its provenance
        established before anything can automatically replace it.

        Raises:
            ModelProvenanceError: an artifact exists but its provenance is
                absent, malformed, or does not match this runtime. Propagated
                so startup aborts with an actionable message.
        """
        from core.feature_engineering import FEATURE_NAMES
        from core.hmm_engine import HMMEngine, ModelProvenanceError

        model_file = Path(self._model_path)
        if not model_file.exists():
            logger.info(
                "No HMM model file found at %s. Training from scratch.",
                self._model_path,
            )
            return self._train_hmm()

        # An artifact exists. Establish whether it is usable before any
        # automatic decision can replace it.
        hmm = HMMEngine(self.config.get("hmm", {}))
        try:
            hmm.load(
                self._model_path,
                expected_timeframe=TRAINING_TIMEFRAME,
                expected_symbol=self._primary,
                expected_n_features=len(FEATURE_NAMES),
            )
        except ModelProvenanceError:
            # Deliberately NOT folded into the broad handler below. Retraining
            # here would fetch market data and overwrite the artifact whose
            # provenance is in question, destroying the evidence and doing it
            # silently. The operator must decide.
            logger.critical(
                "Refusing to start: HMM model provenance check failed for %s. "
                "No data was fetched and the artifact was not modified.",
                self._model_path,
            )
            raise
        except Exception as exc:
            # Ordinary corruption / unpickling failure — recoverable.
            logger.warning(
                "Failed to load HMM from %s: %s — retraining.",
                self._model_path, exc,
            )
            return self._train_hmm()

        # Provenance is valid. Now apply the staleness policy.
        mtime = datetime.fromtimestamp(model_file.stat().st_mtime)
        age_days = (datetime.now() - mtime).days
        if age_days > self._model_max_age_days:
            logger.info(
                "HMM model is stale (%d days old, max=%d). Retraining.",
                age_days, self._model_max_age_days,
            )
            return self._train_hmm()

        logger.info(
            "Loading cached HMM model from %s (age=%d days, timeframe=%s, symbol=%s).",
            self._model_path, age_days, hmm.training_timeframe, hmm.training_symbol,
        )
        return hmm

    def _train_hmm(self):
        """
        Fetch historical data, train a new HMMEngine, persist to disk, and return it.
        """
        from core.hmm_engine import HMMEngine

        logger.warning("Training HMM from scratch…")
        training_symbol = self._primary
        bars = self.market_data.get_latest_bars(
            training_symbol, 2000, TRAINING_TIMEFRAME
        )
        features = self.feature_engineer.compute_features(bars)

        hmm = HMMEngine(self.config.get("hmm", {}))
        hmm.fit(features, timeframe=TRAINING_TIMEFRAME, symbol=training_symbol)

        # Ensure output directory exists
        model_file = Path(self._model_path)
        model_file.parent.mkdir(parents=True, exist_ok=True)
        hmm.save(self._model_path)

        logger.warning(
            "HMM trained and saved | n_regimes=%d BIC=%.2f path=%s",
            hmm.n_regimes, hmm.bic, self._model_path,
        )
        return hmm

    # ------------------------------------------------------------------
    # Snapshot persistence
    # ------------------------------------------------------------------

    def _restore_snapshot(self) -> None:
        """
        Restore state from the last saved snapshot JSON.

        On a new calendar day only non-daily fields are restored (daily
        counters and circuit-breaker state are intentionally reset).
        """
        snap_file = Path(self._snapshot_path)
        if not snap_file.exists():
            logger.info("No snapshot file found at %s — starting fresh.", self._snapshot_path)
            return

        try:
            with snap_file.open("r", encoding="utf-8") as fh:
                snap: dict = json.load(fh)
        except Exception as exc:
            logger.warning("Failed to load snapshot from %s: %s", self._snapshot_path, exc)
            return

        # Determine if this is the same calendar day
        snap_time_str = snap.get("snapshot_time", "")
        same_day = False
        if snap_time_str:
            try:
                snap_dt = datetime.fromisoformat(snap_time_str)
                same_day = snap_dt.date() == datetime.now().date()
            except ValueError:
                pass

        # Always restore regime state — for display and continuity. Whether
        # it may authorise exposure is decided by regime freshness, not here.
        self._current_regime_label = snap.get("current_regime", "")
        self._current_regime_confidence = float(snap.get("regime_confidence", 0.0))
        self._current_regime_asof = self._parse_restored_regime_asof(snap)

        lbt = snap.get("last_bar_time", "")
        if lbt:
            try:
                self._last_bar_time = pd.Timestamp(lbt)
            except Exception:
                pass

        if same_day:
            # Restore daily counters only if we're resuming the same day
            trades_today = int(snap.get("trades_today", 0))
            self._trades_this_session = trades_today

        # Restore weekly start equity if the snapshot is from the same ISO week,
        # so weekly P&L accumulates correctly across session restarts.
        snap_weekly_start = float(snap.get("weekly_start_equity", 0.0))
        if snap_weekly_start > 0 and self.tracker is not None:
            try:
                snap_dt = datetime.fromisoformat(snap_time_str) if snap_time_str else None
                same_week = (
                    snap_dt is not None
                    and snap_dt.isocalendar()[:2] == datetime.now().isocalendar()[:2]
                )
                if same_week:
                    self.tracker.set_weekly_start_equity(snap_weekly_start)
                    logger.info(
                        "Weekly start equity restored: $%.2f", snap_weekly_start
                    )
            except Exception:
                pass

        logger.info(
            "Snapshot restored | same_day=%s regime=%s confidence=%.2f",
            same_day, self._current_regime_label, self._current_regime_confidence,
        )

    def _save_snapshot(self) -> None:
        """
        Atomically write the current state to the snapshot file.

        Uses write-then-rename to prevent partial reads: the snapshot is
        serialized to a same-directory temporary file, hardened to
        SNAPSHOT_MODE (0o600), then moved into place with Path.replace().

        The chmod happens before the replacement, not after. Path.replace()
        carries the temp file's mode onto the destination, and a freshly
        created temp file inherits the process umask (0o644 under the common
        022) — so hardening afterwards would leave a window in which the live
        snapshot is group/world readable, and a chmod failure at that point
        would arrive too late to matter. Hardening the temp first means the
        destination is never observable at a looser mode.

        Failures are logged, never raised: losing a snapshot must not stop the
        trading loop. The previous snapshot is left intact in that case,
        because the destination is never opened directly.
        """
        try:
            positions_at_close: dict = {}
            if self.tracker is not None:
                for pos in self.tracker.get_all_positions():
                    positions_at_close[pos.symbol] = {
                        "qty": pos.qty,
                        "entry_price": pos.entry_price,
                        "stop_loss": pos.stop_loss,
                    }

            peak_equity = (
                self.tracker.get_peak_equity()
                if self.tracker is not None
                else 0.0
            )
            weekly_pnl = 0.0
            weekly_pnl_pct = 0.0
            weekly_start_equity = 0.0
            if self.tracker is not None:
                snap_obj = self.tracker.get_snapshot()
                weekly_pnl = snap_obj.weekly_pnl if hasattr(snap_obj, "weekly_pnl") else 0.0
                weekly_pnl_pct = snap_obj.weekly_pnl_pct if hasattr(snap_obj, "weekly_pnl_pct") else 0.0
                weekly_start_equity = getattr(snap_obj, "weekly_start_equity", 0.0)

            cb_status = "clear"
            if self.circuit_breaker is not None:
                cb_status = self.circuit_breaker.status.value

            current_equity = (
                self.tracker.get_portfolio_value()
                if self.tracker is not None
                else 0.0
            )

            snapshot: dict = {
                "current_regime": self._current_regime_label,
                "regime_confidence": self._current_regime_confidence,
                # Explicit tz-aware ISO-8601, never an object repr. None when
                # provenance is unknown, which restores as unknown rather
                # than being back-filled from snapshot_time (R2-A2).
                "regime_asof": (
                    pd.Timestamp(self._current_regime_asof)
                    .tz_convert("UTC").isoformat()
                    if self._current_regime_asof is not None
                    else None
                ),
                "hmm_model_path": self._model_path,
                "last_bar_time": (
                    self._last_bar_time.isoformat()
                    if self._last_bar_time is not None
                    else ""
                ),
                "session_start_equity": self._session_start_equity,
                "current_equity": current_equity,
                "peak_equity": peak_equity,
                "circuit_breaker_status": cb_status,
                "trades_today": self._trades_this_session,
                "weekly_pnl": weekly_pnl,
                "weekly_pnl_pct": weekly_pnl_pct,
                "weekly_start_equity": weekly_start_equity,
                "positions_at_close": positions_at_close,
                "session_id": self.session_id,
                "snapshot_time": datetime.now().isoformat(),
            }

            snap_path = Path(self._snapshot_path)
            tmp_path = snap_path.with_suffix(".tmp")
            with tmp_path.open("w", encoding="utf-8") as fh:
                json.dump(snapshot, fh, indent=2, default=str)
            os.chmod(tmp_path, SNAPSHOT_MODE)
            tmp_path.replace(snap_path)

        except Exception as exc:
            logger.error("_save_snapshot failed: %s", exc, exc_info=True)
            # Never leave a partial temp file behind. The path is recomputed
            # rather than reused from above because the failure may have
            # occurred while building the snapshot dict, before tmp_path was
            # bound. The destination is untouched either way.
            try:
                Path(self._snapshot_path).with_suffix(".tmp").unlink(missing_ok=True)
            except OSError:
                pass

    # ------------------------------------------------------------------
    # Live trading loop
    # ------------------------------------------------------------------

    def run_live(self, dry_run: bool = False, show_dashboard: bool = True) -> None:
        """
        Full live trading loop driven by real-time bar subscriptions.

        Blocks until _shutdown_requested or KeyboardInterrupt.

        Dry-run is a SAFETY FLOOR, not a value to overwrite. The effective
        state is `dry_run OR config['system']['dry_run']`, so an explicit
        input may only ADD suppression, never clear it. `system.dry_run: true`
        therefore still holds under --mode live, which passes dry_run=False.

        Args:
            dry_run:         Request order suppression for this run. Cannot
                             clear suppression already enabled by config.
            show_dashboard:  Launch TerminalDashboard in a daemon thread.
        """
        config_dry_run = bool(self.config.get("system", {}).get("dry_run", False))
        self._dry_run = bool(dry_run) or config_dry_run

        if config_dry_run and not dry_run:
            logger.critical(
                "DRY RUN forced by config system.dry_run=true — no orders will "
                "be submitted, modified, cancelled, or closed this session."
            )

        try:
            self._startup()
        except BaseException as exc:
            # OWNER P1: a startup failure that latched a terminal OPERATOR
            # HOLD (the tracker could not be confirmed stopped) never
            # returns: like `complete_shutdown` (H-5), it waits in the hold,
            # so the PROCESS stays up and the runtime, journal (its
            # exclusive lock) and PID marker stay owned by it until it is
            # terminated. This applies whatever exception reached here once
            # a hold is latched -- the original failure, or an interruption
            # that escaped the hold transition: on the terminal-hold path
            # the hold takes priority over re-raising. Interruptions during
            # the transition were recorded in the hold by
            # `_hold_failed_start`. Otherwise unchanged: the failure is
            # re-raised.
            hold = self.__dict__.get("_shutdown_hold")
            if hold is not None:
                try:
                    hold.setdefault("startup_exception", type(exc).__name__)
                    if isinstance(exc, RuntimeError):
                        logger.critical("Startup failed: %s", exc)
                    logger.critical(
                        "STARTUP FAILED INTO OPERATOR HOLD for session %s: "
                        "%s: %s. Cleanup is NOT confirmed; the process, "
                        "journal and PID marker stay owned; terminate the "
                        "process to end the hold.",
                        getattr(self, "session_id", "?"),
                        type(exc).__name__, exc)
                except BaseException as interrupt:
                    self._record_hold_interrupt(interrupt)
                while True:
                    # H-5, as in `complete_shutdown`: an interruption that
                    # escapes the hold wait (e.g. during its setup, before
                    # its own handler) is recorded, not propagated, and the
                    # wait is re-entered -- ownership retained. Recording,
                    # reporting and the paced re-entry are each guarded so
                    # they cannot open a further escape; the pause keeps a
                    # repeated escape from becoming a busy loop.
                    try:
                        self._operator_hold_wait()
                    except BaseException as interrupt:
                        try:
                            hold.setdefault("absorbed_by_cleanup_owner",
                                            []).append(type(interrupt).__name__)
                            self._log_hold(hold)
                        except BaseException:
                            pass
                        try:
                            time.sleep(SHUTDOWN_HOLD_STATUS_LOG_INTERVAL_SECONDS)
                        except BaseException:
                            pass
            if isinstance(exc, RuntimeError):
                logger.critical("Startup failed: %s", exc)
            raise

        # FROM HERE THE SYSTEM IS RUNNING, AND CLEANUP HAS EXACTLY ONE OWNER:
        # the `finally` below, which does not return until shutdown has
        # COMPLETED (`complete_shutdown`). Nothing in this block calls
        # `shutdown()` itself -- a fatal error raises, falls through to that
        # owner, and is re-raised after cleanup, so it still ends the
        # process nonzero with its original traceback. Signals only call
        # `request_shutdown()`, which the loop below observes.
        try:
            # Dashboard in background daemon thread
            if show_dashboard and self.dashboard is not None:
                dash_thread = threading.Thread(
                    target=self.dashboard.start,
                    name="dashboard",
                    daemon=True,
                )
                dash_thread.start()

            # Subscribe to real-time stock bars
            try:
                self.market_data.subscribe_bars(
                    self._symbols,
                    self._bar_timeframe,
                    self._on_bar,
                )
                logger.warning(
                    "Subscribed to bars for %d symbols on %s timeframe.",
                    len(self._symbols), self._bar_timeframe,
                )
            except Exception as exc:
                logger.critical("Failed to subscribe to bars: %s", exc)
                raise RuntimeError(
                    "failed to subscribe to bars; shutting down") from exc

            # Subscribe to crypto bars (24/7, separate stream)
            if self._crypto_symbols:
                try:
                    self.market_data.subscribe_crypto_bars(
                        self._crypto_symbols,
                        self._on_crypto_bar,
                    )
                    logger.warning(
                        "Subscribed to crypto bars for %s.",
                        self._crypto_symbols,
                    )
                except Exception as exc:
                    logger.warning("Failed to subscribe to crypto bars: %s — continuing without crypto.", exc)

            # Main sleep loop — _on_bar fires from the WebSocket thread
            while not self._shutdown_requested:
                time.sleep(1)
        except KeyboardInterrupt:
            # Without the process handlers installed (they replace SIGINT),
            # Ctrl-C arrives here: treated as a shutdown request.
            logger.warning("KeyboardInterrupt received — shutting down.")
            self.request_shutdown()
        finally:
            self.request_shutdown()
            self.complete_shutdown()

    # ------------------------------------------------------------------
    # Regime provenance (R2-A2)
    # ------------------------------------------------------------------

    @staticmethod
    def _parse_restored_regime_asof(snap: dict) -> Optional[pd.Timestamp]:
        """
        Read `regime_asof` from a restored snapshot, or return None.

        Fails closed on every doubt. A legacy snapshot predating R2-A2 has no
        `regime_asof`, and its age is NOT inferred from `snapshot_time`,
        `last_bar_time`, the file mtime or the restore time: Step 27 observed
        a snapshot written 2026-09-06 carrying a regime computed in June, so
        those fields say nothing about regime age. Backward compatibility
        means a legacy snapshot can LOAD, not that it can TRADE.

        A malformed or naive value returns None with a diagnostic rather than
        raising, so an old snapshot cannot prevent startup. The regime is
        still restored for display; it simply cannot authorise exposure.

        Args:
            snap: Parsed snapshot dict.

        Returns:
            Timezone-aware UTC timestamp, or None when unknown.
        """
        raw = snap.get("regime_asof")
        if raw is None or raw == "":
            if snap.get("current_regime"):
                logger.warning(
                    "Restored regime %r has no regime_asof (legacy snapshot). "
                    "Treating its provenance as UNKNOWN: it will be displayed "
                    "but cannot authorise new exposure until a fresh "
                    "inference runs.", snap.get("current_regime"),
                )
            return None

        try:
            ts = pd.Timestamp(raw)
        except (TypeError, ValueError) as exc:
            logger.error(
                "Restored regime_asof %r is malformed (%s) — treating regime "
                "provenance as UNKNOWN.", raw, exc,
            )
            return None

        if pd.isna(ts):
            logger.error(
                "Restored regime_asof %r parsed to NaT — treating regime "
                "provenance as UNKNOWN.", raw,
            )
            return None

        if ts.tzinfo is None:
            logger.error(
                "Restored regime_asof %r is timezone-naive — treating regime "
                "provenance as UNKNOWN rather than guessing a zone.", raw,
            )
            return None

        return ts.tz_convert("UTC")

    def _regime_is_fresh_for_new_exposure(self) -> bool:
        """
        True if the stored regime may authorise NEW or INCREASED exposure.

        Judged by EQUITY session semantics, because the regime is produced by
        the daily equity HMM. That holds even where the crypto path borrows
        it: a borrowed regime is judged by the market clock that created it.
        Applying the crypto 26-hour rule here would refuse a valid Friday
        regime every Sunday.

        Whether crypto should borrow an equity regime at all is an
        architecture question owned by R6. This only insists the borrowed
        value be truthfully timestamped and current.

        Never raises, so a provenance problem cannot break the loop or block
        risk-reducing work.
        """
        label = self._current_regime_label
        if not label:
            logger.debug("No regime stored yet — no new exposure.")
            return False
        try:
            assert_regime_fresh(
                self._current_regime_asof,
                datetime.now(timezone.utc),
                label=label,
                max_age_days=self._equity_bar_max_age_days,
            )
        except StaleRegimeError as exc:
            logger.warning("Refusing new exposure: %s", exc)
            return False
        except Exception as exc:
            logger.warning(
                "Refusing new exposure — regime freshness check failed for "
                "%s: %s", label, exc,
            )
            return False
        return True

    # ------------------------------------------------------------------
    # Market-data freshness (R2-A1)
    # ------------------------------------------------------------------

    def _bars_are_fresh(self, bars, symbol: str, timeframe: str) -> bool:
        """
        True if *bars* may back a NEW or INCREASED exposure decision.

        Refuses on a stale, missing, malformed, naive or materially future
        newest venue timestamp, logs why, and returns False so the caller can
        skip its decision cycle. Never raises: a data problem must not take
        down the loop, and it must not block risk-REDUCING work either.

        The authoritative clock is `bars.index[-1]`, the venue timestamp. It
        is deliberately not `self._last_bar_time`, which is
        `pd.Timestamp.now()` at callback arrival and moves even when the data
        does not -- the live snapshot currently carries a June `last_bar_time`
        beside a September `snapshot_time` for exactly that reason.

        `now` is passed explicitly to keep the predicate itself testable.
        """
        from core.market_data import MarketData

        try:
            latest = assert_bars_fresh(
                bars,
                symbol=symbol,
                timeframe=timeframe,
                now=datetime.now(timezone.utc),
                is_crypto=MarketData._is_crypto(symbol),
                equity_max_age_days=self._equity_bar_max_age_days,
                crypto_max_age=self._crypto_bar_max_age,
            )
        except StaleMarketDataError as exc:
            # WARNING, not CRITICAL: one stale reading is an ordinary market
            # or vendor condition. Persistent-stale escalation is R2-A4.
            logger.warning(
                "Refusing decision on stale market data: %s", exc
            )
            return False
        except Exception as exc:      # malformed `now`, unexpected shape
            logger.warning(
                "Refusing decision — market-data freshness check failed for "
                "%s %s: %s", symbol, timeframe, exc,
            )
            return False

        logger.debug(
            "Market data fresh: %s %s newest=%s", symbol, timeframe,
            latest.isoformat(),
        )
        return True

    # ------------------------------------------------------------------
    # Equity feed health (R2-A4)
    # ------------------------------------------------------------------

    def _failed_observation_label(self, bars) -> object:
        """
        Best-effort truthful venue provenance for a refused equity cycle.

        Returns the newest venue observation in *bars* when the frame is
        structurally valid -- which it usually is, since a merely STALE window
        parses perfectly well -- and the string "unavailable" when it is not.

        Deliberately never `self._last_bar_time`: that is
        `pd.Timestamp.now()` at callback arrival and moves even when the data
        does not. The live snapshot currently carries a June `last_bar_time`
        beside a September `snapshot_time` for exactly that reason, so
        reporting it as the failed observation would be worse than reporting
        nothing. Never `snapshot_time`, and never a manufactured current time.
        """
        try:
            return latest_bar_timestamp(
                bars, symbol=self._primary, timeframe=self._bar_timeframe
            )
        except Exception:
            return "unavailable"

    def _record_equity_feed_failure(self, bars) -> None:
        """
        Count one consecutive R2-A1 equity market-data failure and escalate
        once at the configured threshold.

        This changes NO exposure decision. A1 already refused this cycle, and
        it refused the first one too -- new exposure has been blocked since
        failure #1. What A4 adds is persistent feed-health state, a single
        escalation, and recovery observability, so an operator can tell one
        transient stale reading from a feed that has stopped advancing.

        Equity only. `_on_crypto_bar` never calls this: crypto has its own
        24/7 clock and fires per symbol per minute, so mixing it into one
        counter would hit the threshold within three minutes of a hiccup
        while a genuine equity outage took three sessions. Only A1
        market-data failures count -- a stale regime, an HMM error, a risk
        rejection or a dry-run refusal are different faults.
        """
        self._missed_bars += 1
        if self._missed_bars == 1:
            self._stale_since = pd.Timestamp.now()

        if self._missed_bars < self._max_missed_bars:
            # A1's WARNING is the ordinary record for a single stale cycle.
            return

        if self._feed_degraded:
            # Already degraded: keep counting, but do not repeat the CRITICAL
            # or re-fire the alert on every subsequent bar.
            return

        self._feed_degraded = True
        observed = self._failed_observation_label(bars)
        logger.critical(
            "EQUITY MARKET-DATA FEED DEGRADED — %s %s: %d consecutive "
            "freshness failures (threshold %d). Newest venue observation: "
            "%s. New exposure has already been refused since failure #1 by "
            "the market-data freshness gate; this is the persistence "
            "threshold, not the point at which blocking began. "
            "Risk-reducing operations — stop tightening, cancellation, "
            "closing and liquidation — remain available.",
            self._primary, self._bar_timeframe, self._missed_bars,
            self._max_missed_bars, observed,
        )
        if self.alert_manager is not None:
            try:
                self.alert_manager.data_feed_down(self._missed_bars, observed)
            except Exception as exc:      # alerting must not break the loop
                logger.warning("data_feed_down alert failed: %s", exc)

    def _resolve_quantity_rules(self, symbol: str):
        """
        Resolve and cache the venue quantity rules for *symbol* (R2-B3c).

        The narrow resolver injected into OrderExecutor. Returns validated
        `QuantityRules`, or None when they could not be resolved.

        Three outcomes, deliberately distinguished:

          * cached rules            -> returned with no network call
          * resolved and valid      -> cached for the process lifetime
          * unresolved (transient)  -> None, and NOT cached

        A malformed-metadata `QuantityPolicyError` is allowed to PROPAGATE
        rather than becoming None, so the executor can tell "the broker sent
        something impossible" (investigate) from "we could not reach it"
        (may work next cycle). Neither is cached.

        Best-effort by design: an unresolvable symbol refuses that crypto
        BUY and nothing else. It does not stop startup, does not touch
        equities, and does not block risk-reducing SELLs -- this gap is far
        less severe than R2-B3a's double-fill paths, and a global
        availability dependency would be a worse trade than the gap itself.
        """
        from core.quantity_policy import quantity_rules_from_asset

        cached = self._quantity_rules_cache.get(symbol)
        if cached is not None:
            return cached

        try:
            raw = self.client.get_asset_quantity_rules(symbol)
        except Exception as exc:
            logger.warning(
                "venue quantity rules unresolved for %s (%s: %s); a crypto "
                "BUY for it will be refused until they resolve.",
                symbol, type(exc).__name__, exc)
            return None

        # QuantityPolicyError propagates on purpose -- see the docstring.
        rules = quantity_rules_from_asset(raw, symbol=symbol)
        self._quantity_rules_cache[symbol] = rules
        return rules

    def _prefetch_quantity_rules(self) -> None:
        """
        Warm the quantity-rules cache for the configured crypto universe.

        BEST EFFORT, and deliberately not a fail-stop. A failure here is
        logged and startup continues: equities and every risk-reducing path
        remain fully available, and a crypto BUY that needs an unresolved
        rule refuses on its own at the execution boundary. Turning a
        metadata network hiccup into a refusal to start would be a broader
        availability dependency than this gap warrants.
        """
        for symbol in (self._crypto_symbols or []):
            try:
                if self._resolve_quantity_rules(symbol) is not None:
                    continue
                logger.warning(
                    "startup: venue quantity rules unavailable for %s; "
                    "crypto BUYs for it will refuse until resolved.", symbol)
            except Exception as exc:
                logger.warning(
                    "startup: venue quantity rules for %s are unusable "
                    "(%s: %s); crypto BUYs for it will refuse.",
                    symbol, type(exc).__name__, exc)

    def _record_quote_gate_outcome(self, signal, decision) -> None:
        """
        Track consecutive execution-quote-gate refusals and escalate once.

        Changes NO exposure decision. The gate already refused this signal
        inside `RiskManager.validate_signal`, and it refused the first one
        too -- new exposure has been blocked since refusal #1. What this adds
        is persistence state and a single alert, so an operator can tell one
        transient wide print from a feed that has stopped being usable.

        BUY ONLY, in both directions. A `sell` is not gated, so it produces
        no evidence about quote health: it must neither increment a counter
        nor CLEAR one. Letting an ordinary reduction wipe accumulated
        degradation state would hide a persistently unusable feed behind
        routine rebalancing.

        RESET SEMANTICS -- the deliberate choice. An approved BUY cannot
        identify WHICH earlier reason recovered: the decision carries one
        outcome, not a per-reason report, and a quote that is fresh and
        narrow tells us every quote fault for that symbol has cleared. So a
        successful gate passage clears ALL quote/spread counters and latches
        for that symbol, rather than requiring a per-reason success signal
        that does not exist and could not be synthesised without inventing
        one. The alternative -- decrementing only the reason that last
        failed -- would leave a stale QUOTE_STALE counter alive after the
        feed recovered, and it would eventually alert on a fault that was
        already over.

        Rejections for NON-gate reasons (duplicate, exposure cap, circuit
        breaker) neither increment nor clear: they say nothing about the
        quote, and treating them as recovery would clear real degradation on
        an unrelated refusal.
        """
        if str(getattr(signal, "side", "")).lower() != "buy":
            return

        symbol = str(getattr(signal, "symbol", "") or "")
        if not symbol:
            return

        # Self-initialising rather than assuming __init__ ran. Both decision
        # methods wrap this call in a broad `except Exception`, so an
        # AttributeError here would be swallowed and would silently abort the
        # whole cycle -- turning an observability helper into a trading
        # outage. Cheap insurance against any construction path that bypasses
        # __init__.
        if not hasattr(self, "_quote_gate_rejections"):
            self._quote_gate_rejections = {}
        if not hasattr(self, "_quote_gate_alerted"):
            self._quote_gate_alerted = set()

        if getattr(decision, "approved", False):
            # Gate passed: this symbol's quote is fresh, structurally sound
            # and inside its spread bound. Clear everything for it.
            for key in [k for k in self._quote_gate_rejections if k[0] == symbol]:
                del self._quote_gate_rejections[key]
            for key in [k for k in self._quote_gate_alerted if k[0] == symbol]:
                self._quote_gate_alerted.discard(key)
            return

        reason = getattr(decision, "reason", None)
        if reason not in QUOTE_GATE_REJECTION_REASONS:
            return

        key = (symbol, reason.value)
        count = self._quote_gate_rejections.get(key, 0) + 1
        self._quote_gate_rejections[key] = count

        if count < QUOTE_GATE_ALERT_THRESHOLD:
            # The RiskManager's own durable log_rejection record is the
            # ordinary evidence for a single refusal.
            return
        if key in self._quote_gate_alerted:
            # Already escalated: keep counting, do not re-alert.
            return

        self._quote_gate_alerted.add(key)
        logger.warning(
            "EXECUTION-QUOTE GATE: %s refused %d consecutive BUY signals for "
            "%s (threshold %d). New exposure has been blocked since refusal "
            "#1; this is the persistence threshold, not where blocking "
            "began. Risk-reducing operations -- reductions, stop tightening, "
            "closing and liquidation -- remain available.",
            reason.value, count, symbol, QUOTE_GATE_ALERT_THRESHOLD,
        )
        alert_manager = getattr(self, "alert_manager", None)
        if alert_manager is not None:
            try:
                alert_manager.order_rejected(symbol, reason.value, count)
            except Exception as exc:      # alerting must not break the loop
                logger.warning("order_rejected alert failed: %s", exc)

    def _record_equity_feed_recovery(self) -> None:
        """
        Clear feed-health state after a fresh R2-A1 equity cycle.

        Self-clearing by design: one fresh cycle is enough, and the caller
        continues its normal decision path in the same cycle. Nothing latches
        and nothing persists, so a restart re-earns degraded status from
        observation.

        A DATA_FEED_RESTORED alert fires only if the degradation threshold was
        actually reached. A run of one or two failures that recovers on its
        own resets silently -- alerting on it would train an operator to
        ignore the channel.
        """
        previous_count = self._missed_bars
        if previous_count == 0 and not self._feed_degraded:
            return

        if self._feed_degraded:
            downtime_minutes = 0.0
            if self._stale_since is not None:
                downtime_minutes = max(
                    (pd.Timestamp.now() - self._stale_since).total_seconds() / 60.0,
                    0.0,
                )
            logger.info(
                "EQUITY MARKET-DATA FEED RESTORED — %s %s: fresh venue data "
                "returned after %d consecutive freshness failures and %.1f "
                "minutes. Normal new-exposure processing resumes in this "
                "cycle.",
                self._primary, self._bar_timeframe, previous_count,
                downtime_minutes,
            )
            if self.alert_manager is not None:
                try:
                    self.alert_manager.data_feed_restored(downtime_minutes)
                except Exception as exc:
                    logger.warning("data_feed_restored alert failed: %s", exc)

        self._missed_bars = 0
        self._stale_since = None
        self._feed_degraded = False

    # ------------------------------------------------------------------
    # Bar handler (WebSocket callback)
    # ------------------------------------------------------------------

    def _on_bar(self, symbol: str, bar_series: pd.Series) -> None:
        """
        Process a new bar for *symbol*.  Called from the WebSocket thread.

        Steps:
          1. Update timing counters.
          2. Compute features on recent history (no future data).
          3. Predict regime.
          4. Update position tracker.
          5. Compute allocation; rebalance if needed.
          6. Update trailing stops.
          7. Evaluate circuit breaker; close positions if newly halted.
          8. Check weekly retrain schedule.
          9. Save snapshot.
        """
        # ADMISSION IS CLOSED FOR GOOD once shutdown has begun -- also while
        # a refused shutdown awaits its retry. A late bar does no work.
        if getattr(self, "_shutdown_requested", False):
            return
        # Only act on bars for the primary symbol to avoid redundant full-cycle calls
        if symbol != self._primary:
            return

        try:
            # 1. Timing
            self._last_bar_time = pd.Timestamp.now()

            # 2. Fetch recent bars and compute features (strict no-lookahead: n=1500)
            bars = self.market_data.get_latest_bars(self._primary, 1500, self._bar_timeframe)

            # 2a. Market-data freshness gate (R2-A1). Placed BEFORE feature
            # engineering so stale bars cannot reach the FeatureEngineer, the
            # HMM, the current regime, signal generation, risk validation or
            # the executor. Skipping the cycle holds the last regime and
            # leaves existing positions and their stops alone.
            #
            # The feed-health counter (R2-A4) is updated from the RESULT of
            # this gate, not from the fact that _on_bar was invoked. The reset
            # used to sit above this gate, which meant a refused cycle still
            # cleared the counter and the threshold could never be reached.
            if not self._bars_are_fresh(
                bars, self._primary, self._bar_timeframe
            ):
                self._record_equity_feed_failure(bars)
                return

            # A1 passed: the feed is healthy. Recover feed-health state and
            # continue the normal decision path in this SAME cycle -- recovery
            # must not cost an extra bar.
            self._record_equity_feed_recovery()

            features = self.feature_engineer.compute_features(bars)

            # 3. Predict regime (thread-safe read of self.hmm)
            with self._hmm_lock:
                hmm = self.hmm

            try:
                regime = hmm.predict_regime(features)
            except Exception as exc:
                logger.warning("predict_regime failed: %s — holding last regime.", exc)
                return

            # Regime provenance (R2-A2). regime.timestamp is
            # features.index[-1], i.e. the venue bar timestamp preserved
            # through feature engineering. Validated before it is stored so a
            # regime with unusable provenance never becomes the stored one.
            try:
                regime_asof = regime_asof_from_state(regime)
            except StaleRegimeError as exc:
                logger.error(
                    "Refusing to store regime %s: %s", regime.label, exc
                )
                return

            old_label = self._current_regime_label
            self._current_regime_label = regime.label
            label_cell = getattr(self, "_regime_label_cell", None)
            if label_cell is not None:
                label_cell[0] = regime.label
            self._current_regime_confidence = regime.probability
            self._current_regime_asof = regime_asof

            # Track regime distribution for session summary
            self._regime_distribution[regime.label] = (
                self._regime_distribution.get(regime.label, 0) + 1
            )

            # Fire alert and log on confirmed regime change
            if old_label and old_label != regime.label and regime.is_confirmed:
                try:
                    self.alert_manager.regime_changed(old_label, regime.label, regime.probability)
                except Exception:
                    pass
                if self._trade_logger is not None:
                    try:
                        self._trade_logger.log_regime_change(old_label, regime.label, regime.probability)
                    except Exception:
                        pass

            # 4. Update position tracker with current regime
            self.tracker.update_current_regime(regime.label)

            # 5. Compute allocation target
            current_weights = self.tracker.get_weights()
            try:
                allocation = self.strategy.compute_allocation(regime, current_weights, 0.0)
            except Exception as exc:
                logger.warning("compute_allocation failed: %s", exc)
                return

            # Rebalance if weights have drifted enough
            if self.strategy.should_rebalance(current_weights, allocation.symbol_weights):
                portfolio_value = self.tracker.get_portfolio_value()
                portfolio_state = self._build_portfolio_state()

                for sym, target_w in allocation.symbol_weights.items():
                    current_w = current_weights.get(sym, 0.0)
                    # Determine direction of change
                    if target_w > current_w:
                        side = "buy"
                    elif target_w < current_w * 0.9:
                        side = "sell"
                    else:
                        continue

                    # Build a Signal-like structure via TradeSignal
                    try:
                        sym_bars = self.market_data.get_latest_bars(sym, 60, self._bar_timeframe)
                        entry_price = float(sym_bars["close"].iloc[-1])
                        atr = _compute_atr(sym_bars, window=14)
                        stop_loss = entry_price - 2.0 * atr
                    except Exception:
                        entry_price = 1.0
                        atr = 0.01
                        stop_loss = entry_price * 0.95

                    from core.regime_strategies import Signal
                    sig = Signal(
                        symbol=sym,
                        direction=Direction.LONG if side == "buy" else Direction.FLAT,
                        confidence=regime.probability,
                        entry_price=entry_price,
                        stop_loss=stop_loss,
                        take_profit=None,
                        position_size_pct=target_w,
                        leverage=allocation.leverage,
                        regime_id=regime.state_id,
                        regime_name=regime.label,
                        regime_probability=regime.probability,
                        timestamp=regime.timestamp,
                        reasoning=f"rebalance: {current_w:.3f} → {target_w:.3f}",
                        strategy_name="Orchestrator",
                    )

                    trade_signal = self._signal_to_trade_signal(sig)
                    risk_decision = self.risk_manager.validate_signal(trade_signal, portfolio_state)
                    self._record_quote_gate_outcome(trade_signal, risk_decision)

                    if risk_decision.approved:
                        if not self._dry_run:
                            # IDENTITY IS MINTED HERE, NOT IN THE EXECUTOR
                            # (audit F17-5). This is the earliest point at
                            # which ONE logical trading decision is
                            # unambiguously known: the symbol, side, target
                            # weight, price evidence and the risk verdict
                            # are all fixed, and the decision has been
                            # approved. Naming it here rather than inside
                            # submit_order is what makes the name survive a
                            # caller re-entry -- an identity born on entry
                            # to the executor cannot.
                            #
                            # ONE INTENT PER ORDER, NOT PER CALLBACK. This
                            # sits inside the per-symbol loop, so a bar that
                            # approves three symbols mints three distinct
                            # trade_ids. The identity belongs to the order
                            # decision, never to the callback.
                            #
                            # INSIDE THE DRY-RUN BRANCH, DELIBERATELY. A
                            # dry-run decision mints nothing: an identity
                            # for an order that provably never reached the
                            # broker would, once write-before-submit lands,
                            # become a record that replay reports as needing
                            # reconciliation forever.
                            intent = new_intent(
                                self.order_executor.generate_trade_id(),
                                IntentKind.ENTRY,
                                1,
                            )
                            try:
                                from core.order_executor import \
                                    is_shutdown_not_submitted
                                result = self.order_executor.submit_order(
                                    trade_signal, risk_decision, intent=intent)
                                # OBS-C1: the D-7 zero-send refusal (shutdown
                                # closed admission before the send) is not a
                                # submission -- it is neither counted nor
                                # logged as one. Every other return, including
                                # any success=False that may carry exposure,
                                # keeps the existing accounting.
                                if is_shutdown_not_submitted(result):
                                    logger.warning(
                                        "Order not submitted (shutdown closed "
                                        "mutation admission): %s %s "
                                        "weight=%.3f", sym, side, target_w,
                                    )
                                else:
                                    self.risk_manager.increment_trade_count()
                                    self._trades_this_session += 1
                                    logger.info(
                                        "Order submitted: %s %s weight=%.3f",
                                        sym, side, target_w,
                                    )
                            except Exception as exc:
                                logger.error("submit_order failed for %s: %s", sym, exc)
                        else:
                            logger.info(
                                "[DRY RUN] Would submit: %s %s weight=%.3f",
                                sym, side, target_w,
                            )
                    else:
                        logger.info(
                            "Signal rejected for %s: %s",
                            sym, risk_decision.reason.value,
                        )

            # 6. Update trailing stops
            self._update_trailing_stops(regime)

            # 7. CIRCUIT-BREAKER OBSERVATION ONLY (circuit-breaker L1).
            #
            # The bar thread no longer EVALUATES the breaker: the risk-off
            # worker is the sole evaluator, from exact account equity and
            # durable baselines. The old step computed drawdown from the
            # tracker's startup-only equity and, on a trip, called
            # `close_all_positions` directly -- an unprotected liquidation
            # that is retired here and deliberately NOT replaced until the
            # protected liquidation path exists.
            #
            # A halt already stops new strategy exposure through the
            # existing checks (signal validation, the crypto path). This
            # step only reports the halt once, and it does NOT consume the
            # worker's trip latch: that is reserved for the future sole
            # liquidation consumer.
            try:
                if (self.circuit_breaker.is_halted()
                        and not getattr(self, "_cb_halt_alerted", False)):
                    self._cb_halt_alerted = True
                    self._cb_events_this_session += 1
                    status = self.circuit_breaker.status.value
                    logger.critical(
                        "Circuit breaker HALTED: %s. New strategy exposure "
                        "is blocked; no automatic liquidation is performed "
                        "in this build.", status)
                    try:
                        # History is a read; the trip latch is untouched.
                        history = self.circuit_breaker.get_history()
                        drawdown = (history[-1].get("peak_dd", 0.0)
                                    if history else 0.0)
                        self.alert_manager.circuit_breaker_triggered(
                            reason=status, drawdown=drawdown)
                    except Exception:
                        pass
            except Exception as exc:
                logger.warning("Circuit breaker observation error: %s", exc)

            # 8. Weekly retrain check
            self._check_weekly_retrain()

            # 9. Update logger context so equity/regime appear in every log line
            if self._trade_logger is not None and self.tracker is not None:
                try:
                    positions = self.tracker.get_all_positions()
                    equity = self.tracker.get_portfolio_value()
                    snap_obj = self.tracker.snapshot()
                    daily_pnl = snap_obj.get("daily_pnl", 0.0) if isinstance(snap_obj, dict) else 0.0
                    self._trade_logger.set_context(
                        regime=regime.label,
                        regime_probability=regime.probability,
                        equity=equity,
                        position_count=len(positions),
                        daily_pnl=daily_pnl,
                    )
                except Exception:
                    pass

            # 10. Persist snapshot
            self._save_snapshot()

            # Update dashboard if running
            if self.dashboard is not None:
                try:
                    self.dashboard.update({
                        "snapshot": self.tracker.snapshot(),
                        "regime": regime.label,
                        "regime_confidence": regime.probability,
                    })
                except Exception:
                    pass

        except Exception as exc:
            logger.error("_on_bar unhandled error: %s", exc, exc_info=True)

    # ------------------------------------------------------------------
    # Crypto bar handler
    # ------------------------------------------------------------------

    def _on_crypto_bar(self, symbol: str, bar: dict) -> None:
        """
        Process a new 1-minute crypto bar. Uses the last known stock-market
        regime to decide target allocation, then rebalances the crypto position
        if drift exceeds the threshold.

        Called from the CryptoDataStream thread; must be thread-safe.
        """
        # ADMISSION IS CLOSED FOR GOOD once shutdown has begun -- also while
        # a refused shutdown awaits its retry. A late bar does no work.
        if getattr(self, "_shutdown_requested", False):
            return
        try:
            # All subsystems are None until _startup() completes; guard defensively.
            if (self.circuit_breaker is None or self.tracker is None
                    or self.strategy is None or self.market_data is None
                    or self.risk_manager is None or self.order_executor is None):
                return

            if self.circuit_breaker.is_halted():
                return

            if not self._crypto_symbols:
                return

            # Use last known regime, or skip if none yet
            regime_label = self._current_regime_label
            regime_confidence = self._current_regime_confidence
            if not regime_label:
                return

            # Regime freshness gate (R2-A2). The crypto path borrows the
            # equity regime, so a stale or unknown-provenance regime must not
            # authorise a new crypto position. Step 27 saw a June regime drive
            # this path on September 6 because nothing recorded its age.
            if not self._regime_is_fresh_for_new_exposure():
                return
            regime_asof = self._current_regime_asof

            portfolio_value = self.tracker.get_portfolio_value()
            if portfolio_value <= 0:
                return

            # Compute target crypto weight per symbol:
            #   stock_total_alloc × crypto_allocation_scale / n_crypto_symbols
            current_weights = self.tracker.get_weights()
            try:
                import numpy as np
                from core.hmm_engine import RegimeState
                # timestamp is the REAL observation behind the borrowed
                # regime, not the local clock. Stamping pd.Timestamp.now()
                # here is what made a three-month-old regime look current.
                dummy_regime = RegimeState(
                    label=regime_label,
                    state_id=0,
                    probability=regime_confidence,
                    state_probabilities=np.array([regime_confidence]),
                    timestamp=regime_asof,
                    is_confirmed=True,
                    consecutive_bars=3,
                )
                alloc = self.strategy.compute_allocation(dummy_regime, current_weights, 0.0)
                stock_total_alloc = sum(alloc.symbol_weights.values())
            except Exception:
                stock_total_alloc = 0.40  # conservative default

            rebalance_threshold: float = (
                self.config.get("strategy", {}).get("rebalance_threshold", 0.03)
            )

            n_crypto = len(self._crypto_symbols)
            per_crypto_weight = (stock_total_alloc * self._crypto_allocation_scale) / max(n_crypto, 1)

            # Only rebalance the symbol that triggered this bar
            current_w = current_weights.get(symbol, 0.0)
            target_w = per_crypto_weight

            needs_rebalance = (
                (target_w > 0.0 and current_w == 0.0)
                or abs(target_w - current_w) > rebalance_threshold
            )

            if not needs_rebalance:
                return

            side = "buy" if target_w > current_w else "sell"

            # Market-data freshness gate (R2-A1) for this symbol's own daily
            # window. Deliberately OUTSIDE the try below: that block swallows
            # every exception and falls back to the stream bar or a literal
            # 1.0 price, so a refusal raised inside it would be discarded and
            # the signal built anyway.
            #
            # Alpaca returns the current in-progress UTC day for crypto, and
            # that partial bar is accepted here -- it is maximally fresh. Its
            # incompleteness is a separate defect owned by R6.
            fresh_bars = self.market_data.get_latest_bars(symbol, 60, "1Day")
            if not self._bars_are_fresh(fresh_bars, symbol, "1Day"):
                return
            # Truthful crypto market-data provenance for this signal (R2-A3).
            crypto_bar_asof = pd.Timestamp(fresh_bars.index[-1]).tz_convert("UTC")

            try:
                sym_bars = fresh_bars
                entry_price = float(sym_bars["close"].iloc[-1]) if not sym_bars.empty else float(bar.get("close", 1.0))
                atr = _compute_atr(sym_bars, window=14) if not sym_bars.empty else entry_price * 0.02
                stop_loss = entry_price - 2.0 * atr
            except Exception:
                entry_price = float(bar.get("close", 1.0))
                atr = entry_price * 0.02
                stop_loss = entry_price * 0.95

            from core.regime_strategies import Signal
            sig = Signal(
                symbol=symbol,
                direction=Direction.LONG if side == "buy" else Direction.FLAT,
                confidence=regime_confidence,
                entry_price=entry_price,
                stop_loss=stop_loss,
                take_profit=None,
                position_size_pct=target_w,
                leverage=1.0,
                regime_id=0,
                regime_name=regime_label,
                regime_probability=regime_confidence,
                # The CRYPTO bar timestamp (R2-A3), not the local clock and
                # not the equity regime's asof. Crypto market data and the
                # borrowed equity regime are deliberately separate clocks:
                # a 24/7 feed judged by age, a daily regime judged by NYSE
                # sessions.
                timestamp=crypto_bar_asof,
                reasoning=f"crypto rebalance: {current_w:.3f} → {target_w:.3f}",
                strategy_name="Orchestrator",
            )

            trade_signal = self._signal_to_trade_signal(
                sig, market_data_asof=crypto_bar_asof
            )
            portfolio_state = self._build_portfolio_state()
            risk_decision = self.risk_manager.validate_signal(trade_signal, portfolio_state)
            self._record_quote_gate_outcome(trade_signal, risk_decision)

            if risk_decision.approved:
                if not self._dry_run:
                    # Identity ownership, identical to the equity path above
                    # (audit F17-5) -- same seam, same ENTRY/1 shape, same
                    # placement inside the non-dry-run branch. The symmetry
                    # is the property: one ownership model, not two that
                    # happen to agree today.
                    intent = new_intent(
                        self.order_executor.generate_trade_id(),
                        IntentKind.ENTRY,
                        1,
                    )
                    try:
                        from core.order_executor import \
                            is_shutdown_not_submitted
                        result = self.order_executor.submit_order(
                            trade_signal, risk_decision, intent=intent)
                        # OBS-C1: identical rule to the equity site above.
                        if is_shutdown_not_submitted(result):
                            logger.warning(
                                "Crypto order not submitted (shutdown closed "
                                "mutation admission): %s %s weight=%.3f",
                                symbol, side, target_w)
                        else:
                            self.risk_manager.increment_trade_count()
                            self._trades_this_session += 1
                            logger.info("Crypto order submitted: %s %s weight=%.3f", symbol, side, target_w)
                    except Exception as exc:
                        logger.error("Crypto submit_order failed for %s: %s", symbol, exc)
                else:
                    logger.info("[DRY RUN] Crypto would submit: %s %s weight=%.3f", symbol, side, target_w)
            else:
                logger.debug("Crypto signal rejected for %s: %s", symbol, risk_decision.reason.value)

        except Exception as exc:
            logger.error("_on_crypto_bar unhandled error for %s: %s", symbol, exc, exc_info=True)

    # ------------------------------------------------------------------
    # Signal / portfolio helpers
    # ------------------------------------------------------------------

    def _signal_to_trade_signal(self, sig, *, market_data_asof=None):
        """
        Convert a regime_strategies.Signal to a risk_manager.TradeSignal.

        Carries provenance through (R2-A3). This conversion used to DROP
        `sig.timestamp` -- the venue bar timestamp that
        `RegimeState.timestamp` had faithfully preserved -- after which
        `TradeSignal.timestamp` defaulted to `time.time()` and the executor
        had no way to know how old the data behind a signal was. That is the
        gap this closes.

        Args:
            sig:              regime_strategies.Signal.
            market_data_asof: Newest venue observation behind the decision.
                              Defaults to `sig.timestamp`, which for the
                              equity path IS the bar timestamp. The crypto
                              path passes its own crypto bar timestamp
                              explicitly, because its market feed and its
                              borrowed regime are different clocks.

        Nothing here manufactures a timestamp: if provenance is genuinely
        unknown it stays None and fails closed at execution.
        """
        from core.risk_manager import TradeSignal

        side = "buy" if sig.direction == Direction.LONG else "sell"
        asof = market_data_asof if market_data_asof is not None else sig.timestamp
        return TradeSignal(
            symbol=sig.symbol,
            side=side,
            entry_price=sig.entry_price,
            stop_loss=sig.stop_loss,
            proposed_weight=sig.position_size_pct,
            sector="unknown",
            bid=0.0,
            ask=0.0,
            market_data_asof=asof,
            regime_asof=self._current_regime_asof,
            regime_name=sig.regime_name,
            confidence=sig.confidence,
            leverage=sig.leverage,
        )

    def _build_portfolio_state(self):
        """Build a PortfolioState from tracker + circuit_breaker state."""
        from core.risk_manager import PortfolioState

        positions_mv: dict[str, float] = {}
        for pos in self.tracker.get_all_positions():
            positions_mv[pos.symbol] = pos.qty * pos.current_price

        equity = self.tracker.get_portfolio_value()
        snap = self.tracker.snapshot()
        buying_power = snap.get("cash", equity * 0.2)  # fallback estimate

        return PortfolioState(
            equity=equity,
            buying_power=buying_power,
            positions=positions_mv,
            sector_exposure={},
            trades_today=self._trades_this_session,
            daily_start_equity=equity - snap.get("daily_pnl", 0.0),
            weekly_start_equity=0.0,
            peak_equity=self.tracker.get_peak_equity(),
        )

    # ------------------------------------------------------------------
    # Trailing stop management
    # ------------------------------------------------------------------

    def _update_trailing_stops(self, regime) -> None:
        """
        Tighten trailing stops based on ATR and regime volatility category.

        ATR multiplier mapping:
          - Label contains "low"                      → 2.0×
          - Label contains "high" / "crash" / "bear"  → 4.0×
          - Otherwise                                  → 3.0×

        Skips if:
          - regime label contains "uncertainty"
          - regime is not confirmed
        """
        label_lower = regime.label.lower()
        if "uncertainty" in label_lower:
            return
        if not regime.is_confirmed:
            return

        if "low" in label_lower:
            atr_mult = 2.0
        elif any(word in label_lower for word in ("high", "crash", "bear")):
            atr_mult = 4.0
        else:
            atr_mult = 3.0

        for pos in self.tracker.get_all_positions():
            try:
                sym_bars = self.market_data.get_latest_bars(pos.symbol, 30, self._bar_timeframe)
                current_price = float(sym_bars["close"].iloc[-1])
                atr = _compute_atr(sym_bars, window=14)
                new_stop = current_price - atr_mult * atr

                # Only tighten — never widen
                if new_stop > pos.stop_loss:
                    old_stop = pos.stop_loss
                    # Update in-memory position directly (works after restart)
                    pos.stop_loss = new_stop
                    # Also tighten the executor's LOCAL order record (if one
                    # exists). This is bookkeeping only: no broker stop order
                    # exists and none is modified -- the trailing stop is
                    # local state, not venue-enforced protection.
                    if not self._dry_run:
                        self.order_executor.modify_stop(pos.symbol, new_stop)
                    else:
                        logger.info(
                            "[DRY RUN] Would tighten local trailing stop: "
                            "%s %.4f -> %.4f",
                            pos.symbol, old_stop, new_stop,
                        )
                    logger.debug(
                        "Trailing stop tightened: %s %.4f → %.4f",
                        pos.symbol, old_stop, new_stop,
                    )
            except Exception as exc:
                logger.debug("_update_trailing_stops failed for %s: %s", pos.symbol, exc)

    # ------------------------------------------------------------------
    # Background retrain
    # ------------------------------------------------------------------

    def _check_weekly_retrain(self) -> None:
        """
        On the configured retrain_day, kick off a background retrain if not
        already done today.
        """
        today = datetime.now().date()
        day_name = today.strftime("%A")  # e.g. "Monday"

        if day_name != self._retrain_day:
            return
        if self._last_retrain_date == today:
            return

        self._last_retrain_date = today
        retrain_thread = threading.Thread(
            target=self._retrain_background,
            name="hmm-retrain",
            daemon=True,
        )
        retrain_thread.start()
        logger.info("Background HMM retrain thread started for %s.", today)

    def _retrain_background(self) -> None:
        """
        Train a new HMM in a background thread.

        Validates the new model's BIC is not more than 5 % worse than the
        current model before atomically swapping self.hmm.
        """
        from core.hmm_engine import HMMEngine

        logger.info("Background retrain started.")
        try:
            training_symbol = self._primary
            bars = self.market_data.get_latest_bars(
                training_symbol, 2000, TRAINING_TIMEFRAME
            )
            features = self.feature_engineer.compute_features(bars)

            new_hmm = HMMEngine(self.config.get("hmm", {}))
            new_hmm.fit(
                features, timeframe=TRAINING_TIMEFRAME, symbol=training_symbol
            )

            with self._hmm_lock:
                current_bic = self.hmm.bic if self.hmm is not None else float("inf")

            if new_hmm.bic <= current_bic * 1.05:
                # Save to disk first
                model_file = Path(self._model_path)
                model_file.parent.mkdir(parents=True, exist_ok=True)
                new_hmm.save(self._model_path)

                with self._hmm_lock:
                    self.hmm = new_hmm
                # Update strategy mapping to new regime layout
                self.strategy.initialize(new_hmm.regime_info)

                logger.warning(
                    "Background retrain complete — new BIC=%.2f (was %.2f).",
                    new_hmm.bic, current_bic,
                )
            else:
                logger.warning(
                    "Background retrain rejected — new BIC=%.2f > 1.05 × current=%.2f.",
                    new_hmm.bic, current_bic,
                )
        except Exception as exc:
            logger.error("_retrain_background failed: %s", exc, exc_info=True)

    # ------------------------------------------------------------------
    # Shutdown
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # Shutdown (D8-A): request, one owner, retry until complete
    # ------------------------------------------------------------------

    def request_shutdown(self) -> None:
        """
        Close admission. SIGNAL-SAFE: sets one flag and does nothing else --
        no cleanup, no logging, no lock, no exit. The main loop observes it
        and hands control to the ONE cleanup owner (`run_live`'s `finally`
        via `complete_shutdown`). Calling it again, from a second signal
        while cleanup runs, changes nothing and interrupts nothing.
        """
        self._shutdown_requested = True
        # Shutdown-request admission closure (OD-PS1): one more lock-free
        # store; half-built-object safe; no exception path.
        sig = self.__dict__.get("_ordinary_admission_signal")
        if sig is not None:
            sig.closing = True

    @property
    def shutdown_state(self) -> "ShutdownState":
        """Where shutdown stands. Local cleanup only -- never broker state."""
        if getattr(self, "_shutdown_complete", False):
            return ShutdownState.COMPLETE
        if self.__dict__.get("_shutdown_hold") is not None:
            return ShutdownState.OPERATOR_HOLD
        lock = self.__dict__.get("_shutdown_lock")
        if lock is not None and lock.locked():
            return ShutdownState.IN_PROGRESS
        if getattr(self, "_shutdown_last_refusal", None) is not None:
            return ShutdownState.INCOMPLETE
        if getattr(self, "_shutdown_requested", False):
            return ShutdownState.REQUESTED
        return ShutdownState.RUNNING

    def cleanup_confirmed(self) -> bool:
        """
        May this process release its PID marker and exit as cleaned up?

        True when shutdown COMPLETED, or when shutdown was never begun and
        no mutation runtime is held -- the startup-failure path, where
        `_startup` releases its own runtime before re-raising, which it does
        only after the position tracker was CONFIRMED stopped. False for
        every refused, incomplete or in-progress state, and for the
        OPERATOR_HOLD a startup failure latches when the tracker could not
        be confirmed stopped (owner P1).
        """
        state = self.shutdown_state
        if state is ShutdownState.COMPLETE:
            return True
        return (state is ShutdownState.RUNNING
                and getattr(self, "_mutation_runtime", None) is None)

    def complete_shutdown(self, *,
                          retry_interval: Optional[float] = None,
                          sleep: Optional[Callable[[float], None]] = None,
                          clock: Optional[Callable[[], float]] = None,
                          ) -> "ShutdownState":
        """
        THE ONE PROCESS-LEVEL CLEANUP OWNER. Returns only when cleanup is
        COMPLETE.

        Calls `shutdown()` and, while it is refused (live risk worker,
        in-flight protected liquidation, a component that did not stop) or
        fails in finalization, logs the reason and waits `retry_interval`
        before trying again. Waits happen HERE, outside any lock and never
        in a signal handler; there is no busy-spin and no total deadline.

        WAITING CAN BE INDEFINITE, AND THAT IS STATED RATHER THAN HIDDEN.
        An account read in flight has no proven wall-clock bound, so a
        worker can stay non-quiescent for as long as that read takes. The
        retained runtime is never closed under active work to make the wait
        end. Forced termination (SIGKILL) skips all of this.

        A `BaseException` that is not an `Exception` -- an interrupt, an
        exit -- is not swallowed: it propagates with cleanup INCOMPLETE.
        """
        # Resolved at CALL time, so the pacing constant is the one in force.
        if retry_interval is None:
            retry_interval = SHUTDOWN_RETRY_INTERVAL_SECONDS
        sleep = time.sleep if sleep is None else sleep
        clock = time.monotonic if clock is None else clock
        last_reason: Optional[str] = None
        last_logged = float("-inf")
        while True:
            try:
                state = self.shutdown()
                if state is ShutdownState.COMPLETE:
                    return state
                if state is ShutdownState.OPERATOR_HOLD:
                    # Terminal hold: never returns; never retries.
                    self._operator_hold_wait()
                reason = "another shutdown attempt is in progress"
            except Exception as exc:
                reason = "%s: %s" % (type(exc).__name__, exc)
            except BaseException as interrupt:
                # On the TERMINAL-HOLD path the hold takes priority over
                # re-raising (H-5). Record, do not propagate, hold (ownership
                # retained). Off that path a step-1 interruption is
                # re-raised after the one-time teardown.
                hold = self.__dict__.get("_shutdown_hold")
                if hold is None:
                    raise
                hold.setdefault("absorbed_by_cleanup_owner", []).append(
                    type(interrupt).__name__)
                self._log_hold(hold)
                self._operator_hold_wait()
            now = clock()
            if reason != last_reason or \
                    now - last_logged >= SHUTDOWN_STATUS_LOG_INTERVAL_SECONDS:
                logger.critical(
                    "SHUTDOWN INCOMPLETE for session %s: %s. The journal and "
                    "process stay up; retrying every %gs until cleanup "
                    "completes. This can wait indefinitely (account reads "
                    "have no proven time bound). Forced termination skips "
                    "orderly cleanup.",
                    getattr(self, "session_id", "?"), reason, retry_interval)
                last_reason, last_logged = reason, now
            sleep(retry_interval)

    def _stop_component(self, name: str, stop: Callable[[], None]) -> bool:
        """
        Run one component's stop exactly until it SUCCEEDS once. True when
        it is stopped (now or before); False when its stop raised -- then it
        stays incomplete and the next attempt calls it again, which is safe
        for all three components (see `shutdown`).
        """
        done = self.__dict__.setdefault("_shutdown_stopped_components", set())
        if name in done:
            return True
        try:
            stop()
        except Exception as exc:
            logger.error("shutdown: %s did not stop (%s: %s); cleanup stays "
                         "incomplete and it will be retried.",
                         name, type(exc).__name__, exc)
            return False
        done.add(name)
        return True

    def shutdown(self) -> "ShutdownState":
        """
        ONE cleanup attempt -- RETRYABLE until it completes (D8-A).

          1. Close admission, permanently.
          2. Stop dashboard.            } each marked stopped only after its
          3. Unsubscribe market data.   } stop SUCCEEDS; a failed one is
          4. Stop position tracker.     } retried, a stopped one never re-run
          4b. Stop the risk-off worker (safe to repeat by contract).
          5. NO broker cancellation (D8-A containment): warn instead.
          5c. Refuse if any component is still not stopped.
          5b. Release the mutation runtime -- may REFUSE.
          6. Save final snapshot.
          7. Print session summary.
          8. Log "System offline".

        RETURNS `ShutdownState.COMPLETE` when this or an earlier attempt
        completed, or `ShutdownState.IN_PROGRESS` when another call owns the
        attempt right now (it does nothing and does not wait). RAISES when
        cleanup is refused or incomplete: `ShutdownIncompleteError`,
        `WorkerNotQuiescentError`, `LiquidationRuntimeBusyError`, or a
        finalization failure -- the runtime is kept, nothing after the
        refusal runs, and no "System offline" is logged.

        ADMISSION AND COMPLETION ARE DIFFERENT FACTS. `_shutdown_requested`
        is admission: set True and never reset, so the main loops and bar
        handlers stop admitting work for good. `_shutdown_complete` is set
        only after step 8.

        COMPONENT RETRY IS JUSTIFIED BY THEIR ACTUAL STOPS: market data's
        `unsubscribe_all` clears each stream in a `finally` and is a no-op
        when nothing is left; the dashboard's `stop` clears a flag, stops
        the live display and joins with a timeout; the tracker's `stop`
        records the stop, cancels an admitted stream run, and returns only
        once its worker is CONFIRMED terminated (bounded wait and join),
        raising `TrackerStopError` otherwise -- a repeated call re-checks.
        None leaves a state a second call would corrupt.

        OVERLAPPING CALLS DO NOT RUN TWICE. The attempt lock is taken
        WITHOUT blocking, so a competing or reentrant call returns
        IN_PROGRESS immediately -- never a deadlock against the worker join
        or a callback -- and it is never held across a retry wait.
        """
        # `setdefault` is atomic under the GIL, so even a half-built object
        # (`__init__` never completed -- teardown must still work) gets one
        # lock rather than two.
        lock = self.__dict__.setdefault("_shutdown_lock", threading.Lock())
        if not lock.acquire(blocking=False):
            logger.warning(
                "Shutdown already in progress for session %s; this call "
                "returns without waiting or tearing anything down.",
                getattr(self, "session_id", "?"))
            return ShutdownState.IN_PROGRESS
        try:
            if getattr(self, "_shutdown_complete", False):
                return ShutdownState.COMPLETE  # idempotent
            # A HELD process never re-attempts anything.
            if self.__dict__.get("_shutdown_hold") is not None:
                return ShutdownState.OPERATOR_HOLD

            # 1. ADMISSION CLOSES FIRST AND STAYS CLOSED.
            if not self._shutdown_requested or getattr(
                    self, "_shutdown_last_refusal", None) is None:
                logger.warning("Initiating shutdown for session %s.",
                               self.session_id)
            else:
                logger.warning(
                    "Retrying shutdown cleanup for session %s; admission "
                    "stays closed.", self.session_id)
            self._shutdown_requested = True
            # The ORIGINAL budget's deadline is set ONCE, at the first
            # step 1, and shared by every drain (never reset).
            if self.__dict__.get("_shutdown_deadline") is None:
                self._shutdown_deadline = (time.monotonic()
                                           + float(SHUTDOWN_DRAIN_BUDGET_SECONDS))
            # Step-1 closure never raises an Exception. An INTERRUPTION
            # (BaseException) latches the hold, attempts safe local teardown
            # ONCE, and is then re-raised; on the terminal-hold path the
            # cleanup owner keeps the hold (see complete_shutdown).
            try:
                closure = self._close_ordinary_admission_step1()
            except BaseException as interrupt:
                self._on_step1_interrupt(interrupt)
                raise

            try:
                # 2-5. LOCAL TEARDOWN (unchanged statements; extracted so the
                # interruption path can attempt it ONCE).
                stopped = self._local_teardown()

                # 5a. NOTHING BELOW (runtime release,
                # finalization, any future D8 step) RUNS UNLESS step-1 closure
                # is PROVEN and admitted flows DRAINED within the original
                # budget. Otherwise: terminal non-trading OPERATOR HOLD.
                hold = self._operator_hold_reason(closure)
                if hold is not None:
                    # FULL D8 5a (K-21, U-3): healthy-writer not-run record
                    # for the two budget-expired holds, then HOLD.
                    self._d8_record_hold_not_run(hold)
                    self._enter_operator_hold(hold)
                    return ShutdownState.OPERATOR_HOLD

                # 4c. FULL D8 PASS (U-4): after closure and drain are
                # proven, before 5c/5b. Once per process; an Exception is
                # contained; a BaseException propagates (P7).
                self._run_d8_pass_once(
                    self.__dict__.get("_d8_worker_quiescent") is True)

                # 5c. A COMPONENT THAT DID NOT STOP BLOCKS EVERYTHING BELOW.
                # Releasing the journal or finalizing while a stream or the
                # tracker may still be running would report a clean stop
                # that did not happen.
                if not all(stopped):
                    pending = sorted(
                        {"dashboard", "market_data", "tracker"}
                        - self._shutdown_stopped_components)
                    raise ShutdownIncompleteError(
                        "shutdown components did not stop: %s; the mutation "
                        "runtime was NOT released and nothing was "
                        "finalized." % ", ".join(pending))

                # 5b. THE MUTATION RUNTIME CLOSES LAST AMONG
                # MUTATION-RELEVANT WORK. After the risk-off worker has
                # stopped, and never while a protected liquidation is in
                # flight: `MutationRuntime.close()` deliberately does not
                # wait for anything, so `_release_mutation_runtime` refuses
                # -- RAISES, keeping the runtime -- under a live worker or a
                # busy liquidation, and that refusal ends this attempt here,
                # unfinalized and retryable.
                #
                # BEFORE the snapshot below, deliberately. `_save_snapshot`
                # and `_print_session_summary` are unguarded, so a failure in
                # either would skip this if it sat at the end, and a leaked
                # flock blocks the NEXT start with an error that describes
                # the wrong problem.
                try:
                    self._release_mutation_runtime()
                except D8SendUnresolvedError:
                    self._enter_operator_hold(
                        {"reason": "d8_send_unresolved", "closure": closure})
                    return ShutdownState.OPERATOR_HOLD
                except D8PassBusyError:
                    self._enter_operator_hold(
                        {"reason": "d8_pass_scope_leaked",
                         "closure": closure})
                    return ShutdownState.OPERATOR_HOLD

                # 6. Final snapshot
                self._save_snapshot()

                # 7. Session summary
                self._print_session_summary()
            except Exception as exc:
                self._shutdown_last_refusal = type(exc).__name__
                raise

            logger.warning("System offline | session=%s", self.session_id)
            # 8. Completion is recorded only after every step succeeded.
            self._shutdown_complete = True
            self._shutdown_last_refusal = None
            return ShutdownState.COMPLETE
        finally:
            lock.release()

    # --- Step-1 closure, shared drain, OPERATOR HOLD -----------------------
    def _local_teardown(self) -> list:
        """Steps 2-5, statements unchanged from HEAD. Safe to call on the
        interruption path: it never releases the runtime or finalizes."""
        # 2-4. COMPONENT TEARDOWN, tracked per component. All three
        # are attempted even if one fails; none is skipped.
        stopped = [
            # 2. Dashboard
            self.dashboard is None or self._stop_component(
                "dashboard", lambda: self.dashboard.stop()),
            # 3. Unsubscribe bars
            self.market_data is None or self._stop_component(
                "market_data",
                lambda: self.market_data.unsubscribe_all()),
            # 4. Stop position tracker
            self.tracker is None or self._stop_component(
                "tracker", lambda: self.tracker.stop()),
        ]

        # 4b. Stop the risk-off worker (L1). After the tracker, so no
        # new fill nudges arrive; before the runtime closes below.
        # Safe to repeat. Not raising here keeps the rest of the
        # attempt running; `_release_mutation_runtime` re-checks and
        # refuses to close under a worker that is still alive.
        # FULL D8: the result is kept for 4c (OD-B4a), so 4c needs no
        # second stop call.
        self._d8_worker_quiescent = self._stop_risk_worker()

        # 5. NO BROKER CANCELLATION (D8-A containment, owner-approved).
        #
        # Shutdown used to issue an unjournalled bulk `DELETE /orders`
        # here and log the broker's count as if it were a completed
        # cancellation. There is no protected bulk cancellation yet,
        # so shutdown performs NO broker mutation at all -- no bulk
        # or individual cancel, no SDK fallback, no liquidation and
        # no broker query. The operator is told plainly what that
        # means instead, on every attempt. TEMPORARY: D8 remains
        # OPEN pending a protected design and its certification.
        self._warn_no_shutdown_cancellation()
        return stopped

    def _close_ordinary_admission_step1(self) -> dict:
        """
        Close ordinary admission ONCE; return the LATCHED record.

        "closed" only after `close_ordinary_admission()` RETURNED; the
        record is latched "unproven" BEFORE any executor access. An ordinary
        Exception is caught here (unproven, revoke). A BaseException
        propagates to `shutdown`, which calls `_on_step1_interrupt`.
        """
        prior = self.__dict__.get("_shutdown_admission_closure")
        if prior is not None:
            return prior
        record = {"result": "unproven", "phase": "start", "exception": None,
                  "authority": None}
        self._shutdown_admission_closure = record
        try:
            # (a) the orchestrator-owned pre-created signal. One plain
            # store, no executor access, no lock, no revoke: every admission
            # (flow, mutation, cancel) of the executor built by
            # _startup_components refuses from here on.
            record["phase"] = "signal"
            sig = self.__dict__.get("_ordinary_admission_signal")
            if sig is not None:
                sig.closing = True
                record["signal_closed"] = True
            # (b) liquidation admission, one-way.
            record["phase"] = "liquidation"
            runtime = self.__dict__.get("_mutation_runtime")
            if runtime is not None:
                record["liquidation_active"] = int(
                    runtime.close_liquidation_admission_for_shutdown())
                record["liquidation_closed"] = True
            # (c) the executor gate itself (repeats the store; _open=False).
            executor = self.__dict__.get("order_executor")
            if executor is None:
                record.update(result=("closed" if runtime is not None
                                      else "not_applicable"), phase=None)
                return record
            record["phase"] = "access"
            close = executor.close_ordinary_admission
            record["phase"] = "call"
            close()
            record.update(result="closed", phase=None)
            return record
        except Exception as exc:
            record["exception"] = type(exc).__name__
            self._fail_closed_unproven(record)
            return record

    def _ensure_revoked(self, record: dict) -> None:
        """Revoke on an unproven closure (defence in depth: the admission
        closure is revoke-independent). Revoke unless already revoked.
        Ordinary failures recorded; an interrupt propagates."""
        runtime = self.__dict__.get("_mutation_runtime")
        authority = (None if runtime is None
                     else getattr(runtime, "mutation_authority", None))
        if authority is None:
            record["authority"] = "no_runtime_authority"
            return
        try:
            if getattr(getattr(authority, "state", None), "value",
                       None) != "revoked":
                authority.revoke(
                    reason=REVOKE_REASON_SHUTDOWN_CLOSURE_UNPROVEN,
                    exception_type=record.get("exception"))
            state = getattr(getattr(authority, "state", None), "value", None)
            record["authority"] = ("revoked" if state == "revoked"
                                   else "not_revoked:%s" % state)
        except Exception as exc:
            record["authority"] = "revoke_failed:%s" % type(exc).__name__

    def _ensure_admission_closed(self, record: dict) -> None:
        """Revoke-INDEPENDENT closures, repeated on the interrupt path
        (idempotent plain store; one-way liquidation close)."""
        sig = self.__dict__.get("_ordinary_admission_signal")
        if sig is not None:
            sig.closing = True
            record["signal_closed"] = True
        runtime = self.__dict__.get("_mutation_runtime")
        if runtime is not None and not record.get("liquidation_closed"):
            try:
                record["liquidation_active"] = int(
                    runtime.close_liquidation_admission_for_shutdown())
                record["liquidation_closed"] = True
            except Exception as exc:
                record["liquidation_closed"] = "failed:%s" % type(
                    exc).__name__

    def _fail_closed_unproven(self, record: dict) -> None:
        record["result"] = "unproven"
        self._ensure_revoked(record)

    def _on_step1_interrupt(self, interrupt: BaseException) -> None:
        """
        An interruption during step 1: latch unproven + HOLD,
        ensure revocation, attempt safe local teardown ONCE,
        record any secondary interruption, then return so `shutdown`
        RE-RAISES the original interruption. Never releases the runtime.
        """
        record = self.__dict__.get("_shutdown_admission_closure")
        if record is None:
            record = {"result": "unproven", "phase": "before_record",
                      "exception": None, "authority": None}
            self._shutdown_admission_closure = record
        record["result"] = "unproven"
        if record.get("exception") is None:
            record["exception"] = type(interrupt).__name__
        teardown = {"attempted": False, "completed": False,
                    "interrupted_by": None, "stopped": None}
        hold = {"reason": "step1_interrupted", "closure": record,
                "interrupt": type(interrupt).__name__, "teardown": teardown,
                "secondary_interrupts": []}
        self._shutdown_hold = hold
        self._shutdown_last_refusal = "OperatorHold"
        try:
            self._ensure_admission_closed(record)
        except BaseException as second:
            hold["secondary_interrupts"].append(type(second).__name__)
        try:
            self._ensure_revoked(record)
        except BaseException as second:
            record["authority"] = "revoke_interrupted:%s" % type(
                second).__name__
            hold["secondary_interrupts"].append(type(second).__name__)
        teardown["attempted"] = True
        try:
            teardown["stopped"] = self._local_teardown()
            teardown["completed"] = True
        except BaseException as third:
            teardown["interrupted_by"] = type(third).__name__
            hold["secondary_interrupts"].append(type(third).__name__)
        hold["runtime_retained"] = (
            self.__dict__.get("_mutation_runtime") is not None)
        self._log_hold(hold)

    def _operator_hold_reason(self, closure: dict):
        """None => proceed to release. Else a HOLD record."""
        result = closure.get("result")
        if result == "not_applicable":
            return None
        if result == "unproven":
            return {"reason": "closure_unproven", "closure": closure}
        executor = self.__dict__.get("order_executor")
        if executor is None:
            return self._liquidation_drain_or_hold(closure)
        try:
            flows = int(executor.ordinary_flows_active())
            if flows == 0:
                return self._liquidation_drain_or_hold(closure)
            remaining = max(0.0, self._shutdown_deadline - time.monotonic())
            try:
                drained = bool(executor.wait_ordinary_flows_drained(remaining))
            except Exception:
                raise
            except BaseException as interrupt:
                self._enter_operator_hold({
                    "reason": "drain_interrupted", "closure": closure,
                    "interrupt": type(interrupt).__name__,
                    "flows_at_entry": flows})
                raise
            if drained:
                return self._liquidation_drain_or_hold(closure)
            return {"reason": "drain_budget_expired", "closure": closure,
                    "flows_at_entry": flows,
                    "flows_at_expiry": int(executor.ordinary_flows_active()),
                    "budget_seconds": float(SHUTDOWN_DRAIN_BUDGET_SECONDS)}
        except Exception as exc:
            closure.update(phase="flows", exception=type(exc).__name__)
            self._fail_closed_unproven(closure)
            return {"reason": "closure_unproven", "closure": closure}

    def _liquidation_drain_or_hold(self, closure: dict):
        """
        Liquidation admission was
        closed one-way at step 1; an already-admitted scope may finish, but
        only within the ORIGINAL shutdown budget (same deadline as the flow
        drain; never reset). Still active at expiry -> OPERATOR_HOLD with
        the runtime retained. None => safe to proceed to release.
        """
        runtime = self.__dict__.get("_mutation_runtime")
        if runtime is None:
            return None
        try:
            active = int(runtime.liquidation_scopes_active())
            if active == 0:
                return None
            remaining = max(0.0, self._shutdown_deadline - time.monotonic())
            try:
                drained = bool(runtime.wait_liquidation_drained(remaining))
            except Exception:
                raise
            except BaseException as interrupt:
                self._enter_operator_hold({
                    "reason": "liquidation_drain_interrupted",
                    "closure": closure,
                    "interrupt": type(interrupt).__name__,
                    "liquidation_active_at_entry": active})
                raise
            if drained:
                return None
            return {"reason": "liquidation_drain_budget_expired",
                    "closure": closure,
                    "liquidation_active_at_entry": active,
                    "liquidation_active_at_expiry":
                        int(runtime.liquidation_scopes_active()),
                    "budget_seconds": float(SHUTDOWN_DRAIN_BUDGET_SECONDS)}
        except Exception as exc:
            closure.update(phase="liquidation_drain",
                           exception=type(exc).__name__)
            self._fail_closed_unproven(closure)
            return {"reason": "closure_unproven", "closure": closure}

    def _enter_operator_hold(self, hold: dict) -> None:
        """Latch the HOLD (runtime and journal stay owned; nothing closed)."""
        hold["runtime_retained"] = (
            self.__dict__.get("_mutation_runtime") is not None)
        self._shutdown_hold = hold
        self._shutdown_last_refusal = "OperatorHold"
        self._log_hold(hold)

    # The ownership sentence states the ACTUAL local fact at hold entry
    # (structured twin: operator_hold_report()["runtime_owned"]).
    HOLD_OWNERSHIP_RETAINED = (
        "The mutation runtime and its journal remain OWNED by this process "
        "and were NOT released")
    HOLD_OWNERSHIP_ABSENT = (
        "This process holds NO mutation runtime and therefore NO mutation "
        "journal (none was present at hold entry); the hold released "
        "nothing")

    def _log_hold(self, hold: dict) -> None:
        try:
            closure = hold.get("closure") or {}
            ownership = (self.HOLD_OWNERSHIP_RETAINED
                         if self.__dict__.get("_mutation_runtime") is not None
                         else self.HOLD_OWNERSHIP_ABSENT)
            logger.critical(
                "SHUTDOWN OPERATOR HOLD for session %s: reason=%s; closure=%s "
                "(phase=%s, exception=%s); mutation authority=%s; teardown=%s. "
                "Trading is stopped: no new ordinary flow or mutation is "
                "admitted. %s; no automatic restart, "
                "retry or repeated close will occur, and signals do not resume "
                "cleanup. Already-admitted flows may still finish. End the "
                "hold only by terminating this process; fresh replay at the "
                "next start decides.",
                getattr(self, "session_id", "?"), hold.get("reason"),
                closure.get("result"), closure.get("phase"),
                closure.get("exception"), closure.get("authority"),
                hold.get("teardown"), ownership)
            if hold.get("reason") == "d8_send_unresolved":
                logger.critical(D8_SEND_UNRESOLVED_REPORT)
        except Exception:
            pass

    def operator_hold_report(self) -> Optional[dict]:
        """Local facts only; never a broker claim."""
        hold = self.__dict__.get("_shutdown_hold")
        if hold is None:
            return None
        out = {k: v for k, v in hold.items() if k != "closure"}
        out["closure"] = dict(hold.get("closure") or {})
        out["runtime_owned"] = (
            self.__dict__.get("_mutation_runtime") is not None)
        try:
            out["flows_active_now"] = int(
                self.__dict__.get("order_executor").ordinary_flows_active())
        except Exception as exc:
            out["flows_active_now"] = "unreadable:%s" % type(exc).__name__
        return out

    def _operator_hold_wait(self) -> None:
        """
        Terminal hold. Block for the life of the process. Blocking wait (never a
        busy loop); periodic status log; never retries, closes, releases or
        returns. Signal handlers still run (they only store flags). A
        KeyboardInterrupt (no handler installed), SystemExit or ANY other
        BaseException reaching this wait is recorded and the hold
        continues (D-2): none deliberately escapes. Not a universal
        survival guarantee (e.g. interpreter or OS termination); only
        external process termination ends the hold (D-1).
        """
        event = self.__dict__.setdefault("_shutdown_hold_event",
                                         threading.Event())
        while True:
            try:
                event.wait(SHUTDOWN_HOLD_STATUS_LOG_INTERVAL_SECONDS)
                try:
                    logger.critical("OPERATOR HOLD continues: %s",
                                    self.operator_hold_report())
                except Exception:
                    pass
            except BaseException as interrupt:
                # D-2: EVERY BaseException reaching the hold -- including an
                # unexpected one, and one raised during the status log -- is
                # recorded and the hold continues (H-5 priority).
                self._record_hold_interrupt(interrupt)

    def _record_hold_interrupt(self, interrupt: BaseException) -> None:
        """Record an interruption absorbed by the terminal hold. Never
        raises deliberately: a further interruption arriving while this
        records is itself absorbed (the hold continues unrecorded)."""
        try:
            hold = self.__dict__.get("_shutdown_hold") or {}
            hold.setdefault("absorbed_in_hold", []).append(
                type(interrupt).__name__)
            logger.critical(
                "interrupt received in OPERATOR HOLD for session %s (%s); "
                "recorded and ignored. Terminate the process to end the "
                "hold.", getattr(self, "session_id", "?"),
                type(interrupt).__name__)
        except BaseException:
            pass

    # --- FULL D8 shutdown pass (4c) ----------------------------------------

    def _d8_coordinator_exact(self):
        """The runtime's coordinator IF it is exactly a
        `D8ShutdownCoordinator`, else None. EXACT TYPE: a stand-in (a mock,
        a subclass) is never treated as D8-capable, so a pass can never be
        "entered" against an object that cannot refuse."""
        runtime = self.__dict__.get("_mutation_runtime")
        coord = None if runtime is None else getattr(
            runtime, "d8_coordinator", None)
        return coord if type(coord) is D8ShutdownCoordinator else None

    def _d8_capable(self) -> bool:
        runtime = self.__dict__.get("_mutation_runtime")
        return (not getattr(self, "_dry_run", False)
                and runtime is not None
                and self.__dict__.get("order_executor") is not None
                and self._d8_coordinator_exact() is not None)

    def _set_d8_phase(self, phase, detail: str) -> None:
        self._d8_pass_state = phase
        self._d8_pass_detail = detail

    def _log_d8_report(self) -> None:
        """R-29..R-34 report lines, from in-memory state only. Never a
        broker claim; private error names never appear."""
        try:
            phase = self.__dict__.get("_d8_pass_state")
            detail = self.__dict__.get("_d8_pass_detail")
            runtime = self.__dict__.get("_mutation_runtime")
            coord = None if runtime is None else getattr(
                runtime, "d8_coordinator", None)
            report = {} if coord is None else coord.report()
            logger.warning("D8 SHUTDOWN REPORT: state=%s; %s; %s",
                           getattr(phase, "value", phase), detail, report)
            if report.get("lease_release_failed"):
                logger.critical(D8_LEASE_RELEASE_REPORT)
        except Exception:
            pass

    def _d8_record_hold_not_run(self, hold: dict) -> None:
        """U-3 5a: write the approved not-run for the two budget-expired
        holds (healthy writer only), then the hold follows. Once-flag set
        (F-5); no broker contact."""
        if self.__dict__.get("_d8_pass_started"):
            return
        self._d8_pass_started = True
        reason_name = hold.get("reason")
        if not self._d8_capable():
            self._set_d8_phase(D8PassPhase.P6_NOT_APPLICABLE,
                               "DRY_RUN_LOCAL_ONLY" if getattr(
                                   self, "_dry_run", False)
                               else "no D8-capable runtime")
            return
        wire = {"drain_budget_expired": D8NotRunReason.DRAIN_INCOMPLETE,
                "liquidation_drain_budget_expired":
                    D8NotRunReason.LIQUIDATION_ACTIVE}.get(reason_name)
        if wire is None:
            self._set_d8_phase(
                D8PassPhase.P7_ABORTED,
                "D8 not run: %s; no order examined; broker state not "
                "observed" % reason_name)
            self._log_d8_report()
            return
        coord = self._mutation_runtime.d8_coordinator
        try:
            with coord.pass_scope(deadline=self._shutdown_deadline):
                phase = self._d8_not_run(coord, wire)
        except Exception as exc:
            # The pass scope itself was refused (an admission refusal):
            # nothing was attempted; U-3 applies only if the gate is not OPEN.
            phase = D8PassPhase.P7_ABORTED
            self._d8_pass_detail = pass_abort_detail(
                exc, epoch_opened=coord.epoch_is_opened(),
                gate=coord.append_gate)
        self._set_d8_phase(phase, self._d8_pass_detail)
        self._log_d8_report()

    def _d8_not_run(self, coord, reason) -> "D8PassPhase":
        """The writer binds THIS process's epoch under its lock and writes
        nothing without one (R-20); the outcome is reported distinctly."""
        write = coord.record_not_run(reason)
        phase, self._d8_pass_detail = not_run_outcome(
            reason, write, coord.append_gate)
        return phase

    def _run_d8_pass_once(self, worker_quiescent: bool) -> None:
        """
        4c. ONE D8 pass per process (Gate B §5.3, U-2..U-4). The once-flag
        is stored before any work; a retry only re-logs the report. The
        selection lease (site 5) admits through the coordinator's
        selection admission as its first executing statement; E-F/E-G
        refusals are recorded inside the lease.
        """
        if self.__dict__.get("_d8_pass_started"):
            self._log_d8_report()
            return
        if getattr(self, "_dry_run", False):
            self._d8_pass_started = True
            self._set_d8_phase(D8PassPhase.P6_NOT_APPLICABLE,
                               "DRY_RUN_LOCAL_ONLY")
            self._log_d8_report()
            return
        runtime = self.__dict__.get("_mutation_runtime")
        executor = self.__dict__.get("order_executor")
        coord = self._d8_coordinator_exact()
        if runtime is None or executor is None or coord is None:
            self._d8_pass_started = True
            self._set_d8_phase(D8PassPhase.P6_NOT_APPLICABLE,
                               "no D8-capable runtime")
            self._log_d8_report()
            return
        if not worker_quiescent:
            self._set_d8_phase(D8PassPhase.P1_DEFERRED_WORKER,
                               "D8 deferred: risk worker not quiescent")
            self._log_d8_report()
            return
        self._d8_pass_started = True
        self._set_d8_phase(D8PassPhase.P3_RUNNING, "running")
        lease_manager = runtime.mutation_lease_manager
        phase = None                       # None until a decision is reached
        handle = None
        stage = D8PassStage.BEFORE_SELECTION
        try:
            with coord.pass_scope(deadline=self._shutdown_deadline):
                handle = None
                if coord.remaining() <= 0.0:                          # E-A
                    phase = self._d8_not_run(
                        coord, D8NotRunReason.BUDGET_EXPIRED_BEFORE_SELECTION)
                elif executor.ordinary_flows_active() > 0:   # defensive
                    phase = self._d8_not_run(
                        coord, D8NotRunReason.DRAIN_INCOMPLETE)
                elif runtime.liquidation_scopes_active() > 0:  # defensive
                    phase = self._d8_not_run(
                        coord, D8NotRunReason.LIQUIDATION_ACTIVE)
                else:
                    stage = D8PassStage.SELECTION
                    try:
                        with lease_manager.acquire(
                                timeout=coord.remaining()) as lease:  # site 5
                            try:
                                coord.require_selection_admissible(
                                    lease=lease)
                                inventory = coord.selection_snapshot()
                                if inventory.blocked_by_liquidation:
                                    phase = self._d8_not_run(
                                        coord, D8NotRunReason
                                        .CONFLICTING_LIQUIDATION_DEBT)
                                elif not inventory.targets:
                                    phase = self._d8_not_run(
                                        coord,
                                        D8NotRunReason.NO_ELIGIBLE_TARGETS)
                                elif len(inventory.targets) > D8_MAX_TARGETS:
                                    phase = self._d8_not_run(
                                        coord,
                                        D8NotRunReason.TARGET_SET_OVER_LIMIT)
                                else:
                                    stage = D8PassStage.OPENING
                                    handle = coord.open_pass(
                                        inventory, budget_seconds=float(
                                            SHUTDOWN_DRAIN_BUDGET_SECONDS))
                                    stage = D8PassStage.OPENED
                            except Exception as refusal:          # E-F/E-G
                                reason = selection_refusal_reason(refusal)
                                if reason is None:
                                    raise
                                phase = self._d8_not_run(coord, reason)
                    except Exception as refusal:                  # E-B/E-C
                        reason = selection_refusal_reason(refusal)
                        if reason is None:
                            raise
                        phase = self._d8_not_run(coord, reason)
                if handle is not None:
                    phase = self._d8_run_targets(coord, executor, handle)
        except Exception as exc:
            # Explicit facts only: the stage reached, whether a decision was
            # made, this pass's opened/closed append facts and the gate. No
            # exception TYPE name (U-5) and never "no pass" after opening.
            phase, self._d8_pass_detail = pass_failure_outcome(
                exc, stage=stage, decided=phase is not None,
                epoch_opened=coord.epoch_is_opened(),
                gate=coord.append_gate, opening=coord.opening_append,
                closing=coord.close_append)
        except BaseException:
            self._set_d8_phase(D8PassPhase.P7_ABORTED, "interrupted")
            self._log_d8_report()
            raise
        if phase is None:                  # defensive: no decision reached
            phase = D8PassPhase.P7_ABORTED
            self._d8_pass_detail = pass_failure_outcome(
                RuntimeError(), stage=stage, decided=False,
                epoch_opened=coord.epoch_is_opened(),
                gate=coord.append_gate, opening=coord.opening_append,
                closing=coord.close_append)[1]
        self._d8_pass_state = phase
        self._log_d8_report()

    def _d8_stop(self, coord, handle, index, disposition, reason):
        ok = coord.skip_not_admitted(handle, handle.targets[index:],
                                     disposition)
        ok = ok and coord.close_pass(handle, D8CloseResult.INCOMPLETE, reason)
        phase, self._d8_pass_detail = pass_close_outcome(
            D8CloseResult.INCOMPLETE, reason, ok, coord.append_gate,
            coord.close_append)
        return phase

    def _d8_run_targets(self, coord, executor, handle):
        """The per-target driver (Gate B §3.3, contract REV4 §1.3)."""
        outcomes = {}
        for index, target in enumerate(handle.targets):
            try:
                out = executor.run_d8_attempt(coord, handle, target)
            except Exception as exc:
                disposition, reason = attempt_stop(exc)
                return self._d8_stop(coord, handle, index, disposition,
                                     reason)
            outcomes[target] = out
            if out.state is D8CancelState.AMBIGUOUS:
                return self._d8_stop(
                    coord, handle, index + 1,
                    D8SkipDisposition.NOT_ADMITTED_PASS_TERMINATED,
                    D8CloseReason.AMBIGUOUS_REVOKED)
        if all(d8_complete_qualifies(outcomes.get(t)) for t in handle.targets):
            ok = coord.close_pass(handle, D8CloseResult.COMPLETE,
                                  D8CloseReason.ALL_TARGETS_DISPOSITIONED)
            phase, self._d8_pass_detail = pass_close_outcome(
                D8CloseResult.COMPLETE,
                D8CloseReason.ALL_TARGETS_DISPOSITIONED, ok,
                coord.append_gate, coord.close_append)
        else:
            ok = coord.close_pass(handle, D8CloseResult.INCOMPLETE,
                                  D8CloseReason.ATTEMPT_ERROR)
            phase, self._d8_pass_detail = pass_close_outcome(
                D8CloseResult.INCOMPLETE, D8CloseReason.ATTEMPT_ERROR, ok,
                coord.append_gate, coord.close_append)
        return phase

    def _warn_no_shutdown_cancellation(self) -> None:
        """
        Say what shutdown did NOT do (D8-A). Logs only; never contacts a
        broker, and never claims that orders do or do not exist.

        A non-dry-run session gets a WARNING an operator cannot miss. A
        dry-run session is described as non-mutating -- and explicitly not
        as having checked the live account, which it did not do either.
        """
        if getattr(self, "_dry_run", False):
            logger.info(
                "[DRY RUN] Shutdown performed no broker cancellation; a "
                "dry-run session never mutates the broker. Live broker state "
                "was not checked.")
            return
        if self._d8_capable():
            # FULL D8: this path has a D8 shutdown pass; its own report
            # (logged at 4c or at the hold) states what it did and did not
            # do. The D8-A sentence is kept for every other path.
            return
        logger.warning(
            "SHUTDOWN: automatic broker cancellation was NOT performed "
            "(D8-A containment; D8 remains OPEN). Working orders may remain "
            "at the broker and may fill after shutdown. Existing positions "
            "were not closed. Check broker orders and positions separately.")

    # ------------------------------------------------------------------
    # Session summary
    # ------------------------------------------------------------------

    def _print_session_summary(self) -> None:
        """Print a Rich table summarising the session to the console."""
        console = Console()
        duration = datetime.now() - self._session_start_time
        hours, remainder = divmod(int(duration.total_seconds()), 3600)
        minutes = remainder // 60

        current_equity = 0.0
        if self.tracker is not None:
            try:
                current_equity = self.tracker.get_portfolio_value()
            except Exception:
                pass

        session_pnl = current_equity - self._session_start_equity
        session_pnl_pct = (
            session_pnl / self._session_start_equity
            if self._session_start_equity > 0
            else 0.0
        )

        table = Table(title=f"Session Summary — {self.session_id}", show_header=True)
        table.add_column("Metric", style="cyan")
        table.add_column("Value", style="white")

        table.add_row("Duration", f"{hours}h {minutes}m")
        table.add_row("Start Equity", f"${self._session_start_equity:,.2f}")
        table.add_row("End Equity", f"${current_equity:,.2f}")
        table.add_row(
            "Session P&L",
            f"${session_pnl:+,.2f} ({session_pnl_pct:+.2%})",
        )
        table.add_row("Trades", str(self._trades_this_session))
        table.add_row("CB Events", str(self._cb_events_this_session))
        table.add_row("Final Regime", self._current_regime_label or "unknown")
        table.add_row("Dry Run", str(self._dry_run))

        if self._regime_distribution:
            dist_str = ", ".join(
                f"{k}:{v}" for k, v in sorted(
                    self._regime_distribution.items(), key=lambda x: -x[1]
                )
            )
            table.add_row("Regime Distribution", dist_str)

        console.print(table)

    # ------------------------------------------------------------------
    # Exception handler
    # ------------------------------------------------------------------

    def _handle_unhandled_exception(self, exc: Exception, context: str = "") -> None:
        """
        Log a CRITICAL error, save the snapshot, shut down cleanly, and exit.

        Args:
            exc:     The unhandled exception.
            context: Human-readable description of where the error occurred.
        """
        logger.critical(
            "UNHANDLED EXCEPTION in %s: %s",
            context, exc, exc_info=True,
        )
        try:
            self._save_snapshot()
        except Exception as snap_exc:
            logger.error("Emergency snapshot failed: %s", snap_exc)
        try:
            self.shutdown()
        except Exception:
            pass
        sys.exit(1)

    # ------------------------------------------------------------------
    # Backtest mode
    # ------------------------------------------------------------------

    def run_backtest(self) -> None:
        """
        Fetch historical data, run walk-forward backtest, print metrics,
        and generate an HTML performance report.

        Does not connect to real-time streams or submit orders.
        """
        from core.alpaca_client import AlpacaClient
        from core.market_data import MarketData
        from core.backtester import WalkForwardBacktester
        from core.performance import PerformanceAnalyzer, PerformanceReport
        from dataclasses import fields as dc_fields

        console = Console()
        console.print("[bold cyan]Initialising backtest mode…[/]")

        self.client = AlpacaClient(self.config, self._trade_logger)
        self.market_data = MarketData(
            self.client, config=self.config, logger=self._trade_logger
        )

        console.print(f"Fetching data for {len(self._symbols)} symbols…")
        data: dict[str, pd.DataFrame] = {}
        for sym in self._symbols:
            try:
                bars = self.market_data.get_latest_bars(sym, 2000)
                data[sym] = bars
                console.print(f"  {sym}: {len(bars)} bars")
            except Exception as exc:
                console.print(f"  [red]{sym}: fetch failed — {exc}[/]")

        if not data:
            console.print("[red]ERROR: No market data fetched. Check credentials.[/]")
            sys.exit(1)

        available = [s for s in self._symbols if s in data]
        console.print(f"\nRunning walk-forward backtest on {available}…")

        backtester = WalkForwardBacktester(self.config)
        result = backtester.run(data, available)
        m = result.metrics

        console.print(_f12_backtest_table(result))
        _f12_print_disclosures(console, result)

        # Generate HTML report
        rfr = float(self.config.get("backtest", {}).get("risk_free_rate", 0.045))
        report_path = (
            f"backtest_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.html"
        )
        analyzer = PerformanceAnalyzer(rfr)
        valid_fields = {f.name for f in dc_fields(PerformanceReport)}
        report_kwargs = {k: v for k, v in m.items() if k in valid_fields}
        rp = PerformanceReport(**report_kwargs)
        _f12_write_labelled_html_report(analyzer, rp, result, report_path)
        console.print(f"\nHTML report written to: [green]{report_path}[/]")

    # ------------------------------------------------------------------
    # Train-only mode
    # ------------------------------------------------------------------

    def run_train_only(self) -> None:
        """
        Fetch data, train HMM, save model, and print a regime summary.

        No live loop, no order execution.
        """
        from core.alpaca_client import AlpacaClient
        from core.market_data import MarketData
        from core.hmm_engine import HMMEngine

        console = Console()
        console.print("[bold cyan]Initialising train-only mode…[/]")

        self.client = AlpacaClient(self.config, self._trade_logger)
        self.market_data = MarketData(
            self.client, config=self.config, logger=self._trade_logger
        )
        self.feature_engineer = __import__(
            "core.feature_engineering", fromlist=["FeatureEngineer"]
        ).FeatureEngineer(self.config)

        training_symbol = self._primary
        console.print(
            f"Fetching {2000} {TRAINING_TIMEFRAME} bars for {training_symbol}…"
        )
        bars = self.market_data.get_latest_bars(
            training_symbol, 2000, TRAINING_TIMEFRAME
        )
        features = self.feature_engineer.compute_features(bars)
        console.print(f"  {training_symbol}: {len(bars)} bars → {len(features)} feature rows")

        hmm = HMMEngine(self.config.get("hmm", {}))
        console.print("Training HMM (this may take a few minutes)…")
        hmm.fit(features, timeframe=TRAINING_TIMEFRAME, symbol=training_symbol)

        model_file = Path(self._model_path)
        model_file.parent.mkdir(parents=True, exist_ok=True)
        hmm.save(self._model_path)

        table = Table(title=f"HMM Regime Summary (n={hmm.n_regimes}, BIC={hmm.bic:.2f})")
        table.add_column("State ID", style="cyan")
        table.add_column("Label", style="white")
        table.add_column("Exp Return", style="green")
        table.add_column("Exp Volatility", style="yellow")
        table.add_column("Strategy Type", style="blue")

        for state_id, info in sorted(hmm.regime_info.items()):
            table.add_row(
                str(state_id),
                info.regime_name,
                f"{info.expected_return:.4f}",
                f"{info.expected_volatility:.4f}",
                info.recommended_strategy_type,
            )

        console.print(table)
        console.print(f"\nModel saved to: [green]{self._model_path}[/]")

    # ------------------------------------------------------------------
    # Stress-test mode
    # ------------------------------------------------------------------

    def run_stress_test(self) -> None:
        """
        Run the strategy through three historical crisis periods and print
        a combined metrics table.

        Periods:
          - 2020 COVID crash  : 2019-01-01 to 2021-12-31
          - 2022 Rate hikes   : 2021-01-01 to 2023-12-31
          - 2008 GFC          : 2007-01-01 to 2009-12-31
        """
        from core.alpaca_client import AlpacaClient
        from core.market_data import MarketData
        from core.backtester import WalkForwardBacktester
        from core.stress_test import StressTester

        console = Console()
        console.print("[bold cyan]Initialising stress-test mode…[/]")

        self.client = AlpacaClient(self.config, self._trade_logger)
        self.market_data = MarketData(
            self.client, config=self.config, logger=self._trade_logger
        )

        # Start dates extended ~18 months before the crisis event to satisfy the
        # 451-bar feature warmup (200-bar SMA + 252-bar z-score) plus the
        # 252-bar IS training window. GFC (2007-2009) requires premium data not
        # available on Alpaca free tier; replaced with the 2022 bear market cycle.
        periods = [
            ("2020 COVID",        "2018-06-01", "2021-12-31"),
            ("2022 Rate Hike",    "2018-06-01", "2023-12-31"),
            ("2018-2024 Drawdowns","2018-06-01", "2024-12-31"),
        ]

        from core.backtester import EVALUATION_LABEL
        table = Table(
            title=f"Stress-Test Results Across Crisis Periods — {EVALUATION_LABEL}"
        )
        table.add_column("Period", style="cyan")
        table.add_column("Total Return", style="white")
        table.add_column("Max Drawdown", style="red")
        table.add_column("Sharpe", style="white")
        table.add_column("Benchmark", style="yellow")
        table.add_column("Bars", style="white")
        table.add_column("Reservation overruns", style="white")
        table.add_column("Limit breaches (pos/exp/cash)", style="red")
        period_results: list = []

        for period_name, start_str, end_str in periods:
            console.print(f"\nFetching data for {period_name} ({start_str} to {end_str})…")
            data: dict[str, pd.DataFrame] = {}
            for sym in self._symbols:
                try:
                    df = self.market_data.get_multi_historical(
                        [sym], "1Day",
                        start=start_str,
                        end=end_str,
                    )
                    if sym in df and not df[sym].empty:
                        data[sym] = df[sym]
                        console.print(f"  {sym}: {len(data[sym])} bars")
                except Exception as exc:
                    console.print(f"  [yellow]{sym}: {exc}[/]")

            if not data:
                console.print(f"  [red]No data for {period_name} — skipping.[/]")
                table.add_row(period_name, "N/A", "N/A", "N/A", "N/A", "0", "N/A", "N/A")
                continue

            available = [s for s in self._symbols if s in data]
            try:
                backtester = WalkForwardBacktester(self.config)
                result = backtester.run(data, available)
                m = result.metrics
                table.add_row(
                    period_name,
                    f"{m.get('total_return', 0):+.2%}",
                    f"{m.get('max_drawdown', 0):.2%}",
                    f"{m.get('sharpe_ratio', 0):.3f}",
                    f"{m.get('benchmark_return', 0):+.2%}",
                    str(len(result.equity_curve)),
                    str((result.diagnostics or {}).get("reservation_overruns", 0)),
                    _f12_breach_summary(result),
                )
                period_results.append((period_name, result))
            except Exception as exc:
                console.print(f"  [red]Backtest failed for {period_name}: {exc}[/]")
                table.add_row(period_name, "ERROR", "ERROR", "ERROR", "ERROR", "0",
                              "ERROR", "ERROR")

        console.print(table)
        for period_name, result in period_results:
            console.print(f"\n{period_name}:", markup=False, highlight=False)
            _f12_print_disclosures(console, result)

    # ------------------------------------------------------------------
    # Compare mode
    # ------------------------------------------------------------------

    def run_compare(self) -> None:
        """
        Run a full backtest and compare against three passive benchmarks:
          1. SPY buy-and-hold
          2. 60/40 (SPY 60 % + bonds proxy 40 %)
          3. Equal-weight universe buy-and-hold

        Prints a side-by-side metrics table.
        """
        from core.alpaca_client import AlpacaClient
        from core.market_data import MarketData
        from core.backtester import WalkForwardBacktester
        from core.performance import PerformanceAnalyzer

        console = Console()
        console.print("[bold cyan]Initialising compare mode…[/]")

        self.client = AlpacaClient(self.config, self._trade_logger)
        self.market_data = MarketData(
            self.client, config=self.config, logger=self._trade_logger
        )

        console.print(f"Fetching data for {len(self._symbols)} symbols…")
        data: dict[str, pd.DataFrame] = {}
        for sym in self._symbols:
            try:
                bars = self.market_data.get_latest_bars(sym, 2000)
                data[sym] = bars
                console.print(f"  {sym}: {len(bars)} bars")
            except Exception as exc:
                console.print(f"  [yellow]{sym}: {exc}[/]")

        if not data:
            console.print("[red]No data fetched.[/]")
            return

        available = [s for s in self._symbols if s in data]

        console.print("\nRunning walk-forward backtest (strategy)…")
        backtester = WalkForwardBacktester(self.config)
        result = backtester.run(data, available)
        strategy_metrics = result.metrics
        equity_curve = result.equity_curve

        # ----- Benchmark 1: SPY buy-and-hold -----
        spy_bars = data.get("SPY")
        if spy_bars is None:
            spy_bars = data.get(self._primary)
        spy_equity: Optional[pd.Series] = None
        if spy_bars is not None and not spy_bars.empty:
            initial_cap = float(
                self.config.get("backtest", {}).get("initial_capital", 100_000)
            )
            spy_returns = spy_bars["close"].pct_change().fillna(0.0)
            aligned = spy_returns.reindex(equity_curve.index, method="ffill").fillna(0.0)
            spy_equity = initial_cap * (1 + aligned).cumprod()

        # ----- Benchmark 2: 60/40 -----
        # Proxy bonds with a flat 4 % annual return (0.016 % daily)
        bnd_daily_return = 0.00016
        if spy_bars is not None and not spy_bars.empty:
            spy_ret = spy_bars["close"].pct_change().fillna(0.0).reindex(
                equity_curve.index, method="ffill"
            ).fillna(0.0)
            mixed_return = 0.6 * spy_ret + 0.4 * bnd_daily_return
            sixty_forty_equity = (
                float(self.config.get("backtest", {}).get("initial_capital", 100_000))
                * (1 + mixed_return).cumprod()
            )
        else:
            sixty_forty_equity = None

        # ----- Benchmark 3: Equal-weight universe -----
        ew_daily_returns = []
        for sym, df in data.items():
            r = df["close"].pct_change().fillna(0.0).reindex(
                equity_curve.index, method="ffill"
            ).fillna(0.0)
            ew_daily_returns.append(r)
        if ew_daily_returns:
            ew_return = sum(ew_daily_returns) / len(ew_daily_returns)
            ew_equity = (
                float(self.config.get("backtest", {}).get("initial_capital", 100_000))
                * (1 + ew_return).cumprod()
            )
        else:
            ew_equity = None

        def _curve_metrics(eq: pd.Series) -> dict:
            """Compute basic metrics for a single equity curve."""
            if eq is None or len(eq) < 2:
                return {"total_return": 0.0, "sharpe_ratio": 0.0, "max_drawdown": 0.0}
            total_return = float(eq.iloc[-1] / eq.iloc[0] - 1.0)
            rets = eq.pct_change().dropna()
            mean_r = float(rets.mean())
            std_r = float(rets.std())
            rfr = float(self.config.get("backtest", {}).get("risk_free_rate", 0.045))
            daily_rf = (1 + rfr) ** (1 / 252) - 1
            sharpe = (
                (mean_r - daily_rf) / std_r * (252 ** 0.5)
                if std_r > 0
                else 0.0
            )
            running_max = eq.cummax()
            drawdown = (eq - running_max) / running_max
            max_dd = float(drawdown.min())
            return {
                "total_return": total_return,
                "sharpe_ratio": sharpe,
                "max_drawdown": max_dd,
            }

        table = Table(title=f"Strategy vs Benchmarks — {result.evaluation_label}")
        table.add_column("Metric", style="cyan")
        table.add_column("Strategy", style="green")
        table.add_column("SPY B&H", style="yellow")
        table.add_column("60/40", style="yellow")
        table.add_column("Equal-Weight", style="yellow")

        spy_m = _curve_metrics(spy_equity)
        eq60_m = _curve_metrics(sixty_forty_equity)
        ew_m = _curve_metrics(ew_equity)

        for metric_key, label in [
            ("total_return", "Total Return"),
            ("sharpe_ratio", "Sharpe Ratio"),
            ("max_drawdown", "Max Drawdown"),
        ]:
            s_val = strategy_metrics.get(metric_key, 0.0)
            if metric_key in ("total_return", "max_drawdown"):
                fmt = lambda v: f"{v:+.2%}"
            else:
                fmt = lambda v: f"{v:.3f}"
            table.add_row(
                label,
                fmt(s_val),
                fmt(spy_m.get(metric_key, 0.0)),
                fmt(eq60_m.get(metric_key, 0.0)),
                fmt(ew_m.get(metric_key, 0.0)),
            )

        # Additional strategy-only metrics
        table.add_row(
            "CAGR",
            f"{strategy_metrics.get('cagr', 0):+.2%}",
            "—", "—", "—",
        )
        table.add_row(
            "Win Rate",
            f"{strategy_metrics.get('win_rate', 0):.1%}",
            "—", "—", "—",
        )
        table.add_row(
            "Calmar Ratio",
            f"{strategy_metrics.get('calmar_ratio', 0):.3f}",
            "—", "—", "—",
        )
        table.add_row(
            "Limit breaches (pos/exp/cash)", _f12_breach_summary(result),
            "—", "—", "—",
        )

        console.print(table)
        _f12_print_disclosures(console, result)

    # ------------------------------------------------------------------
    # Dashboard-only mode
    # ------------------------------------------------------------------

    def run_dashboard_only(self) -> None:
        """
        Poll state_snapshot.json every 5 seconds and display its contents
        in a Rich table.  No broker connection required.

        Warns if the snapshot has not been updated for more than 60 seconds.
        """
        console = Console()
        console.print("[bold cyan]Dashboard-only mode — reading snapshot…[/]")
        console.print("Press Ctrl+C to exit.\n")

        snap_path = Path(self._snapshot_path)
        poll_interval = 5  # seconds

        try:
            while True:
                if not snap_path.exists():
                    console.print(
                        f"[yellow]Snapshot not found at {snap_path}. "
                        "Waiting for live session to start…[/]"
                    )
                    time.sleep(poll_interval)
                    continue

                try:
                    with snap_path.open("r", encoding="utf-8") as fh:
                        snap: dict = json.load(fh)
                except Exception as exc:
                    console.print(f"[red]Failed to read snapshot: {exc}[/]")
                    time.sleep(poll_interval)
                    continue

                # Staleness check
                snap_time_str = snap.get("snapshot_time", "")
                stale_warning = ""
                if snap_time_str:
                    try:
                        snap_dt = datetime.fromisoformat(snap_time_str)
                        age_secs = (datetime.now() - snap_dt).total_seconds()
                        if age_secs > 60:
                            stale_warning = f" [yellow](STALE: {int(age_secs)}s ago)[/]"
                    except ValueError:
                        pass

                table = Table(
                    title=f"Regime Trader — Live Snapshot{stale_warning}",
                    show_header=True,
                )
                table.add_column("Field", style="cyan")
                table.add_column("Value", style="white")

                table.add_row("Snapshot Time", snap.get("snapshot_time", "—"))
                table.add_row("Session ID", snap.get("session_id", "—"))
                table.add_row("Current Regime", snap.get("current_regime", "—"))
                table.add_row(
                    "Regime Confidence",
                    f"{float(snap.get('regime_confidence', 0)):.2%}",
                )
                table.add_row(
                    "Circuit Breaker",
                    snap.get("circuit_breaker_status", "—"),
                )
                table.add_row(
                    "Session Start Equity",
                    f"${float(snap.get('session_start_equity', 0)):,.2f}",
                )
                table.add_row(
                    "Peak Equity",
                    f"${float(snap.get('peak_equity', 0)):,.2f}",
                )
                table.add_row("Trades Today", str(snap.get("trades_today", 0)))
                table.add_row(
                    "Weekly P&L",
                    f"${float(snap.get('weekly_pnl', 0)):+,.2f} "
                    f"({float(snap.get('weekly_pnl_pct', 0)):+.2%})",
                )
                table.add_row("Last Bar Time", snap.get("last_bar_time", "—"))

                positions: dict = snap.get("positions_at_close", {})
                if positions:
                    pos_str = ", ".join(
                        f"{sym}:{v.get('qty', 0):.0f}@{v.get('entry_price', 0):.2f}"
                        for sym, v in positions.items()
                    )
                else:
                    pos_str = "flat"
                table.add_row("Positions", pos_str)

                console.clear()
                console.print(table)
                time.sleep(poll_interval)

        except KeyboardInterrupt:
            console.print("\n[cyan]Dashboard-only mode stopped.[/]")

    # ------------------------------------------------------------------
    # Status print (no broker needed)
    # ------------------------------------------------------------------

    def print_status(self) -> None:
        """
        Read and pretty-print the state snapshot.  No Alpaca connection needed.
        """
        console = Console()
        snap_path = Path(self._snapshot_path)

        if not snap_path.exists():
            console.print(
                f"[yellow]No snapshot found at {snap_path}. "
                "Has a live session been run?[/]"
            )
            return

        try:
            with snap_path.open("r", encoding="utf-8") as fh:
                snap: dict = json.load(fh)
        except Exception as exc:
            console.print(f"[red]Failed to read snapshot: {exc}[/]")
            return

        table = Table(title="Regime Trader — Status", show_header=True)
        table.add_column("Field", style="cyan", no_wrap=True)
        table.add_column("Value", style="white")

        table.add_row("Snapshot Time", snap.get("snapshot_time", "—"))
        table.add_row("Session ID", snap.get("session_id", "—"))
        table.add_row("Regime", snap.get("current_regime", "—"))
        table.add_row(
            "Confidence", f"{float(snap.get('regime_confidence', 0)):.2%}"
        )
        table.add_row("Circuit Breaker", snap.get("circuit_breaker_status", "—"))
        table.add_row(
            "Start Equity", f"${float(snap.get('session_start_equity', 0)):,.2f}"
        )
        table.add_row("Peak Equity", f"${float(snap.get('peak_equity', 0)):,.2f}")
        table.add_row("Trades Today", str(snap.get("trades_today", 0)))
        table.add_row(
            "Weekly P&L",
            f"${float(snap.get('weekly_pnl', 0)):+,.2f} "
            f"({float(snap.get('weekly_pnl_pct', 0)):+.2%})",
        )
        table.add_row("Last Bar", snap.get("last_bar_time", "—"))
        table.add_row("Model Path", snap.get("hmm_model_path", "—"))

        positions: dict = snap.get("positions_at_close", {})
        if positions:
            for sym, v in positions.items():
                table.add_row(
                    f"  Position: {sym}",
                    f"qty={v.get('qty', 0):.2f}  "
                    f"entry={v.get('entry_price', 0):.4f}  "
                    f"stop={v.get('stop_loss', 0):.4f}",
                )
        else:
            table.add_row("Positions", "flat")

        console.print(table)
