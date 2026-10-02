"""
core/risk_off_worker.py -- the circuit breaker's future SOLE EVALUATOR.

WHY THIS EXISTS. The breaker was structurally blind. Its equity input,
`PositionTracker._equity`, is assigned only in `sync()`, which runs only at
startup; `_on_bar_update` has no production caller; the daily and peak
baselines reset whenever equity makes a new high and are not restored across
restarts. Every drawdown the breaker saw during a session was therefore a
number frozen at startup, and an intra-session loss could not trip it.

This worker is the foundation of the fix. Each evaluation:

  1. reads the EXACT broker account equity through an injected reader;
  2. makes sure the three durable baselines -- session start, week start,
     peak -- exist for the current NYSE session, writing each only when it
     is genuinely new;
  3. computes drawdown with the one authoritative formula,
     `risk_manager.compute_drawdowns`;
  4. evaluates the `CircuitBreaker` and takes any latched trip event;
  5. returns a structured `RiskEvaluation`.

WHAT IT DOES NOT DO -- AND IN THIS SLICE (L0) MUST NOT. It performs no broker
mutation of any kind. It is given only a narrow, zero-argument account-equity
callable and contains no broker mutation API and no broker client field. A
BOUND METHOD IS REFUSED at construction: `client.get_account` would carry the
whole client in its `__self__`, so the integration boundary must hand over a
narrow callable instead (for example a small function that performs the read).
That is capability minimisation, not a sandbox -- Python reflection can reach
almost anything -- which is why the module is additionally pinned by an AST
census that forbids the introspection primitives a recovery would need, and by
a trip-path behavioural test. A latched trip is REPORTED, never acted on;
routing it into protected liquidation is a later slice with its own durable
boundary. It is not wired into the Orchestrator yet either.

COVERAGE STARTS AT THE FIRST ACCEPTED READING. A baseline is the first
accepted exact account reading of its period, not the period's open. If the
very first initialisation happens mid-session, losses earlier that session
are NOT measured, and the INITIAL origin recorded in the journal says so.
Nothing here backfills historical equity.

DETERMINISM. `run_once()` never sleeps and takes every dependency -- clock,
session resolver, account reader, baseline store, breaker, monotonic time --
by injection. The optional thread wrapper only decides WHEN to call it.
"""
from __future__ import annotations

import datetime as _datetime
import functools
import logging
import math
import threading
import time
from enum import Enum
from typing import Any, Callable, NamedTuple, Optional, Tuple

from core.mutation_journal_record import (
    EMPTY_RISK_BASELINES,
    JOURNAL_SCHEMA,
    SEQ_UNASSIGNED,
    RiskBaselineKind,
    RiskBaselineOrigin,
    RiskBaselineRecord,
    RiskBaselineState,
    apply_risk_baseline,
    iso_week_key,
)
from core.risk_manager import Drawdowns, compute_drawdowns
from core.trading_calendar import NYSE_TZ, REGULAR_CLOSE_ET, is_nyse_session

__all__ = [
    "RISK_EVALUATION_INTERVAL_SECONDS",
    "NUDGE_MIN_SPACING_SECONDS",
    "REGULAR_OPEN_ET",
    "nyse_regular_session",
    "BaselineView",
    "view_from_state",
    "JournalBaselineStore",
    "EphemeralBaselineStore",
    "baseline_store_for",
    "RiskTrigger",
    "RiskEvaluationOutcome",
    "RiskEvaluation",
    "WorkerStopResult",
    "WorkerLifecycleError",
    "RiskOffWorker",
]

logger = logging.getLogger(__name__)

#: Periodic exact-equity evaluation while the NYSE regular session is open.
RISK_EVALUATION_INTERVAL_SECONDS: float = 60.0

#: Minimum spacing between evaluations when the only reason to run is a fill
#: nudge. Nudges inside the window collapse into one pending evaluation, so a
#: burst of fills cannot become a burst of account reads.
NUDGE_MIN_SPACING_SECONDS: float = 5.0

#: Regular NYSE open. The close comes from `trading_calendar`, which does not
#: model early closes; on a half day this evaluates until 16:00 ET, which
#: costs extra reads and never skips one.
REGULAR_OPEN_ET = _datetime.time(9, 30)


def nyse_regular_session(now: _datetime.datetime) -> Optional[_datetime.date]:
    """
    The NYSE session date if *now* is inside regular hours, else None.

    Aware datetimes only: a naive one raises, because guessing its zone is
    exactly how a session boundary gets misplaced by hours.
    """
    if not isinstance(now, _datetime.datetime) or now.tzinfo is None \
            or now.tzinfo.utcoffset(now) is None:
        raise ValueError(f"now must be a timezone-aware datetime, got {now!r}.")
    local = now.astimezone(NYSE_TZ)
    if not is_nyse_session(local.date()):
        return None
    if not (REGULAR_OPEN_ET <= local.time() < REGULAR_CLOSE_ET):
        return None
    return local.date()


# ---------------------------------------------------------------------------
# Baseline stores
# ---------------------------------------------------------------------------

class BaselineView(NamedTuple):
    """The worker's view of the durable baselines. All None until set."""

    session: Optional[_datetime.date] = None
    session_equity: Optional[float] = None
    week: Optional[str] = None
    week_equity: Optional[float] = None
    peak_equity: Optional[float] = None


def view_from_state(state: RiskBaselineState) -> BaselineView:
    """Project replayed baseline records onto the fields the worker uses."""
    s, w, p = state.session_start, state.week_start, state.peak
    return BaselineView(
        session=s.session if s is not None else None,
        session_equity=s.equity if s is not None else None,
        week=w.week if w is not None else None,
        week_equity=w.equity if w is not None else None,
        peak_equity=p.equity if p is not None else None,
    )


class JournalBaselineStore:
    """
    Durable baselines, appended to the mutation journal.

    SEEDED FROM REPLAY, ADVANCED ONLY BY A SUCCESSFUL APPEND. The in-memory
    state changes only after `append_risk_baseline_at_next_seq` returns, so a
    failed durable write can never leave the worker believing in a baseline
    that is not on disk.

    Takes the session's writer and its replayed baselines, never the session
    object's other capabilities.
    """

    persistent = True

    def __init__(self, *, writer: Any, replayed: RiskBaselineState) -> None:
        self._writer = writer
        self._state = replayed if replayed is not None else EMPTY_RISK_BASELINES
        self._lock = threading.Lock()

    def current(self) -> BaselineView:
        with self._lock:
            return view_from_state(self._state)

    def record(self, *, kind: RiskBaselineKind, origin: RiskBaselineOrigin,
               session: _datetime.date, equity: float,
               observed_at: _datetime.datetime) -> None:
        """Append one baseline durably, then remember it. Raises on failure."""
        with self._lock:
            draft = RiskBaselineRecord(
                journal_schema=JOURNAL_SCHEMA, kind=kind, origin=origin,
                session=session, week=iso_week_key(session),
                equity=float(equity),
                account_fingerprint=self._writer.fingerprint,
                mode=self._writer.mode,
                observed_at=observed_at, seq=SEQ_UNASSIGNED,
            )
            durable = self._writer.append_risk_baseline_at_next_seq(draft)
            self._state = apply_risk_baseline(self._state, durable)


class EphemeralBaselineStore:
    """
    In-memory baselines for DRY-RUN. Never persists anything.

    Seeded from the durable history when one is available, so a dry run
    measures against the same references a live run would, but every update
    stays in this object. The dry-run contract is that simulation leaves no
    persistent mutation state behind, and a baseline written during a dry
    run would change what the next live process measures against.

    The same one-way rules apply in memory: sessions and weeks only move
    forward, the peak only rises.
    """

    persistent = False

    def __init__(self, seed: Optional[BaselineView] = None) -> None:
        self._view = seed if seed is not None else BaselineView()
        self._lock = threading.Lock()

    def current(self) -> BaselineView:
        with self._lock:
            return self._view

    def record(self, *, kind: RiskBaselineKind, origin: RiskBaselineOrigin,
               session: _datetime.date, equity: float,
               observed_at: _datetime.datetime) -> None:
        with self._lock:
            v = self._view
            if kind is RiskBaselineKind.SESSION_START:
                if v.session is not None and not session > v.session:
                    raise ValueError("session baseline does not move forward")
                self._view = v._replace(session=session,
                                        session_equity=float(equity))
            elif kind is RiskBaselineKind.WEEK_START:
                week = iso_week_key(session)
                if v.week is not None and not week > v.week:
                    raise ValueError("week baseline does not move forward")
                self._view = v._replace(week=week, week_equity=float(equity))
            else:
                if v.peak_equity is not None and not equity > v.peak_equity:
                    raise ValueError("peak does not rise")
                self._view = v._replace(peak_equity=float(equity))


def baseline_store_for(session: Any, *, dry_run: bool):
    """
    The store a worker should use for *session*.

    Dry-run gets an `EphemeralBaselineStore` seeded read-only from the
    replayed history; the writer is never touched. Otherwise the durable
    journal store.
    """
    replayed = getattr(session.replay, "risk_baselines", EMPTY_RISK_BASELINES)
    if dry_run:
        return EphemeralBaselineStore(seed=view_from_state(replayed))
    return JournalBaselineStore(writer=session.writer, replayed=replayed)


# ---------------------------------------------------------------------------
# Evaluation result
# ---------------------------------------------------------------------------

class RiskTrigger(Enum):
    """Why an evaluation ran."""

    PERIODIC = "periodic"
    NUDGE = "nudge"
    MANUAL = "manual"


class RiskEvaluationOutcome(Enum):
    """What one evaluation established. Only EVALUATED and
    TRIP_ACCEPTANCE_FAILED carry drawdowns."""

    EVALUATED = "evaluated"
    #: Outside the NYSE regular session. No account read was made.
    SESSION_CLOSED = "session_closed"
    #: The account reader raised. No baseline written, breaker untouched.
    ACCOUNT_READ_FAILED = "account_read_failed"
    #: The reading was missing, non-numeric, non-finite or not positive.
    INVALID_EQUITY = "invalid_equity"
    #: A required baseline could not be durably recorded. The breaker was
    #: NOT evaluated: a result computed against a baseline that is not on
    #: disk would claim durable protection that does not exist.
    BASELINE_WRITE_FAILED = "baseline_write_failed"
    #: Another evaluation was already running. Nothing was done.
    BUSY = "busy"
    #: The worker was stopping. No new account read was started; a read
    #: already in flight was discarded -- no baseline written, breaker not
    #: evaluated, no trip taken.
    STOPPED = "stopped"
    #: The breaker was evaluated and is HALTED with a pending trip, but the
    #: trip could NOT be durably accepted. Nothing was consumed: the trip is
    #: still pending and the breaker still halted. Never a handled trip.
    TRIP_ACCEPTANCE_FAILED = "trip_acceptance_failed"


class WorkerStopResult(Enum):
    """What `RiskOffWorker.stop()` established. Only QUIESCENT is success."""

    #: The worker thread is not alive and no evaluation is in flight.
    QUIESCENT = "quiescent"
    #: Something is still running after the timeout -- typically an exact
    #: account read with no total deadline. Its dependencies must stay open.
    NOT_QUIESCENT = "not_quiescent"


class WorkerLifecycleError(RuntimeError):
    """A lifecycle call the worker's state does not allow."""


class RiskEvaluation(NamedTuple):
    outcome: RiskEvaluationOutcome
    trigger: RiskTrigger
    session: Optional[_datetime.date] = None
    equity: Optional[float] = None
    drawdowns: Optional[Drawdowns] = None
    status: Any = None
    #: The trip this evaluation got DURABLY ACCEPTED and consumed, if any.
    #: Observational only: the journal's accepted record is the authority.
    trip: Any = None
    #: Baseline kinds durably (or, in dry-run, ephemerally) recorded.
    baselines_written: Tuple[RiskBaselineKind, ...] = ()
    #: Exception class name for a failure outcome. Never a message.
    error_type: Optional[str] = None


def _require_narrow_reader(reader: object,
                           name: str = "account_reader") -> None:
    """
    Refuse an account reader that carries a bound receiver.

    A bound method -- `client.get_account` above all -- keeps its object in
    `__self__`, and for the broker client that object is the entire mutation
    API. Storing one would give this worker a capability it must not have.
    The check reads the attribute once, at construction, from the caller's
    object; nothing in the evaluation path ever looks at it again.
    """
    if not callable(reader):
        raise TypeError(f"{name} must be callable, got {reader!r}.")
    if isinstance(reader, functools.partial):
        raise TypeError(
            f"{name} must not be a functools.partial: its func and "
            "args can carry a bound receiver.")
    if getattr(reader, "__self__", None) is not None:
        raise TypeError(
            f"{name} must be a narrow zero-argument callable, not a "
            "bound method: its receiver would give the risk-off worker a "
            "path to the whole object behind it. Wrap the read in a small "
            "function at the integration boundary instead.")


def _validated_equity(value: object) -> Optional[float]:
    """A finite, strictly positive float, or None."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    if not math.isfinite(number) or number <= 0.0:
        return None
    return number


# ---------------------------------------------------------------------------
# Worker
# ---------------------------------------------------------------------------

class RiskOffWorker:
    """
    Deterministic risk evaluator with an optional scheduling thread.

    ONE EVALUATION AT A TIME. `run_once` takes a non-blocking lock; a second
    concurrent call returns BUSY immediately rather than queueing, so two
    threads can never read equity and write baselines in interleaved order.

    NUDGES ARE A FLAG, NOT A QUEUE. `nudge()` sets one boolean and wakes the
    scheduler. A thousand fills leave exactly one pending evaluation, and
    that evaluation still waits out `nudge_min_spacing` since the previous
    one. The periodic cadence runs independently of nudges.
    """

    def __init__(self, *, account_reader: Callable[[], Any],
                 baseline_store: Any,
                 circuit_breaker: Any,
                 trip_acceptor: Callable[[], Any],
                 clock: Callable[[], _datetime.datetime],
                 session_resolver: Callable[[_datetime.datetime],
                                            Optional[_datetime.date]]
                 = nyse_regular_session,
                 monotonic: Callable[[], float] = time.monotonic,
                 regime_label: Callable[[], str] = lambda: "",
                 interval: float = RISK_EVALUATION_INTERVAL_SECONDS,
                 nudge_min_spacing: float = NUDGE_MIN_SPACING_SECONDS,
                 log: Optional[logging.Logger] = None) -> None:
        _require_narrow_reader(account_reader)
        # L2-B: the worker never touches the trip latch. A HALTED trip is
        # handed to this narrow callable, which durably accepts it BEFORE
        # consuming it. Required: an evaluator with no acceptance path would
        # leave every trip undurable without saying so.
        _require_narrow_reader(trip_acceptor, "trip_acceptor")
        for name, value in (("account_reader", account_reader),
                            ("clock", clock),
                            ("session_resolver", session_resolver),
                            ("monotonic", monotonic),
                            ("regime_label", regime_label)):
            if not callable(value):
                raise TypeError(f"{name} must be callable, got {value!r}.")
        if not (isinstance(interval, (int, float)) and interval > 0):
            raise ValueError(f"interval must be positive, got {interval!r}.")
        if not (isinstance(nudge_min_spacing, (int, float))
                and nudge_min_spacing > 0):
            raise ValueError(
                f"nudge_min_spacing must be positive, got {nudge_min_spacing!r}.")
        self._read_account = account_reader
        self._store = baseline_store
        self._breaker = circuit_breaker
        self._accept_trip = trip_acceptor
        self._clock = clock
        self._session_of = session_resolver
        self._monotonic = monotonic
        self._regime_label = regime_label
        self._interval = float(interval)
        self._spacing = float(nudge_min_spacing)
        self._log = log if log is not None else logger

        self._eval_lock = threading.Lock()
        self._sched_lock = threading.Lock()
        self._nudge_pending = False
        self._nudges_received = 0
        self._last_periodic: Optional[float] = None
        self._last_evaluation: Optional[float] = None

        self._wake = threading.Event()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._started = False
        #: ADMISSION. Set once by `stop()` and never cleared: after it, no
        #: nudge is accepted, no evaluation starts and `start()` refuses.
        #: Guarded by `_sched_lock`.
        self._closed = False

    def _admission_closed(self) -> bool:
        with self._sched_lock:
            return self._closed

    # -- nudges ------------------------------------------------------------

    def nudge(self) -> bool:
        """
        Ask for a prompt evaluation. Never blocks, never mutates anything.

        Safe to call from the TradingStream callback: it holds a lock that
        is never held across I/O, sets a flag and wakes the scheduler.
        Returns False, doing nothing, once the worker has been stopped.
        """
        with self._sched_lock:
            if self._closed:
                return False
            self._nudge_pending = True
            self._nudges_received += 1
        self._wake.set()
        return True

    @property
    def nudge_pending(self) -> bool:
        with self._sched_lock:
            return self._nudge_pending

    @property
    def nudges_received(self) -> int:
        with self._sched_lock:
            return self._nudges_received

    # -- scheduling (pure over the injected monotonic clock) ----------------

    def _due_locked(self, now: float) -> Optional[RiskTrigger]:
        if self._last_periodic is None or \
                now - self._last_periodic >= self._interval:
            return RiskTrigger.PERIODIC
        if self._nudge_pending and (
                self._last_evaluation is None
                or now - self._last_evaluation >= self._spacing):
            return RiskTrigger.NUDGE
        return None

    def due(self) -> Optional[RiskTrigger]:
        """Which evaluation is due right now, if any. No side effects."""
        now = self._monotonic()
        with self._sched_lock:
            return self._due_locked(now)

    def seconds_until_due(self) -> float:
        """How long the scheduler may wait before something is due."""
        now = self._monotonic()
        with self._sched_lock:
            if self._last_periodic is None:
                return 0.0
            wait = self._interval - (now - self._last_periodic)
            if self._nudge_pending:
                since = (self._spacing if self._last_evaluation is None
                         else now - self._last_evaluation)
                wait = min(wait, self._spacing - since)
            return max(0.0, min(wait, self._interval))

    def tick(self) -> Optional[RiskEvaluation]:
        """
        Run the evaluation that is due, if any, and return its result.

        A periodic evaluation also satisfies a pending nudge: it reads the
        same exact equity a nudge would have.
        """
        now = self._monotonic()
        with self._sched_lock:
            if self._closed:
                return None
            trigger = self._due_locked(now)
            if trigger is None:
                return None
            if trigger is RiskTrigger.PERIODIC:
                self._last_periodic = now
            self._nudge_pending = False
            self._last_evaluation = now
        return self.run_once(trigger)

    # -- the evaluation ----------------------------------------------------

    def run_once(self, trigger: RiskTrigger = RiskTrigger.MANUAL
                 ) -> RiskEvaluation:
        """
        One deterministic evaluation. Never sleeps; never mutates the broker.

        Returns a `RiskEvaluation` for every expected failure rather than
        raising, so a scheduler loop cannot be killed by a bad reading.
        """
        if not self._eval_lock.acquire(blocking=False):
            return RiskEvaluation(RiskEvaluationOutcome.BUSY, trigger)
        try:
            return self._evaluate(trigger)
        finally:
            self._eval_lock.release()

    def _evaluate(self, trigger: RiskTrigger) -> RiskEvaluation:
        # PRE-READ BARRIER: a stopping worker starts no new account read.
        if self._admission_closed():
            return RiskEvaluation(RiskEvaluationOutcome.STOPPED, trigger)
        now = self._clock()
        session = self._session_of(now)
        if session is None:
            return RiskEvaluation(RiskEvaluationOutcome.SESSION_CLOSED, trigger)

        try:
            account = self._read_account()
        except Exception as exc:  # noqa: BLE001 -- classified, not hidden
            self._log.warning("risk-off: account read failed (%s)",
                              type(exc).__name__)
            return RiskEvaluation(RiskEvaluationOutcome.ACCOUNT_READ_FAILED,
                                  trigger, session=session,
                                  error_type=type(exc).__name__)

        # POST-READ BARRIER. The read has no proven total deadline, so stop()
        # may have given up waiting on it; whatever it returned is discarded
        # before anything is written, evaluated or consumed.
        if self._admission_closed():
            self._log.warning("risk-off: stopped during the account read; "
                              "the reading was discarded")
            return RiskEvaluation(RiskEvaluationOutcome.STOPPED, trigger,
                                  session=session)

        equity = _validated_equity(getattr(account, "equity", None))
        if equity is None:
            self._log.warning("risk-off: account equity unusable; no "
                              "evaluation performed")
            return RiskEvaluation(RiskEvaluationOutcome.INVALID_EQUITY,
                                  trigger, session=session)

        observed_at = now.astimezone(_datetime.timezone.utc)
        written = []
        view = self._store.current()
        week = iso_week_key(session)
        needed = []
        if view.session != session:
            needed.append((RiskBaselineKind.SESSION_START,
                           RiskBaselineOrigin.INITIAL if view.session is None
                           else RiskBaselineOrigin.ROLLOVER))
        if view.week != week:
            needed.append((RiskBaselineKind.WEEK_START,
                           RiskBaselineOrigin.INITIAL if view.week is None
                           else RiskBaselineOrigin.ROLLOVER))
        if view.peak_equity is None or equity > view.peak_equity:
            needed.append((RiskBaselineKind.PEAK,
                           RiskBaselineOrigin.INITIAL
                           if view.peak_equity is None
                           else RiskBaselineOrigin.ADVANCE))
        for kind, origin in needed:
            try:
                self._store.record(kind=kind, origin=origin, session=session,
                                   equity=equity, observed_at=observed_at)
            except Exception as exc:  # noqa: BLE001
                self._log.critical(
                    "risk-off: %s baseline could NOT be durably recorded "
                    "(%s); the breaker was not evaluated.",
                    kind.value, type(exc).__name__)
                return RiskEvaluation(
                    RiskEvaluationOutcome.BASELINE_WRITE_FAILED, trigger,
                    session=session, equity=equity,
                    baselines_written=tuple(written),
                    error_type=type(exc).__name__)
            written.append(kind)

        if self._admission_closed():
            return RiskEvaluation(RiskEvaluationOutcome.STOPPED, trigger,
                                  session=session, equity=equity,
                                  baselines_written=tuple(written))

        view = self._store.current()
        drawdowns = compute_drawdowns(
            current_equity=equity,
            session_start_equity=view.session_equity,
            week_start_equity=view.week_equity,
            peak_equity=view.peak_equity,
        )
        status = self._breaker.evaluate(drawdowns.daily, drawdowns.weekly,
                                        drawdowns.peak, self._regime_label())
        try:
            trip = self._accept_trip()
        except Exception as exc:  # noqa: BLE001 -- surfaced, never success
            self._log.critical(
                "risk-off: circuit breaker is %s but the trip could NOT be "
                "durably accepted (%s); it remains pending.",
                status.value, type(exc).__name__)
            return RiskEvaluation(
                RiskEvaluationOutcome.TRIP_ACCEPTANCE_FAILED, trigger,
                session=session, equity=equity, drawdowns=drawdowns,
                status=status, baselines_written=tuple(written),
                error_type=type(exc).__name__)
        if trip is not None:
            self._log.critical(
                "risk-off: circuit breaker TRIP durably accepted (%s). No "
                "broker action is taken here.", status.value)
        return RiskEvaluation(
            RiskEvaluationOutcome.EVALUATED, trigger, session=session,
            equity=equity, drawdowns=drawdowns, status=status, trip=trip,
            baselines_written=tuple(written))

    # -- thread lifecycle --------------------------------------------------

    def start(self) -> None:
        """
        Start the scheduling thread. At most once per worker, never after
        `stop()` -- a stopped worker is not reusable.

        DAEMON, DELIBERATELY, FOR NOW. The exact account read has no proven
        total wall-clock deadline (DNS, idle-only read timeout, retries), so
        a non-daemon thread could keep the process alive indefinitely. That
        is NOT permission to close this worker's dependencies while it is
        alive: `stop()` reports NOT_QUIESCENT and the owner must not close.
        """
        with self._sched_lock:
            if self._closed:
                raise WorkerLifecycleError(
                    "RiskOffWorker was stopped and cannot be restarted.")
            if self._started:
                raise WorkerLifecycleError(
                    "RiskOffWorker.start() may be called only once.")
            self._started = True
            self._thread = threading.Thread(
                target=self._loop, name="risk-off-worker", daemon=True)
            self._thread.start()

    def stop(self, timeout: float = 5.0) -> WorkerStopResult:
        """
        Permanently close admission, wake the thread and wait up to
        *timeout* seconds for it to finish.

        QUIESCENT only when the thread is not alive AND no evaluation is in
        flight on any thread -- never merely because a join returned.
        Idempotent; a NOT_QUIESCENT result never reopens admission, and a
        later call may return QUIESCENT once the blocker resolves.
        """
        with self._sched_lock:
            self._closed = True
            self._nudge_pending = False
            thread = self._thread
        self._stop.set()
        self._wake.set()
        # Validated AFTER admission closes: a bad argument must not leave
        # the worker admitting work.
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) \
                or not timeout >= 0 or math.isinf(timeout):
            raise ValueError(
                f"timeout must be a finite number >= 0, got {timeout!r}.")
        deadline = time.monotonic() + timeout
        if thread is not None and thread.is_alive():
            thread.join(timeout)
        if thread is not None and thread.is_alive():
            return WorkerStopResult.NOT_QUIESCENT
        # An evaluation may be running on a caller's thread, not ours.
        if not self._eval_lock.acquire(
                timeout=max(0.0, deadline - time.monotonic())):
            return WorkerStopResult.NOT_QUIESCENT
        self._eval_lock.release()
        return WorkerStopResult.QUIESCENT

    @property
    def is_running(self) -> bool:
        thread = self._thread
        return thread is not None and thread.is_alive()

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                self.tick()
            except Exception as exc:  # noqa: BLE001 -- never kill the loop
                self._log.error("risk-off: evaluation raised %s",
                                type(exc).__name__)
            if self._stop.is_set():
                break
            self._wake.wait(timeout=self.seconds_until_due())
            self._wake.clear()
