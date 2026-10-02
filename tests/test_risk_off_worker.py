"""
tests/test_risk_off_worker.py -- circuit-breaker L0 foundation.

Pins, with fakes only (no Alpaca, no network):

  * `compute_drawdowns` is the one authoritative formula and fails loudly on
    unusable input;
  * `RiskOffWorker` reads EXACT account equity through its injected reader,
    never cached tracker equity;
  * durable baselines initialise, roll over by session and week, advance the
    peak only upward, survive restart, and are never believed in before the
    durable write succeeds;
  * scheduling: 60 s periodic in-session, fill nudges coalesce into one
    pending evaluation spaced at least 5 s, nudges never block, one
    evaluation at a time, `run_once` never sleeps;
  * `CircuitBreaker` state is thread-safe and latches exactly one trip;
  * dry-run persists nothing;
  * THE FIREWALL: nothing in this path can reach a broker mutator. L0 reports
    a trip; it never liquidates.

COVERAGE LIMITATION, PINNED ON PURPOSE. The first-ever initialisation takes
the first accepted reading as every baseline, even mid-session. Losses that
happened before that reading are not measured, and nothing backfills them.
"""
import ast
import datetime as dt
import math
import os
import pathlib
import threading
import time

import pytest
from zoneinfo import ZoneInfo

import core.mutation_journal as J
import core.mutation_journal_record as R
from core.mutation_journal_session import open_journal_session
from core.risk_manager import (
    CircuitBreaker,
    CircuitBreakerStatus,
    Drawdowns,
    RiskInputError,
    compute_drawdowns,
)
import core.risk_off_worker as W
from core.risk_off_worker import (
    NUDGE_MIN_SPACING_SECONDS,
    RISK_EVALUATION_INTERVAL_SECONDS,
    EphemeralBaselineStore,
    JournalBaselineStore,
    RiskEvaluationOutcome as Out,
    RiskOffWorker,
    RiskTrigger,
    WorkerLifecycleError,
    WorkerStopResult,
    baseline_store_for,
    nyse_regular_session,
)

from core.risk_trip_coordinator import EphemeralTripStore, RiskTripCoordinator

REPO = pathlib.Path(__file__).resolve().parent.parent

#: A well-formed journal account fingerprint for ephemeral trip stores.
TEST_FINGERPRINT = "0123456789abcdef0123456789abcdef"


def acceptor_for(cb):
    """
    A narrow trip acceptor over an in-memory coordinator for *cb*: the
    worker's L2-B dependency, with no journal behind it.
    """
    coordinator = RiskTripCoordinator(
        circuit_breaker=cb,
        store=EphemeralTripStore(fingerprint=TEST_FINGERPRINT,
                                 mode=J.JournalMode.PAPER))
    return lambda: coordinator.accept_pending_trip()
ACCOUNT = "acct-risk-off-0001"
UTC = dt.timezone.utc
# Wednesday 2026-09-23, 10:00 ET (14:00 UTC): inside the regular session.
WED_10ET = dt.datetime(2026, 9, 23, 14, 0, tzinfo=UTC)
THU_10ET = dt.datetime(2026, 9, 24, 14, 0, tzinfo=UTC)
NEXT_MON_10ET = dt.datetime(2026, 9, 28, 14, 0, tzinfo=UTC)
SAT_NOON = dt.datetime(2026, 9, 26, 16, 0, tzinfo=UTC)
WED_PREOPEN = dt.datetime(2026, 9, 23, 13, 0, tzinfo=UTC)   # 09:00 ET
WED_CLOSE = dt.datetime(2026, 9, 23, 20, 0, tzinfo=UTC)     # 16:00 ET

RISK_CFG = {"risk": {"daily_dd_reduce": 0.02, "daily_dd_halt": 0.03,
                     "weekly_dd_reduce": 0.05, "weekly_dd_halt": 0.07,
                     "max_dd_from_peak": 0.10}}


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    import socket

    def _boom(*a, **k):
        raise AssertionError("network access attempted")
    monkeypatch.setattr(socket, "create_connection", _boom)


@pytest.fixture(autouse=True)
def _reap_worker_threads(monkeypatch):
    """
    TEST HYGIENE, NOT A CONTRACT. A worker whose loop fails to exit after
    stop() -- a mutant, or a broken test -- would otherwise keep spinning for
    the rest of the session and starve every later test into a timeout. The
    stop contract itself is asserted by the lifecycle tests; this only reaps
    leftovers so a failure stays a bounded failure.
    """
    started = []
    real_start = RiskOffWorker.start

    def start(self):
        started.append(self)
        return real_start(self)
    monkeypatch.setattr(RiskOffWorker, "start", start)
    yield
    for w in started:
        w._stop.set()
        w._wake.set()
        if w._thread is not None:
            w._thread.join(2)


class Acct:
    def __init__(self, equity):
        self.equity = equity


class Reader:
    """Exact account reader fake: returns queued equities, counts calls."""

    def __init__(self, *equities):
        self.queue = list(equities)
        self.calls = 0

    def __call__(self):
        self.calls += 1
        value = self.queue.pop(0) if len(self.queue) > 1 else self.queue[0]
        if isinstance(value, BaseException):
            raise value
        return Acct(value)


class Clock:
    def __init__(self, now=WED_10ET):
        self.now = now

    def __call__(self):
        return self.now


class Mono:
    def __init__(self, t=0.0):
        self.t = t

    def __call__(self):
        return self.t


def breaker(tmp_path):
    return CircuitBreaker(RISK_CFG, lock_file_path=str(tmp_path / "lock"))


def worker(tmp_path, reader, *, store=None, clock=None, mono=None, cb=None):
    cb = cb if cb is not None else breaker(tmp_path)
    return RiskOffWorker(
        account_reader=reader,
        baseline_store=store if store is not None else EphemeralBaselineStore(),
        circuit_breaker=cb,
        trip_acceptor=acceptor_for(cb),
        clock=clock if clock is not None else Clock(),
        monotonic=mono if mono is not None else Mono(),
    )


def _session(tmp_path, create=True):
    return open_journal_session(
        mode=J.JournalMode.PAPER, account_id=ACCOUNT, base=str(tmp_path),
        path=os.path.join(str(tmp_path), "mj", "paper", "journal.jsonl"),
        allow_create=create)


# ---------------------------------------------------------------------------
# compute_drawdowns
# ---------------------------------------------------------------------------

class TestComputeDrawdowns:

    def _dd(self, e, s=100.0, w=100.0, p=100.0):
        return compute_drawdowns(current_equity=e, session_start_equity=s,
                                 week_start_equity=w, peak_equity=p)

    def test_zero_drawdown(self):
        assert self._dd(100.0) == Drawdowns(0.0, 0.0, 0.0)

    def test_daily_loss(self):
        assert self._dd(97.0, s=100.0, w=97.0, p=97.0).daily == \
            pytest.approx(-0.03)

    def test_weekly_loss(self):
        d = self._dd(93.0, s=93.0, w=100.0, p=93.0)
        assert d.weekly == pytest.approx(-0.07) and d.daily == 0.0

    def test_peak_loss(self):
        assert self._dd(90.0, s=90.0, w=90.0, p=100.0).peak == \
            pytest.approx(-0.10)

    def test_gain_is_zero_never_positive(self):
        d = self._dd(110.0)
        assert d == Drawdowns(0.0, 0.0, 0.0)

    @pytest.mark.parametrize("field", ["s", "w", "p"])
    @pytest.mark.parametrize("bad", [0, 0.0, -1.0])
    def test_invalid_baseline_refused(self, field, bad):
        with pytest.raises(RiskInputError):
            self._dd(100.0, **{field: bad})

    @pytest.mark.parametrize("bad", [None, math.nan, math.inf, -math.inf,
                                     True, "100", 0.0, -5.0])
    def test_invalid_equity_refused(self, bad):
        with pytest.raises(RiskInputError):
            self._dd(bad)

    def test_is_pure(self):
        src = ast.parse(pathlib.Path(REPO / "core" / "risk_manager.py")
                        .read_text())
        fn = next(n for n in ast.walk(src) if isinstance(n, ast.FunctionDef)
                  and n.name == "compute_drawdowns")
        names = {n.id for n in ast.walk(fn) if isinstance(n, ast.Name)}
        attrs = {n.attr for n in ast.walk(fn) if isinstance(n, ast.Attribute)}
        assert not names & {"time", "datetime", "self"}
        assert not attrs & {"now", "time", "get_account", "_client"}


# ---------------------------------------------------------------------------
# Session resolver
# ---------------------------------------------------------------------------

class TestSessionResolver:

    def test_in_session(self):
        assert nyse_regular_session(WED_10ET) == dt.date(2026, 9, 23)

    @pytest.mark.parametrize("when", [SAT_NOON, WED_PREOPEN, WED_CLOSE])
    def test_outside_session(self, when):
        assert nyse_regular_session(when) is None

    def test_naive_refused(self):
        with pytest.raises(ValueError):
            nyse_regular_session(dt.datetime(2026, 9, 23, 14, 0))


# ---------------------------------------------------------------------------
# The exact regular-session open, 09:30:00 America/New_York
# ---------------------------------------------------------------------------

NY = ZoneInfo("America/New_York")
WED = dt.date(2026, 9, 23)          # EDT, UTC-4
WINTER_WED = dt.date(2026, 1, 7)    # EST, UTC-5
TUE_10ET = dt.datetime(2026, 9, 22, 10, 0, tzinfo=NY)


def _et(day, h, m, s=0, us=0):
    """A wall-clock time in New York, via the zone -- never a fixed offset."""
    return dt.datetime(day.year, day.month, day.day, h, m, s, us, tzinfo=NY)


class RecordingStore(EphemeralBaselineStore):
    """The dry-run store, recording every baseline write it is asked for."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.writes = []

    def record(self, **kwargs):
        self.writes.append(kwargs)
        return super().record(**kwargs)


class TestSessionOpenBoundary:
    """
    W03/W04: the regular session opens at EXACTLY 09:30:00 ET, inclusive.
    09:29:59 is closed; 09:30:00, 09:30:01 and 09:31 are open.
    """

    @pytest.mark.parametrize("day", [WED, WINTER_WED], ids=["EDT", "EST"])
    @pytest.mark.parametrize("hms,is_open", [
        ((9, 29, 0), False),
        ((9, 29, 59), False),
        ((9, 29, 59, 999999), False),
        ((9, 30, 0), True),
        ((9, 30, 0, 1), True),
        ((9, 30, 1), True),
        ((9, 31, 0), True),
    ])
    def test_open_is_exactly_0930_inclusive(self, day, hms, is_open):
        when = _et(day, *hms)
        assert nyse_regular_session(when) == (day if is_open else None)
        # the same instant expressed in UTC resolves identically
        utc = when.astimezone(UTC)
        assert nyse_regular_session(utc) == (day if is_open else None)

    def test_open_instant_in_utc_follows_the_zone(self):
        """09:30 ET is 13:30Z in summer and 14:30Z in winter."""
        assert nyse_regular_session(
            dt.datetime(2026, 9, 23, 13, 30, tzinfo=UTC)) == WED
        assert nyse_regular_session(
            dt.datetime(2026, 9, 23, 13, 29, 59, tzinfo=UTC)) is None
        assert nyse_regular_session(
            dt.datetime(2026, 1, 7, 14, 30, tzinfo=UTC)) == WINTER_WED
        assert nyse_regular_session(
            dt.datetime(2026, 1, 7, 14, 29, 59, tzinfo=UTC)) is None

    def test_policy_constant(self):
        assert W.REGULAR_OPEN_ET == dt.time(9, 30, 0)


class TestWorkerAtExactOpen:
    """The worker's behaviour on either side of 09:30:00 ET."""

    def test_exact_open_reads_equity_and_initialises_the_session(
            self, tmp_path):
        store, reader = RecordingStore(), Reader(100.0)
        w = worker(tmp_path, reader, store=store,
                   clock=Clock(_et(WED, 9, 30, 0)))
        r = w.tick()
        assert r is not None and r.trigger is RiskTrigger.PERIODIC
        assert r.outcome is Out.EVALUATED
        assert r.session == WED
        assert reader.calls == 1
        assert r.equity == 100.0
        assert r.baselines_written == (R.RiskBaselineKind.SESSION_START,
                                       R.RiskBaselineKind.WEEK_START,
                                       R.RiskBaselineKind.PEAK)
        # first accepted exact reading, observed AT the open -- nothing
        # invented for before it.
        assert [(x["kind"], x["origin"], x["session"], x["equity"],
                 x["observed_at"]) for x in store.writes] == [
            (k, R.RiskBaselineOrigin.INITIAL, WED, 100.0,
             _et(WED, 9, 30, 0).astimezone(UTC))
            for k in r.baselines_written]
        v = store.current()
        assert (v.session, v.session_equity) == (WED, 100.0)
        assert r.status is CircuitBreakerStatus.CLEAR

    def test_one_second_before_open_reads_and_writes_nothing(self, tmp_path):
        store, reader = RecordingStore(), Reader(100.0)
        w = worker(tmp_path, reader, store=store,
                   clock=Clock(_et(WED, 9, 29, 59)))
        r = w.tick()
        assert r is not None and r.trigger is RiskTrigger.PERIODIC
        assert r.outcome is Out.SESSION_CLOSED
        assert reader.calls == 0
        assert store.writes == []
        assert store.current() == W.BaselineView()

    def test_first_session_baseline_is_taken_at_the_open_not_later(
            self, tmp_path):
        """
        Pre-open ticks do nothing; the first in-session tick at exactly
        09:30:00 rolls the session baseline from the prior session, using
        the exact reading taken then.
        """
        store, clock = RecordingStore(), Clock(TUE_10ET)
        mono = Mono(0.0)
        reader = Reader(100.0, 97.0, 96.0)
        w = worker(tmp_path, reader, store=store, clock=clock, mono=mono)
        assert w.run_once().outcome is Out.EVALUATED       # Tuesday: 100
        assert store.current().session == dt.date(2026, 9, 22)
        tuesday_writes = len(store.writes)

        clock.now = _et(WED, 9, 29, 59)
        pre = w.run_once()
        assert pre.outcome is Out.SESSION_CLOSED
        assert reader.calls == 1 and len(store.writes) == tuesday_writes

        clock.now = _et(WED, 9, 30, 0)
        at_open = w.run_once()
        assert at_open.outcome is Out.EVALUATED
        assert at_open.session == WED
        assert reader.calls == 2
        assert at_open.baselines_written == (R.RiskBaselineKind.SESSION_START,)
        assert store.writes[-1]["origin"] is R.RiskBaselineOrigin.ROLLOVER
        assert store.writes[-1]["equity"] == 97.0
        assert store.writes[-1]["observed_at"] == \
            _et(WED, 9, 30, 0).astimezone(UTC)
        assert store.current().session_equity == 97.0

        clock.now = _et(WED, 9, 31, 0)
        later = w.run_once()
        assert later.baselines_written == ()
        assert later.drawdowns.daily == pytest.approx(96.0 / 97.0 - 1.0)


# ---------------------------------------------------------------------------
# Baseline initialisation and rollover
# ---------------------------------------------------------------------------

class TestBaselines:

    def test_first_ever_mid_session_initialises_all_three(self, tmp_path):
        store = EphemeralBaselineStore()
        r = worker(tmp_path, Reader(100_000.0), store=store).run_once()
        assert r.outcome is Out.EVALUATED
        assert r.baselines_written == (R.RiskBaselineKind.SESSION_START,
                                       R.RiskBaselineKind.WEEK_START,
                                       R.RiskBaselineKind.PEAK)
        v = store.current()
        assert (v.session, v.session_equity) == (dt.date(2026, 9, 23),
                                                 100_000.0)
        assert (v.week, v.week_equity) == ("2026-W39", 100_000.0)
        assert v.peak_equity == 100_000.0
        # Coverage starts here: every drawdown is zero at initialisation,
        # including any loss that happened earlier this session.
        assert r.drawdowns == Drawdowns(0.0, 0.0, 0.0)

    def test_same_session_writes_nothing_and_measures(self, tmp_path):
        store = EphemeralBaselineStore()
        w = worker(tmp_path, Reader(100_000.0, 98_500.0), store=store)
        w.run_once()
        r = w.run_once()
        assert r.baselines_written == ()
        assert r.drawdowns.daily == pytest.approx(-0.015)
        assert store.current().peak_equity == 100_000.0

    def test_new_high_advances_peak_once(self, tmp_path):
        class CountingStore(EphemeralBaselineStore):
            """Counts ATTEMPTED writes, so a refused duplicate is visible."""
            attempts = 0

            def record(self, **kw):
                CountingStore.attempts += 1
                return super().record(**kw)

        store = CountingStore()
        w = worker(tmp_path, Reader(100.0, 105.0, 105.0), store=store)
        assert w.run_once().outcome is Out.EVALUATED
        advanced = w.run_once()
        assert advanced.outcome is Out.EVALUATED
        assert advanced.baselines_written == (R.RiskBaselineKind.PEAK,)
        # An equal reading must be a SUCCESSFUL evaluation that needed no
        # write -- not a duplicate that was attempted and refused, which
        # would also report `baselines_written == ()`.
        attempts_before = CountingStore.attempts
        same = w.run_once()
        assert same.outcome is Out.EVALUATED, "duplicate peak was attempted"
        assert same.baselines_written == ()
        assert same.error_type is None
        assert CountingStore.attempts == attempts_before, (
            "an equal reading ATTEMPTED a write; no write was needed")
        assert store.current().peak_equity == 105.0

    def test_peak_never_decreases(self, tmp_path):
        store = EphemeralBaselineStore()
        w = worker(tmp_path, Reader(100.0, 80.0), store=store)
        w.run_once()
        w.run_once()
        assert store.current().peak_equity == 100.0

    def test_new_session_rolls_session_not_week(self, tmp_path):
        store, clock = EphemeralBaselineStore(), Clock()
        w = worker(tmp_path, Reader(100.0, 96.0), store=store, clock=clock)
        w.run_once()
        clock.now = THU_10ET
        r = w.run_once()
        assert r.baselines_written == (R.RiskBaselineKind.SESSION_START,)
        v = store.current()
        assert (v.session, v.session_equity) == (dt.date(2026, 9, 24), 96.0)
        assert v.week_equity == 100.0
        assert r.drawdowns.daily == 0.0
        assert r.drawdowns.weekly == pytest.approx(-0.04)

    def test_new_week_rolls_week(self, tmp_path):
        store, clock = EphemeralBaselineStore(), Clock()
        w = worker(tmp_path, Reader(100.0, 97.0), store=store, clock=clock)
        w.run_once()
        clock.now = NEXT_MON_10ET
        r = w.run_once()
        assert r.baselines_written == (R.RiskBaselineKind.SESSION_START,
                                       R.RiskBaselineKind.WEEK_START)
        assert store.current().week == "2026-W40"
        assert r.drawdowns.peak == pytest.approx(-0.03)
        # S12: the new week's baseline is the CURRENT exact reading, not the
        # previous week's. Pinned by value, and by its consequence: against
        # the stale 100 the weekly drawdown would read -3%, not 0.
        v = store.current()
        assert v.week_equity == 97.0 and v.week_equity != 100.0
        assert v.session_equity == 97.0
        assert r.drawdowns.weekly == 0.0
        assert r.drawdowns.daily == 0.0

    def test_new_week_baseline_drives_later_weekly_drawdown(self, tmp_path):
        """
        S12 consequence: after a week rollover, later readings measure the
        weekly drawdown from the NEW week's baseline.

        Week N baseline 100; week N+1 opens at 96; a later reading of 94 is
        -2.08% for the week (and for the session), which is REDUCED_DAILY.
        Against a stale week baseline of 100 it would be -6% weekly --
        REDUCED_WEEKLY, a different and wrong breaker state.
        """
        store, clock = EphemeralBaselineStore(), Clock()
        w = worker(tmp_path, Reader(100.0, 96.0, 94.0), store=store,
                   clock=clock)
        assert w.run_once().outcome is Out.EVALUATED
        clock.now = NEXT_MON_10ET
        rolled = w.run_once()
        assert rolled.outcome is Out.EVALUATED
        assert R.RiskBaselineKind.WEEK_START in rolled.baselines_written
        assert store.current().week_equity == 96.0
        later = w.run_once()
        assert later.outcome is Out.EVALUATED
        assert later.baselines_written == ()
        expected = 94.0 / 96.0 - 1.0
        assert later.drawdowns == compute_drawdowns(
            current_equity=94.0, session_start_equity=96.0,
            week_start_equity=96.0, peak_equity=100.0)
        assert later.drawdowns.weekly == pytest.approx(expected)
        assert later.drawdowns.weekly != pytest.approx(94.0 / 100.0 - 1.0)
        assert later.status is CircuitBreakerStatus.REDUCED_DAILY

    def test_session_regression_fails_closed(self, tmp_path):
        store, clock = EphemeralBaselineStore(), Clock(THU_10ET)
        cb = breaker(tmp_path)
        w = worker(tmp_path, Reader(100.0), store=store, clock=clock, cb=cb)
        w.run_once()
        clock.now = WED_10ET
        r = w.run_once()
        assert r.outcome is Out.BASELINE_WRITE_FAILED
        assert store.current().session == dt.date(2026, 9, 24)


# ---------------------------------------------------------------------------
# Drawdown -> breaker argument mapping
# ---------------------------------------------------------------------------

MON_10ET = dt.datetime(2026, 9, 21, 14, 0, tzinfo=UTC)


class RecordingBreaker(CircuitBreaker):
    """The real breaker, recording exactly what each evaluate() received."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.received = []

    def evaluate(self, daily_dd, weekly_dd, peak_dd, regime_label=""):
        self.received.append(
            {"daily": daily_dd, "weekly": weekly_dd, "peak": peak_dd})
        return super().evaluate(daily_dd, weekly_dd, peak_dd, regime_label)


# Each case: (Monday readings, Wednesday readings) and the drawdowns and
# breaker outcome of the LAST reading. The three drawdowns are all distinct,
# and in every case swapping any two of them -- or feeding one into another's
# slot -- changes the status the real breaker reaches (RISK_CFG thresholds:
# daily 2%/3%, weekly 5%/7%, peak 10%).
DRAWDOWN_CASES = {
    # week opens at 90, session at 100, now 96.5: only the DAILY loss is
    # large. daily -3.5% halts; weekly is a gain (0); peak -5.39% is under 10%.
    # With daily<->weekly swapped the breaker would read daily 0 / weekly
    # -3.5% -> CLEAR.
    "daily_halts_weekly_quiet": (
        (90.0, 102.0), (100.0, 96.5),
        {"daily": 96.5 / 100.0 - 1.0, "weekly": 0.0,
         "peak": 96.5 / 102.0 - 1.0},
        CircuitBreakerStatus.HALTED_DAILY, True),
    # week opens at 100, session at 93.5: only the WEEKLY loss is large.
    # weekly -6.5% reduces; daily 0. Swapped: daily -6.5% -> HALTED_DAILY.
    "weekly_reduces_daily_quiet": (
        (100.0, 102.0), (93.5,),
        {"daily": 0.0, "weekly": 93.5 / 100.0 - 1.0,
         "peak": 93.5 / 102.0 - 1.0},
        CircuitBreakerStatus.REDUCED_WEEKLY, False),
    # only the PEAK loss is material (-3.08%, under the 10% peak halt):
    # CLEAR. Peak fed into the daily slot would halt daily.
    "only_peak_material": (
        (100.0, 104.0), (101.0, 100.8),
        {"daily": 100.8 / 101.0 - 1.0, "weekly": 0.0,
         "peak": 100.8 / 104.0 - 1.0},
        CircuitBreakerStatus.CLEAR, False),
}


class TestDrawdownArgumentMapping:
    """
    DD1: the worker must hand the breaker daily, weekly and peak drawdown in
    exactly those slots. Checked behaviourally against the REAL breaker, and
    by what the breaker actually received.
    """

    @pytest.mark.parametrize("case", sorted(DRAWDOWN_CASES))
    def test_each_drawdown_reaches_its_own_breaker_slot(self, tmp_path, case):
        monday, wednesday, expected, status, trips = DRAWDOWN_CASES[case]
        cb = RecordingBreaker(RISK_CFG, lock_file_path=str(tmp_path / "lock"))
        clock = Clock(MON_10ET)
        w = worker(tmp_path, Reader(*monday, *wednesday), clock=clock, cb=cb)
        for _ in monday:
            assert w.run_once().outcome is Out.EVALUATED
        clock.now = WED_10ET
        results = [w.run_once() for _ in wednesday]
        last = results[-1]
        assert last.outcome is Out.EVALUATED

        # the exact drawdowns, all three distinct ...
        assert last.drawdowns.daily == pytest.approx(expected["daily"])
        assert last.drawdowns.weekly == pytest.approx(expected["weekly"])
        assert last.drawdowns.peak == pytest.approx(expected["peak"])
        assert len({round(v, 9) for v in expected.values()}) == 3
        # ... reach the breaker in their own named slots ...
        got = cb.received[-1]
        assert got == {"daily": last.drawdowns.daily,
                       "weekly": last.drawdowns.weekly,
                       "peak": last.drawdowns.peak}
        assert got["daily"] == pytest.approx(expected["daily"])
        assert got["weekly"] == pytest.approx(expected["weekly"])
        assert got["peak"] == pytest.approx(expected["peak"])
        # ... and produce exactly this breaker state.
        assert last.status is status
        assert cb.status is status
        assert (any(r.trip is not None for r in results)) is trips

    @pytest.mark.parametrize("case", sorted(DRAWDOWN_CASES))
    def test_any_misrouting_would_change_the_breaker_state(self, tmp_path,
                                                           case):
        """Positive control: each case really separates every misrouting."""
        _, _, dd, status, _ = DRAWDOWN_CASES[case]
        d, wk, p = dd["daily"], dd["weekly"], dd["peak"]
        misroutings = {"swap daily/weekly": (wk, d, p),
                       "swap daily/peak": (p, wk, d),
                       "swap weekly/peak": (d, p, wk),
                       "daily everywhere": (d, d, d),
                       "weekly into daily": (wk, wk, p),
                       "peak into daily": (p, wk, p)}
        right = CircuitBreaker(RISK_CFG, lock_file_path=str(tmp_path / "r"))
        assert right.evaluate(d, wk, p) is status
        separated = set()
        for name, args in misroutings.items():
            cb = CircuitBreaker(RISK_CFG,
                                lock_file_path=str(tmp_path / name.replace(
                                    " ", "_").replace("/", "_")))
            if cb.evaluate(*args) is not status:
                separated.add(name)
        # daily<->weekly (DD1) is behaviourally separated in the two cases
        # built for it; the recorded-slot assertion covers the rest.
        if case != "only_peak_material":
            assert "swap daily/weekly" in separated
        assert separated, "case separates no misrouting at all"


# ---------------------------------------------------------------------------
# Durable store, restart, write failure
# ---------------------------------------------------------------------------

class TestDurable:

    def test_journal_store_persists_and_restart_rewrites_nothing(self,
                                                                 tmp_path):
        s = _session(tmp_path)
        try:
            store = baseline_store_for(s, dry_run=False)
            assert isinstance(store, JournalBaselineStore)
            w = worker(tmp_path, Reader(100.0, 104.0, 99.0), store=store)
            w.run_once()
            w.run_once()
            w.run_once()
            seq_after = s.writer.next_seq
        finally:
            s.close()
        # 3 initial + 1 peak advance, after the header.
        assert seq_after == J.FIRST_RECORD_SEQ + 4

        s2 = _session(tmp_path, create=False)
        try:
            b = s2.replay.risk_baselines
            assert b.session_start.equity == 100.0
            assert b.peak.equity == 104.0
            store2 = baseline_store_for(s2, dry_run=False)
            before = s2.writer.next_seq
            r = worker(tmp_path, Reader(101.0), store=store2).run_once()
            assert r.baselines_written == (), "durable state wins on restart"
            assert r.drawdowns.peak == pytest.approx(101.0 / 104.0 - 1.0)
            assert s2.writer.next_seq == before
        finally:
            s2.close()

    def test_worker_after_restart_rolls_and_advances_durably(self, tmp_path):
        """
        Review finding M38, at the worker level: after a restart, a later
        session and a new high must be RECORDED and EVALUATED -- not end as
        BASELINE_WRITE_FAILED because the reopened writer forgot history.
        """
        s = _session(tmp_path)
        try:
            worker(tmp_path, Reader(100.0),
                   store=baseline_store_for(s, dry_run=False)).run_once()
        finally:
            s.close()
        s2 = _session(tmp_path, create=False)
        try:
            r = worker(tmp_path, Reader(106.0),
                       store=baseline_store_for(s2, dry_run=False),
                       clock=Clock(THU_10ET)).run_once()
            assert r.outcome is Out.EVALUATED, r
            assert r.baselines_written == (R.RiskBaselineKind.SESSION_START,
                                           R.RiskBaselineKind.PEAK)
        finally:
            s2.close()
        s3 = _session(tmp_path, create=False)
        try:
            b = s3.replay.risk_baselines
            assert b.session_start.session == dt.date(2026, 9, 24)
            assert b.session_start.equity == 106.0
            assert b.peak.equity == 106.0
            assert b.week_start.equity == 100.0
        finally:
            s3.close()

    def test_week_rollover_records_current_equity_through_the_journal(
            self, tmp_path):
        """
        S12 through the REAL writer and replay: the durable WEEK_START for a
        new week carries the new exact reading. No private state is used --
        every step goes through `open_journal_session` and replay.
        """
        s = _session(tmp_path)
        try:
            r0 = worker(tmp_path, Reader(100.0),
                        store=baseline_store_for(s, dry_run=False)).run_once()
            assert r0.outcome is Out.EVALUATED
        finally:
            s.close()

        s2 = _session(tmp_path, create=False)
        try:
            assert s2.replay.risk_baselines.week_start.equity == 100.0
            w = worker(tmp_path, Reader(92.0, 90.5),
                       store=baseline_store_for(s2, dry_run=False),
                       clock=Clock(NEXT_MON_10ET))
            r = w.run_once()
            assert r.outcome is Out.EVALUATED, r
            assert r.baselines_written == (R.RiskBaselineKind.SESSION_START,
                                           R.RiskBaselineKind.WEEK_START)
            assert r.drawdowns.weekly == 0.0
            later = w.run_once()
            # Weekly from the NEW 92, not the stale 100 (which would be
            # -9.5% and REDUCED_WEEKLY).
            assert later.drawdowns.weekly == pytest.approx(90.5 / 92.0 - 1.0)
            assert later.drawdowns.peak == pytest.approx(90.5 / 100.0 - 1.0)
            assert later.status is not CircuitBreakerStatus.REDUCED_WEEKLY
        finally:
            s2.close()

        s3 = _session(tmp_path, create=False)
        try:
            b = s3.replay.risk_baselines
            assert b.week_start.week == "2026-W40"
            assert b.week_start.origin is R.RiskBaselineOrigin.ROLLOVER
            assert b.week_start.equity == 92.0
            assert b.week_start.equity != 100.0
            assert (b.session_start.session, b.session_start.equity) == (
                dt.date(2026, 9, 28), 92.0)
            assert b.peak.equity == 100.0
        finally:
            s3.close()

    def test_failed_durable_write_changes_no_belief(self, tmp_path):
        class FailingWriter:
            fingerprint = J.account_fingerprint(J.JournalMode.PAPER, ACCOUNT)
            mode = J.JournalMode.PAPER

            def append_risk_baseline_at_next_seq(self, record):
                raise J.JournalDurabilityError("disk full")

        store = JournalBaselineStore(writer=FailingWriter(),
                                     replayed=R.EMPTY_RISK_BASELINES)
        cb = breaker(tmp_path)
        calls = []
        real = cb.evaluate
        cb.evaluate = lambda *a, **k: calls.append(a) or real(*a, **k)
        r = worker(tmp_path, Reader(100.0), store=store, cb=cb).run_once()
        assert r.outcome is Out.BASELINE_WRITE_FAILED
        assert r.error_type == "JournalDurabilityError"
        assert r.drawdowns is None and r.status is None
        assert calls == [], "no fabricated breaker result"
        assert store.current() == W.BaselineView()

    def test_partial_failure_keeps_only_durable_part(self, tmp_path):
        class OnceWriter:
            fingerprint = J.account_fingerprint(J.JournalMode.PAPER, ACCOUNT)
            mode = J.JournalMode.PAPER
            n = 0

            def append_risk_baseline_at_next_seq(self, record):
                self.n += 1
                if self.n > 1:
                    raise J.JournalDurabilityError("fail")
                return record._replace(seq=2)

        store = JournalBaselineStore(writer=OnceWriter(),
                                     replayed=R.EMPTY_RISK_BASELINES)
        r = worker(tmp_path, Reader(100.0), store=store).run_once()
        assert r.outcome is Out.BASELINE_WRITE_FAILED
        assert r.baselines_written == (R.RiskBaselineKind.SESSION_START,)
        v = store.current()
        assert v.session_equity == 100.0 and v.week is None \
            and v.peak_equity is None


# ---------------------------------------------------------------------------
# Account input
# ---------------------------------------------------------------------------

class TestAccountInput:

    def test_exact_account_read_is_used(self, tmp_path):
        reader = Reader(123_456.0)
        r = worker(tmp_path, reader).run_once()
        assert reader.calls == 1 and r.equity == 123_456.0

    def test_tracker_cached_equity_is_never_consulted(self):
        tree = ast.parse((REPO / "core" / "risk_off_worker.py").read_text())
        names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
        attrs = {n.attr for n in ast.walk(tree)
                 if isinstance(n, ast.Attribute)}
        for forbidden in ("get_portfolio_value", "get_snapshot", "snapshot",
                          "_equity", "tracker", "get_peak_equity"):
            assert forbidden not in attrs | names, forbidden
        imported = {a.name for n in ast.walk(tree)
                    if isinstance(n, (ast.Import, ast.ImportFrom))
                    for a in n.names} | {n.module for n in ast.walk(tree)
                                         if isinstance(n, ast.ImportFrom)}
        assert "core.position_tracker" not in imported

    @pytest.mark.parametrize("bad", [None, math.nan, math.inf, 0.0, -1.0,
                                     "100", True])
    def test_invalid_equity_is_refused(self, tmp_path, bad):
        store = EphemeralBaselineStore()
        r = worker(tmp_path, Reader(bad), store=store).run_once()
        assert r.outcome is Out.INVALID_EQUITY
        assert store.current() == W.BaselineView()

    def test_account_read_failure(self, tmp_path):
        store = EphemeralBaselineStore()
        r = worker(tmp_path, Reader(TimeoutError("x")), store=store).run_once()
        assert r.outcome is Out.ACCOUNT_READ_FAILED
        assert r.error_type == "TimeoutError"
        assert store.current() == W.BaselineView()

    @pytest.mark.parametrize("when", [SAT_NOON, WED_PREOPEN, WED_CLOSE])
    def test_session_closed_makes_no_read(self, tmp_path, when):
        reader = Reader(100.0)
        r = worker(tmp_path, reader, clock=Clock(when)).run_once()
        assert r.outcome is Out.SESSION_CLOSED and reader.calls == 0


# ---------------------------------------------------------------------------
# Scheduling
# ---------------------------------------------------------------------------

class TestScheduling:

    def test_policy_constants(self):
        assert RISK_EVALUATION_INTERVAL_SECONDS == 60.0
        assert NUDGE_MIN_SPACING_SECONDS == 5.0

    def test_periodic_every_60_seconds(self, tmp_path):
        mono, reader = Mono(0.0), Reader(100.0)
        w = worker(tmp_path, reader, mono=mono)
        assert w.tick().trigger is RiskTrigger.PERIODIC
        mono.t = 59.9
        assert w.tick() is None
        mono.t = 60.0
        assert w.tick().trigger is RiskTrigger.PERIODIC
        assert reader.calls == 2

    def test_nudge_prompts_evaluation(self, tmp_path):
        mono, reader = Mono(0.0), Reader(100.0)
        w = worker(tmp_path, reader, mono=mono)
        w.tick()
        mono.t = 20.0
        assert w.tick() is None
        w.nudge()
        r = w.tick()
        assert r is not None and r.trigger is RiskTrigger.NUDGE
        assert reader.calls == 2

    def test_nudges_coalesce_and_respect_spacing(self, tmp_path):
        mono, reader = Mono(0.0), Reader(100.0)
        w = worker(tmp_path, reader, mono=mono)
        w.tick()                       # periodic at t=0
        mono.t = 1.0
        for _ in range(500):
            w.nudge()
        assert w.nudges_received == 500
        assert w.nudge_pending is True
        assert w.tick() is None, "inside the 5 s spacing window"
        mono.t = 4.99
        assert w.tick() is None
        mono.t = 5.0
        assert w.tick().trigger is RiskTrigger.NUDGE
        assert w.tick() is None, "500 nudges produced ONE evaluation"
        assert reader.calls == 2
        assert w.nudge_pending is False

    def test_nudge_state_is_a_flag_not_a_queue(self, tmp_path):
        w = worker(tmp_path, Reader(100.0))
        for _ in range(1000):
            w.nudge()
        assert isinstance(w._nudge_pending, bool)
        assert not [v for v in vars(w).values()
                    if isinstance(v, (list, tuple, dict)) and len(v) >= 1000]

    def test_periodic_continues_independently_of_nudges(self, tmp_path):
        mono, reader = Mono(0.0), Reader(100.0)
        w = worker(tmp_path, reader, mono=mono)
        w.tick()
        for t in (10.0, 20.0, 30.0, 40.0, 50.0):
            mono.t = t
            w.nudge()
            w.tick()
        mono.t = 60.0
        assert w.tick().trigger is RiskTrigger.PERIODIC

    def test_seconds_until_due(self, tmp_path):
        mono = Mono(0.0)
        w = worker(tmp_path, Reader(100.0), mono=mono)
        assert w.seconds_until_due() == 0.0
        w.tick()
        mono.t = 10.0
        assert w.seconds_until_due() == pytest.approx(50.0)
        w.nudge()
        mono.t = 12.0
        assert w.seconds_until_due() == 0.0
        w.tick()
        mono.t = 13.0
        w.nudge()
        assert w.seconds_until_due() == pytest.approx(4.0)

    def test_run_once_never_sleeps(self, tmp_path, monkeypatch):
        def _no_sleep(*_a, **_k):
            raise AssertionError("run_once slept")
        monkeypatch.setattr(time, "sleep", _no_sleep)
        monkeypatch.setattr(W.time, "sleep", _no_sleep)
        w = worker(tmp_path, Reader(100.0))
        for _ in range(3):
            w.run_once()
            w.tick()

    def test_nudge_never_blocks_while_evaluation_runs(self, tmp_path):
        entered, release = threading.Event(), threading.Event()

        def slow_reader():
            entered.set()
            release.wait(5)
            return Acct(100.0)

        w = worker(tmp_path, slow_reader)
        t = threading.Thread(target=w.run_once)
        t.start()
        try:
            assert entered.wait(5)
            start = time.monotonic()
            w.nudge()
            assert time.monotonic() - start < 0.5
            # And a concurrent evaluation is refused, not queued.
            assert w.run_once().outcome is Out.BUSY
        finally:
            release.set()
            t.join(5)

    def test_only_one_evaluation_at_a_time(self, tmp_path):
        active, peak = [0], [0]
        lock = threading.Lock()
        gate = threading.Barrier(8)

        def reader():
            with lock:
                active[0] += 1
                peak[0] = max(peak[0], active[0])
            time.sleep(0.05)
            with lock:
                active[0] -= 1
            return Acct(100.0)

        w = worker(tmp_path, reader)
        outcomes = []

        def go():
            gate.wait()
            outcomes.append(w.run_once().outcome)

        threads = [threading.Thread(target=go) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(5)
        assert peak[0] == 1
        assert outcomes.count(Out.EVALUATED) >= 1
        assert set(outcomes) <= {Out.EVALUATED, Out.BUSY}


# ---------------------------------------------------------------------------
# Thread lifecycle
# ---------------------------------------------------------------------------

class TestLifecycle:

    def _live(self, tmp_path, reader):
        cb = breaker(tmp_path)
        return RiskOffWorker(
            account_reader=reader, baseline_store=EphemeralBaselineStore(),
            circuit_breaker=cb, trip_acceptor=acceptor_for(cb), clock=Clock(),
            interval=0.05, nudge_min_spacing=0.01)

    def test_start_runs_and_stop_joins(self, tmp_path):
        reader = Reader(100.0)
        w = self._live(tmp_path, reader)
        w.start()
        try:
            deadline = time.monotonic() + 5
            while reader.calls < 2 and time.monotonic() < deadline:
                time.sleep(0.01)
            assert reader.calls >= 2
        finally:
            w.stop()
        assert not w.is_running

    def test_start_at_most_once(self, tmp_path):
        w = self._live(tmp_path, Reader(100.0))
        w.start()
        try:
            with pytest.raises(RuntimeError):
                w.start()
        finally:
            w.stop()
        with pytest.raises(RuntimeError):
            w.start()

    def test_loop_survives_a_raising_evaluation(self, tmp_path):
        class BoomStore(EphemeralBaselineStore):
            def current(self):
                raise RuntimeError("boom")

        reader = Reader(100.0)
        cb = breaker(tmp_path)
        w = RiskOffWorker(account_reader=reader, baseline_store=BoomStore(),
                          circuit_breaker=cb, trip_acceptor=acceptor_for(cb),
                          clock=Clock(), interval=0.02, nudge_min_spacing=0.01)
        w.start()
        try:
            deadline = time.monotonic() + 5
            while reader.calls < 3 and time.monotonic() < deadline:
                time.sleep(0.01)
            assert reader.calls >= 3 and w.is_running
        finally:
            w.stop()
        assert not w.is_running


# ---------------------------------------------------------------------------
# The scheduler loop, driven deterministically
# ---------------------------------------------------------------------------

class ScriptedWake:
    """
    Stands in for the worker's wake event. `wait()` never blocks: it records
    the timeout it was given and runs the next scripted step, which plays the
    part of "time passed" or "something woke us".
    """

    def __init__(self, steps):
        self.steps = list(steps)
        self.waits = []
        self.clears = 0
        self.flag = False

    def set(self):
        self.flag = True

    def is_set(self):
        return self.flag

    def clear(self):
        self.clears += 1
        self.flag = False

    def wait(self, timeout=None):
        self.waits.append(timeout)
        if self.steps:
            self.steps.pop(0)()
        return self.flag


class BoundedStop:
    """
    Stands in for the stop event. A loop that never waits would spin forever,
    so after `limit` checks this reports stopped and records that it had to.
    A wait on it returns at once (no wall clock) and ends the loop.
    """

    def __init__(self, limit=200):
        self.flag = False
        self.checks = 0
        self.limit = limit
        self.exhausted = False
        self.waits = []

    def set(self):
        self.flag = True

    def is_set(self):
        self.checks += 1
        if self.checks > self.limit:
            self.exhausted = True
            return True
        return self.flag

    def wait(self, timeout=None):
        self.waits.append(timeout)
        self.flag = True
        return True


class TimedReader(Reader):
    """Records the monotonic time of every exact account read."""

    def __init__(self, mono, *equities):
        super().__init__(*equities)
        self.mono = mono
        self.at = []

    def __call__(self):
        self.at.append(self.mono.t)
        return super().__call__()


class TestSchedulerLoop:
    """
    WK1/WK2: `_loop` must wait on the wake event, for `seconds_until_due`,
    between iterations -- never spin, never sleep out the full interval
    through a nudge. The loop runs on the test thread with scripted events
    and a fake monotonic clock: no real sleeping, no thread.
    """

    def _run(self, tmp_path, steps_for, *, limit=200):
        mono = Mono(0.0)
        reader = TimedReader(mono, 100.0)
        w = worker(tmp_path, reader, mono=mono)
        wake, stop = ScriptedWake([]), BoundedStop(limit)
        wake.steps = steps_for(w, mono, wake, stop)
        w._wake, w._stop = wake, stop
        w._loop()
        return w, reader, wake, stop

    @staticmethod
    def _elapse(mono, seconds):
        def step():
            mono.t += seconds
        return step

    def test_idle_loop_waits_every_iteration_and_never_spins(self, tmp_path):
        """A: nothing due -> one wait per iteration, each for time > 0."""
        def steps(w, mono, wake, stop):
            return [self._elapse(mono, 30.0), self._elapse(mono, 30.0),
                    self._elapse(mono, 30.0), stop.set]

        w, reader, wake, stop = self._run(tmp_path, steps)
        assert not stop.exhausted, "the loop spun without waiting"
        assert stop.waits == [], "the loop must wait on the WAKE event"
        # iterations at t=0, 30, 60, 90: evaluations at 0 and 60 only.
        assert wake.waits == [60.0, 30.0, 60.0, 30.0]
        assert all(t is not None and t > 0 for t in wake.waits)
        assert reader.at == [0.0, 60.0]
        assert wake.clears == len(wake.waits)

    def test_periodic_deadline_is_the_wait_timeout(self, tmp_path):
        """B/F: the timeout is seconds_until_due; the cadence stays 60 s."""
        def steps(w, mono, wake, stop):
            def expire():
                assert wake.waits[-1] == pytest.approx(w.seconds_until_due())
                mono.t += wake.waits[-1]
            return [expire, expire, expire, stop.set]

        w, reader, wake, stop = self._run(tmp_path, steps)
        assert not stop.exhausted
        assert wake.waits == [60.0, 60.0, 60.0, 60.0]
        assert reader.at == [0.0, 60.0, 120.0, 180.0]

    def test_nudge_wakes_the_loop_and_evaluates_before_the_interval(
            self, tmp_path):
        """C/D: a nudge wakes the wait and is evaluated at once, not at 60 s."""
        def steps(w, mono, wake, stop):
            def fill_at_10():
                mono.t = 10.0
                w.nudge()                 # sets the wake event
                assert wake.flag is True
            return [fill_at_10, stop.set]

        w, reader, wake, stop = self._run(tmp_path, steps)
        assert not stop.exhausted
        assert stop.waits == [], "a stop-event/full-interval wait misses nudges"
        assert reader.at == [0.0, 10.0], "the nudge evaluated at t=10, not 60"
        assert wake.waits == [60.0, 50.0]
        assert w.nudge_pending is False
        assert wake.clears >= 1

    def test_nudge_inside_spacing_waits_out_exactly_the_remainder(
            self, tmp_path):
        """E: a nudge 1 s after an evaluation waits 4 s, then evaluates."""
        def steps(w, mono, wake, stop):
            def fill_at_1():
                mono.t = 1.0
                w.nudge()
            return [fill_at_1, self._elapse(mono, 4.0), stop.set]

        w, reader, wake, stop = self._run(tmp_path, steps)
        assert not stop.exhausted
        assert wake.waits == [60.0, pytest.approx(4.0), pytest.approx(55.0)]
        assert reader.at == [0.0, 5.0]
        assert w.nudge_pending is False

    def test_pending_nudge_is_never_lost(self, tmp_path):
        """D: a burst of nudges during an iteration still gets evaluated."""
        def steps(w, mono, wake, stop):
            def burst():
                mono.t = 20.0
                for _ in range(50):
                    w.nudge()
            return [burst, self._elapse(mono, 1.0), stop.set]

        w, reader, wake, stop = self._run(tmp_path, steps)
        assert reader.at == [0.0, 20.0], "fifty nudges, one evaluation"
        assert w.nudges_received == 50 and w.nudge_pending is False

    def test_stop_ends_the_loop_after_the_current_wait(self, tmp_path):
        """G: stop() wakes the loop and it exits without another evaluation."""
        def steps(w, mono, wake, stop):
            def request_stop():
                mono.t = 5.0
                w.stop()
                assert wake.flag is True and stop.flag is True
            return [request_stop]

        w, reader, wake, stop = self._run(tmp_path, steps)
        assert not stop.exhausted
        assert reader.at == [0.0]
        assert wake.waits == [60.0]

    def test_no_wait_is_detected(self, tmp_path):
        """Positive control: the bounded stop really catches a spinning loop."""
        stop = BoundedStop(limit=10)
        while not stop.is_set():
            pass
        assert stop.exhausted

    def test_real_thread_nudge_wakes_a_long_interval(self, tmp_path):
        """Secondary, real-thread check: a nudge beats a one-hour interval."""
        reader = Reader(100.0)
        cb = breaker(tmp_path)
        w = RiskOffWorker(account_reader=reader,
                          baseline_store=EphemeralBaselineStore(),
                          circuit_breaker=cb, trip_acceptor=acceptor_for(cb),
                          clock=Clock(), interval=3600.0,
                          nudge_min_spacing=0.01)
        w.start()
        try:
            deadline = time.monotonic() + 5
            while reader.calls < 1 and time.monotonic() < deadline:
                time.sleep(0.005)
            assert reader.calls == 1
            time.sleep(0.02)
            w.nudge()
            deadline = time.monotonic() + 5
            while reader.calls < 2 and time.monotonic() < deadline:
                time.sleep(0.005)
            assert reader.calls == 2
        finally:
            start = time.monotonic()
            w.stop()
            stopped_in = time.monotonic() - start
        assert not w.is_running
        assert stopped_in < 2.0, "stop() must wake a long wait"


# ---------------------------------------------------------------------------
# compute_drawdowns: each drawdown from its OWN baseline (R07 / R08)
# ---------------------------------------------------------------------------

class TestDrawdownBaselineRouting:
    """
    Every baseline is deliberately distinct, so a drawdown computed from the
    wrong one is a different number -- and, through the real breaker, a
    different state.
    """

    def test_each_drawdown_uses_its_own_baseline(self):
        # session 100, week 110, peak 125, now 95
        dd = compute_drawdowns(current_equity=95.0, session_start_equity=100.0,
                               week_start_equity=110.0, peak_equity=125.0)
        assert dd.daily == pytest.approx(95.0 / 100.0 - 1.0)     # -5.00%
        assert dd.weekly == pytest.approx(95.0 / 110.0 - 1.0)    # -13.64%
        assert dd.peak == pytest.approx(95.0 / 125.0 - 1.0)      # -24.00%
        assert len({round(dd.daily, 9), round(dd.weekly, 9),
                    round(dd.peak, 9)}) == 3

    @pytest.mark.parametrize("session,week,peak,now", [
        (100.0, 110.0, 125.0, 95.0),
        (125.0, 100.0, 110.0, 95.0),
        (110.0, 125.0, 100.0, 95.0),
    ])
    def test_routing_holds_for_every_baseline_order(self, session, week,
                                                    peak, now):
        dd = compute_drawdowns(current_equity=now, session_start_equity=session,
                               week_start_equity=week, peak_equity=peak)
        assert (dd.daily, dd.weekly, dd.peak) == pytest.approx(
            (now / session - 1.0, now / week - 1.0, now / peak - 1.0))

    def test_daily_from_session_changes_breaker_state(self, tmp_path):
        """R07: daily from the WEEK baseline (90 < now) would read a gain."""
        dd = compute_drawdowns(current_equity=96.5, session_start_equity=100.0,
                               week_start_equity=90.0, peak_equity=101.0)
        assert dd.daily == pytest.approx(-0.035)
        assert dd.weekly == 0.0
        cb = CircuitBreaker(RISK_CFG, lock_file_path=str(tmp_path / "lock"))
        assert cb.evaluate(dd.daily, dd.weekly, dd.peak) is \
            CircuitBreakerStatus.HALTED_DAILY

    def test_peak_from_peak_changes_breaker_state(self, tmp_path):
        """R08: peak from the WEEK baseline would read -0.56% -> CLEAR."""
        dd = compute_drawdowns(current_equity=89.5, session_start_equity=91.0,
                               week_start_equity=90.0, peak_equity=100.0)
        assert dd.peak == pytest.approx(-0.105)
        assert dd.weekly == pytest.approx(89.5 / 90.0 - 1.0)
        cb = CircuitBreaker(RISK_CFG, lock_file_path=str(tmp_path / "lock"))
        assert cb.evaluate(dd.daily, dd.weekly, dd.peak) is \
            CircuitBreakerStatus.HALTED_PEAK


# ---------------------------------------------------------------------------
# The trip latch: peek is non-destructive, consume is one-shot (R09)
# ---------------------------------------------------------------------------

class TestTripLatchOneShot:
    """
    Current L2-A semantics, pinned at the breaker itself. L2-B replaces the
    worker-owned consume only once durable trip acceptance exists.
    """

    def _tripped(self, tmp_path):
        cb = CircuitBreaker(RISK_CFG, lock_file_path=str(tmp_path / "lock"))
        assert cb.peek_trip() is None and cb.consume_trip() is None
        assert cb.evaluate(daily_dd=-0.04, weekly_dd=0.0, peak_dd=0.0) is \
            CircuitBreakerStatus.HALTED_DAILY
        return cb

    def test_peek_does_not_clear(self, tmp_path):
        cb = self._tripped(tmp_path)
        first = cb.peek_trip()
        assert first is not None
        assert cb.peek_trip() is first
        assert cb.peek_trip() is first
        assert cb.consume_trip() is first, "peek must leave the trip pending"

    def test_consume_is_one_shot(self, tmp_path):
        cb = self._tripped(tmp_path)
        pending = cb.peek_trip()
        assert cb.consume_trip() is pending
        assert cb.consume_trip() is None
        assert cb.consume_trip() is None
        assert cb.peek_trip() is None

    def test_consume_leaves_the_breaker_halted(self, tmp_path):
        cb = self._tripped(tmp_path)
        cb.consume_trip()
        assert cb.status is CircuitBreakerStatus.HALTED_DAILY
        assert cb.is_halted()
        # still halted and no new trip from a further halted evaluation
        cb.evaluate(daily_dd=-0.05, weekly_dd=0.0, peak_dd=0.0)
        assert cb.is_halted() and cb.consume_trip() is None


# ---------------------------------------------------------------------------
# L2-A: stop result, admission closure, read barriers
# ---------------------------------------------------------------------------

class CountingBreaker(RecordingBreaker):
    """The real breaker; counts evaluate() and consume_trip() calls."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.consumes = 0

    def consume_trip(self):
        self.consumes += 1
        return super().consume_trip()


class BlockingReader:
    """Signals when a read begins, then blocks until released."""

    def __init__(self, equity=100.0):
        self.equity = equity
        self.entered = threading.Event()
        self.release = threading.Event()
        self.calls = 0

    def __call__(self):
        self.calls += 1
        self.entered.set()
        assert self.release.wait(10), "test never released the reader"
        return Acct(self.equity)


def _quiescence_parts(tmp_path, reader, **kw):
    store = RecordingStore()
    cb = CountingBreaker(RISK_CFG, lock_file_path=str(tmp_path / "lock"))
    w = RiskOffWorker(account_reader=reader, baseline_store=store,
                      circuit_breaker=cb, trip_acceptor=acceptor_for(cb),
                      clock=Clock(), **kw)
    return w, store, cb


class TestQuiescence:

    def test_never_started_stop_is_quiescent_and_final(self, tmp_path):
        reader = Reader(100.0)
        w, store, cb = _quiescence_parts(tmp_path, reader)
        assert w.stop(0.0) is WorkerStopResult.QUIESCENT
        assert w.nudge() is False and w.nudge_pending is False
        with pytest.raises(WorkerLifecycleError):
            w.start()
        assert w._thread is None and not w.is_running
        assert reader.calls == 0 and store.writes == []
        assert cb.received == [] and cb.consumes == 0

    def test_running_worker_stops_promptly_and_is_quiescent(self, tmp_path):
        reader = Reader(100.0)
        w, _, _ = _quiescence_parts(tmp_path, reader, interval=3600.0)
        w.start()
        deadline = time.monotonic() + 5
        while reader.calls < 1 and time.monotonic() < deadline:
            time.sleep(0.005)
        assert reader.calls == 1
        thread = w._thread
        start = time.monotonic()
        result = w.stop(5.0)
        assert time.monotonic() - start < 2.0, "stop must wake the wait"
        assert result is WorkerStopResult.QUIESCENT
        assert not thread.is_alive() and not w.is_running

    def test_repeated_stop_stays_quiescent_and_closed(self, tmp_path):
        w, _, _ = _quiescence_parts(tmp_path, Reader(100.0))
        w.start()
        assert w.stop(5.0) is WorkerStopResult.QUIESCENT
        for _ in range(3):
            assert w.stop(5.0) is WorkerStopResult.QUIESCENT
            assert w.nudge() is False
        with pytest.raises(WorkerLifecycleError):
            w.start()

    def test_blocked_read_is_not_quiescent_then_discarded(self, tmp_path):
        """
        T0 read begins; T1 stop closes admission; T2 read still blocked;
        T3 stop(timeout) -> NOT_QUIESCENT; T4 read returns and is discarded.
        """
        reader = BlockingReader(96.0)
        w, store, cb = _quiescence_parts(tmp_path, reader)
        w.start()
        assert reader.entered.wait(5)
        try:
            assert w.stop(0.05) is WorkerStopResult.NOT_QUIESCENT
            assert w._thread.is_alive() and w.is_running
            # admission is closed while the read is still in flight
            assert w.nudge() is False
            with pytest.raises(WorkerLifecycleError):
                w.start()
            assert w.stop(0.0) is WorkerStopResult.NOT_QUIESCENT
        finally:
            reader.release.set()
        w._thread.join(5)
        assert not w._thread.is_alive()
        assert w.stop(5.0) is WorkerStopResult.QUIESCENT
        assert reader.calls == 1
        assert store.writes == [], "no baseline written after shutdown"
        assert cb.received == [], "breaker never evaluated after shutdown"
        assert cb.consumes == 0, "no trip consumed after shutdown"
        assert store.current() == W.BaselineView()

    def test_post_read_barrier_discards_the_reading(self, tmp_path):
        """Deterministic, one thread: stop arrives while the read runs."""
        seen = []

        def reader():
            seen.append(w.stop(0.0))
            return Acct(100.0)

        w, store, cb = _quiescence_parts(tmp_path, reader)
        r = w.run_once()
        assert r.outcome is Out.STOPPED
        assert r.drawdowns is None and r.status is None and r.trip is None
        # the evaluation was still in flight when stop() looked
        assert seen == [WorkerStopResult.NOT_QUIESCENT]
        assert store.writes == [] and cb.received == [] and cb.consumes == 0
        assert w.stop(0.0) is WorkerStopResult.QUIESCENT

    def test_stop_during_baseline_writes_skips_evaluation(self, tmp_path):
        w, _, cb = _quiescence_parts(tmp_path, Reader(100.0))

        class StoppingStore(RecordingStore):
            def record(self, **kwargs):
                w.stop(0.0)
                return super().record(**kwargs)

        w._store = StoppingStore()
        r = w.run_once()
        assert r.outcome is Out.STOPPED
        assert cb.received == [] and cb.consumes == 0
        assert r.status is None and r.trip is None

    def test_pre_read_barrier(self, tmp_path):
        reader = Reader(100.0)
        w, store, cb = _quiescence_parts(tmp_path, reader)
        w.stop(0.0)
        assert w.run_once().outcome is Out.STOPPED
        assert w.tick() is None
        assert reader.calls == 0 and store.writes == []
        assert cb.received == [] and cb.consumes == 0

    def test_late_nudges_are_refused(self, tmp_path):
        reader = Reader(100.0)
        w, store, cb = _quiescence_parts(tmp_path, reader)
        w.start()
        assert w.stop(5.0) is WorkerStopResult.QUIESCENT
        before = (reader.calls, len(store.writes), len(cb.received),
                  w.nudges_received)
        for _ in range(100):
            assert w.nudge() is False
        assert w.nudge_pending is False
        assert (reader.calls, len(store.writes), len(cb.received),
                w.nudges_received) == before
        assert not w.is_running and w.tick() is None

    def test_pending_nudge_does_not_survive_stop(self, tmp_path):
        mono, reader = Mono(0.0), Reader(100.0)
        w, _, _ = _quiescence_parts(tmp_path, reader, monotonic=mono)
        w.tick()
        mono.t = 30.0
        assert w.nudge() is True and w.nudge_pending is True
        w.stop(0.0)
        assert w.nudge_pending is False
        mono.t = 120.0                  # periodic AND nudge would be due
        assert w.tick() is None
        assert reader.calls == 1

    def test_start_after_stop_refused_even_when_previously_started(
            self, tmp_path):
        w, _, _ = _quiescence_parts(tmp_path, Reader(100.0))
        w.start()
        first = w._thread
        w.stop(5.0)
        with pytest.raises(WorkerLifecycleError):
            w.start()
        assert w._thread is first and not first.is_alive()

    def test_lifecycle_error_is_a_runtime_error(self):
        assert issubclass(WorkerLifecycleError, RuntimeError)

    @pytest.mark.parametrize("bad", [-1.0, float("nan"), float("inf"), True,
                                     None, "5"])
    def test_bad_timeout_still_closes_admission(self, tmp_path, bad):
        w, _, _ = _quiescence_parts(tmp_path, Reader(100.0))
        with pytest.raises(ValueError):
            w.stop(bad)
        assert w.nudge() is False
        with pytest.raises(WorkerLifecycleError):
            w.start()

    def test_evaluation_on_another_thread_blocks_quiescence(self, tmp_path):
        """QUIESCENT also requires no evaluation in flight on ANY thread."""
        reader = BlockingReader()
        w, store, _ = _quiescence_parts(tmp_path, reader)
        t = threading.Thread(target=w.run_once)
        t.start()
        try:
            assert reader.entered.wait(5)
            assert w.stop(0.05) is WorkerStopResult.NOT_QUIESCENT
        finally:
            reader.release.set()
            t.join(5)
        assert w.stop(5.0) is WorkerStopResult.QUIESCENT
        assert store.writes == []

    def test_stop_not_quiescent_when_scheduler_thread_alive_outside_evaluation(
            self, tmp_path):
        """
        S2: QUIESCENT means the thread is DEAD, not merely that no
        evaluation holds the lock. Here the thread is parked in its
        scheduler wait -- alive, outside any evaluation, lock free.
        """
        class HeldWake:
            """A wake whose wait() blocks on a test gate and ignores set()."""

            def __init__(self):
                self.gate = threading.Event()
                self.waiting = threading.Event()
                self.calls = 0

            def wait(self, timeout=None):
                self.calls += 1
                if self.calls > 1:
                    # The loop came back after stop instead of exiting. End
                    # the thread rather than spin on an open gate.
                    raise RuntimeError("loop did not exit after stop")
                self.waiting.set()
                assert self.gate.wait(10), "test never opened the gate"
                return True

            def set(self):
                pass

            def clear(self):
                pass

        reader = Reader(100.0)
        w, _, _ = _quiescence_parts(tmp_path, reader)
        wake = HeldWake()
        w._wake = wake
        w.start()
        try:
            assert wake.waiting.wait(5)
            thread = w._thread
            assert thread.is_alive()
            assert reader.calls == 1                  # the first tick ran
            assert not w._eval_lock.locked(), "no evaluation in flight"
            assert w.stop(0.05) is WorkerStopResult.NOT_QUIESCENT
            assert thread.is_alive()
            assert not w._eval_lock.locked()
        finally:
            wake.gate.set()
        thread.join(5)
        assert w.stop(5.0) is WorkerStopResult.QUIESCENT
        assert not thread.is_alive()
        assert reader.calls == 1
        assert wake.calls == 1, "the loop must exit after one wake"

    def test_worker_thread_is_daemon_for_now(self, tmp_path):
        """
        ACCEPTED L2-A RESIDUAL: the account read has no proven total
        deadline, so the thread stays daemon until a bounded, cancellable
        read exists. Pinned so it is not flipped by accident.
        """
        w, _, _ = _quiescence_parts(tmp_path, Reader(100.0))
        w.start()
        try:
            assert w._thread.daemon is True
        finally:
            w.stop(5.0)

    def test_trip_is_consumed_only_through_the_acceptor(self, tmp_path):
        """
        L2-B: the worker never consumes. Its acceptor (the coordinator)
        consumes exactly once, after acceptance, and the worker reports the
        accepted event.
        """
        w, _, cb = _quiescence_parts(tmp_path, Reader(100.0, 96.0))
        assert w.run_once().trip is None
        assert cb.consumes == 0, "nothing pending, nothing consumed"
        tripped = w.run_once()
        assert tripped.status is CircuitBreakerStatus.HALTED_DAILY
        assert tripped.trip is not None
        assert cb.consumes == 1
        assert cb.consume_trip() is None, "already consumed after acceptance"
        assert cb.is_halted()


# ---------------------------------------------------------------------------
# CircuitBreaker thread safety and the trip latch
# ---------------------------------------------------------------------------

class TestBreakerLatch:

    def test_trip_latched_once_and_consumed_once(self, tmp_path):
        cb = breaker(tmp_path)
        cb.evaluate(-0.04, 0.0, 0.0)
        assert cb.status is CircuitBreakerStatus.HALTED_DAILY
        trip = cb.consume_trip()
        assert trip is not None and trip.status is \
            CircuitBreakerStatus.HALTED_DAILY and trip.trip_seq == 1
        assert cb.consume_trip() is None

    def test_escalation_within_a_trip_is_not_a_new_trip(self, tmp_path):
        cb = breaker(tmp_path)
        cb.evaluate(-0.04, 0.0, 0.0)
        cb.consume_trip()
        cb.evaluate(-0.04, -0.08, 0.0)
        assert cb.status is CircuitBreakerStatus.HALTED_WEEKLY
        assert cb.consume_trip() is None

    def test_reduced_is_not_a_trip(self, tmp_path):
        cb = breaker(tmp_path)
        cb.evaluate(-0.025, 0.0, 0.0)
        assert cb.status is CircuitBreakerStatus.REDUCED_DAILY
        assert cb.consume_trip() is None

    def test_concurrent_crossings_latch_one_trip(self, tmp_path):
        for _ in range(20):
            cb = breaker(tmp_path)
            n = 16
            gate = threading.Barrier(n)

            def go():
                gate.wait()
                cb.evaluate(-0.05, 0.0, 0.0)

            threads = [threading.Thread(target=go) for _ in range(n)]
            for t in threads:
                t.start()
            for t in threads:
                t.join(5)
            trips = [cb.consume_trip() for _ in range(n)]
            assert sum(t is not None for t in trips) == 1
            assert cb._trip_count == 1

    def test_state_reads_are_locked(self, tmp_path):
        src = (REPO / "core" / "risk_manager.py").read_text()
        tree = ast.parse(src)
        klass = next(n for n in tree.body if isinstance(n, ast.ClassDef)
                     and n.name == "CircuitBreaker")
        for name in ("evaluate", "is_halted", "consume_trip", "reset_daily",
                     "reset_weekly"):
            fn = next(f for f in klass.body if isinstance(f, ast.FunctionDef)
                      and f.name == name)
            assert "_state_lock" in ast.dump(fn), name

    def test_worker_reports_trip_without_acting(self, tmp_path):
        w = worker(tmp_path, Reader(100.0, 96.0))
        w.run_once()
        r = w.run_once()
        assert r.status is CircuitBreakerStatus.HALTED_DAILY
        assert r.trip is not None and r.trip.trip_seq == 1

    def test_gain_does_not_trip(self, tmp_path):
        store = EphemeralBaselineStore(W.BaselineView(
            session=dt.date(2026, 9, 23), session_equity=100.0,
            week="2026-W39", week_equity=100.0, peak_equity=200.0))
        r = worker(tmp_path, Reader(150.0), store=store).run_once()
        # +50% vs session/week is a gain, not a 50% "drawdown".
        assert r.drawdowns.daily == 0.0 and r.drawdowns.weekly == 0.0
        assert r.status is CircuitBreakerStatus.HALTED_PEAK  # -25% from peak

    def test_breaker_performs_no_broker_call(self):
        tree = ast.parse((REPO / "core" / "risk_manager.py").read_text())
        klass = next(n for n in tree.body if isinstance(n, ast.ClassDef)
                     and n.name == "CircuitBreaker")
        attrs = {n.attr for n in ast.walk(klass)
                 if isinstance(n, ast.Attribute)}
        assert not attrs & MUTATORS, attrs & MUTATORS
        assert "_client" not in attrs and "_trading" not in attrs


# ---------------------------------------------------------------------------
# Dry-run
# ---------------------------------------------------------------------------

class TestDryRun:

    def test_dry_run_store_never_touches_the_writer(self, tmp_path):
        s = _session(tmp_path)
        path = s.writer.path
        try:
            store = baseline_store_for(s, dry_run=True)
            assert isinstance(store, EphemeralBaselineStore)
            assert store.persistent is False
            before_seq = s.writer.next_seq
            before_bytes = pathlib.Path(path).read_bytes()
            w = worker(tmp_path, Reader(100.0, 104.0), store=store)
            w.run_once()
            r = w.run_once()
            assert r.outcome is Out.EVALUATED
            assert s.writer.next_seq == before_seq
            assert pathlib.Path(path).read_bytes() == before_bytes
        finally:
            s.close()

    def test_dry_run_seeds_from_durable_history(self, tmp_path):
        s = _session(tmp_path)
        try:
            worker(tmp_path, Reader(100.0),
                   store=baseline_store_for(s, dry_run=False)).run_once()
        finally:
            s.close()
        s2 = _session(tmp_path, create=False)
        try:
            store = baseline_store_for(s2, dry_run=True)
            assert store.current().peak_equity == 100.0
        finally:
            s2.close()

    def test_worker_has_no_authority_or_lease(self):
        tree = ast.parse((REPO / "core" / "risk_off_worker.py").read_text())
        mods = {n.module for n in ast.walk(tree)
                if isinstance(n, ast.ImportFrom)}
        for forbidden in ("core.mutation_authority", "core.mutation_lease",
                          "core.mutation_runtime"):
            assert forbidden not in mods
        attrs = {n.attr for n in ast.walk(tree)
                 if isinstance(n, ast.Attribute)}
        for forbidden in ("revoke", "require_allowed",
                          "acquire_for_liquidation", "mutation_lease_manager",
                          "_mutation_lease_manager", "authority"):
            assert forbidden not in attrs, forbidden
        # The only `.acquire` is the worker's OWN evaluation lock.
        acquires = [n for n in ast.walk(tree)
                    if isinstance(n, ast.Attribute) and n.attr == "acquire"]
        assert acquires and all(
            isinstance(n.value, ast.Attribute) and n.value.attr == "_eval_lock"
            for n in acquires)


# ---------------------------------------------------------------------------
# Broker-mutation firewall
# ---------------------------------------------------------------------------

MUTATORS = {
    "submit_order", "cancel_order", "cancel_order_by_id", "cancel_orders",
    "cancel_all_orders", "cancel_all", "replace_order", "replace_order_by_id",
    "close_position", "close_all_positions", "liquidate_all",
    "exercise_options_position", "_mutate_once", "_with_retry",
    "submit_market_order", "submit_limit_order", "submit_bracket_order",
    "execute_rebalance", "patch", "post", "put", "delete",
}


class TestFirewall:

    @pytest.mark.parametrize("module", ["risk_off_worker.py"])
    def test_module_names_no_mutator_and_imports_no_client(self, module):
        tree = ast.parse((REPO / "core" / module).read_text())
        attrs = {n.attr for n in ast.walk(tree)
                 if isinstance(n, ast.Attribute)}
        names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
        assert not (attrs | names) & MUTATORS, (attrs | names) & MUTATORS
        mods = {n.module for n in ast.walk(tree)
                if isinstance(n, ast.ImportFrom)} | {
            a.name for n in ast.walk(tree) if isinstance(n, ast.Import)
            for a in n.names}
        for forbidden in ("alpaca", "requests", "urllib", "http",
                          "core.alpaca_client", "core.order_executor",
                          "core.orchestrator"):
            assert not any(m and (m == forbidden or m.startswith(
                forbidden + ".")) for m in mods), forbidden

    def test_baseline_journal_code_names_no_mutator(self):
        for module in ("mutation_journal_record.py", "mutation_journal.py",
                       "mutation_journal_replay.py"):
            tree = ast.parse((REPO / "core" / module).read_text())
            attrs = {n.attr for n in ast.walk(tree)
                     if isinstance(n, ast.Attribute)}
            assert not attrs & (MUTATORS - {"delete", "post", "put",
                                            "patch"}), module


# ---------------------------------------------------------------------------
# Reader capability boundary (review findings M52 / M53)
# ---------------------------------------------------------------------------

# THE REVIEW STANDARD THESE RULES IMPLEMENT -- read before extending them.
#
# The census below is DEFENCE IN DEPTH against ORDINARY, direct or aliased
# dynamic reach from the worker to a broker client: `client.x` through a
# bound receiver, a closure cell, a type's `__dict__`, an aliased `getattr`,
# an `operator.attrgetter`, a broker-module import. It pins that the
# production worker contains no such path and cannot quietly acquire one.
#
# IT DOES NOT CLAIM PYTHON IS A SANDBOX. A deliberately adversarial chain of
# obscure reflection can always reach an object in-process; chasing every
# such chain is not this file's job. The AUTHORITY for "no broker mutation
# happens" is the behavioural trip-path firewall (`TestTripPathBrokerFirewall`)
# over a hostile client, plus the structural facts pinned here: no client
# field, no bound broker method, no broker import, no mutator name.

#: Attribute names through which an object reachable from the worker could be
#: turned back into the broker client or its class. None has any business in
#: the worker's code.
INTROSPECTION_ATTRS = {
    "__self__", "__closure__", "cell_contents", "__dict__", "__globals__",
    "__func__", "__code__", "__wrapped__", "__defaults__", "__kwdefaults__",
    "__getattribute__", "__class__", "__mro__", "__subclasses__",
    "__builtins__", "__reduce__", "__reduce_ex__",
    # reflection helpers reachable as attributes of an allowed module
    "attrgetter", "methodcaller", "itemgetter",
}

#: Reflective or name-building primitives. EVERY load of one of these names
#: -- a call, an alias `_ga = getattr`, a value passed along
#: `partial(getattr, ...)`, a lambda body, a container element, a return --
#: must match one of the approved AST shapes below, or the census fails.
SENSITIVE_NAMES = {
    "getattr", "setattr", "delattr", "vars", "type", "object", "eval",
    "exec", "compile", "__import__", "globals", "locals", "partial",
    "attrgetter", "methodcaller", "operator", "importlib", "inspect",
}

#: getattr may be CALLED only with a constant name from this set; "__self__"
#: only inside the one function that REFUSES bound readers.
GETATTR_ALLOWED = {"equity", "risk_baselines"}

#: The worker's complete import surface. An ALLOWLIST, not a denylist: any
#: module outside it -- stdlib or repository -- is a visible review event.
ALLOWED_IMPORT_MODULES = {
    "__future__", "datetime", "functools", "logging", "math", "threading",
    "time", "enum", "typing",
    "core.mutation_journal_record", "core.risk_manager",
    "core.trading_calendar",
}

#: Broker, executor, network and mutation-capability modules and classes.
#: Used by `_import_offences`, and exercised by its positive controls.
FORBIDDEN_IMPORT_TARGETS = {
    "core.alpaca_client", "AlpacaClient", "core.order_executor",
    "OrderExecutor", "core.orchestrator", "Orchestrator",
    "core.position_tracker", "core.mutation_lease", "core.mutation_authority",
    "core.mutation_runtime", "core.submission_boundary",
    "core.cancel_boundary", "core.mutation_journal", "alpaca",
    "alpaca.trading", "TradingClient", "requests", "httpx", "urllib",
    "http", "aiohttp", "websockets", "websocket", "socket", "operator",
    "importlib", "inspect", "gc", "ctypes", "sys", "builtins", "types",
}


def _worker_source():
    return (REPO / "core" / "risk_off_worker.py").read_text()


def _worker_tree():
    return ast.parse(_worker_source())


def _parents(tree):
    out = {}
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            out[child] = node
    return out


def _import_targets(tree):
    """
    Every dotted target an import binds, for BOTH statement forms.

    `import a.b` yields "a.b" and "a". `from a.b import C` yields "a.b",
    "a.b.C" and "C" -- so `from core import alpaca_client` is seen as
    "core.alpaca_client", which is what the module-only check missed.
    A relative import is resolved against the `core` package.
    """
    out = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            for a in n.names:
                parts = a.name.split(".")
                out |= {".".join(parts[:i]) for i in range(1, len(parts) + 1)}
        elif isinstance(n, ast.ImportFrom):
            module = n.module or ""
            if n.level:
                module = "core" + ("." + module if module else "")
            parts = module.split(".") if module else []
            out |= {".".join(parts[:i]) for i in range(1, len(parts) + 1)}
            for a in n.names:
                out.add(a.name)
                if module:
                    out.add(f"{module}.{a.name}")
    return out


def _import_offences(source):
    targets = _import_targets(ast.parse(source))
    return sorted(t for t in targets
                  if t in FORBIDDEN_IMPORT_TARGETS
                  or any(t.startswith(f + ".")
                         for f in FORBIDDEN_IMPORT_TARGETS if "." in f
                         or f.islower()))


def _imported_modules(tree):
    mods = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            mods |= {a.name for a in n.names}
        elif isinstance(n, ast.ImportFrom):
            module = n.module or ""
            if n.level:
                module = "core" + ("." + module if module else "")
            mods.add(module)
    return mods


def _annotation_nodes(tree):
    """Nodes inside type annotations -- where `object` may legitimately appear."""
    ids = set()
    for n in ast.walk(tree):
        roots = []
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
            roots.append(n.returns)
            args = n.args
            for a in (args.posonlyargs + args.args + args.kwonlyargs
                      + [args.vararg, args.kwarg]):
                if a is not None:
                    roots.append(a.annotation)
        elif isinstance(n, ast.AnnAssign):
            roots.append(n.annotation)
        for r in roots:
            if r is not None:
                ids |= {id(x) for x in ast.walk(r)}
    return ids


def _enclosing_function(node, parents):
    while node is not None and not isinstance(
            node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        node = parents.get(node)
    return node


def _sensitive_offences(source):
    """
    Every load or binding of a SENSITIVE_NAMES name outside an approved
    AST shape. Returns offending source snippets; [] means clean.

    APPROVED SHAPES, and nothing else:
      * `getattr(x, "<const>"[, default])` called directly, with the constant
        in GETATTR_ALLOWED -- or "__self__" inside `_require_narrow_reader`;
      * `type(x).__name__` -- a class name for diagnostics;
      * `object` inside a type annotation;
      * `functools.partial` as the class argument of `isinstance(...)`
        inside `_require_narrow_reader`.
    """
    tree = ast.parse(source)
    parents = _parents(tree)
    annotations = _annotation_nodes(tree)
    bad = []
    for n in ast.walk(tree):
        # bindings: `getattr = ...`, `def type(...)`, `import x as getattr`
        if isinstance(n, ast.Name) and isinstance(n.ctx, (ast.Store,
                                                          ast.Del)) \
                and n.id in SENSITIVE_NAMES:
            bad.append(f"binds {n.id}")
        if isinstance(n, ast.alias) and ((n.asname or n.name.split(".")[-1])
                                         in SENSITIVE_NAMES
                                         or n.name in SENSITIVE_NAMES):
            bad.append(f"imports {n.name} as {n.asname}")
        if isinstance(n, ast.Attribute) and n.attr in SENSITIVE_NAMES \
                and isinstance(n.ctx, ast.Load):
            parent = parents.get(n)
            fn = _enclosing_function(n, parents)
            ok = (n.attr == "partial" and isinstance(n.value, ast.Name)
                  and n.value.id == "functools"
                  and isinstance(parent, ast.Call)
                  and isinstance(parent.func, ast.Name)
                  and parent.func.id == "isinstance"
                  and n in parent.args[1:]
                  and fn is not None and fn.name == "_require_narrow_reader")
            if not ok:
                bad.append(ast.unparse(parent if parent is not None else n))
        if not (isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)
                and n.id in SENSITIVE_NAMES):
            continue
        parent = parents.get(n)
        fn = _enclosing_function(n, parents)
        if n.id == "getattr":
            ok = (isinstance(parent, ast.Call) and parent.func is n
                  and len(parent.args) >= 2
                  and isinstance(parent.args[1], ast.Constant)
                  and isinstance(parent.args[1].value, str)
                  and (parent.args[1].value in GETATTR_ALLOWED
                       or (parent.args[1].value == "__self__"
                           and fn is not None
                           and fn.name == "_require_narrow_reader")))
        elif n.id == "type":
            grand = parents.get(parent) if parent is not None else None
            ok = (isinstance(parent, ast.Call) and parent.func is n
                  and isinstance(grand, ast.Attribute)
                  and grand.attr == "__name__")
        elif n.id == "object":
            ok = id(n) in annotations
        else:
            ok = False
        if not ok:
            bad.append(ast.unparse(parent if parent is not None else n))
    return bad


class TestReaderCapabilityBoundary:

    def test_no_introspection_attribute(self):
        attrs = {n.attr for n in ast.walk(_worker_tree())
                 if isinstance(n, ast.Attribute)}
        assert not attrs & INTROSPECTION_ATTRS, attrs & INTROSPECTION_ATTRS

    def test_no_sensitive_primitive_outside_an_approved_shape(self):
        """B1: loads, aliases and bindings -- not only direct calls."""
        assert _sensitive_offences(_worker_source()) == []

    @pytest.mark.parametrize("snippet", [
        "_ga = getattr\n_ga(x, 'cancel_all_orders')()",
        "_t = type\n_t(x)",
        "import functools\n_pa = functools.partial\n_pa(f)",
        "import operator as op\nop.attrgetter('a')(x)",
        "from operator import attrgetter as ag\nag('a')(x)",
        "box = {'g': getattr}\nbox['g'](x, 'a')",
        "f = lambda: getattr",
        "def f():\n    return getattr",
        "import functools\nfunctools.partial(getattr, x)('a')",
        "getattr(x, 'a' + 'b')",
        "getattr(x, name)",
        "getattr(x, '__closure__')",
        "vars(type(x))['a']",
        "type(x).__dict__['a']",
        "object.__getattribute__(x, 'a')",
        "eval('x')",
        "exec('x')",
        "__import__('os')",
        "compile('x', 'f', 'exec')",
        "g = globals()",
        "def f(getattr=getattr):\n    pass",
    ])
    def test_alias_detector_positive_controls(self, snippet):
        """The detector must actually catch each ordinary bypass shape."""
        assert _sensitive_offences(snippet), snippet

    @pytest.mark.parametrize("snippet", [
        "getattr(account, 'equity', None)",
        "getattr(session.replay, 'risk_baselines', None)",
        "msg = type(exc).__name__",
        "def f(value: object) -> None:\n    pass",
        "def _require_narrow_reader(reader):\n"
        "    import functools\n"
        "    if isinstance(reader, functools.partial):\n        pass\n"
        "    getattr(reader, '__self__', None)",
    ])
    def test_alias_detector_accepts_the_approved_shapes(self, snippet):
        assert _sensitive_offences(snippet) == [], snippet

    def test_self_getattr_only_inside_the_refusal(self):
        bad = ("def other(r):\n"
               "    return getattr(r, '__self__', None)")
        assert _sensitive_offences(bad)

    def test_no_forbidden_import_in_any_form(self):
        """B2: both `import X` and `from X import Y`, including names."""
        assert _import_offences(_worker_source()) == []

    def test_imports_stay_inside_the_allowlist(self):
        mods = _imported_modules(_worker_tree())
        assert mods <= ALLOWED_IMPORT_MODULES, mods - ALLOWED_IMPORT_MODULES
        assert {"core.mutation_journal_record", "core.risk_manager",
                "core.trading_calendar"} <= mods

    @pytest.mark.parametrize("snippet", [
        "import core.alpaca_client",
        "from core import alpaca_client",
        "from core.alpaca_client import AlpacaClient",
        "from core import order_executor",
        "from core.order_executor import OrderExecutor",
        "from alpaca.trading.client import TradingClient",
        "import alpaca.trading",
        "import requests",
        "import httpx",
        "from . import alpaca_client",
        "from core import orchestrator",
        "import core.mutation_journal",
        "from core import mutation_lease",
        "from urllib import request",
        "import operator",
    ])
    def test_import_detector_positive_controls(self, snippet):
        assert _import_offences(snippet), snippet

    @pytest.mark.parametrize("snippet", [
        "from core.mutation_journal_record import RiskBaselineKind",
        "from core.risk_manager import compute_drawdowns",
        "from core.trading_calendar import NYSE_TZ",
        "import datetime as _datetime",
        "import functools",
        "from typing import Any",
    ])
    def test_import_detector_accepts_approved_imports(self, snippet):
        assert _import_offences(snippet) == [], snippet

    def test_no_subscript_of_a_type_or_mapping_of_members(self):
        # `type(c).__dict__[...]` and `vars(c)[...]` are refused above; this
        # pins that nothing subscripts the result of a call either.
        for n in ast.walk(_worker_tree()):
            if isinstance(n, ast.Subscript):
                assert not isinstance(n.value, ast.Call), ast.unparse(n)

    def test_bound_method_reader_is_refused(self, tmp_path):
        from core.alpaca_client import AlpacaClient
        real = AlpacaClient.__new__(AlpacaClient)  # no __init__, no network
        with pytest.raises(TypeError, match="bound method"):
            worker(tmp_path, real.get_account)

        class Holder:
            def read(self):
                return Acct(100.0)
        with pytest.raises(TypeError, match="bound method"):
            worker(tmp_path, Holder().read)
        with pytest.raises(TypeError, match="bound method"):
            worker(tmp_path, [].copy)  # builtin bound method

    def test_partial_reader_is_refused(self, tmp_path):
        import functools
        with pytest.raises(TypeError, match="partial"):
            worker(tmp_path, functools.partial(Reader(100.0)))

    def test_narrow_callables_are_accepted(self, tmp_path):
        def read():
            return Acct(100.0)
        for reader in (read, lambda: Acct(100.0), Reader(100.0)):
            assert worker(tmp_path, reader).run_once().outcome is \
                Out.EVALUATED


def _hostile_client():
    """
    A spec'd AlpacaClient whose EVERY method raises, plus a spec'd
    TradingClient under `_trading` whose every method raises -- except the
    one legitimate read, `get_account`. Calls are recorded either way.
    """
    from unittest.mock import MagicMock
    from alpaca.trading.client import TradingClient
    from core.alpaca_client import AccountInfo, AlpacaClient

    def trip(name):
        def _raise(*a, **k):
            raise AssertionError(f"broker firewall: {name} was called")
        return _raise

    trading = MagicMock(spec=TradingClient, name="TradingClient")
    for name in dir(TradingClient):
        if not name.startswith("__") and callable(getattr(TradingClient,
                                                          name, None)):
            getattr(trading, name).side_effect = trip(f"_trading.{name}")
    client = MagicMock(spec=AlpacaClient, name="AlpacaClient")
    for name in dir(AlpacaClient):
        if name.startswith("__"):
            continue
        if isinstance(getattr(type(client), name, None), property):
            continue
        if callable(getattr(AlpacaClient, name, None)):
            getattr(client, name).side_effect = trip(f"client.{name}")
    for name in ("_mutate_once", "_with_retry", "_rate_limit"):
        getattr(client, name).side_effect = trip(f"client.{name}")
    client._trading = trading

    equities = iter([100.0, 96.0, 95.0])

    def _account():
        return AccountInfo(
            equity=next(equities), cash=0.0, buying_power=0.0,
            portfolio_value=0.0, daytrade_count=None,
            pattern_day_trader=False, trading_blocked=False,
            account_blocked=False, status="ACTIVE")
    client.get_account.side_effect = _account
    return client, trading


class TestTripPathBrokerFirewall:
    """
    The behavioural firewall MUST exercise a trip: the trip branch is where
    a liquidation call would be added, so a firewall that never trips proves
    nothing about it.
    """

    #: Mutation surfaces that must stay untouched, named explicitly so the
    #: coverage claim is inspectable, not only implied by `dir()`.
    #: `AlpacaClient` has no submit wrapper -- submission goes through
    #: `_trading.submit_order` -- so submit is covered in TRADING_SURFACES.
    CLIENT_SURFACES = ("cancel_order", "cancel_all_orders", "liquidate_all",
                       "_mutate_once", "_with_retry", "_rate_limit")
    TRADING_SURFACES = ("submit_order", "cancel_order_by_id", "cancel_orders",
                        "replace_order_by_id", "close_position",
                        "close_all_positions", "patch", "post", "put",
                        "delete")

    def test_trip_reaches_no_broker_mutation(self, tmp_path):
        client, trading = _hostile_client()
        # The narrow reader the integration boundary is expected to build.
        def read_account():
            return client.get_account()

        w = worker(tmp_path, read_account)
        first = w.run_once()
        assert first.outcome is Out.EVALUATED and first.trip is None
        tripped = w.run_once()          # 100 -> 96: a 4% daily loss
        assert tripped.outcome is Out.EVALUATED
        assert tripped.status is CircuitBreakerStatus.HALTED_DAILY
        assert tripped.trip is not None and tripped.trip.trip_seq == 1
        after = w.run_once()            # already halted: no second trip
        assert after.outcome is Out.EVALUATED and after.trip is None

        assert [c[0] for c in client.mock_calls] == ["get_account"] * 3
        assert trading.mock_calls == []
        for name in self.CLIENT_SURFACES:
            assert not getattr(client, name).called, name
        for name in self.TRADING_SURFACES:
            assert not getattr(trading, name).called, name

    def test_hostile_client_really_is_hostile(self):
        """Positive control: the fake refuses every surface it claims to."""
        client, trading = _hostile_client()
        for name in self.CLIENT_SURFACES:
            with pytest.raises(AssertionError, match="broker firewall"):
                getattr(client, name)()
        for name in self.TRADING_SURFACES:
            with pytest.raises(AssertionError, match="broker firewall"):
                getattr(trading, name)()


# ---------------------------------------------------------------------------
# L2-B: the worker hands the trip to a narrow acceptor and never touches the
# latch itself
# ---------------------------------------------------------------------------

class TestTripAcceptor:

    def _worker(self, tmp_path, reader, acceptor, cb=None):
        cb = cb if cb is not None else breaker(tmp_path)
        return RiskOffWorker(account_reader=reader,
                             baseline_store=EphemeralBaselineStore(),
                             circuit_breaker=cb, trip_acceptor=acceptor,
                             clock=Clock(), monotonic=Mono()), cb

    def test_acceptor_is_required(self, tmp_path):
        with pytest.raises(TypeError):
            RiskOffWorker(account_reader=Reader(100.0),
                          baseline_store=EphemeralBaselineStore(),
                          circuit_breaker=breaker(tmp_path), clock=Clock())

    def test_bound_or_partial_acceptor_refused(self, tmp_path):
        import functools
        cb = breaker(tmp_path)
        coord = RiskTripCoordinator(
            circuit_breaker=cb,
            store=EphemeralTripStore(fingerprint=TEST_FINGERPRINT,
                                     mode=J.JournalMode.PAPER))
        for bad in (coord.accept_pending_trip,
                    functools.partial(lambda: None), None, 7):
            with pytest.raises(TypeError):
                self._worker(tmp_path, Reader(100.0), bad, cb)

    def test_called_once_per_evaluation_after_evaluate(self, tmp_path):
        seen = []
        cb = breaker(tmp_path)

        def acceptor():
            seen.append(cb.status)
            return None
        w, _ = self._worker(tmp_path, Reader(100.0, 96.0), acceptor, cb)
        w.run_once()
        w.run_once()
        assert seen == [CircuitBreakerStatus.CLEAR,
                        CircuitBreakerStatus.HALTED_DAILY], \
            "called after evaluate(), once per evaluation"

    @pytest.mark.parametrize("when", [SAT_NOON, WED_PREOPEN])
    def test_not_called_without_an_evaluation(self, tmp_path, when):
        calls = []
        w, _ = self._worker(tmp_path, Reader(100.0),
                            lambda: calls.append(1))
        w._clock = Clock(when)
        assert w.run_once().outcome is Out.SESSION_CLOSED
        w.stop(0.0)
        assert w.run_once().outcome is Out.STOPPED
        assert calls == []

    def test_accepted_event_is_reported(self, tmp_path):
        cb = breaker(tmp_path)
        w, _ = self._worker(tmp_path, Reader(100.0, 96.0), acceptor_for(cb),
                            cb)
        assert w.run_once().trip is None
        r = w.run_once()
        assert r.outcome is Out.EVALUATED and r.trip is not None
        assert r.trip.status is CircuitBreakerStatus.HALTED_DAILY
        assert cb.peek_trip() is None

    def test_acceptance_failure_is_never_a_handled_trip(self, tmp_path):
        from core.risk_trip_coordinator import RiskTripAcceptanceError
        cb = breaker(tmp_path)

        def failing():
            raise RiskTripAcceptanceError("journal unavailable")
        w, _ = self._worker(tmp_path, Reader(100.0, 96.0), failing, cb)
        w.run_once()
        r = w.run_once()
        assert r.outcome is Out.TRIP_ACCEPTANCE_FAILED
        assert r.error_type == "RiskTripAcceptanceError"
        assert r.trip is None
        assert r.status is CircuitBreakerStatus.HALTED_DAILY
        assert cb.is_halted() and cb.peek_trip() is not None, \
            "the trip stays pending"

    def test_worker_source_never_touches_the_latch(self):
        tree = _worker_tree()
        attrs = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
        assert "consume_trip" not in attrs and "peek_trip" not in attrs
        assert "_accept_trip" in attrs
