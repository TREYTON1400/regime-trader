"""
core/submission_determination_command.py -- F17 S1 Stage 1: the explicitly
invoked PAPER submission-DETERMINATION command (contract Revision 3, §8).

    python -m core.submission_determination_command \\
        --expected-account ACCOUNT_ID \\
        --deadline-seconds SECONDS \\
        --max-obligations N

One pass of `record_submission_determinations` over this system's EXISTING
PAPER mutation journal, then report, close and exit.

CHECK-ONLY EVIDENCE, NON-RESOLVING. Every outstanding submission obligation
remains blocking afterwards, startup still refuses, and nothing here
resolves, clears, releases, admits, restores or re-arms anything. It never
creates, provisions, repairs or deletes a journal, and it builds no mutation
runtime, authority, permit, lease, executor, worker or stream. It has no
release, force, override, resume, repair or automatic-recovery option.

NOT AUTHORISED FOR OPERATIONAL USE. Contract item C22 (operator guidance)
blocks running this against a real journal until it is satisfied.

IT DOES TOUCH TWO REAL THINGS: the broker (one account/health read, then up
to one evidence lookup per obligation) and the journal (one durable,
check-only determination per S1-eligible obligation).

THE ORDER IS THE SAFETY PROPERTY (lock first), exactly as the observation
command's:

    SIGINT is Python's default handler   -> arguments -> config
    -> pure PAPER resolution (no client) -> expected-account syntax
    -> open the EXISTING journal: exclusive lock, header bound to the
       stated account, verified replay      (no broker contact before here)
    -> construct the client UNDER the lock: its one account/health read
    -> broker identity == stated account, and PAPER   (else refuse)
    -> whole-pass obligation cap                       (before any lookup)
    -> ONE determination pass with the cooperative deadline clock
    -> close ONCE -> report -> exit

THE DEADLINE IS COOPERATIVE, NOT A BOUND. It is checked when the pass reads
its clock: at pass entry and after each completed lookup. Every lookup
precedes every append, so when it fires nothing is recorded. It cannot stop
the account check, an in-flight lookup, the append phase or cleanup.

REDACTION. Output never contains the account id, fingerprint, credentials,
raw broker messages, exception messages (class names only) or broker order
UUIDs.
"""
from __future__ import annotations

import argparse
import logging
import math
import signal
import sys
import time
from datetime import datetime, timezone
from typing import Any, Callable, List, Optional

from core.mutation_journal import (
    JournalLockError,
    JournalMode,
    MutationJournalError,
)
from core.mutation_journal_session import JournalOrigin, open_journal_session
from core.submission_determination import (
    DeterminationPassStatus,
    SubmissionDeterminationAborted,
    SubmissionDeterminationAppendUncertain,
    SubmissionDeterminationRefused,
    record_submission_determinations,
)

__all__ = [
    "EXIT_ATTENTION_CLEANUP",
    "EXIT_COMPLETE",
    "EXIT_FAILED",
    "EXIT_INCOMPLETE",
    "EXIT_INTERRUPTED",
    "EXIT_REFUSED",
    "EXIT_UNCERTAIN",
    "DeterminationDeadlineReached",
    "main",
    "run",
]

logger = logging.getLogger(__name__)

#: No obligations, or every obligation was evaluated, and close returned.
EXIT_COMPLETE = 0
#: Refused before any order lookup. Nothing was recorded.
EXIT_REFUSED = 2
#: The cooperative deadline was reached (nothing recorded), or the pass
#: returned NOT_RECORDED or STOPPED (a definite durable prefix).
EXIT_INCOMPLETE = 3
#: One append's outcome is UNCERTAIN; a fresh verified replay decides.
EXIT_UNCERTAIN = 4
#: A pass abort, a defect or an unexpected failure.
EXIT_FAILED = 5
#: Would have exited 0 or 3, but cleanup raised or was interrupted.
EXIT_ATTENTION_CLEANUP = 6
#: Shown in the report only: the interrupt is RE-RAISED after cleanup.
EXIT_INTERRUPTED = 130

BLOCKING_SENTENCE = (
    "Check-only evidence. Every outstanding submission obligation remains "
    "blocking; nothing was resolved, cleared, released, admitted, restored "
    "or re-armed, and startup will still refuse while any remains.")


class DeterminationDeadlineReached(Exception):
    """This command's own clock reached the cooperative deadline. Every
    clock read precedes the append phase, so nothing was recorded."""


class _Refused(Exception):
    """A refusal this command made itself. The message is a fixed text."""


class _Report:
    """Bounded operator output: fixed sentences, counts, per-intent lines."""

    def __init__(self) -> None:
        self.lines: List[str] = []
        self.outcome = "refused"
        self.code = EXIT_REFUSED
        self.obligations: Optional[int] = None
        self.lookups: Optional[int] = None
        self.recorded = 0
        self.broker = "none"
        self.session_opened = False
        self.returned = False

    def add(self, text: str) -> None:
        self.lines.append(text)


class _ArgumentsInvalid(Exception):
    """argparse rejected the arguments. Carries nothing they contained."""


class _Parser(argparse.ArgumentParser):
    """argparse, minus its error output, which can echo what was supplied."""

    def error(self, message: str) -> None:        # noqa: D102
        raise _ArgumentsInvalid()


def _build_parser() -> argparse.ArgumentParser:
    parser = _Parser(
        prog="python -m core.submission_determination_command",
        description=(
            "Record one pass of CHECK-ONLY, NON-RESOLVING submission "
            "determinations for this system's existing PAPER mutation "
            "journal. Evidence only: debt stays blocking. Not authorised for "
            "operational use while contract item C22 is open."),
    )
    parser.add_argument(
        "--expected-account", required=True, metavar="ACCOUNT_ID",
        help=("The broker account the journal is bound to. Checked against "
              "the journal header under the lock and then against the "
              "broker's own answer; never printed."))
    parser.add_argument(
        "--deadline-seconds", required=True, metavar="SECONDS",
        help=("Positive, finite cooperative deadline on a monotonic clock. "
              "Checked only at pass entry and after each completed lookup; "
              "not a bound on total running time."))
    parser.add_argument(
        "--max-obligations", required=True, metavar="N",
        help=("Positive integer whole-pass cap. More outstanding obligations "
              "than this refuses the whole pass before any order lookup."))
    parser.add_argument(
        "--config", default="config/settings.yaml",
        help="Path to settings.yaml. Same default as main.py.")
    return parser


def _deadline_seconds(text: str) -> float:
    try:
        value = float(text)
    except (TypeError, ValueError):
        raise _Refused("--deadline-seconds must be a number.") from None
    if not math.isfinite(value) or value <= 0:
        raise _Refused("--deadline-seconds must be positive and finite.")
    return value


def _max_obligations(text: str) -> int:
    if not isinstance(text, str) or not text.isascii() \
            or not text.isdigit():
        raise _Refused("--max-obligations must be a positive integer.")
    value = int(text)
    if value <= 0:
        raise _Refused("--max-obligations must be a positive integer.")
    return value


def _expected_account(text: Any) -> str:
    if not isinstance(text, str) or not text.strip():
        raise _Refused("--expected-account must be a non-empty account id.")
    return text.strip()


def _require_paper_request(config: Any) -> None:
    """Refuse a non-PAPER request BEFORE any client exists."""
    from core.alpaca_client import AlpacaClient

    if not isinstance(config, dict) \
            or not isinstance(config.get("broker", {}), dict):
        raise _Refused("the config is not shaped like settings.yaml.")
    config_paper = bool(config.get("broker", {}).get("paper_trading", True))
    try:
        env_paper = AlpacaClient._parse_env_paper()
        paper = AlpacaClient._resolve_trading_mode(config_paper, env_paper)
    except RuntimeError:
        raise _Refused(
            "the trading mode could not be resolved (broker.paper_trading "
            "and ALPACA_PAPER disagree or are malformed).") from None
    if paper is not True:
        raise _Refused(
            "LIVE trading is requested. This command examines the PAPER "
            "journal only.")


def _journal_refusal(exc: MutationJournalError) -> str:
    """A fixed sentence per journal-layer refusal; never its message."""
    if isinstance(exc, JournalLockError):
        return ("the journal is held by another process (for example a "
                "running trading process).")
    name = type(exc).__name__
    if name == "JournalNotFoundError":
        return ("no PAPER journal exists. This command never creates one.")
    if name == "JournalEnvironmentError":
        return ("the journal is not bound to the stated account (or to "
                "PAPER mode).")
    if name == "JournalTailDamageError":
        return ("the journal has a damaged final record. Nothing was "
                "repaired; investigate before any start.")
    return ("the journal layer refused it (%s). Nothing was created or "
            "modified." % name)


def _deadline_clock(monotonic: Callable[[], float],
                    wall_clock: Callable[[], datetime],
                    deadline: float) -> Callable[[], datetime]:
    def clock() -> datetime:
        if monotonic() >= deadline:
            raise DeterminationDeadlineReached()
        return wall_clock()
    return clock


def _owned_phase(session: Any, report: _Report, *, config: dict,
                 expected: str, cap: int, deadline: float,
                 client_factory: Callable[[dict], Any],
                 monotonic: Callable[[], float],
                 wall_clock: Callable[[], datetime]) -> None:
    """Everything that runs while this command owns the journal."""
    if session.origin is not JournalOrigin.RESUMED:
        raise _Refused("the journal was not opened as an existing, verified "
                       "journal.")

    report.broker = "account/health check attempted"
    try:
        client = client_factory(config)
    except Exception as exc:
        raise _Refused("the broker client could not be constructed or its "
                       "account/health check failed (%s)."
                       % type(exc).__name__) from None
    try:
        paper = client.is_paper
        actual = client.account_identity()
    except Exception as exc:
        raise _Refused("the broker client reported no usable mode or "
                       "account identity (%s)." % type(exc).__name__) \
            from None
    if paper is not True:
        raise _Refused("the broker client did not resolve to PAPER.")
    if not isinstance(actual, str) or actual.strip() != expected:
        raise _Refused("the broker's account is not the stated account.")
    report.broker = "account/health check only"

    obligations = len(session.replay.reconciliation)
    report.obligations = obligations
    if obligations > cap:
        raise _Refused(
            "%d outstanding obligation(s) exceed --max-obligations %d; the "
            "whole pass is refused before any order lookup."
            % (obligations, cap))

    clock = _deadline_clock(monotonic, wall_clock, deadline)
    report.broker = "account/health check and order evidence lookups"
    result = record_submission_determinations(
        session=session, client=client, clock=clock)
    report.returned = True
    _report_result(result, report)


def _report_result(result: Any, report: _Report) -> None:
    report.lookups = result.lookups
    recorded = [i for i in result.intents if i.outcome.value == "recorded"]
    report.recorded = len(recorded)
    status = result.status
    if status is DeterminationPassStatus.NO_OBLIGATIONS:
        report.outcome, report.code = "no_obligations", EXIT_COMPLETE
        report.add("No outstanding submission obligations; nothing "
                   "examined or recorded.")
    elif status is DeterminationPassStatus.EVALUATED:
        report.outcome, report.code = "evaluated", EXIT_COMPLETE
        report.add("Evaluated %d obligation(s) after %d evidence lookup(s); "
                   "recorded %d determination(s)."
                   % (len(result.intents), result.lookups, report.recorded))
    elif status in (DeterminationPassStatus.NOT_RECORDED,
                    DeterminationPassStatus.STOPPED) \
            and getattr(result.pass_reason, "value", None) \
            == "prior_append_uncertain":
        # R-W1: an earlier append is unresolved. UNCERTAIN, never 0/3.
        report.outcome, report.code = "prior_append_uncertain", \
            EXIT_UNCERTAIN
        report.add("This pass's next append did not start. An earlier append "
                   "in this journal has unresolved durability; "
                   "only a fresh verified replay decides it. "
                   "Every obligation remains blocking.")
    elif status in (DeterminationPassStatus.NOT_RECORDED,
                    DeterminationPassStatus.STOPPED):
        report.outcome, report.code = status.value, EXIT_INCOMPLETE
        report.add("Pass %s (%s); recorded %d determination(s)."
                   % (status.value,
                      "?" if result.pass_reason is None
                      else result.pass_reason.value, report.recorded))
    else:                                   # pragma: no cover - fail closed
        report.outcome, report.code = "unknown_status", EXIT_FAILED
        report.add("The pass returned an unrecognised status.")
    for intent in result.intents:
        report.add("  %s %s %s %s" % (
            intent.client_order_id, intent.outcome.value,
            "-" if intent.reason is None else intent.reason.value,
            intent.suitability.value))


def _at(cid: Optional[str]) -> str:
    return " at %s" % cid if cid else ""


def _classify_failure(exc: BaseException, report: _Report, *,
                      owned: bool) -> None:
    """Map an exception onto the report. Never its message."""
    if report.returned and isinstance(exc, Exception):
        report.outcome, report.code = "report_failed", EXIT_FAILED
        report.add("Reporting a returned pass failed (%s). The journal may "
                   "hold this pass's records; a fresh verified replay "
                   "decides." % type(exc).__name__)
    elif isinstance(exc, _Refused):
        report.outcome, report.code = "refused", EXIT_REFUSED
        report.add("Refused: %s %s" % (
            exc, "No order lookup was made; nothing recorded." if owned
            else "Nothing was opened or recorded."))
    elif isinstance(exc, DeterminationDeadlineReached):
        report.outcome, report.code = "deadline", EXIT_INCOMPLETE
        report.add("The cooperative deadline was reached (checked at pass "
                   "entry or after a completed lookup). Nothing recorded.")
    elif isinstance(exc, SubmissionDeterminationRefused):
        report.outcome, report.code = "pass_refused", EXIT_REFUSED
        report.add("The determination pass refused before any lookup (%s). "
                   "Nothing recorded." % exc.reason.value)
        if exc.reason.value == "determiner_guard_orphaned":
            report.add("The pass guard is orphaned for this process; run "
                       "the command again in a new process.")
    elif isinstance(exc, SubmissionDeterminationAppendUncertain):
        report.outcome, report.code = "uncertain", EXIT_UNCERTAIN
        report.lookups = exc.lookups
        report.recorded = len(exc.recorded)
        report.add("%d recorded; the outcome of %s is UNCERTAIN (%s); %d not "
                   "attempted. Only a fresh verified replay decides."
                   % (len(exc.recorded), exc.uncertain_client_order_id,
                      type(exc.cause).__name__, len(exc.not_attempted)))
    elif isinstance(exc, SubmissionDeterminationAborted):
        report.outcome, report.code = "aborted", EXIT_FAILED
        report.add("Determination pass aborted (%s)%s; nothing recorded. "
                   "Manual investigation required."
                   % (exc.reason.value, _at(exc.client_order_id)))
    elif isinstance(exc, Exception):
        report.outcome, report.code = "failed", EXIT_FAILED
        report.add("Unexpected failure (%s). The pass writes only in its "
                   "append phase, which reports ordinary failures as "
                   "UNCERTAIN, so this pass recorded nothing."
                   % type(exc).__name__)
    elif not owned:
        report.outcome, report.code = "interrupted", EXIT_INTERRUPTED
        report.add("Interrupted (%s) before the journal was opened by this "
                   "command. Nothing was recorded." % type(exc).__name__)
    else:
        report.outcome, report.code = "interrupted", EXIT_INTERRUPTED
        report.add("Interrupted (%s). In-memory progress is unknown; the "
                   "journal holds between 0 and %s new record(s). A fresh "
                   "verified replay decides, and a torn final record will be "
                   "refused by the next open."
                   % (type(exc).__name__,
                      "?" if report.obligations is None
                      else report.obligations))


def _close_once(session: Any, report: _Report) -> Optional[BaseException]:
    """Attempt close EXACTLY once; never retries and never claims release."""
    try:
        session.close()
    except Exception as exc:
        report.add("Cleanup: close raised %s. Journal ownership is NOT "
                   "proven released. The process is exiting, which releases "
                   "the lock at the operating-system level; if the next "
                   "start reports a lock conflict, look for a surviving "
                   "process first." % type(exc).__name__)
        if report.code in (EXIT_COMPLETE, EXIT_INCOMPLETE):
            report.code = EXIT_ATTENTION_CLEANUP
        return None
    except BaseException as exc:
        report.add("Cleanup: close was interrupted (%s). Journal ownership "
                   "is NOT proven released. The process is exiting, which "
                   "releases the lock at the operating-system level."
                   % type(exc).__name__)
        if report.code in (EXIT_COMPLETE, EXIT_INCOMPLETE):
            report.code = EXIT_ATTENTION_CLEANUP
        return exc
    report.add("Cleanup: close was attempted once and returned. Any "
               "operating-system unlock or close error is suppressed by the "
               "journal writer, so release is not independently proven; the "
               "process is exiting, which releases any remaining lock.")
    return None


def _emit(report: _Report, stream: Any, elapsed: float) -> None:
    out = ["F17 submission determination command (PAPER; check-only "
           "evidence; not authorised for operational use)"]
    out.extend(report.lines)
    out.append("Broker contact: %s." % report.broker)
    if report.session_opened:
        out.append(BLOCKING_SENTENCE)
    else:
        out.append("No journal was opened by this command. " + BLOCKING_SENTENCE)
    if report.code == EXIT_INTERRUPTED:
        out.append("The interrupt is re-raised after cleanup; the process "
                   "status is the interpreter's. Elapsed %.3fs (monotonic)."
                   % elapsed)
    else:
        out.append("Exit %d. Elapsed %.3fs (monotonic)."
                   % (report.code, elapsed))
    stream.write("\n".join(out) + "\n")
    stream.flush()
    logger.warning(
        "submission determination command: outcome=%s exit=%d obligations=%s "
        "lookups=%s recorded=%d broker=%s elapsed_s=%.3f",
        report.outcome, report.code,
        "?" if report.obligations is None else report.obligations,
        "?" if report.lookups is None else report.lookups,
        report.recorded, report.broker.replace(" ", "_"), elapsed)


def run(argv: Optional[list] = None, *, stream: Any = None,
        client_factory: Optional[Callable[[dict], Any]] = None,
        config_loader: Optional[Callable[[str], dict]] = None,
        monotonic: Callable[[], float] = time.monotonic,
        wall_clock: Optional[Callable[[], datetime]] = None) -> int:
    """
    One invocation. Returns the exit code, or re-raises an interrupt after
    cleanup and reporting. *client_factory* and *config_loader* default to
    `AlpacaClient` and `main.load_config`; they exist so the lifecycle can
    be tested offline, and production passes neither.
    """
    stream = sys.stdout if stream is None else stream
    wall_clock = (lambda: datetime.now(timezone.utc)) \
        if wall_clock is None else wall_clock
    started = monotonic()
    report = _Report()
    session = None
    primary: Optional[BaseException] = None
    close_interrupt: Optional[BaseException] = None

    try:
        args = _build_parser().parse_args(argv)
    except SystemExit as exc:
        if exc.code in (0, None):
            return EXIT_COMPLETE
        args = None
    except _ArgumentsInvalid:
        args = None

    try:
        try:
            if signal.getsignal(signal.SIGINT) \
                    is not signal.default_int_handler:
                raise _Refused("SIGINT is not Python's default handler here, "
                               "so Ctrl-C could not interrupt this command.")
            if args is None:
                raise _Refused("invalid or missing arguments (see --help).")
            deadline = started + _deadline_seconds(args.deadline_seconds)
            cap = _max_obligations(args.max_obligations)
            expected = _expected_account(args.expected_account)
            try:
                if config_loader is None:
                    from main import load_config as config_loader
                config = config_loader(args.config)
            except Exception as exc:
                raise _Refused("the config could not be loaded (%s)."
                               % type(exc).__name__) from None
            _require_paper_request(config)
            if client_factory is None:
                from core.alpaca_client import AlpacaClient as client_factory
            try:
                session = open_journal_session(
                    mode=JournalMode.PAPER, account_id=expected,
                    allow_create=False)
            except MutationJournalError as exc:
                raise _Refused(_journal_refusal(exc)) from None

            report.session_opened = True
            _owned_phase(session, report, config=config, expected=expected,
                         cap=cap, deadline=deadline,
                         client_factory=client_factory,
                         monotonic=monotonic, wall_clock=wall_clock)
        except BaseException as exc:
            _classify_failure(exc, report, owned=session is not None)
            if not isinstance(exc, Exception):
                primary = exc
    finally:
        if session is not None:
            close_interrupt = _close_once(session, report)
            if close_interrupt is not None and primary is None:
                report.code = EXIT_INTERRUPTED

    _emit(report, stream, monotonic() - started)
    if primary is not None:
        raise primary
    if close_interrupt is not None:
        raise close_interrupt
    return report.code


def main(argv: Optional[list] = None) -> int:
    """The `python -m` entry point. Returns an exit code."""
    return run(argv)


if __name__ == "__main__":
    sys.exit(main())
