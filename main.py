"""
main.py
CLI entry point for regime-trader. Stays thin — all runtime logic is in Orchestrator.
"""
import os
import sys
import signal
import argparse
import uuid
from pathlib import Path

import yaml
from dotenv import load_dotenv

from core.logger import TradeLogger
from core.orchestrator import Orchestrator
from core.spread_policy import validate_spread_policy

load_dotenv()


def load_config(path: str = "config/settings.yaml") -> dict:
    """Load YAML config from *path*, validate required sections, and return it."""
    cfg_path = Path(path)
    if not cfg_path.exists():
        raise FileNotFoundError(
            f"Config file not found: {cfg_path.resolve()}"
        )
    with cfg_path.open("r", encoding="utf-8") as fh:
        config: dict = yaml.safe_load(fh)

    required = ["broker", "hmm", "strategy", "risk", "backtest", "monitoring", "system"]
    missing = [s for s in required if s not in config]
    if missing:
        raise ValueError(
            f"Config file is missing required sections: {missing}"
        )

    # Execution spread policy (R2-B2a). Validated HERE, at config load, so a
    # malformed policy refuses startup while an operator is watching rather
    # than surfacing inside a WebSocket callback on the first cycle that
    # wanted to trade a pair with no threshold.
    #
    # This VALIDATES ONLY. The returned policy is intentionally discarded:
    # nothing enforces spread on a trade until R2-B2b, so B2a must not hand a
    # policy to any decision path. Keeping the call here rather than in
    # Orchestrator or RiskManager also keeps B2a out of both, which is what
    # makes it behaviour-neutral for a valid config.
    validate_spread_policy(config)

    return config


def write_pid_file(path: str) -> None:
    """Write current PID to *path*. Prints a WARNING to stderr if the file already exists."""
    pid_path = Path(path)
    if pid_path.exists():
        print(
            f"WARNING: PID file already exists at {pid_path} — overwriting.",
            file=sys.stderr,
        )
    pid_path.write_text(str(os.getpid()), encoding="utf-8")


def release_pid_file(path: str, pid: int = None) -> bool:
    """
    Remove *path* ONLY if it still names this process. Returns whether it
    was removed.

    VERIFIED OWNERSHIP, NOT A BLIND UNLINK. A marker that now holds another
    PID belongs to another process (a later start overwrote it) and is left
    alone; so is an unreadable one. A missing file is simply not removed.
    """
    pid = os.getpid() if pid is None else pid
    pid_path = Path(path)
    try:
        owner = int(pid_path.read_text(encoding="utf-8").strip())
    except (FileNotFoundError, ValueError, OSError):
        return False
    if owner != pid:
        return False
    pid_path.unlink(missing_ok=True)
    return True


def check_running_instance(pid_file: str) -> tuple[bool, int]:
    """
    Check whether a previously-started instance is still alive.

    Returns:
        (True, pid)  — process is running
        (False, 0)   — no live process (file absent, stale, or unreadable)
    """
    import errno

    pid_path = Path(pid_file)
    if not pid_path.exists():
        return (False, 0)

    try:
        pid = int(pid_path.read_text(encoding="utf-8").strip())
    except (ValueError, OSError):
        return (False, 0)

    try:
        os.kill(pid, 0)
        return (True, pid)
    except OSError as exc:
        if exc.errno == errno.ESRCH:
            # No such process — stale PID file
            return (False, 0)
        if exc.errno == errno.EPERM:
            # No permission to signal, but process exists
            return (True, pid)
        return (False, 0)


def register_signal_handlers(orchestrator) -> None:
    """
    Attach SIGINT and SIGTERM handlers that REQUEST shutdown (D8-A).

    A handler only calls `orchestrator.request_shutdown()`, which sets one
    flag. It does no cleanup, no logging, no PID work and no `sys.exit`:
    the main loop observes the request and the ONE cleanup owner
    (`run_live`'s `finally`) does the work. A second signal during cleanup
    is therefore a harmless no-op -- it cannot interrupt the owner, delete
    the PID marker, or report success. Nothing here waits for anything.
    """

    def _handler(signum, frame):
        orchestrator.request_shutdown()

    signal.signal(signal.SIGINT, _handler)
    signal.signal(signal.SIGTERM, _handler)


def run_live_process(orchestrator, *, dry_run: bool, show_dashboard: bool,
                     pid_file: str = None) -> None:
    """
    Run a live or dry-run session and own its process-level exit.

    `run_live` returns only after shutdown COMPLETED, or raises (startup
    failure, a fatal runtime error re-raised after cleanup). Either way the
    PID marker is released only when the orchestrator CONFIRMS cleanup and
    the marker still names this process; otherwise it is kept, so an
    incomplete shutdown is never presented as a clean exit. An original
    error always propagates (nonzero exit, traceback intact) even when
    cleanup itself succeeded.
    """
    try:
        orchestrator.run_live(dry_run=dry_run, show_dashboard=show_dashboard)
    finally:
        if pid_file is not None:
            if orchestrator.cleanup_confirmed():
                release_pid_file(pid_file)
            else:
                print(
                    f"WARNING: shutdown cleanup was not confirmed complete "
                    f"(state={orchestrator.shutdown_state.value}); PID file "
                    f"{pid_file} retained. Check logs/main.log and the broker.",
                    file=sys.stderr,
                )


def print_banner(config: dict, mode: str, session_id: str) -> None:
    """Print a Rich-formatted startup banner to the console."""
    from rich.console import Console
    from rich.panel import Panel

    console = Console()
    paper = config.get("broker", {}).get("paper_trading", True)
    symbols = config.get("broker", {}).get("symbols", [])
    dry_run = config.get("system", {}).get("dry_run", False)
    bar_tf = config.get("system", {}).get("bar_timeframe", "1Day")

    status_color = "green" if (paper or "DRY" in mode) else "red"
    mode_display = f"[bold {status_color}]{mode}[/]"
    paper_str = "[green]PAPER[/green]" if paper else "[red]LIVE[/red]"

    content = (
        f"Mode:      {mode_display}\n"
        f"Session:   {session_id[:8]}…\n"
        f"Account:   {paper_str}{'  [yellow](DRY RUN)[/yellow]' if dry_run else ''}\n"
        f"Symbols:   {', '.join(symbols[:5])}{'…' if len(symbols) > 5 else ''}\n"
        f"Timeframe: {bar_tf}"
    )
    console.print(
        Panel(
            content,
            title="[bold cyan]regime-trader[/bold cyan]",
            border_style="cyan",
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="regime-trader — HMM Regime-Based Trading Bot"
    )
    parser.add_argument(
        "--mode",
        choices=[
            "live",
            "backtest",
            "train-only",
            "dry-run",
            "stress-test",
            "compare",
            "dashboard",
            "status",
        ],
        default="status",
    )
    parser.add_argument("--config", default="config/settings.yaml")
    parser.add_argument("--symbols", nargs="+")
    parser.add_argument("--no-dashboard", action="store_true")
    args = parser.parse_args()

    config = load_config(args.config)
    if args.symbols:
        config["broker"]["symbols"] = args.symbols

    logger = TradeLogger(config=config)
    session_id = str(uuid.uuid4())

    orchestrator = Orchestrator(config=config, logger_instance=logger, session_id=session_id)

    if args.mode == "live":
        is_running, pid = check_running_instance(config["system"]["pid_file"])
        if is_running:
            print(
                f"ERROR: Another instance is already running (PID {pid})",
                file=sys.stderr,
            )
            sys.exit(1)
        register_signal_handlers(orchestrator)
        write_pid_file(config["system"]["pid_file"])
        print_banner(config, "LIVE", session_id)
        run_live_process(orchestrator, dry_run=False,
                         show_dashboard=not args.no_dashboard,
                         pid_file=config["system"]["pid_file"])

    elif args.mode == "dry-run":
        register_signal_handlers(orchestrator)
        print_banner(config, "DRY RUN", session_id)
        run_live_process(orchestrator, dry_run=True, show_dashboard=True)

    elif args.mode == "backtest":
        orchestrator.run_backtest()

    elif args.mode == "train-only":
        orchestrator.run_train_only()

    elif args.mode == "stress-test":
        orchestrator.run_stress_test()

    elif args.mode == "compare":
        orchestrator.run_compare()

    elif args.mode == "dashboard":
        running, pid = check_running_instance(config["system"]["pid_file"])
        if not running:
            print("ERROR: No running regime-trader instance found.", file=sys.stderr)
            print("Start one with: python main.py --mode live", file=sys.stderr)
            sys.exit(1)
        orchestrator.run_dashboard_only()

    elif args.mode == "status":
        orchestrator.print_status()
