"""
mutation_journal_provisioning.py

The one place in production permitted to create a mutation journal.

WHY THIS MODULE EXISTS. `open_journal_session` takes `allow_create`, it
defaults to False, and until now NOTHING in production passed it at all.
That was correct but incomplete: a journal that may never be created is a
journal that can never be used. This module supplies the missing authority,
and supplies it as an ADMINISTRATIVE ACT rather than a runtime behaviour.

THE INVARIANT THIS MODULE EXISTS FOR.

    A mutation journal is created ONLY by an operator who ran this command
    on purpose, having named the account they meant, on a paper account,
    at a path that was absent.

A MISSING JOURNAL IS NOT EVIDENCE OF A FIRST RUN, and this is the whole
argument. Absence is equally consistent with a journal that was deleted,
restored over or rotated away, and the filesystem cannot tell those apart.
The consequence is sharper than it looks: `classify_replay_eligibility`
returns SAFE_TO_MUTATE unconditionally for a CREATED session -- correctly,
since a journal this process just made can owe nothing -- so a runtime that
recreated a lost journal would hand itself a fully armed mutation authority
over an empty history. Every unfinished order the lost journal knew about
would become invisible. The replay gate cannot defend against that, because
by the time it runs the evidence is already gone. The ONLY defence is who
may pass `allow_create=True`, which is why that call appears here and
nowhere else.

WHAT AUTHORISES CREATION, AND WHAT MERELY PERMITS IT. Exactly one thing
grants: an operator deliberately running this command and typing the
confirmation phrase. Everything else -- paper mode, a readable account
identity, the operator's expected account matching the broker's, the path
being absent -- is a PRECONDITION that can only refuse. Nothing here treats
an empty broker account as evidence: no positions and no open orders is
equally true of an account that filled and closed an order a minute ago, or
of one with an ambiguous submission resting at the venue, which is the exact
condition F17 exists for.

PAPER ONLY, AND STRUCTURALLY SO. Live is refused before a path is resolved,
before a broker client is constructed and before any byte is written. A
provisioning command able to create a LIVE journal would be a live-enablement
primitive arriving before live startup has been designed, and the repository
is explicitly not approved for live trading.

WHAT THIS DOES NOT DO. It does not classify replay eligibility, construct a
`MutationRuntime`, a `MutationAuthority`, a `MutationLeaseManager`, a
`SubmissionBoundary` or a permit registry, import the order executor or the
orchestrator, submit, cancel, replace or close anything, or continue into
trading startup. It creates one journal, proves an ordinary startup could
open it WITHOUT creation authority, closes it, and exits.

IT NEVER DELETES. If verification fails after the journal exists, the file
stays exactly where it is. A created journal has been fsynced -- file
barrier and directory entry both -- so it is durable evidence that a journal
was bound to an account and a mode at a moment in time. Removing it would
destroy the one artifact that makes the next decision safe, and would
recreate inside this very tool the failure mode it was written to prevent:
the next run would see absence and offer to create again.

USAGE

    python -m core.mutation_journal_provisioning --expected-account <uuid>

Run it once, by hand, on a terminal. It is deliberately NOT idempotent: a
second run against an existing journal refuses rather than reporting success,
because a silent no-op is what would make this safe to put in a startup
script, and it must never be.
"""
from __future__ import annotations

import argparse
import sys
from typing import Any, Callable, Optional

from core.mutation_journal import (
    DEFAULT_JOURNAL_ROOT,
    JournalMode,
    MutationJournalError,
    account_fingerprint,
    default_journal_path,
)
from core.mutation_journal_session import (
    JournalOrigin,
    open_journal_session,
)

__all__ = [
    "CONFIRMATION_PHRASE",
    "EXIT_OK",
    "EXIT_REFUSED",
    "EXIT_JOURNAL_ERROR",
    "EXIT_INCOMPLETE",
    "ProvisioningError",
    "ProvisioningRefused",
    "ProvisioningIncomplete",
    "provision_paper_journal",
    "main",
]


#: The exact phrase an operator must type. Provisioning-specific on purpose:
#: reusing `AlpacaClient.LIVE_CONFIRMATION` would train an operator to type
#: the live phrase for a paper action, and a phrase that means two things is
#: a phrase that confirms neither.
CONFIRMATION_PHRASE = "CREATE PAPER MUTATION JOURNAL"

#: How many trailing characters of an account id may be shown. Enough for an
#: operator to recognise the account they meant, far too few to reconstruct
#: it. The full id is never printed and never written to the journal -- the
#: journal stores only `account_fingerprint`'s hash.
ACCOUNT_DISPLAY_TAIL = 6

EXIT_OK = 0
#: A deliberate refusal: live requested, no TTY, wrong phrase, account
#: mismatch, or a journal that already exists. Nothing was created.
EXIT_REFUSED = 2
#: The journal layer refused: corrupt, torn, wrong environment, locked, or a
#: creation race lost. Nothing was created and nothing was modified.
EXIT_JOURNAL_ERROR = 3
#: THE JOURNAL EXISTS ON DISK and verification did not complete. This is the
#: one exit code that means durable state changed. It is distinct precisely
#: so an operator is never told "failed" about a file that is now real.
EXIT_INCOMPLETE = 4


class ProvisioningError(RuntimeError):
    """Base for every provisioning outcome that is not success."""


class ProvisioningRefused(ProvisioningError):
    """
    A precondition was not met. NOTHING WAS CREATED OR MODIFIED.

    Deliberately separate from `ProvisioningIncomplete`: the difference
    between "no journal exists" and "a journal exists but was not verified"
    is the difference between re-running the command and inspecting a file,
    and an operator must never have to guess which one happened.
    """


class ProvisioningIncomplete(ProvisioningError):
    """
    The journal WAS CREATED and something after that failed.

    THE FILE IS STILL THERE AND MUST STAY THERE. It carries `journal_path`
    and `phase` so an operator can inspect the exact bytes rather than infer
    them. Nothing in this module unlinks, truncates or rewrites it: the
    header was fsynced before this could be raised, so the journal may be
    perfectly valid even though provisioning did not finish saying so.
    """

    def __init__(self, message: str, *, journal_path: str, phase: str) -> None:
        super().__init__(message)
        self.journal_path = journal_path
        self.phase = phase


def _mask_account(account_id: str) -> str:
    """
    A recognisable, non-reconstructable rendering of an account id.

    Shown so an operator can confirm they named the right account. The id is
    an account UUID rather than a credential, but it is still a correlator
    that ends up in terminal scrollback and support threads, so only its
    tail is ever printed.
    """
    text = str(account_id)
    if len(text) <= ACCOUNT_DISPLAY_TAIL:
        return "*" * len(text)
    return "..." + text[-ACCOUNT_DISPLAY_TAIL:]


def _refuse_live_request(config: dict) -> None:
    """
    Refuse a live request BEFORE anything else happens. Load-bearing.

    FIRST, AND THAT ORDERING IS THE SAFETY PROPERTY. No path is resolved, no
    directory is descended, no broker client is constructed and no
    credential is read before this returns. A live refusal that happened
    after `AlpacaClient.__init__` would already have reached the network,
    and one that happened after the open would already have created the file
    it was supposed to prevent.

    IT ASKS THE CLIENT'S OWN POLICY RATHER THAN RE-IMPLEMENTING IT.
    `broker.paper_trading` and `ALPACA_PAPER` are two INDEPENDENT safety
    inputs that `AlpacaClient._resolve_trading_mode` refuses to silently
    reconcile when they disagree. Re-deriving that here would be a second
    mode policy free to drift from the first after a change to either input;
    calling the same staticmethod cannot drift, because it is the same code.
    Both helpers are pure -- they read config and the environment and
    construct nothing -- so calling them costs no broker contact.

    Raises:
        ProvisioningRefused: live was requested, or the two mode inputs
            disagree, or the config is not shaped like a config.
    """
    # Imported HERE, not at module import time, so merely importing this
    # module never pulls in the broker client, its credentials or the SDK.
    from core.alpaca_client import AlpacaClient

    if not isinstance(config, dict):
        raise ProvisioningRefused(
            f"config must be a dict, got {type(config).__name__}."
        )
    broker_cfg = config.get("broker", {})
    if not isinstance(broker_cfg, dict):
        raise ProvisioningRefused(
            f"config['broker'] must be a dict, got "
            f"{type(broker_cfg).__name__}."
        )

    config_paper = bool(broker_cfg.get("paper_trading", True))
    try:
        env_paper = AlpacaClient._parse_env_paper()
        paper = AlpacaClient._resolve_trading_mode(config_paper, env_paper)
    except RuntimeError as exc:
        # A malformed ALPACA_PAPER, or an explicit disagreement between the
        # two inputs. Either way the requested mode is not knowable, and
        # "not knowable" must never resolve to "probably paper".
        raise ProvisioningRefused(
            f"refusing to provision: the trading mode could not be "
            f"resolved. {exc}"
        ) from exc

    if not paper:
        raise ProvisioningRefused(
            "refusing to provision: LIVE trading is requested "
            "(broker.paper_trading=false or ALPACA_PAPER=false). This "
            "command creates PAPER mutation journals only. A live mutation "
            "journal is not authorised in this phase -- creating one would "
            "supply the durable artifact live startup needs before live "
            "startup has been designed or reviewed. Nothing was created."
        )


def _require_operator_confirmation(
    *,
    expected_account_id: str,
    journal_path: str,
    stream: Any,
    stdin: Any,
    prompt: Callable[[str], str],
) -> None:
    """
    Require an interactive, typed, human confirmation. Load-bearing.

    REFUSES A NON-TTY OUTRIGHT, AND THAT IS THE POINT. This is the control
    that stops provisioning becoming something a service manager runs on
    every restart -- which would turn "a journal is missing" back into "so
    make one", the exact inference this whole module exists to forbid. The
    repository already uses this idiom for live trading, and for the same
    reason: cron, nohup, systemd, CI and piped input must not be able to
    reach the dangerous act at all.

    IT DOES NOT RELY ON `input()` RAISING. Letting `EOFError` be the guard
    is incidental behaviour: a piped or redirected stdin satisfies `input()`
    happily with script-supplied text, so the phrase alone would be no
    barrier. The TTY check is what makes the phrase mean a person typed it.

    WHAT THE OPERATOR IS SHOWN. The mode, the masked account they named and
    the absolute path that will be created -- the three facts that
    distinguish "the journal I meant" from "a journal". No credential is
    printed and no full account id is printed.

    Raises:
        ProvisioningRefused: stdin is not a TTY, or the phrase is not exact.
    """
    isatty = getattr(stdin, "isatty", None)
    if not callable(isatty) or not isatty():
        raise ProvisioningRefused(
            "refusing to provision: creating a mutation journal requires "
            "interactive typed confirmation, and stdin is not a TTY. This "
            "command must not be reachable from cron, systemd, nohup, CI or "
            "piped input -- a journal that can be created unattended is a "
            "journal that will be recreated after it is lost, silently "
            "discarding whatever the lost one knew. Nothing was created."
        )

    print(
        "\n"
        + "=" * 68
        + "\n  MUTATION JOURNAL PROVISIONING (PAPER)\n"
        + "\n"
        + "  This creates ONE-TIME DURABLE STATE. The journal becomes the\n"
        + "  authority on which broker mutations this system believes are\n"
        + "  unfinished. It is created once and consumed by every later\n"
        + "  start; it is not a cache and it is not regenerable.\n"
        + "\n"
        + "  Mode            : PAPER\n"
        + f"  Account (masked): {_mask_account(expected_account_id)}\n"
        + f"  Journal path    : {journal_path}\n"
        + "\n"
        + "  Proceed ONLY if that is the account and path you intended.\n"
        + "=" * 68,
        file=stream,
        flush=True,
    )

    try:
        answer = prompt(f"  Type '{CONFIRMATION_PHRASE}' to confirm: ")
    except (EOFError, KeyboardInterrupt):
        answer = ""

    if str(answer).strip() != CONFIRMATION_PHRASE:
        raise ProvisioningRefused(
            "refusing to provision: confirmation phrase not given exactly. "
            "Nothing was created."
        )


def _resolved_paper_mode(client: Any) -> bool:
    """
    The mode the CLIENT actually resolved, not the one config asked for.

    WHY THIS IS ASKED A SECOND TIME. `_refuse_live_request` checked what was
    REQUESTED, before anything was built. This checks what was RESOLVED, by
    the object that will hand over the account identity. Between the two
    sits credential loading and a key-prefix consistency check that can
    refuse, and a future change to `AlpacaClient` could make the resolved
    mode differ from the requested one without this module knowing. Deriving
    `JournalMode` from the request rather than the resolution is how a
    journal ends up bound to a mode the trading process disagrees with, and
    `JournalEnvironmentError` is deliberately unrecoverable.

    IT READS A PRIVATE ATTRIBUTE, DELIBERATELY. `AlpacaClient` exposes no
    public accessor for its resolved mode. Reaching for `_paper` follows the
    repository's existing idiom -- `OrderExecutor` reaches through
    `self._client._trading` at seventeen sites -- and is preferable to the
    alternatives: adding a public property would modify a broker module this
    slice must not touch, and re-deriving the mode from config would be the
    second policy the previous paragraph exists to prevent.

    Anything other than exactly `True` is treated as not-paper.
    """
    return getattr(client, "_paper", None) is True


def provision_paper_journal(
    config: dict,
    *,
    expected_account_id: str,
    client_factory: Optional[Callable[..., Any]] = None,
    path: Optional[str] = None,
    root: str = DEFAULT_JOURNAL_ROOT,
    base: Optional[str] = None,
    stream: Any = None,
    stdin: Any = None,
    prompt: Optional[Callable[[str], str]] = None,
) -> str:
    """
    Create this system's PAPER mutation journal, once, or refuse.

    THE ORDER IS THE SAFETY PROPERTY:

        refuse live -> resolve path (display only) -> confirm -> build
        client -> read account identity -> re-assert paper -> match the
        operator's expected account -> CREATE -> require CREATED -> verify
        binding -> close -> reopen WITHOUT creation authority -> require
        RESUMED -> close

    Each refusal is placed at the earliest point that can make it, so the
    cheapest and most dangerous mistakes are caught before anything durable
    or remote happens. Live dies before a path exists; a non-TTY dies before
    a credential is read; a wrong account dies before a byte is written.

    THERE IS NO EXISTENCE PRE-CHECK, and that omission is deliberate. `if
    not exists: create` is a check-then-use race, and the journal layer says
    so in as many words: the authoritative answer is the one `os.open` gives
    under `O_EXCL`. The path is resolved here ONLY to show the operator what
    will be written and to name it in errors. Absence is discovered by
    `open_journal_session` and by nothing else.

    Args:
        config: The loaded application config. Read for `broker`, never
            written, and never consulted for the journal's mode after the
            client has resolved it.
        expected_account_id: The account the OPERATOR says they mean. It is
            compared against the broker's answer and then discarded --
            never persisted, and never used in place of the broker's value.
        client_factory: Builds the broker client. Defaults to
            `AlpacaClient`. Injectable so tests can supply a read-only
            double rather than reaching a venue; production passes nothing.
        path, root, base: Passed through to `open_journal_session`
            UNCHANGED, with its own defaults, so provisioning and a later
            startup resolve the same file from one authority. The CLI
            exposes none of them -- an operator cannot select an arbitrary
            path, because a journal created somewhere startup will not look
            is worse than no journal at all.
        stream: Where the banner goes. Defaults to stderr.
        stdin: Checked for `isatty()`. Defaults to `sys.stdin`.
        prompt: Reads the confirmation line. Defaults to `input`.

    Returns:
        str: the path of the created, verified journal.

    Raises:
        ProvisioningRefused: a precondition failed. Nothing was created.
        MutationJournalError: the journal layer refused -- corrupt, torn,
            wrong environment, locked, or a creation race lost. Propagated
            unchanged, because re-typing it would drop the evidence
            (`JournalTailDamageError` carries `damage` and `verified`) and
            nothing here can add to what it already says. Nothing was
            created and nothing was modified.
        ProvisioningIncomplete: THE JOURNAL EXISTS and verification did not
            finish. The file is intact and was not removed.
    """
    stream = sys.stderr if stream is None else stream
    stdin = sys.stdin if stdin is None else stdin
    prompt = input if prompt is None else prompt

    if not isinstance(expected_account_id, str) or not expected_account_id.strip():
        raise ProvisioningRefused(
            "refusing to provision: an expected account identity is "
            "required. It is the operator's statement of which account they "
            "mean, and without it a journal could be bound to whichever "
            "account the ambient credentials happen to reach."
        )
    expected = expected_account_id.strip()

    # 1. LIVE DIES FIRST. Before a path, before a client, before a byte.
    _refuse_live_request(config)

    # 2. The path, for display and for error messages only. Resolved through
    #    the journal layer's own resolver rather than by joining strings
    #    here: a second path formula is how provisioning writes one file and
    #    startup opens another.
    journal_path = (path if path is not None
                    else default_journal_path(JournalMode.PAPER, root))

    # 3. A person, on a terminal, who typed the phrase.
    _require_operator_confirmation(
        expected_account_id=expected,
        journal_path=journal_path,
        stream=stream,
        stdin=stdin,
        prompt=prompt,
    )

    # 4. The broker, read-only. `AlpacaClient` performs its own health check
    #    during construction and retains the account id from that response;
    #    no extra request is made here, and no mutation method is called.
    if client_factory is None:
        from core.alpaca_client import AlpacaClient
        client_factory = AlpacaClient
    client = client_factory(config)

    try:
        actual = client.account_identity()
    except Exception as exc:
        # A failed identity read is NOT licence to create. It is the reason
        # not to: a journal bound to a guessed account is worse than none.
        raise ProvisioningRefused(
            f"refusing to provision: the broker account identity could not "
            f"be established ({exc}). Nothing was created."
        ) from exc

    # 5. PAPER, ASSERTED AGAINST THE RESOLUTION rather than the request.
    if not _resolved_paper_mode(client):
        raise ProvisioningRefused(
            "refusing to provision: the broker client did not resolve to "
            "PAPER. The journal's mode must come from the resolved client "
            "rather than from config, or the journal could be bound to a "
            "mode the trading process disagrees with -- which is "
            "unrecoverable by design. Nothing was created."
        )

    if not isinstance(actual, str) or not actual.strip():
        raise ProvisioningRefused(
            "refusing to provision: the broker returned no usable account "
            "identity. Nothing was created."
        )
    actual = actual.strip()

    # 6. The operator's intent, checked against the broker's answer. The
    #    BROKER'S value is what binds the journal; the operator's is only
    #    ever a veto.
    if actual != expected:
        raise ProvisioningRefused(
            f"refusing to provision: the broker account "
            f"({_mask_account(actual)}) is not the account named on the "
            f"command line ({_mask_account(expected)}). Nothing was "
            f"created."
        )

    mode = JournalMode.PAPER

    # 7. THE ONE CREATION-CAPABLE CALL IN PRODUCTION. Every refusal the
    #    journal layer can raise -- corrupt, torn tail, wrong account, wrong
    #    mode, locked, or a create race lost to another process -- reaches
    #    the caller unchanged, and NONE of them is retried or routed around.
    session = open_journal_session(
        mode=mode,
        account_id=actual,
        path=path,
        root=root,
        base=base,
        allow_create=True,
    )

    # From here on the file may exist. Nothing below deletes it.
    created_path = session.writer.path

    if session.origin is not JournalOrigin.CREATED:
        # RESUMED: a journal was already there. `open_journal_session`
        # adopted it without ever consulting `allow_create`, so nothing was
        # created and nothing was written -- but this process now holds its
        # lock, and must let go before refusing.
        session.close()
        raise ProvisioningRefused(
            f"refusing to provision: a mutation journal already exists at "
            f"{created_path!r} and was resumed, not created. Provisioning "
            f"is deliberately not idempotent: an existing journal is owned "
            f"by ordinary startup, and reporting success here would hide "
            f"durable state an operator did not expect. Nothing was "
            f"modified."
        )

    try:
        # 8. The binding, read back from the writer that just wrote it.
        expected_fingerprint = account_fingerprint(mode, actual)
        if session.writer.mode is not mode:
            raise ProvisioningIncomplete(
                f"journal at {created_path!r} reports mode "
                f"{session.writer.mode!r}, expected {mode!r}.",
                journal_path=created_path,
                phase="verify-binding",
            )
        if session.writer.fingerprint != expected_fingerprint:
            raise ProvisioningIncomplete(
                f"journal at {created_path!r} carries an unexpected account "
                f"fingerprint.",
                journal_path=created_path,
                phase="verify-binding",
            )
    finally:
        # 9. ALWAYS CLOSE. The writer holds an exclusive `flock` for its
        #    lifetime, and the verification reopen below would lose to this
        #    process's own lock if it were still held.
        session.close()

    # 10. PROVE ORDINARY STARTUP NO LONGER NEEDS CREATION AUTHORITY. This is
    #     the step that catches a path that provisioning wrote and startup
    #     would not find, and a header that was written but is not
    #     replayable. `allow_create=False` is the point: if this succeeded
    #     with creation authority it would prove nothing.
    try:
        verify = open_journal_session(
            mode=mode,
            account_id=actual,
            path=path,
            root=root,
            base=base,
            allow_create=False,
        )
    except Exception as exc:
        raise ProvisioningIncomplete(
            f"the journal at {created_path!r} WAS CREATED, but reopening it "
            f"without creation authority failed ({exc}). The file has been "
            f"left exactly as it is and must be inspected rather than "
            f"deleted -- its header was made durable before this failure, "
            f"so it may well be valid.",
            journal_path=created_path,
            phase="verify-reopen",
        ) from exc

    try:
        if verify.origin is not JournalOrigin.RESUMED:
            raise ProvisioningIncomplete(
                f"the journal at {created_path!r} WAS CREATED, but "
                f"reopening it reported origin {verify.origin!r} rather "
                f"than RESUMED. The file has been left intact.",
                journal_path=created_path,
                phase="verify-origin",
            )
    finally:
        # 11. No session outlives a successful provisioning run.
        verify.close()

    return created_path


def _build_parser() -> argparse.ArgumentParser:
    """
    The command line. Deliberately tiny.

    THERE IS NO PATH ARGUMENT, NO ROOT ARGUMENT AND NO MODE ARGUMENT. A path
    flag would let an operator create a journal somewhere ordinary startup
    will never look, which is strictly worse than having none: startup would
    fail closed forever while a perfectly good journal sat unreachable. A
    mode flag would be a live switch. Neither exists, so neither can be set
    by accident.

    THERE IS ALSO NO `--force`, NO `--overwrite` AND NO `--yes`. Each would
    be a documented way around one of the refusals above, and the refusals
    are the product.
    """
    parser = argparse.ArgumentParser(
        prog="python -m core.mutation_journal_provisioning",
        description=(
            "Create this system's PAPER mutation journal, once. "
            "Requires an interactive terminal. Refuses if a journal already "
            "exists, if live trading is requested, or if the broker account "
            "is not the one named."
        ),
    )
    parser.add_argument(
        "--expected-account",
        required=True,
        metavar="ACCOUNT_ID",
        help=(
            "The broker account id you intend to bind the journal to. "
            "Compared against the account the broker actually reports; a "
            "mismatch refuses. Never written to the journal -- only its "
            "fingerprint is stored."
        ),
    )
    parser.add_argument(
        "--config",
        default="config/settings.yaml",
        help="Path to settings.yaml. Same default as main.py.",
    )
    return parser


def main(argv: Optional[list] = None) -> int:
    """
    The dedicated entry point. Returns an exit code; never falls through.

    NOTHING HERE REACHES TRADING. It does not import or call `main.py`,
    `Orchestrator`, `run_live`, `OrderExecutor` or `MutationRuntime`, and it
    returns an integer to `sys.exit` rather than continuing. There is no
    code path from provisioning into a trading runtime, by construction
    rather than by discipline.

    THE EXIT CODES DISTINGUISH "NOTHING HAPPENED" FROM "A FILE NOW EXISTS",
    because those demand different operator actions: re-run the command, or
    go and look at the file.
    """
    args = _build_parser().parse_args(argv)

    # Imported here so this module never depends on the CLI loader at import
    # time, and so a config failure is reported the same way as any other
    # refusal rather than as a traceback.
    try:
        from main import load_config
        config = load_config(args.config)
    except Exception as exc:
        print(f"PROVISIONING REFUSED: could not load config: {exc}",
              file=sys.stderr)
        return EXIT_REFUSED

    try:
        created = provision_paper_journal(
            config, expected_account_id=args.expected_account)
    except ProvisioningIncomplete as exc:
        print(
            f"PROVISIONING INCOMPLETE ({exc.phase}): {exc}\n"
            f"  The journal at {exc.journal_path} EXISTS and has NOT been "
            f"removed.\n"
            f"  Inspect it before doing anything else. Do not delete it "
            f"simply to retry:\n"
            f"  it may be a valid journal, and if it is, deleting it "
            f"discards durable evidence.",
            file=sys.stderr,
        )
        return EXIT_INCOMPLETE
    except ProvisioningRefused as exc:
        print(f"PROVISIONING REFUSED: {exc}", file=sys.stderr)
        return EXIT_REFUSED
    except MutationJournalError as exc:
        print(
            f"PROVISIONING FAILED: the journal layer refused: {exc}\n"
            f"  Nothing was created and nothing was modified. This is an "
            f"existing journal that could not be trusted, or one owned by "
            f"another process. Investigate it manually; provisioning will "
            f"not replace it.",
            file=sys.stderr,
        )
        return EXIT_JOURNAL_ERROR

    print(
        f"PROVISIONED: created and verified the PAPER mutation journal at "
        f"{created}\n"
        f"  It was reopened WITHOUT creation authority and resumed cleanly, "
        f"so ordinary startup can now consume it.\n"
        f"  Do not run this command again: a second run will refuse.",
        file=sys.stderr,
    )
    return EXIT_OK


if __name__ == "__main__":  # pragma: no cover - exercised as a subprocess
    sys.exit(main())
