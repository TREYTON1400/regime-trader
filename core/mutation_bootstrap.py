"""
mutation_bootstrap.py

Turn an already-running PAPER client plus an already-existing journal into
exactly one `MutationRuntime`, or refuse.

WHAT THIS IS FOR. `MutationRuntime` composes the F17 safety stack around an
open `JournalSession` but deliberately cannot obtain one -- the pushed
tripwire model forbids it a journal factory, because a composition root able
to open its own session could open a different one from the process it
serves. Something has to bridge that gap at startup. This is that bridge,
and it is deliberately the narrowest possible one: it opens an EXISTING
journal, hands it over, and returns.

THE ONE THING IT WILL NOT DO. It never creates a journal. `allow_create` is
passed explicitly as `False` -- not omitted and left to the default -- so the
boundary is countable by the same AST census that pins provisioning as the
only `True`. A missing journal is a refusal here, never an inference that
this must be a first run, and there is no code path from this module to
`mutation_journal_provisioning`: no import, no call, no subprocess, no
fallback. Absence of durable state is not evidence that durable state never
existed.

PAPER ONLY, AND BEFORE ANY FILE IS TOUCHED. The mode gate is the first
statement, ahead of the account read and far ahead of the journal open,
because a live journal must not even be looked at in this phase. There is no
live provisioning, so a live journal cannot legitimately exist; if one is
present it was hand-made, and opening it would turn its mere existence into
authorization. Journal validity is not live authorization.

IT FORMS NO OPINION ABOUT REPLAY. `classify_replay_eligibility` is never
called here. `MutationRuntime` classifies the exact session it was given,
and a second classification in the caller would be a second policy free to
disagree after a state-model change. This function therefore returns the
runtime whether the verdict is SAFE_TO_MUTATE or RECONCILIATION_REQUIRED --
deciding what startup should DO about reconciliation is the wiring slice's
job, not this one's. Returning a reconciliation-blocked runtime is not an
endorsement: that runtime structurally has no authority and no lease
manager, so nothing can mutate through it.

OWNERSHIP IS THE OTHER HALF OF THE JOB. Until `MutationRuntime.__init__`
returns, the session belongs to this function; afterwards it belongs to the
runtime. The constructor deliberately does not tidy up after itself -- it
would be closing a resource its caller still owns -- so the cleanup is here,
and it catches `BaseException` rather than `Exception`. A `KeyboardInterrupt`
between the open and the handover would otherwise leak an exclusive `flock`
for the life of the process, and the next start would refuse for a reason
that has nothing to do with what actually happened.

UNWIRED BY DESIGN (this slice). Nothing in production calls this. It is
landed on its own so the refusals, the ordering and the ownership transfer
are settled and reviewed before any startup path depends on them.
"""
from __future__ import annotations

from typing import Any

from core.liquidation_boundary import issue_paper_liquidation_adapter
from core.mutation_journal import JournalMode, default_journal_path
from core.mutation_journal_session import (
    JournalOrigin,
    open_journal_session,
)
from core.mutation_runtime import MutationRuntime

__all__ = [
    "MutationBootstrapError",
    "bootstrap_mutation_runtime",
]


class MutationBootstrapError(RuntimeError):
    """
    A refusal this module made itself. Nothing was created or modified.

    NARROW ON PURPOSE. Every failure that came from the journal layer --
    absent, corrupt, torn, foreign, locked, undurable -- propagates as
    ITSELF, unwrapped. Re-typing those would drop evidence
    (`JournalTailDamageError` carries `damage` and `verified`) and force a
    caller to unpack two layers to learn what `MutationJournalError` already
    says plainly. This type is reserved for the two refusals the journal
    layer cannot make on our behalf: a live client, and a session whose
    origin is not the one `allow_create=False` can produce.
    """


def bootstrap_mutation_runtime(*, client: Any) -> MutationRuntime:
    """
    Compose this process's mutation runtime over its existing PAPER journal.

    THE ORDER IS THE SAFETY PROPERTY:

        resolved mode -> account identity -> resolve path (diagnostic)
                      -> open EXISTING journal -> require RESUMED
                      -> MutationRuntime, or close and re-raise

    Live dies first, before an account is read and before a path exists. The
    account identity is read next because a journal cannot be opened without
    it and a failure there must not become a reason to create one. The open
    comes last of the fallible steps, so by the time any byte is touched
    every cheap refusal has already had its chance.

    IT TAKES THE CLIENT AND NOTHING ELSE. No `JournalMode`, no `account_id`,
    no `allow_create`, no replay verdict, no authority, no path. Each of
    those would let a caller state a fact this function is supposed to
    derive from a trusted primitive -- and the one that matters most,
    "is this paper?", is exactly the question a caller most wants to answer
    for itself. `client.is_paper` and `client.account_identity()` are the
    only two things asked of the client, and no broker mutation is reachable
    through either.

    THE PATH COMES FROM THE SHARED RESOLVER, and this function adds no path
    policy of its own: the open uses `open_journal_session`'s own defaults,
    which are the defaults provisioning's CLI also uses, so the file
    provisioning created is the file this opens. `default_journal_path` is
    called ONLY to name that file in the refusal below; it decides nothing.

    Args:
        client: An already-constructed `AlpacaClient` whose `__init__`
            completed -- so its trading mode is resolved and its health
            check has established an account identity. Not constructed here,
            and never asked for anything but those two facts. Typed `Any`
            rather than `AlpacaClient` deliberately: this module needs no
            import of the broker class, and a narrower annotation would
            claim an exact-type requirement that nothing here enforces or
            needs.

    Returns:
        MutationRuntime: owning the resumed session. Returned for BOTH
        eligibilities -- a RECONCILIATION_REQUIRED runtime has no authority
        and no lease manager, so it grants nothing, and what startup should
        do about it is the caller's decision rather than this function's.

    Raises:
        MutationBootstrapError: the client did not resolve to PAPER, or the
            reopened session carried an origin `allow_create=False` cannot
            produce. Nothing was created.
        RuntimeError: propagated from `client.is_paper` or
            `client.account_identity()` when the client never finished
            resolving one. No journal is opened.
        MutationJournalError: propagated UNCHANGED from the journal layer --
            `JournalNotFoundError` (absent: provision it explicitly),
            `JournalEnvironmentError` (another account or mode),
            `JournalIntegrityError`, `JournalTailDamageError`,
            `JournalLockError`, `JournalDurabilityError`. Nothing is
            created, truncated, replaced, rotated or retried.
    """
    # 1. LIVE DIES FIRST -- before an account read, before a path exists,
    #    and far before any journal is opened. `is True` rather than a
    #    truthiness test because the accessor guarantees an exact bool and a
    #    structural gate should insist on one; it raises rather than
    #    defaulting if the client never resolved a mode, and that RuntimeError
    #    is deliberately left to propagate.
    if client.is_paper is not True:
        raise MutationBootstrapError(
            "refusing to bootstrap the mutation runtime: this client did "
            "not resolve to PAPER. Live trading is not authorised in this "
            "phase, and no live mutation journal may be opened -- there is "
            "no live provisioning, so a live journal cannot legitimately "
            "exist, and treating one's presence as permission would make "
            "journal existence an authorization mechanism. Nothing was "
            "opened."
        )

    # 2. The broker's own identity. Never supplied by a caller, never
    #    derived from the journal header, never invented. If the client
    #    cannot produce one it raises, and that is the reason NOT to open a
    #    journal rather than a problem to route around.
    account_id = client.account_identity()

    # 3. Diagnostics only. Resolved through the journal layer's own resolver
    #    so this module never spells a path fragment; the open below uses
    #    the same defaults rather than this value, so the two cannot drift.
    journal_path = default_journal_path(JournalMode.PAPER)

    # 4. THE EXISTING JOURNAL, AND ONLY AN EXISTING ONE. `allow_create` is
    #    stated rather than defaulted: a call that omits it is invisible to
    #    the AST census that pins provisioning as production's only creator,
    #    and this is the boundary that census exists to watch.
    #
    #    Every refusal the journal layer can make reaches the caller
    #    unchanged, and none of them is retried or routed around.
    session = open_journal_session(
        mode=JournalMode.PAPER,
        account_id=account_id,
        allow_create=False,
    )

    if session.origin is not JournalOrigin.RESUMED:
        # DEFENSIVE, AND TODAY A TAUTOLOGY. With `allow_create=False`,
        # `open_journal_session` re-raises `JournalNotFoundError` before it
        # can reach the branch that builds a CREATED session, so a returned
        # session is always RESUMED. The check costs three lines and would
        # catch a future change to that control flow the moment it happened
        # -- and the failure it guards against is a runtime composed over a
        # journal this process just made, which classifies SAFE_TO_MUTATE
        # over an empty history.
        session.close()
        raise MutationBootstrapError(
            f"refusing to bootstrap the mutation runtime: the journal at "
            f"{journal_path!r} reported origin {session.origin!r} rather "
            f"than RESUMED, which creation-free opening must not produce. "
            f"The journal was left untouched."
        )

    # 5. OWNERSHIP TRANSFERS ON SUCCESSFUL RETURN, NOT BEFORE. Until the
    #    constructor returns, the session is ours to clean up; afterwards it
    #    is the runtime's, and closing it here would release a lock the
    #    runtime still believes it holds.
    #
    #    `BaseException`, NOT `Exception`. A KeyboardInterrupt or SystemExit
    #    raised between the open above and the handover below would
    #    otherwise leave an exclusive `flock` held for the life of the
    #    process, and the next start would refuse with a lock conflict that
    #    describes nothing about what went wrong.
    try:
        # CIRCUIT-BREAKER L2-D2B. The ONE adapter, ISSUED -- not built --
        # from this exact client: only a genuine PAPER `AlpacaClient` earns
        # one, with its fingerprint derived from the client's own account
        # identity. Anything else (a test double included) gets None, and
        # the runtime then composes no liquidation boundary at all. The
        # runtime adopts it once, with no way to replace it. Nothing calls
        # the boundary.
        adapter = issue_paper_liquidation_adapter(client)
        runtime = MutationRuntime(session=session,
                                  liquidation_adapter=adapter)
    except BaseException:
        session.close()
        raise

    # NOTHING BELOW CLOSES THE SESSION. The runtime owns it now, and
    # `runtime.close()` is the one route that releases it.
    return runtime
