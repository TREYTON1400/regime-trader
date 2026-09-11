"""
mutation_journal_session.py

Create-or-resume selection for the mutation journal (audit F17, journal
session bootstrap).

WHAT THIS OWNS. Exactly one decision: for one explicit journal path, mode and
account identity, does this process obtain its append authority by RESUMING
an existing verified journal (F17-3c) or by CREATING a genuinely new one
(F17-3b)? It then owns the resulting writer's lifetime and reports, without
embellishment, which of the two happened.

THE INVARIANT.

    A call yields AT MOST ONE journal authority, or it refuses. `create()`
    becomes reachable only when a COMPLETED resume attempt reported
    `JournalNotFoundError` -- the journal file itself was absent -- AND the
    caller explicitly authorised creation. Every other outcome is a refusal
    that leaves existing bytes untouched, and nothing is retried
    automatically.

"At most one", not "exactly one": a refusal is a legitimate terminal
outcome. An invariant promising "exactly one" would licence the retry loop
this module deliberately does not have.

WHY THIS IS ITS OWN COMPONENT. The obvious implementation is

    try: resume(...)
    except <something>: create(...)

and the "something" is the whole safety property. With F17-3c's exception
family, EVERY broader handler silently converts evidence into a fresh-journal
attempt: `JournalIntegrityError`, `JournalEnvironmentError` and
`JournalTailDamageError` all SUBCLASS `JournalReplayError`, so catching the
base swallows a corrupt journal, another account's journal and a torn tail;
and the base itself is raised for symlinks, wrong ownership, hard links,
FIFOs, wrong file modes, permission failures and even a bad `mode` argument.
`except MutationJournalError` additionally swallows the directory descent's
refusals and a lock conflict.

`O_EXCL` means the resulting `create()` cannot overwrite the file, so the
visible symptom of getting this wrong is a confusing `JournalExistsError`
rather than data loss -- which is WORSE for review, because it looks like a
guard worked. That is why the tests observe whether `create` was ATTEMPTED,
not merely which exception surfaced.

A SESSION IS AUTHORITY, NOT PERMISSION. Holding a `JournalSession` means a
durable append authority exists and is exclusively held by this process. It
says nothing whatsoever about whether any broker order may be sent. A
replayed PREPARED is a reconciliation obligation under F17-3a's dual-reading
rule, and first-submit permission is F17-5's, carried as process-local
control flow rather than derived from stored state.

A MISSING JOURNAL DOES NOT PROVE A FIRST RUN. See `open_journal_session`.

WHAT THIS DOES NOT OWN. The broker -- nothing here contacts Alpaca. Record
semantics -- it does not import F17-3a's model, read a `JournalState` or
interpret a transition; it selects an authority. Configuration and the
environment -- it reads neither. Reconciliation and symbol locks. And it
never appends: the writer stays the one append authority, and this module
adds no wrapper for it.
"""
from __future__ import annotations

from enum import Enum
from typing import NamedTuple, Optional

from core.mutation_journal import (
    DEFAULT_JOURNAL_ROOT,
    JournalMode,
    MutationJournalError,
    MutationJournalWriter,
)
from core.mutation_journal_replay import (
    JournalNotFoundError,
    ReplayResult,
    resume_journal,
)

__all__ = [
    "JournalOrigin",
    "JournalSession",
    "open_journal_session",
]


# ---------------------------------------------------------------------------
# Origin
# ---------------------------------------------------------------------------

class JournalOrigin(Enum):
    """
    How this process obtained its journal authority.

    The VALUE is the stable token, matching every other enum in this layer
    (`JournalMode`, `IntentKind`, `JournalState`): if an origin is ever
    logged or stored, `.value` is what may be written, never `.name` and
    never `str(...)`.

    Exactly two members, and no third is coming. "Reused", "adopted" or
    "recovered" would all describe RESUMED, and a state whose meaning
    overlaps another is how a reader ends up trusting the wrong one.
    """

    #: A genuinely new journal was created: the file did not exist, and the
    #: caller explicitly authorised creating it.
    CREATED = "created"
    #: An existing journal was fully verified by F17-3c and adopted.
    RESUMED = "resumed"


# ---------------------------------------------------------------------------
# Session
# ---------------------------------------------------------------------------

class JournalSession(NamedTuple):
    """
    One journal authority and the truthful story of where it came from.

    THE METADATA IS FROZEN, THE WRITER IS NOT, and that split is correct
    rather than a compromise. How this session was obtained can never change
    -- it is a fact about a moment -- while the append position must. So the
    selection outcome is a `NamedTuple`, matching the repository's
    value-object idiom (`OrderIntent`, `QuantityRules`, `SpreadPolicy`,
    `ReplayResult`, `_RetryPlan`), and it holds a deliberately stateful
    writer.

    `replay` IS `None` FOR A CREATED JOURNAL, AND THAT IS THE HONEST SHAPE.
    A new journal has no history. Manufacturing an "empty" `ReplayResult`
    would be worse than it looks: `last_seq=1, next_seq=2, intents={}` is
    STRUCTURALLY accurate for a header-only file, so the object would pass
    every field check while asserting something that did not happen -- that
    bytes were read back and verified. `ReplayResult` means exactly "these
    stored bytes were validated", and nothing should be allowed to say that
    falsely. `origin` removes the ambiguity a bare `Optional` would leave:
    `None` here never means "an error", it means "there was nothing to
    replay".

    THE WRITER REMAINS THE APPEND AUTHORITY. No `append_prepared` or
    `append_transition` wrapper exists here. A second way to append would be
    a second place for sequence and poisoning rules to drift.
    """

    #: The one append authority. For RESUMED this is the exact writer
    #: F17-3c adopted, holding the same descriptor and the same unbroken
    #: `flock`; for CREATED it is the exact writer `create()` returned.
    writer: MutationJournalWriter
    #: How it was obtained.
    origin: JournalOrigin
    #: The verified replay, iff `origin is RESUMED`.
    replay: Optional[ReplayResult]

    # -- construction --------------------------------------------------

    @classmethod
    def created(cls, writer: MutationJournalWriter) -> "JournalSession":
        """Build the CREATED case, so `replay=None` cannot be forgotten."""
        return cls(writer=writer, origin=JournalOrigin.CREATED, replay=None)

    @classmethod
    def resumed(cls, writer: MutationJournalWriter,
                replay: ReplayResult) -> "JournalSession":
        """
        Build the RESUMED case, refusing a missing replay.

        A `NamedTuple` cannot forbid an inconsistent direct construction, so
        the pairing is validated where it is built and again in
        `validate()`. Both constructors exist so the ordinary path cannot
        produce a mismatch by omission.
        """
        if replay is None:
            raise MutationJournalError(
                "a RESUMED session requires the ReplayResult that "
                "resume_journal returned. Without it the session would claim "
                "an existing journal was adopted while carrying no evidence "
                "of what it contained."
            )
        return cls(writer=writer, origin=JournalOrigin.RESUMED, replay=replay)

    # -- validation ----------------------------------------------------

    def validate(self) -> "JournalSession":
        """
        Require `origin` and `replay` to agree, and return self.

        `NamedTuple` gives immutability but not a validating constructor, so
        a caller can still build `JournalSession(writer, CREATED, result)`
        directly. This is the check that such an object cannot pass silently
        -- `open_journal_session` runs it on every return, so the invariant
        holds for every session this module hands out.

        The two failures are named separately because they lie in opposite
        directions: CREATED-with-a-replay claims a replay that never ran,
        and RESUMED-without-one claims an adoption with no evidence.
        """
        if not isinstance(self.origin, JournalOrigin):
            raise MutationJournalError(
                f"origin must be a JournalOrigin member, got {self.origin!r}."
            )
        if self.origin is JournalOrigin.CREATED and self.replay is not None:
            raise MutationJournalError(
                "a CREATED session must carry replay=None. A new journal has "
                "no history, and a ReplayResult means bytes were read back "
                "and verified -- which did not happen here."
            )
        if self.origin is JournalOrigin.RESUMED and self.replay is None:
            raise MutationJournalError(
                "a RESUMED session must carry the ReplayResult that "
                "resume_journal returned; replay=None would claim an "
                "existing journal was adopted on no evidence."
            )
        if not isinstance(self.writer, MutationJournalWriter):
            raise MutationJournalError(
                f"writer must be a MutationJournalWriter, got "
                f"{type(self.writer).__name__}."
            )
        return self

    # -- lifetime ------------------------------------------------------

    def close(self) -> None:
        """
        Release the journal by closing its writer.

        ONE OWNERSHIP MODEL: the session owns the writer, and closing the
        session closes it. `session.writer.close()` stays reachable and is
        harmless, because F17-3b's `close()` is idempotent and takes the
        same lock as `append` -- so there is no double-close ambiguity to
        design around. `session.close()` is the documented route.

        The `replay` is not "closed". It is immutable data and stays
        readable afterwards, which is deliberate: what was found in the
        journal is still worth reading after the writer is done with it.
        """
        self.writer.close()

    def __enter__(self) -> "JournalSession":
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        # Closes on the exception path too. A journal left locked by a
        # process that raised is exactly the state that makes the NEXT
        # start refuse for the wrong reason.
        self.close()
        return False


# ---------------------------------------------------------------------------
# Selection
# ---------------------------------------------------------------------------

def open_journal_session(*, mode: JournalMode, account_id: str,
                         path: Optional[str] = None,
                         root: str = DEFAULT_JOURNAL_ROOT,
                         base: Optional[str] = None,
                         allow_create: bool = False) -> JournalSession:
    """
    Obtain this process's journal authority, or refuse.

    Resume an existing journal if one is there; create a new one ONLY when
    the file was absent and *allow_create* says so. Every other outcome
    propagates unchanged.

    A MISSING JOURNAL DOES NOT PROVE A FIRST RUN. Absence is equally
    consistent with:

      * a genuine first run;
      * a journal that existed and was deleted, restored over, or rotated
        away -- which the filesystem cannot distinguish from the first case,
        because a journal's sequence numbers are self-describing and a lost
        one leaves no trace (F17-3c's documented residual);
      * a mode whose journal has simply not been created yet, since paper
        and live resolve to SEPARATE default paths.

    So `allow_create` DEFAULTS TO FALSE and is caller authority, not an
    inference. This module does not decide whether creating a journal is
    operationally safe; it only refuses to decide that by itself. Production
    startup must supply that authority deliberately -- the repository
    already has the idiom for it, in `trading_halted.lock`'s
    operator-cleared halt and in the typed live-trading confirmation, and
    NOT in `_restore_snapshot`, which treats a missing OR corrupt snapshot
    as licence to start fresh. Advisory state may do that. Authority
    evidence may not.

    THE PAPER/LIVE CASE, CONCRETELY. With default paths a paper journal
    lives at `<root>/paper/journal.jsonl` and a live one at
    `<root>/live/journal.jsonl`. A LIVE process therefore sees
    `JournalNotFoundError` for its own path even though a healthy paper
    journal exists -- correct, since they are separate authorities, and
    exactly the moment when "absence means first run" would be most
    dangerous if left implicit. The paper journal's existence authorises
    nothing about the live one.

    WHAT IT REFUSES, AND CREATE IS NEVER REACHED FOR ANY OF THEM. A corrupt
    or empty journal, a wrong account or mode on the same file, a torn tail,
    a lock held by another writer, a wrong file mode or owner, a hard link,
    a symlink, a FIFO, a permission failure, an `EIO`, a journal replaced or
    removed after opening, and a bad `mode` argument. None is wrapped or
    re-typed: `JournalTailDamageError` in particular reaches the caller with
    its `damage` and `verified` attributes intact, since re-wrapping would
    either drop the evidence or force the caller to unpack two layers.

    A LOST CREATION RACE FAILS CLOSED. See below.

    NO FILESYSTEM PRE-CHECK. There is no `os.path.exists` here, and that is
    deliberate: a pre-check is a check-then-use race, and the authoritative
    answer is the one `os.open` gives under the descent F17-3b validated.

    Args:
        mode: PAPER or LIVE. Selects the default path and binds the header.
        account_id: Stable account identity, e.g.
            `AlpacaClient.account_identity()`. Passed through rather than
            pre-hashed: `create` and `resume_journal` both derive the
            fingerprint themselves, so accepting one here would either
            duplicate that derivation or let a caller supply a mismatched
            (mode, fingerprint) pair -- the binding F17-3c refuses to
            override.
        path: Override for the journal path.
        root: Runtime root for the default path.
        base: Ownership boundary; see `MutationJournalWriter.create`.
        allow_create: Caller authority to create a journal when, and only
            when, the file is absent. False by default.

    Returns:
        JournalSession: validated, with `origin` and `replay` in agreement.

    Raises:
        MutationJournalError: the one root that catches every refusal below.
        JournalNotFoundError: the journal is absent and *allow_create* is
            False. The only refusal that a caller holding first-run
            authority may reasonably act on.
        JournalExistsError: a journal appeared between the resume attempt
            and `create()`. ONE attempt is made and the loss is reported;
            nothing is deleted, resumed or retried.
        JournalIntegrityError / JournalEnvironmentError /
        JournalTailDamageError / JournalLockError: propagated from F17-3c
            unchanged.
        JournalDurabilityError: `create` reached the device and failed.
            Propagated; no cleanup and no second attempt.
        OSError: propagated for a genuine device-level failure.
    """
    try:
        resumed = resume_journal(mode=mode, account_id=account_id,
                                 path=path, root=root, base=base)
    except JournalNotFoundError:
        # THE ONLY HANDLER, AND ITS NARROWNESS IS THE SAFETY PROPERTY.
        # `except JournalReplayError` would also catch a corrupt journal,
        # another account's journal and a torn tail, because all three
        # subclass it; `except MutationJournalError` would additionally
        # catch a lock conflict and every path, ownership and permission
        # refusal; `except Exception` would catch a bug in this module.
        # Each of those turns evidence that a journal EXISTS into an attempt
        # to make a new one. Nothing here reads an exception message.
        if not allow_create:
            # Absence alone is not authority. Re-raised unchanged so a
            # caller that does hold first-run authority sees the same type
            # and the same path in the message.
            raise
        # Exactly once. No pre-check, no unlink, no truncate, no rename, no
        # loop, and no cleanup of anything another process may have put
        # here. If the file appeared in the meantime, `O_EXCL` refuses and
        # `JournalExistsError` reaches the caller -- losing that race is
        # positive evidence that another authority just came into
        # existence, and adopting its journal automatically would make this
        # process a silent second writer for a journal the first believes
        # it owns.
        writer = MutationJournalWriter.create(
            mode=mode, account_id=account_id, path=path, root=root, base=base)
        return JournalSession.created(writer).validate()
    else:
        # `else` rather than code after the block: anything after it would
        # also run on the create path, and the two authorities must stay
        # strictly disjoint.
        #
        # Taken VERBATIM. F17-3c already handed its own locked descriptor to
        # this writer with the lock never released, so nothing here clones
        # it, reopens the path, re-locks, or recomputes `next_seq` -- doing
        # any of those would reintroduce the check-then-use window that
        # design exists to close.
        return JournalSession.resumed(resumed.writer, resumed.result).validate()
