"""
mutation_journal.py

Durable writer for the mutation journal (audit F17-3b).

WHAT THIS OWNS. Turning the semantic records of F17-3a into bytes that
survive a power loss, under exclusive ownership. Physical framing, canonical
serialization, checksums, file and directory durability, process-local and
cross-process locking, sequence allocation, and a fail-closed lifecycle.

WHAT THIS DOES NOT OWN.

  * REPLAY AND VERIFICATION. Reading an existing journal, checking its
    checksums, proving its sequence has no gap, classifying tail damage and
    recovering the next sequence number are F17-3c's. Because none of that
    exists yet, this writer REFUSES any pre-existing journal -- see
    `JournalExistsError`. There is deliberately no partial replay here.
  * SUBMISSION. Nothing here contacts Alpaca, sends a `client_order_id`, or
    knows what an order is. It is not wired to any order path at F17-3b.
  * RECONCILIATION, SYMBOL LOCKS, B3a/B3b. None of it.

THE DURABILITY CLAIM, STATED EXACTLY. When `append_*` returns, the complete
physical line has been written to the journal fd and a DEVICE-LEVEL BARRIER
has completed successfully on it. On creation, the header's barrier and an
`os.fsync` of the containing DIRECTORY both completed before the writer
became usable, so the file's directory entry is durable and not only its
contents. The claim covers the journal file and its immediate directory. It
does NOT cover the parent chain above that directory, and it says nothing
about a network or sync-backed filesystem, where `fsync` semantics belong to
the mount rather than to this module.

WHY A "DEVICE-LEVEL BARRIER" AND NOT JUST fsync. On Darwin, `fsync()` does
not force the drive to flush its own write cache; `fcntl(fd, F_FULLFSYNC)`
does. Measured on the development machine: `fsync` 0.055 ms against
`F_FULLFSYNC` 6.9 ms -- a 126x gap, which is the signature of a real barrier
rather than a page-cache flush. Claiming durability from `fsync` alone on
this platform would be a stronger statement than the evidence supports, so
`_durability_barrier` uses `F_FULLFSYNC` on Darwin and `os.fsync` elsewhere,
and REFUSES to silently downgrade.

FAIL CLOSED, ALWAYS. Every failure raises; nothing here logs and continues.
That is the deliberate opposite of `Orchestrator._save_snapshot`, which
swallows exceptions into `logger.error` -- correct for telemetry, fatal for a
write-before-submit gate whose entire value is that a caller may treat a
successful return as a durability guarantee.
"""
from __future__ import annotations

import errno
import fcntl
import hashlib
import json
import os
import platform
import threading
from enum import Enum
from typing import Any, Mapping, Optional

from core.mutation_journal_record import (
    JOURNAL_SCHEMA,
    JournalMode,
    PreparedRecord,
    TransitionRecord,
    serialize_prepared,
    serialize_transition,
)
from core.order_intent import CLIENT_ORDER_ID_SCHEMA

__all__ = [
    "MutationJournalError",
    "JournalExistsError",
    "JournalDurabilityError",
    "JournalLockError",
    "JournalPoisonedError",
    "JournalMode",
    "WriterState",
    "FINGERPRINT_DOMAIN",
    "FINGERPRINT_HEX_LENGTH",
    "CHECKSUM_HEX_LENGTH",
    "MAX_RECORD_BYTES",
    "DEFAULT_JOURNAL_ROOT",
    "JOURNAL_DIR_MODE",
    "JOURNAL_FILE_MODE",
    "HEADER_SEQ",
    "FIRST_RECORD_SEQ",
    "account_fingerprint",
    "default_journal_path",
    "canonical_bytes",
    "payload_checksum",
    "frame_record",
    "resolve_paths",
    "MutationJournalWriter",
]


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------

class MutationJournalError(RuntimeError):
    """Base for every mutation-journal writer failure."""


class JournalExistsError(MutationJournalError):
    """
    A journal already exists at the target path and cannot be verified.

    F17-3b can create a journal but cannot READ one: verifying a header,
    checking checksums, proving the sequence has no gap and recovering the
    next sequence number are F17-3c's. Appending to an unverified journal
    would mean guessing the next sequence over real records, so it is
    refused.
    """


class JournalDurabilityError(MutationJournalError):
    """A durability barrier or a required fsync did not succeed."""


class JournalLockError(MutationJournalError):
    """Exclusive ownership of the journal could not be acquired."""


class JournalPoisonedError(MutationJournalError):
    """
    The writer is poisoned and refuses further appends.

    Raised after any failure where bytes may already have reached the file
    while durability stayed uncertain. Retrying such an append could add a
    second physical record for one sequence number, so the writer makes that
    impossible by construction rather than by convention.
    """


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

#: `JournalMode` IS IMPORTED, NOT DEFINED HERE, and is re-exported below.
#:
#: There used to be a second `JournalMode` in this module with the same two
#: members and the same wire values. The two classes were never equal and
#: never `isinstance` of one another, so a mode that crossed the layer
#: boundary was refused by `_require_member` with an error in which the type
#: NAME matched but the class did not -- about the least helpful diagnostic
#: available. Nothing broke only because the header serialises `mode.value`
#: and no writer has ever constructed a cancellation record; the first one
#: that did would have been handed the runtime's mode and refused.
#:
#: THE DIRECTION IS FORCED, not chosen. This module already imports the
#: record module, and the record module's `_FINGERPRINT_HEX_LENGTH` comment
#: records that importing back would create a cycle. So the record layer --
#: where wire semantics belong anyway -- owns the enum, and every existing
#: `from core.mutation_journal import JournalMode` keeps working unchanged
#: because the import binds the name here and `__all__` already lists it.


class WriterState(Enum):
    """Writer lifecycle. POISONED and CLOSED are both terminal for appends."""

    INITIALIZING = "initializing"
    READY = "ready"
    POISONED = "poisoned"
    CLOSED = "closed"


#: Domain separator for the account fingerprint. Present so the digest can
#: never collide with any other use of the same account id, and versioned so
#: a future change is a deliberate namespace change rather than a silent one.
FINGERPRINT_DOMAIN: str = "regime-trader/mutation-journal/v1"

#: 128 bits, far more than namespace separation needs and short enough to
#: read in a header.
FINGERPRINT_HEX_LENGTH: int = 32

#: Same length, same reasoning. This is CORRUPTION DETECTION, not
#: authentication: no adversarial guarantee is claimed.
CHECKSUM_HEX_LENGTH: int = 32

#: Ceiling on one complete physical line, envelope and newline included.
#:
#: A DEFENSIVE IMPLEMENTATION CEILING, and PROVISIONAL. It is NOT
#: broker-derived, NOT a trading or risk threshold, and NOT ratified project
#: policy -- there is no prior authority for it in `config/settings.yaml` or
#: `docs/`. It exists because JSONL append atomicity is not guaranteed for
#: arbitrarily large records, so a bounded line is likelier to land whole.
#: MEASURED COMPLETE PHYSICAL LINES, envelope and newline included, which is
#: exactly what this ceiling bounds: header 200 bytes, a PREPARED line 430,
#: and a transition line with both diagnostic text fields at their maximum
#: 820. (An earlier revision of this comment quoted 404/774 -- those were
#: canonical PAYLOAD sizes, not framed lines, so they measured something
#: else.) 4096 leaves roughly 5x headroom over the worst case and stays
#: within one page. An over-long record is REFUSED, never truncated.
MAX_RECORD_BYTES: int = 4096

#: Runtime root. Deliberately NOT a `settings.yaml` key at F17-3b: no caller
#: exists to configure it, and promoting it to a tunable before then would
#: imply an operator has grounds to move it.
DEFAULT_JOURNAL_ROOT: str = "state/mutation-journal"

JOURNAL_DIR_MODE: int = 0o700
JOURNAL_FILE_MODE: int = 0o600

#: The header occupies the first sequence number so that every physical line
#: participates in the same journal-wide counter; a header outside the
#: sequence would leave the first line outside F17-3c's gap detection.
HEADER_SEQ: int = 1
FIRST_RECORD_SEQ: int = 2

_CANONICAL_JSON = {
    "sort_keys": True,
    "separators": (",", ":"),
    "ensure_ascii": True,
    "allow_nan": False,
}


# ---------------------------------------------------------------------------
# Pure helpers
# ---------------------------------------------------------------------------

def account_fingerprint(mode: JournalMode, account_id: str) -> str:
    """
    Derive the journal's account fingerprint.

    `sha256(domain | mode | account_id)`, first `FINGERPRINT_HEX_LENGTH`
    lowercase hex characters.

    NAMESPACE SEPARATION, NOT PASSWORD HASHING. No secret is involved and
    none is claimed: the fingerprint exists so a journal cannot be opened
    against a different account, and so the raw account id never has to be
    persisted. There is deliberately NO SALT -- a random one would change
    across restarts and destroy the only property that matters, and a fixed
    one would merely be a longer domain separator.

    `mode` is inside the hashed input, so the same account under paper and
    live cannot produce the same fingerprint.

    Python's builtin `hash()` is never used: it is randomised per process by
    PYTHONHASHSEED and would differ across restarts.

    Raises:
        MutationJournalError: mode or account id is missing or malformed.
    """
    if not isinstance(mode, JournalMode):
        raise MutationJournalError(
            f"mode must be a JournalMode member, got {mode!r} of type "
            f"{type(mode).__name__}."
        )
    if not isinstance(account_id, str) or not account_id.strip():
        raise MutationJournalError(
            "account identity is required to fingerprint a journal, got "
            f"{account_id!r}. This is fatal in PAPER as well as LIVE: paper "
            "must exercise the same environment binding live depends on, or "
            "the control that matters most in live would be the one never "
            "tested."
        )
    material = f"{FINGERPRINT_DOMAIN}|{mode.value}|{account_id}".encode("utf-8")
    return hashlib.sha256(material).hexdigest()[:FINGERPRINT_HEX_LENGTH]


def default_journal_path(mode: JournalMode,
                         root: str = DEFAULT_JOURNAL_ROOT) -> str:
    """
    Default journal path for *mode*.

    `state/mutation-journal/<mode>/journal.jsonl`. Paper and live are
    separated by PATH as well as by header, so a mode switch cannot even
    open the wrong file.

    NEITHER THE ACCOUNT ID NOR ITS FINGERPRINT APPEARS IN THE PATH. A
    filename is quoted in logs, screenshots and support threads; an account
    correlator does not belong there, and an unpredictable name would make
    the file hard for an operator to find. The header check is the one that
    matters, and it happens before any append.
    """
    if not isinstance(mode, JournalMode):
        raise MutationJournalError(
            f"mode must be a JournalMode member, got {mode!r}."
        )
    return os.path.join(root, mode.value, "journal.jsonl")


def canonical_bytes(payload: Mapping[str, Any]) -> bytes:
    """
    Canonical, deterministic bytes for one JSON object.

    Sorted keys and tight separators make the encoding a function of the
    VALUE rather than of insertion order, which is what lets F17-3c
    reproduce a checksum byte for byte. `ensure_ascii=True` keeps the line
    pure ASCII, so no multi-byte sequence can appear and byte length equals
    character length. `allow_nan=False` makes a NaN or infinity a raise
    rather than the non-standard `NaN`/`Infinity` tokens a strict parser
    rejects.

    Encoded as ASCII rather than UTF-8 deliberately: with
    `ensure_ascii=True` the two are identical, and asserting ASCII turns a
    future canonicalization regression into an immediate error instead of a
    silent change in byte length.
    """
    return json.dumps(payload, **_CANONICAL_JSON).encode("ascii")


def payload_checksum(payload: Mapping[str, Any]) -> str:
    """
    Checksum over the canonical bytes of the SEMANTIC PAYLOAD ONLY.

    Computed BEFORE the envelope exists, so the digest never covers itself.
    F17-3c reproduces it by re-canonicalising the envelope's `payload` --
    deterministic because `sort_keys` makes key order irrelevant to the
    round trip.
    """
    return hashlib.sha256(
        canonical_bytes(payload)).hexdigest()[:CHECKSUM_HEX_LENGTH]


def frame_record(payload: Mapping[str, Any]) -> bytes:
    """
    Frame one semantic payload as a complete physical line.

    `{"checksum": ..., "payload": {...}}` canonicalised the same way, plus a
    trailing newline. A literal newline cannot appear inside the line
    because `json.dumps` escapes it, so exactly one record occupies exactly
    one physical line.

    Raises:
        MutationJournalError: the framed line exceeds `MAX_RECORD_BYTES`.
    """
    line = canonical_bytes({
        "checksum": payload_checksum(payload),
        "payload": payload,
    }) + b"\n"
    if len(line) > MAX_RECORD_BYTES:
        raise MutationJournalError(
            f"physical record is {len(line)} bytes, over the "
            f"{MAX_RECORD_BYTES}-byte ceiling. It is REFUSED rather than "
            f"truncated: a truncated line is a corrupt line, and the caller "
            f"should decide what to shorten."
        )
    return line


def _durability_barrier(fd: int) -> None:
    """
    Force *fd*'s written bytes to durable media.

    On Darwin this is `fcntl(fd, F_FULLFSYNC)`, because `fsync()` there does
    not force the drive to flush its own write cache. Elsewhere it is
    `os.fsync(fd)`, which does issue a barrier on the platforms this runs
    on.

    NO SILENT DOWNGRADE. If Darwin unexpectedly lacks `F_FULLFSYNC`, this
    raises rather than falling back to `os.fsync` while the module's
    docstring claims the stronger guarantee.

    Raises:
        JournalDurabilityError: the barrier did not complete.
    """
    if platform.system() == "Darwin":
        full_fsync = getattr(fcntl, "F_FULLFSYNC", None)
        if full_fsync is None:
            raise JournalDurabilityError(
                "running on Darwin but fcntl.F_FULLFSYNC is unavailable, so "
                "no device-level barrier can be issued. Refusing rather "
                "than downgrading to os.fsync, which on this platform does "
                "not flush the drive's own write cache."
            )
        try:
            fcntl.fcntl(fd, full_fsync)
        except OSError as exc:
            raise JournalDurabilityError(
                f"F_FULLFSYNC failed on the journal: {exc}"
            ) from exc
        return
    try:
        os.fsync(fd)
    except OSError as exc:
        raise JournalDurabilityError(
            f"fsync failed on the journal: {exc}"
        ) from exc


def _fsync_directory_fd(dir_fd: int, path: str) -> None:
    """
    Make a directory ENTRY durable, given an already-open directory fd.

    Without this a power loss can leave a journal whose contents were
    flushed but whose name never existed.

    Takes an FD rather than a path deliberately: the caller has already
    validated this directory by descending into it without following any
    symlink, and reopening by path would reintroduce the substitution window
    that descent exists to close. *path* is carried for the message only.

    Raises:
        JournalDurabilityError: the fsync did not succeed.
    """
    try:
        os.fsync(dir_fd)
    except OSError as exc:
        raise JournalDurabilityError(
            f"fsync failed on the journal directory {path!r}: {exc}"
        ) from exc


def resolve_paths(*, mode: JournalMode, path: Optional[str],
                  root: str, base: Optional[str]):
    """
    Resolve a journal path into its ownership boundary and owned components.

    Shared by creation and by F17-3c's verified reopen so both agree on which
    components are writer-owned. A second copy of this arithmetic is exactly
    how a reopen path would end up policing a different set of directories
    than creation did.

    Returns:
        (journal_path, directory, filename, base, components)

    Raises:
        MutationJournalError: the path names no file, or escapes *base*.
    """
    journal_path = path if path is not None else default_journal_path(
        mode, root)
    directory = os.path.dirname(journal_path) or os.path.curdir
    filename = os.path.basename(journal_path)
    if not filename:
        raise MutationJournalError(
            f"journal path {journal_path!r} names no file."
        )

    if base is None:
        base = (os.path.curdir if path is None
                else (os.path.dirname(directory) or os.path.curdir))

    relative = os.path.relpath(directory, base)
    components = [p for p in relative.split(os.sep)
                  if p and p != os.path.curdir]
    if os.path.pardir in components or os.path.isabs(relative):
        raise MutationJournalError(
            f"journal directory {directory!r} does not lie beneath its "
            f"ownership base {base!r}. Refusing: a path that escapes the "
            f"base would police, or create, directories this component "
            f"does not own."
        )
    return journal_path, directory, filename, base, components


# ---------------------------------------------------------------------------
# Writer
# ---------------------------------------------------------------------------

class MutationJournalWriter:
    """
    Exclusive, durable, append-only writer for ONE new journal.

    CREATES ONLY. A pre-existing journal -- empty or not -- is refused,
    because verifying one is F17-3c's job and guessing its next sequence
    number over real records is exactly the half-safe reopen path the design
    review rejected.

    OWNERSHIP IS TWO LOCKS, NOT ONE. A `threading.Lock` covers the whole
    append critical section, because two order-submitting threads are
    confirmed in this application -- `_on_bar` runs on the equity
    bar-stream thread and `_on_crypto_bar` on the crypto one, and both reach
    order submission. A `flock(LOCK_EX | LOCK_NB)` held for the object's
    lifetime covers other processes, non-blocking so a stuck holder fails
    fast instead of parking the order path.

    Construct via `create`. The constructor is not the public entry point.
    """

    def __init__(self, *, path: str, mode: JournalMode, fingerprint: str,
                 fd: int, next_seq: int) -> None:
        self._path = path
        self._mode = mode
        self._fingerprint = fingerprint
        self._fd: Optional[int] = fd
        self._next_seq = next_seq
        self._lock = threading.Lock()
        self._state = WriterState.READY

    # -- introspection -------------------------------------------------

    @property
    def path(self) -> str:
        return self._path

    @property
    def mode(self) -> JournalMode:
        return self._mode

    @property
    def fingerprint(self) -> str:
        return self._fingerprint

    @property
    def state(self) -> WriterState:
        return self._state

    @property
    def next_seq(self) -> int:
        return self._next_seq

    # -- construction --------------------------------------------------

    @classmethod
    def create(cls, *, mode: JournalMode, account_id: str,
               path: Optional[str] = None,
               root: str = DEFAULT_JOURNAL_ROOT,
               base: Optional[str] = None) -> "MutationJournalWriter":
        """
        Create a NEW journal and return a READY writer.

        Sequence, in this order, because each step depends on the previous
        one being durable: create the directory tree at 0o700, create the
        file exclusively at 0o600 with symlinks refused, take the exclusive
        lock, write the header, barrier the file, fsync the DIRECTORY, and
        only then become READY. A writer that never reached READY has
        written nothing a caller may rely on.

        Args:
            mode: PAPER or LIVE. Semantic input; never inferred from a path.
            account_id: Stable account identity, e.g.
                `AlpacaClient.account_identity()`. Required in paper as well
                as live.
            path: Override for the journal path. Defaults to
                `default_journal_path(mode, root)`.
            root: Runtime root for the default path.
            base: OWNERSHIP BOUNDARY. Every directory component BELOW this is
                writer-owned: created if absent, required to be a real
                directory rather than a symlink, and required to be 0o700.
                *base* itself is opened as given and never inspected or
                chmod'ed, so arbitrary ancestors are not policed.

                Defaults to the current directory when the default layout is
                used, which makes `state/`, `mutation-journal/` and the mode
                directory all writer-owned. With an explicit *path* it
                defaults to that path's grandparent, i.e. only the journal's
                own directory is owned; a caller wanting more components
                policed passes *base* explicitly.

        Raises:
            MutationJournalError: inputs are invalid, or an owned component
                is a symlink, not a directory, or has an unexpected mode.
            JournalExistsError: anything already exists at the path.
            JournalLockError: another writer owns the journal.
            JournalDurabilityError: a barrier or fsync failed.
        """
        if not isinstance(mode, JournalMode):
            raise MutationJournalError(
                f"mode must be a JournalMode member, got {mode!r}."
            )
        # Derived, never accepted from a caller, so the header's mode and
        # fingerprint cannot disagree with each other by construction.
        fingerprint = account_fingerprint(mode, account_id)

        journal_path, directory, filename, base, components = resolve_paths(
            mode=mode, path=path, root=root, base=base)

        dir_fd = cls._descend_owned(base, components)
        try:
            fd = cls._create_file(dir_fd, filename, journal_path)
        except BaseException:
            os.close(dir_fd)
            raise

        try:
            cls._acquire_lock(fd, journal_path)
            header = {
                "journal_schema": JOURNAL_SCHEMA,
                "id_schema": CLIENT_ORDER_ID_SCHEMA,
                "record_type": "header",
                "mode": mode.value,
                "account_fingerprint": fingerprint,
                "seq": HEADER_SEQ,
            }
            line = frame_record(header)
            cls._write_all(fd, line)
            _durability_barrier(fd)
            # Fsync the ALREADY-VALIDATED directory fd rather than reopening
            # the path, so the entry made durable is provably the one the
            # journal was created in.
            _fsync_directory_fd(dir_fd, directory)
        except BaseException:
            # Nothing may claim to be READY, and the fd must not leak. The
            # file may exist with a partial header; a later open will refuse
            # it, which is the correct outcome.
            try:
                os.close(fd)
            except OSError:
                pass
            raise
        finally:
            try:
                os.close(dir_fd)
            except OSError:
                pass

        return cls(path=journal_path, mode=mode, fingerprint=fingerprint,
                   fd=fd, next_seq=FIRST_RECORD_SEQ)

    @classmethod
    def _adopt(cls, *, path: str, mode: JournalMode, fingerprint: str,
               fd: int, next_seq: int) -> "MutationJournalWriter":
        """
        INTERNAL. Adopt a journal fd that F17-3c has already verified.

        PRECONDITIONS THE CALLER MUST HAVE ESTABLISHED, and which this method
        deliberately does NOT re-check, because re-checking would mean
        re-resolving state the caller proved under a lock this method cannot
        see:

          * *fd* is open on the journal, obtained through the same owned
            directory descent `create` uses;
          * an exclusive `flock` is HELD ON *fd* and has been held
            continuously since before the first byte was read, so nothing
            could have written between verification and adoption;
          * the whole file has been replayed and verified;
          * *next_seq* is the verified last sequence plus one.

        Underscore-prefixed and absent from `__all__` on purpose: `create`
        must not become create-or-reopen, and no public caller may supply a
        sequence number. F17-3c's `resume_journal` is the only intended
        caller.
        """
        if not isinstance(mode, JournalMode):
            raise MutationJournalError(
                f"mode must be a JournalMode member, got {mode!r}."
            )
        if not isinstance(next_seq, int) or isinstance(next_seq, bool) \
                or next_seq < FIRST_RECORD_SEQ:
            raise MutationJournalError(
                f"next_seq must be an int >= {FIRST_RECORD_SEQ}, got "
                f"{next_seq!r}."
            )
        return cls(path=path, mode=mode, fingerprint=fingerprint, fd=fd,
                   next_seq=next_seq)

    # -- directory / file safety ---------------------------------------

    @staticmethod
    def _descend_owned(base: str, components: "list") -> int:
        """
        Open the journal directory by descending *components* beneath *base*,
        creating each as needed, NEVER following a symlink.

        WHY openat-STYLE DESCENT AND NOT PATH CHECKS. `O_NOFOLLOW` protects
        only the FINAL component of a path, and `os.makedirs` follows links,
        so an `os.path.islink` check on the journal directory left every
        PARENT unprotected. Review demonstrated the consequence: with
        `state` a symlink, the journal was created inside the link target
        with no refusal at all. Adding more `islink` checks would not fix it
        either -- each would be a check-then-use against a path that can be
        replaced before the following `makedirs`/`open`.

        Descending by DIRECTORY FILE DESCRIPTOR removes the race rather than
        narrowing it. Each component is opened relative to its parent's fd
        with `O_DIRECTORY | O_NOFOLLOW`, so the kernel resolves one name at a
        time and refuses a symlink at every level; a component swapped after
        validation cannot affect the fd already held.

        ONLY WRITER-OWNED COMPONENTS ARE POLICED. *base* is the ownership
        boundary and is opened as-is -- arbitrary ancestors like `/`,
        `Users`, or a home directory are never inspected or chmod'ed. That
        matters concretely on macOS, where `/tmp` is itself a symlink.

        Returns:
            int: fd of the journal directory. The caller owns closing it.
        """
        try:
            dir_fd = os.open(base, os.O_RDONLY | os.O_DIRECTORY)
        except OSError as exc:
            raise MutationJournalError(
                f"could not open journal base directory {base!r}: {exc}"
            ) from exc

        try:
            for name in components:
                try:
                    os.mkdir(name, JOURNAL_DIR_MODE, dir_fd=dir_fd)
                    created = True
                except FileExistsError:
                    created = False
                except OSError as exc:
                    raise MutationJournalError(
                        f"could not create journal directory component "
                        f"{name!r} under {base!r}: {exc}"
                    ) from exc

                try:
                    child = os.open(
                        name,
                        os.O_RDONLY | os.O_DIRECTORY
                        | getattr(os, "O_NOFOLLOW", 0)
                        | getattr(os, "O_CLOEXEC", 0),
                        dir_fd=dir_fd,
                    )
                except OSError as exc:
                    # ELOOP and ENOTDIR are BOTH the O_NOFOLLOW refusal here,
                    # and which one arrives is a platform detail: on Darwin,
                    # opening a symlink-to-directory with
                    # O_DIRECTORY | O_NOFOLLOW reports ENOTDIR rather than
                    # ELOOP. They are reported together so the message names
                    # the cause an operator will actually be looking for.
                    if exc.errno in (errno.ELOOP, errno.ENOTDIR,
                                     errno.EMLINK):
                        raise MutationJournalError(
                            f"journal directory component {name!r} under "
                            f"{base!r} is a SYMLINK or not a directory. "
                            f"Refusing: a link could silently redirect "
                            f"trading intent to another location."
                        ) from exc
                    raise MutationJournalError(
                        f"could not open journal directory component "
                        f"{name!r} under {base!r}: {exc}"
                    ) from exc

                os.close(dir_fd)
                dir_fd = child

                actual = os.fstat(dir_fd).st_mode & 0o777
                if created:
                    # We made it, so mkdir's umask-masked mode is ours to fix.
                    if actual != JOURNAL_DIR_MODE:
                        os.fchmod(dir_fd, JOURNAL_DIR_MODE)
                else:
                    if actual != JOURNAL_DIR_MODE:
                        raise MutationJournalError(
                            f"journal directory component {name!r} has mode "
                            f"{actual:#o}, expected {JOURNAL_DIR_MODE:#o}. "
                            f"Refusing rather than changing permissions on a "
                            f"directory this component did not create."
                        )
                    # OWNERSHIP, checked only on a directory we did NOT
                    # create. F17-3c is the first component to ADOPT
                    # existing authority -- a journal under a directory
                    # owned by another user is not evidence about this
                    # account's trading. Never chown'ed, only refused.
                    owner = os.fstat(dir_fd).st_uid
                    if owner != os.getuid():
                        raise MutationJournalError(
                            f"journal directory component {name!r} is owned "
                            f"by uid {owner}, not {os.getuid()}. Refusing: a "
                            f"directory owned by another user cannot be "
                            f"trusted to hold this account's journal."
                        )
            return dir_fd
        except BaseException:
            os.close(dir_fd)
            raise

    @staticmethod
    def _create_file(dir_fd: int, filename: str, journal_path: str) -> int:
        """
        Create the journal file exclusively inside *dir_fd*, or refuse.

        Opened RELATIVE TO THE VALIDATED DIRECTORY FD rather than by full
        path, so the directory that was checked is provably the directory
        written into -- no component can be substituted in between.

        `O_EXCL` means two creators cannot both believe they created it, and
        it is what turns "a journal already exists" into a refusal rather
        than an append. `O_NOFOLLOW` refuses a symlink at the final
        component; `O_CLOEXEC` stops the fd -- and its lock -- leaking into
        a subprocess. `fchmod` on the fd is immune to umask.
        """
        flags = (os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_APPEND
                 | getattr(os, "O_NOFOLLOW", 0)
                 | getattr(os, "O_CLOEXEC", 0))
        try:
            fd = os.open(filename, flags, JOURNAL_FILE_MODE, dir_fd=dir_fd)
        except OSError as exc:
            if exc.errno == errno.EEXIST:
                raise JournalExistsError(
                    f"a journal already exists at {journal_path!r}. F17-3b "
                    f"can create a journal but cannot verify one: checking "
                    f"its header, checksums and sequence integrity, and "
                    f"recovering its next sequence number, are F17-3c's. "
                    f"Appending without that verification would mean "
                    f"guessing the next sequence over real records, so this "
                    f"is refused. VERIFIED REOPEN REQUIRES F17-3c."
                ) from exc
            if exc.errno == errno.ELOOP:
                raise MutationJournalError(
                    f"journal path {journal_path!r} is a symlink. Refusing: "
                    f"a link could silently redirect trading intent."
                ) from exc
            if exc.errno == errno.EISDIR:
                raise MutationJournalError(
                    f"journal path {journal_path!r} is a directory."
                ) from exc
            raise MutationJournalError(
                f"could not create journal {journal_path!r}: {exc}"
            ) from exc

        try:
            os.fchmod(fd, JOURNAL_FILE_MODE)
            actual = os.fstat(fd).st_mode & 0o777
            if actual != JOURNAL_FILE_MODE:
                raise MutationJournalError(
                    f"journal {journal_path!r} has mode {actual:#o}, "
                    f"expected {JOURNAL_FILE_MODE:#o}."
                )
        except BaseException:
            os.close(fd)
            raise
        return fd

    @staticmethod
    def _acquire_lock(fd: int, journal_path: str) -> None:
        """
        Take exclusive, non-blocking ownership of the journal.

        NON-BLOCKING ON PURPOSE. Waiting for another holder would park the
        order path for an unbounded time, which is its own hazard; failing
        immediately names the problem while the operator can still act.
        """
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise JournalLockError(
                f"another writer already owns the journal at "
                f"{journal_path!r} ({exc}). Refusing immediately rather "
                f"than waiting: two writers would interleave sequence "
                f"numbers and could interleave bytes within a record."
            ) from exc

    # -- writing --------------------------------------------------------

    @staticmethod
    def _write_all(fd: int, data: bytes) -> None:
        """
        Write every byte of *data*, handling legal short writes.

        `os.write` may legally write fewer bytes than requested, so the loop
        is required rather than defensive. A write that returns 0 makes no
        progress and would loop forever, so it is treated as an ambiguous
        failure -- bytes may already be on disk.
        """
        view = memoryview(data)
        written = 0
        while written < len(data):
            try:
                count = os.write(fd, view[written:])
            except OSError as exc:
                raise JournalDurabilityError(
                    f"write failed after {written} of {len(data)} bytes: "
                    f"{exc}. The record may be partially on disk."
                ) from exc
            if count <= 0:
                raise JournalDurabilityError(
                    f"write made no progress after {written} of "
                    f"{len(data)} bytes. The record may be partially on "
                    f"disk."
                )
            written += count

    def _poison(self) -> None:
        self._state = WriterState.POISONED

    def _require_ready(self) -> None:
        if self._state is WriterState.POISONED:
            raise JournalPoisonedError(
                f"journal writer for {self._path!r} is POISONED after an "
                f"ambiguous durability failure and refuses further appends. "
                f"Bytes may already be on disk, so retrying could add a "
                f"second physical record for one sequence number. Only "
                f"close and a VERIFIED reopen (F17-3c) can clear this."
            )
        if self._state is WriterState.CLOSED:
            raise MutationJournalError(
                f"journal writer for {self._path!r} is closed."
            )
        if self._state is not WriterState.READY:
            raise MutationJournalError(
                f"journal writer for {self._path!r} is not ready "
                f"({self._state.value})."
            )

    def _append_payload(self, payload: Mapping[str, Any], seq: int) -> None:
        """
        Append one framed payload under the lock.

        THE WHOLE CRITICAL SECTION IS ONE LOCK. Sequence validation,
        framing, the size check, the write and the barrier are inseparable:
        releasing between any two of them would let a second thread take a
        sequence number that has not been written, or write bytes between
        another thread's write and its barrier.

        Failures BEFORE any byte is written -- sequence mismatch, size
        bound, serialization -- leave the journal untouched and the writer
        usable. Failures at or after the write poison it.
        """
        with self._lock:
            self._require_ready()

            if seq != self._next_seq:
                raise MutationJournalError(
                    f"record carries seq {seq}, but this journal's next "
                    f"sequence is {self._next_seq}. The record's own "
                    f"sequence is never silently rewritten: a mismatch "
                    f"means the caller's view of the journal has diverged."
                )

            line = frame_record(payload)          # may raise: nothing written

            fd = self._fd
            if fd is None:                      # closed between checks
                raise MutationJournalError(
                    f"journal writer for {self._path!r} has no open file."
                )
            try:
                self._write_all(fd, line)
            except BaseException:
                self._poison()
                raise
            try:
                _durability_barrier(fd)
            except BaseException:
                self._poison()
                raise

            # Only after durability succeeds.
            self._next_seq = seq + 1

    # -- public API -----------------------------------------------------

    def append_prepared(self, record: PreparedRecord) -> None:
        """
        Append one PREPARED record.

        Returns only when the line is durable. A raise means the caller must
        not treat the record as recorded.
        """
        self._append_payload(serialize_prepared(record), record.seq)

    def append_transition(self, record: TransitionRecord) -> None:
        """
        Append one transition record.

        Returns only when the line is durable.
        """
        self._append_payload(serialize_transition(record), record.seq)

    def close(self) -> None:
        """
        Release the lock and the fd. Idempotent.

        TAKES THE SAME LOCK `append` DOES, and this is not incidental. An
        earlier revision closed the fd without synchronising, which review
        demonstrated as a real race: an append could be mid-critical-section,
        holding this lock and about to write, when `close` set `_fd = None`
        and closed the descriptor underneath it. The observed symptom was
        `[Errno 9] Bad file descriptor` from the barrier; the unobserved and
        far worse outcome is that the descriptor NUMBER may be reused by any
        other `open()` in the process between `os.close` and the appending
        thread's `os.write`, sending journal bytes into an unrelated file.
        This process runs six threads and opens sockets continuously, so fd
        reuse is not exotic.

        ONE LOCK SERIALISES APPEND AND CLOSE. There is deliberately no
        second lifecycle lock: two locks would need an ordering, and the
        wrong order is a deadlock.

        A poisoned writer still closes -- closing is how a poisoned writer
        is retired -- but it stays POISONED rather than becoming CLOSED, and
        pre-F17-3c a reopen of the now non-empty journal will itself refuse.
        """
        with self._lock:
            fd, self._fd = self._fd, None
            if fd is not None:
                try:
                    fcntl.flock(fd, fcntl.LOCK_UN)
                except OSError:
                    pass
                try:
                    os.close(fd)
                except OSError:
                    pass
            if self._state is not WriterState.POISONED:
                self._state = WriterState.CLOSED

    def __enter__(self) -> "MutationJournalWriter":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()
