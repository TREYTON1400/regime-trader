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
from typing import Any, Dict, Mapping, NamedTuple, Optional, Tuple

from core.journal_identity import (
    FINGERPRINT_DOMAIN,
    FINGERPRINT_HEX_LENGTH,
    fingerprint_digest,
)
from core.mutation_journal_record import (
    CANCEL_LEGAL_TRANSITIONS,
    JOURNAL_SCHEMA,
    CancelJournalState,
    CancelPreparedRecord,
    CancelTransitionRecord,
    JournalMode,
    JournalState,
    EMPTY_RISK_BASELINES,
    LiquidationOutcomeRecord,
    LiquidationPreparedRecord,
    LiquidationRecoveryObservationRecord,
    EMPTY_SUBMISSION_DETERMINATIONS,
    EMPTY_SUBMISSION_OBSERVATIONS,
    JournalRecordError,
    OwnershipSource,
    PreparedRecord,
    RiskBaselineRecord,
    RiskTripAcceptedRecord,
    SubmissionDeterminationRecord,
    SubmissionDeterminationState,
    SubmissionObservationState,
    SubmissionRecoveryObservationRecord,
    TransitionRecord,
    apply_submission_determination,
    apply_liquidation_recovery,
    apply_submission_observation,
    broker_ownership_error,
    apply_risk_baseline,
    deserialize_prepared,
    deserialize_transition,
    liquidation_attempt_key_material,
    liquidation_outcome_error,
    liquidation_prepared_error,
    liquidation_recovery_error,
    risk_baseline_successor_error,
    risk_trip_successor_error,
    serialize_cancel_prepared,
    serialize_cancel_transition,
    serialize_liquidation_outcome,
    serialize_liquidation_prepared,
    serialize_liquidation_recovery,
    serialize_prepared,
    serialize_risk_baseline,
    serialize_risk_trip_accepted,
    risk_trip_key_material,
    liquidation_created_order_ids,
    liquidation_sweep_present,
    serialize_submission_determination,
    serialize_submission_observation,
    serialize_transition,
    submission_determination_error,
    submission_observation_error,
    EMPTY_D8_STATE,
    D8CancelPreparedRecord,
    D8CancelTransitionRecord,
    D8JournalState,
    D8OwnershipContext,
    D8PassClosedRecord,
    D8PassNotRunRecord,
    D8PassOpenedRecord,
    D8TargetAdmittedRecord,
    D8TargetSkipRecord,
    ProcessEpochOpenedRecord,
    apply_d8_record,
    d8_inventory,
    d8_record_error,
    serialize_d8_cancel_prepared,
    serialize_d8_cancel_transition,
    serialize_d8_pass_closed,
    serialize_d8_pass_not_run,
    serialize_d8_pass_opened,
    serialize_d8_target_admitted,
    serialize_d8_target_skip,
    serialize_process_epoch_opened,
)
from core.order_intent import CLIENT_ORDER_ID_SCHEMA

# R-W1 CE-3 (OD-4, B-SNAPSHOT): the pre-lock exact input snapshot.
import datetime as _rw1_datetime
import core.mutation_journal_record as _rw1_record_module
import core.order_intent as _rw1_intent_module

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
    "risk_trip_source_key",
    "require_risk_trip_key_matches",
    "liquidation_attempt_id",
    "require_liquidation_attempt_id_matches",
    "default_journal_path",
    "canonical_bytes",
    "payload_checksum",
    "frame_record",
    "SUBMISSION_PREPARED_DIGEST_DOMAIN",
    "submission_prepared_digest",
    "resolve_paths",
    "MutationJournalWriter",
]


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------

class MutationJournalError(RuntimeError):
    """Base for every mutation-journal writer failure."""


class D8SnapshotRefused(MutationJournalError):
    """
    PRIVATE (U-5; never in `__all__`, never persisted, never reported by
    name). The writer refused a D8 selection snapshot before reading
    anything. Raised BY THE WRITER, so every direct caller gets the same
    fail-closed refusal; it is a `MutationJournalError`, so a caller that
    only knows the journal family still refuses.

    `epoch_absent` distinguishes "this process never opened its epoch"
    (an in-memory outcome, never journal uncertainty) from "the writer is
    not READY" (`writer_state` names the state).
    """

    def __init__(self, message: str, *, epoch_absent: bool,
                 writer_state: str) -> None:
        super().__init__(message)
        self.epoch_absent = bool(epoch_absent)
        self.writer_state = writer_state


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
#: records that importing back would create a cycle. Since F12 S3 the enum
#: is DEFINED in the standard-library-only leaf `core.journal_identity` and
#: re-exported, as the same object, by the record module and by this one, so
#: broker-facing code can name a mode without reaching the journal layer.
#: Every existing `from core.mutation_journal import JournalMode` and
#: `from core.mutation_journal_record import JournalMode` keeps working
#: unchanged because each import binds the one class and `__all__` lists it.


class WriterState(Enum):
    """Writer lifecycle. POISONED and CLOSED are both terminal for appends."""

    INITIALIZING = "initializing"
    READY = "ready"
    #: R-W1. An append passed validation and may have changed bytes, but
    #: has not committed publication. Terminal for appends: entered
    #: BEFORE the first byte, so no post-write handler is needed to keep
    #: a failed append from leaving a usable writer. Left only by
    #: `_commit_locked` after publication. OD-2 (owner-approved): a
    #: failed armed append refuses EVERY later journal-backed append --
    #: including protective cancellation and liquidation -- until a
    #: verified restart and fresh replay. Nothing re-grants in process.
    ARMED = "armed"
    POISONED = "poisoned"
    CLOSED = "closed"


#: `FINGERPRINT_DOMAIN` ("regime-trader/mutation-journal/v1") and
#: `FINGERPRINT_HEX_LENGTH` (32) are imported from `core.journal_identity`,
#: which owns the single fingerprint derivation, and re-exported unchanged.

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
    # Validated above, unchanged; the digest itself has one home.
    return fingerprint_digest(mode, account_id)


def risk_trip_source_key(**facts: Any) -> str:
    """
    The deterministic source-trip key: SHA-256 of the canonical bytes of
    `risk_trip_key_material(**facts)`. Same facts, same key, in any
    process; no `hash()`, no randomness, no `trip_seq`.
    """
    return hashlib.sha256(canonical_bytes(
        risk_trip_key_material(**facts))).hexdigest()


def require_risk_trip_key_matches(record: RiskTripAcceptedRecord) -> None:
    """Raise unless *record*'s key is the digest of its own trip facts."""
    expected = risk_trip_source_key(
        account_fingerprint=record.account_fingerprint, mode=record.mode,
        status=record.status, daily_dd=record.daily_dd,
        weekly_dd=record.weekly_dd, peak_dd=record.peak_dd,
        trip_at=record.trip_at)
    if record.source_trip_key != expected:
        raise MutationJournalError(
            "the accepted trip's source_trip_key is not the digest of the "
            "trip facts it carries; a key cannot be stated independently "
            "of them.")


def liquidation_attempt_id(**facts: Any) -> str:
    """
    The deterministic liquidation attempt id: SHA-256 of the canonical bytes
    of `liquidation_attempt_key_material(**facts)`. CORRELATION ONLY -- the
    same facts give the same id in any process, and that proves nothing
    about what the venue did or whether a resend is safe.
    """
    return hashlib.sha256(canonical_bytes(
        liquidation_attempt_key_material(**facts))).hexdigest()


def require_liquidation_attempt_id_matches(
        record: LiquidationPreparedRecord) -> None:
    """Raise unless *record*'s attempt id is the digest of its own facts."""
    expected = liquidation_attempt_id(
        source_trip_key=record.source_trip_key,
        trip_record_seq=record.trip_record_seq, status=record.status,
        account_fingerprint=record.account_fingerprint, mode=record.mode,
        operation=record.operation, cancel_open_orders=record.cancel_open_orders)
    if record.attempt_id != expected:
        raise MutationJournalError(
            "the liquidation attempt_id is not the digest of the facts the "
            "record carries; an attempt identity cannot be stated "
            "independently of them.")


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


#: Domain of the PREPARED content digest an observation binds to (F17 Slice
#: D). VERSIONED: a change to the PREPARED key set or its encoding needs a
#: new version, never a silent change to this one.
SUBMISSION_PREPARED_DIGEST_DOMAIN: bytes = (
    b"regime-trader/submission-prepared-digest/v1")


def submission_prepared_digest(payload: Mapping[str, Any]) -> str:
    """
    The exact content digest of one PREPARED payload, as 64 lower-case hex.

    `sha256(domain || 0x00 || canonical_bytes(payload))` over the payload
    EXACTLY AS FRAMED -- all sixteen keys, sequence included. Lives here,
    beside the one canonical encoder, because the record layer cannot import
    this module; the writer derives it from the payload it frames and replay
    from the verified payload it read, and a test pins the two equal.

    CONTENT BINDING, NOTHING MORE. No secret is involved, so this is not
    authentication, and two journals with identical PREPARED content give
    identical digests, so it is not journal-instance identity either.
    """
    return hashlib.sha256(SUBMISSION_PREPARED_DIGEST_DOMAIN + b"\x00"
                          + canonical_bytes(payload)).hexdigest()


#: FULL D8 operation digest domain (owner design §3.2). A binding between a
#: pass and its frozen target set, recomputed by the writer and by replay.
#: NEVER a broker idempotency key.
D8_TARGET_SET_DIGEST_DOMAIN: str = "d8-target-set-v1"

#: Canonical placeholder for a not-run draft built before the writer lock;
#: never written -- always replaced by THIS writer's epoch under the lock.
_D8_EPOCH_PLACEHOLDER: str = "00000000-0000-0000-0000-000000000000"


def d8_target_set_digest(*, operation_id: str, process_epoch: str,
                         account_fingerprint: str, mode: JournalMode,
                         targets) -> str:
    """sha256 over the domain, operation, epoch, account, mode and the
    sorted targets, newline-joined. Pure."""
    text = "\n".join([D8_TARGET_SET_DIGEST_DOMAIN, operation_id,
                      process_epoch, account_fingerprint, mode.value]
                     + sorted(targets))
    return hashlib.sha256(text.encode("ascii")).hexdigest()


def d8_pass_digest_error(record) -> Optional[str]:
    """None iff a `d8_pass_opened_v1` carries its recomputed digest."""
    if type(record) is not D8PassOpenedRecord:
        return None
    expected = d8_target_set_digest(
        operation_id=record.operation_id, process_epoch=record.process_epoch,
        account_fingerprint=record.account_fingerprint, mode=record.mode,
        targets=record.target_set)
    if record.target_set_digest != expected:
        return "target_set_digest does not match the recomputed digest"
    return None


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

class _CancelWriteState(NamedTuple):
    """
    The minimum the writer must remember about one cancellation to refuse an
    append that replay would later reject. Internal; never serialised.

    TWO FIELDS, AND THE OMISSIONS ARE THE DESIGN. `account_fingerprint` and
    `mode` are NOT here because they are journal-wide facts the writer
    already holds once, so storing them per identity would create a second
    copy that could disagree with the header. `prepared_seq`, `last_seq` and
    `transition_count` are replay's audit concern, not an append precondition.
    `last_observation` is broker meaning this layer must never interpret.

    THIS IS NOT A SECOND STATE MACHINE. It is one target to compare against
    and one current state to look up in `CANCEL_LEGAL_TRANSITIONS`, which
    the record layer owns. Replay keeps its own richer reconstruction and
    re-verifies the persisted bytes independently; neither trusts the other.
    """

    #: The broker order this cancellation names, as its PREPARED recorded it.
    target_broker_order_id: str
    #: Where this cancellation currently stands, per durable records so far.
    state: CancelJournalState


class _SubmissionWriteState(NamedTuple):
    """
    The minimum the writer must remember about one submission intent to
    refuse an append that replay would later reject. Internal; never
    serialised.

    EXACTLY WHAT REPLAY CHECKS, AND NOTHING MORE. Replay refuses a duplicate
    PREPARED, a transition for an identity with no PREPARED, a transition
    whose `prev_state` is not the reconstructed state, and a change to a
    broker order id once known. Those four rules need these two fields. The
    PREPARED's order parameters, `last_seq` and `transition_count` are not an
    append precondition and stay replay's concern.

    THIS IS NOT A SECOND STATE MACHINE. `LEGAL_TRANSITIONS` is the record
    layer's, and edge legality is checked by running the record through that
    layer's own deserializer -- the same code replay runs.
    """

    #: Where this intent currently stands, per durable records so far.
    state: JournalState
    #: The broker order id once one is durably known; None until then.
    broker_order_id: Optional[str]


# ---------------------------------------------------------------------------
# R-W1 CE-3 input boundary B-SNAPSHOT (OD-4, with C-DT)
# ---------------------------------------------------------------------------
#
# Purpose: no caller-defined code may run while the writer lock is held.
# Method: before the lock, replace the caller's record by an exact-typed
# snapshot, using ONLY base-type C slot copies and exact NamedTuple rebuilds,
# so nothing the caller defined is ever invoked -- not before, not under the
# lock. Accept-set preserving: a subclass is converted only at a field path
# the baseline acceptance census shows is accepted today; every other
# non-exact value is refused here, before the lock (it is refused today too,
# except the explicit C-DT tightening below).
#
# C-DT (explicit tightening): datetime/date subclasses and
# tzinfo objects that are not exactly `datetime.timezone` are refused. No
# pure conversion exists for them, and no production producer emits them.


class JournalInputTypeError(MutationJournalError, JournalRecordError):
    """A caller-defined type was refused BEFORE the journal lock (CE-3).
    Pre-write and non-poisoning; matches handlers of either base class."""


#: (record type name, field path) where a str/int/float SUBCLASS is accepted
#: by today's validators and writer. Allowlist version 1, taken from the
#: acceptance census at d8f92c4; changing it needs a reviewed version
#: bump and updated compatibility tests.
_RW1_CANON_FIELDS = frozenset((
    ('CancelPreparedRecord', 'journal_schema'),
    ('CancelPreparedRecord', 'seq'),
    ('CancelTransitionRecord', 'journal_schema'),
    ('CancelTransitionRecord', 'last_observation.broker_code'),
    ('CancelTransitionRecord', 'last_observation.exception_type'),
    ('CancelTransitionRecord', 'last_observation.http_status'),
    ('CancelTransitionRecord', 'last_observation.note'),
    ('CancelTransitionRecord', 'seq'),
    ('LiquidationOutcomeRecord', 'journal_schema'),
    ('LiquidationOutcomeRecord', 'observations[*].failure_code'),
    ('LiquidationOutcomeRecord', 'observations[*].http_status'),
    ('LiquidationOutcomeRecord', 'prepared_seq'),
    ('LiquidationOutcomeRecord', 'seq'),
    ('LiquidationOutcomeRecord', 'trip_record_seq'),
    ('LiquidationPreparedRecord', 'journal_schema'),
    ('LiquidationPreparedRecord', 'seq'),
    ('LiquidationPreparedRecord', 'trip_record_seq'),
    ('LiquidationRecoveryObservationRecord', 'evidence.exception_type'),
    ('LiquidationRecoveryObservationRecord', 'evidence.http_status'),
    ('LiquidationRecoveryObservationRecord', 'journal_schema'),
    ('LiquidationRecoveryObservationRecord', 'outcome_seq'),
    ('LiquidationRecoveryObservationRecord', 'prepared_seq'),
    ('LiquidationRecoveryObservationRecord', 'seq'),
    ('LiquidationRecoveryObservationRecord', 'trip_record_seq'),
    ('PreparedRecord', 'client_order_id'),
    ('PreparedRecord', 'id_schema'),
    ('PreparedRecord', 'journal_schema'),
    ('PreparedRecord', 'limit_price'),
    ('PreparedRecord', 'ordinal'),
    ('PreparedRecord', 'qty'),
    ('PreparedRecord', 'seq'),
    ('PreparedRecord', 'symbol'),
    ('PreparedRecord', 'trade_id'),
    ('RiskBaselineRecord', 'equity'),
    ('RiskBaselineRecord', 'journal_schema'),
    ('RiskBaselineRecord', 'seq'),
    ('RiskBaselineRecord', 'week'),
    ('RiskTripAcceptedRecord', 'daily_dd'),
    ('RiskTripAcceptedRecord', 'journal_schema'),
    ('RiskTripAcceptedRecord', 'peak_dd'),
    ('RiskTripAcceptedRecord', 'seq'),
    ('RiskTripAcceptedRecord', 'trip_seq'),
    ('RiskTripAcceptedRecord', 'weekly_dd'),
    ('SubmissionDeterminationRecord', 'journal_schema'),
    ('SubmissionDeterminationRecord', 'seq'),
    ('SubmissionRecoveryObservationRecord', 'journal_schema'),
    ('SubmissionRecoveryObservationRecord', 'seq'),
    ('TransitionRecord', 'client_order_id'),
    ('TransitionRecord', 'journal_schema'),
    ('TransitionRecord', 'last_observation.broker_code'),
    ('TransitionRecord', 'last_observation.exception_type'),
    ('TransitionRecord', 'last_observation.http_status'),
    ('TransitionRecord', 'last_observation.note'),
    ('TransitionRecord', 'seq'),
    # ALLOWLIST v2 (full D8, F-4 option (a)): exactly the eight observation
    # paths mirroring the v1 CancelTransitionRecord paths. No other D8 path
    # is convertible; D8 records admit no container subclass.
    ('D8CancelTransitionRecord', 'last_observation.broker_code'),
    ('D8CancelTransitionRecord', 'last_observation.exception_type'),
    ('D8CancelTransitionRecord', 'last_observation.http_status'),
    ('D8CancelTransitionRecord', 'last_observation.note'),
    ('D8TargetSkipRecord', 'last_observation.broker_code'),
    ('D8TargetSkipRecord', 'last_observation.exception_type'),
    ('D8TargetSkipRecord', 'last_observation.http_status'),
    ('D8TargetSkipRecord', 'last_observation.note'),
))
#: record types whose container subclass is accepted today (rebuilt exactly).
_RW1_CANON_CONTAINERS = frozenset((
    'CancelPreparedRecord',
    'CancelTransitionRecord',
    'PreparedRecord',
    'RiskBaselineRecord',
    'RiskTripAcceptedRecord',
    'TransitionRecord',
))
_RW1_MAX_DEPTH = 8


#: Version of the explicit input allowlist: `_RW1_CANON_FIELDS`,
#: `_RW1_CANON_CONTAINERS`, `_RW1_RECORD_TYPES` and `_RW1_ENUM_TYPES`. Any
#: change to them -- a new record, enum, field or accepted subclass path --
#: is a reviewed change that bumps this number and updates the compatibility
#: tests (tests/test_journal_input_snapshot.py). An unlisted type is refused
#: before the lock; nothing is discovered at import time.
_RW1_ALLOWLIST_VERSION = 2

#: The exact record (NamedTuple) types admitted, by identity.
_RW1_RECORD_TYPES = (
    _rw1_record_module.Observation,
    _rw1_record_module.PreparedRecord,
    _rw1_record_module.TransitionRecord,
    _rw1_record_module.JournalHeader,
    _rw1_record_module.CancelPreparedRecord,
    _rw1_record_module.CancelTransitionRecord,
    _rw1_record_module.RiskBaselineRecord,
    _rw1_record_module.RiskBaselineState,
    _rw1_record_module.RiskTripAcceptedRecord,
    _rw1_record_module.LiquidationPreparedRecord,
    _rw1_record_module.LiquidationPositionObservation,
    _rw1_record_module.LiquidationEvidence,
    _rw1_record_module.LiquidationOutcomeRecord,
    _rw1_record_module.LiquidationRecoveryObservationRecord,
    _rw1_record_module.SubmissionLookupEvidence,
    _rw1_record_module.SubmissionRecoveryObservationRecord,
    _rw1_record_module.SubmissionObservationState,
    _rw1_record_module.SubmissionDeterminationRecord,
    _rw1_record_module.SubmissionDeterminationState,
    _rw1_intent_module.OrderIntent,
    # v2 (full D8): appended after the 20 v1 entries, order unchanged.
    _rw1_record_module.ProcessEpochOpenedRecord,
    _rw1_record_module.D8PassOpenedRecord,
    _rw1_record_module.D8PassNotRunRecord,
    _rw1_record_module.D8TargetAdmittedRecord,
    _rw1_record_module.D8TargetSkipRecord,
    _rw1_record_module.D8CancelPreparedRecord,
    _rw1_record_module.D8CancelTransitionRecord,
    _rw1_record_module.D8PassClosedRecord,
)

#: The exact Enum types whose members are admitted, by identity.
_RW1_ENUM_TYPES = (
    _rw1_record_module.JournalState,
    _rw1_record_module.JournalSide,
    _rw1_record_module.JournalOrderType,
    _rw1_record_module.JournalTimeInForce,
    _rw1_record_module.JournalMode,
    _rw1_record_module.CancelJournalState,
    _rw1_record_module.RiskBaselineKind,
    _rw1_record_module.RiskBaselineOrigin,
    _rw1_record_module.RiskTripStatus,
    _rw1_record_module.LiquidationOperation,
    _rw1_record_module.LiquidationOutcomeState,
    _rw1_record_module.LiquidationPositionResult,
    _rw1_record_module.LiquidationMalformation,
    _rw1_record_module.LiquidationLookupDisposition,
    _rw1_record_module.LiquidationOrderStatus,
    _rw1_record_module.SubmissionObservationKind,
    _rw1_record_module.SubmissionOrderStatus,
    _rw1_record_module.OwnershipSource,
    _rw1_record_module.SubmissionDeterminationReason,
    _rw1_record_module.DeterminationSuitability,
    _rw1_record_module.DeterminationStaleReason,
    _rw1_intent_module.IntentKind,
    # v2 (full D8): appended after the 22 v1 entries, order unchanged.
    _rw1_record_module.D8NotRunReason,
    _rw1_record_module.D8SkipDisposition,
    _rw1_record_module.D8CancelState,
    _rw1_record_module.D8CloseResult,
    _rw1_record_module.D8CloseReason,
)


def _rw1_refuse(where, value):
    raise JournalInputTypeError(
        "record refused before the journal lock: %s has type %s, which is "
        "not an exact library type and is not convertible without running "
        "caller-defined code (R-W1 CE-3). Nothing was written."
        % (where, type(value).__qualname__))


def _rw1_snapshot(value, rname, path, depth):
    if depth > _RW1_MAX_DEPTH:
        _rw1_refuse(path or rname, value)
    t = type(value)
    if t is str or t is int or t is float or t is bool or value is None \
            or t is _rw1_datetime.date:
        return value
    if t is _rw1_datetime.datetime:
        tz = value.tzinfo
        if tz is None or type(tz) is _rw1_datetime.timezone:
            return value
        _rw1_refuse(path + ".tzinfo", tz)
    for enum_type in _RW1_ENUM_TYPES:
        if t is enum_type:
            return value
    for record_type in _RW1_RECORD_TYPES:
        if t is record_type:
            return _rw1_rebuild(value, record_type, rname, path, depth)
    if t is tuple:
        items = [_rw1_snapshot(item, rname, path + "[*]", depth + 1)
                 for item in tuple.__iter__(value)]
        if all(a is b for a, b in zip(items, tuple.__iter__(value))):
            return value
        return tuple(items)
    if (rname, path) in _RW1_CANON_FIELDS:
        if issubclass(t, str):
            return str.__str__(value)
        if issubclass(t, float):
            return float.__float__(value)
        if issubclass(t, int) and not issubclass(t, bool):
            return int.__int__(value)
    _rw1_refuse(path or rname, value)


def _rw1_rebuild(value, record_type, rname, path, depth):
    old = list(tuple.__iter__(value))
    new = [_rw1_snapshot(item, rname,
                         (path + "." if path else "") + name, depth + 1)
           for name, item in zip(record_type._fields, old)]
    if type(value) is record_type and all(a is b for a, b in zip(new, old)):
        return value
    return record_type._make(new)


def _rw1_canonical_record(record, expected):
    """Exact snapshot of *record*, built BEFORE the writer lock."""
    t = type(record)
    if t is not expected:
        if expected.__name__ in _RW1_CANON_CONTAINERS \
                and issubclass(t, expected):
            record = expected._make(tuple.__iter__(record))
        else:
            _rw1_refuse("record", record)
    return _rw1_rebuild(record, expected, expected.__name__, "", 0)


def _rw1_canonical_payload(payload, depth=0):
    """`_append_payload` only: exact dict/list/scalars; nothing converted."""
    t = type(payload)
    if depth > _RW1_MAX_DEPTH:
        _rw1_refuse("payload", payload)
    if t is str or t is int or t is float or t is bool or payload is None:
        return payload
    if t is list:
        for item in payload:
            _rw1_canonical_payload(item, depth + 1)
        return payload
    if t is dict:
        for key in payload:
            if type(key) is not str:
                _rw1_refuse("payload key", key)
            _rw1_canonical_payload(dict.__getitem__(payload, key), depth + 1)
        return payload
    _rw1_refuse("payload", payload)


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
                 fd: int, next_seq: int,
                 cancel_states: Optional[Mapping[str, Any]] = None,
                 risk_baselines: Any = None,
                 risk_trip: Optional[RiskTripAcceptedRecord] = None,
                 liquidation_attempt: Optional[LiquidationPreparedRecord]
                 = None,
                 liquidation_outcome: Optional[LiquidationOutcomeRecord]
                 = None,
                 liquidation_recovery: Tuple[
                     LiquidationRecoveryObservationRecord, ...] = (),
                 submission_states: Optional[Mapping[str, Any]] = None,
                 prepared_digests: Optional[Mapping[str, str]] = None,
                 submission_observations: SubmissionObservationState
                 = EMPTY_SUBMISSION_OBSERVATIONS,
                 submission_determinations: SubmissionDeterminationState
                 = EMPTY_SUBMISSION_DETERMINATIONS,
                 submission_ack_seqs: Optional[Mapping[str, int]] = None,
                 d8_state: Optional[D8JournalState] = None,
                 ) -> None:
        self._path = path
        self._mode = mode
        self._fingerprint = fingerprint
        self._fd: Optional[int] = fd
        self._next_seq = next_seq
        self._lock = threading.Lock()
        self._state = WriterState.READY
        # HYDRATED AT CONSTRUCTION, NEVER AFTERWARDS. There is deliberately
        # no `hydrate_cancel_states()` step: a writer that existed for even
        # one statement without its cancel history would accept a duplicate
        # PREPARED, and the window would be invisible at the call site.
        #
        # COPIED, NOT ALIASED. `ReplayResult.cancel_states` is a
        # mappingproxy over replay's own reconstruction; keeping a reference
        # would tie this mutable append state to an object that is supposed
        # to be an immutable record of what was read back.
        self._cancel_states: Dict[str, _CancelWriteState] = {}
        for cancel_id, replayed in (cancel_states or {}).items():
            self._cancel_states[cancel_id] = _CancelWriteState(
                target_broker_order_id=replayed.target_broker_order_id,
                state=replayed.state,
            )
        # RISK BASELINES, HYDRATED THE SAME WAY AND FOR THE SAME REASON. A
        # writer that did not know the current peak would accept a lower
        # one, and replay refuses to read a peak that moves down. The
        # replayed value is an immutable NamedTuple, so holding it is not
        # aliasing mutable state.
        self._risk_baselines = (risk_baselines if risk_baselines is not None
                                else EMPTY_RISK_BASELINES)
        # THE UNRESOLVED ACCEPTED RISK TRIP, IF ANY -- hydrated the same way.
        # A writer that did not know one exists would append a second, and
        # replay refuses to read a journal holding two.
        self._risk_trip: Optional[RiskTripAcceptedRecord] = risk_trip
        # THE DURABLE LIQUIDATION ATTEMPT FOR THAT TRIP, IF ANY -- hydrated
        # the same way, so a resumed writer refuses a second PREPARED that
        # replay would refuse to read.
        self._liquidation_attempt: Optional[LiquidationPreparedRecord] = (
            liquidation_attempt)
        # ITS ONE RECORDED OUTCOME, IF ANY -- hydrated the same way, so a
        # resumed writer refuses a second outcome replay would refuse.
        self._liquidation_outcome: Optional[LiquidationOutcomeRecord] = (
            liquidation_outcome)
        # THE LATEST RECOVERY OBSERVATION PER ATTRIBUTED CLOSE ORDER --
        # hydrated the same way, so this writer's view always equals what
        # replay of its own file would reconstruct. An immutable tuple of
        # immutable records, so holding it is not aliasing. Not needed to
        # enforce the append rule (that reads the PREPARED and outcome) and
        # never consulted for debt: it is evidence, nothing more.
        self._liquidation_recovery: Tuple[
            LiquidationRecoveryObservationRecord, ...] = tuple(
                liquidation_recovery)
        # SUBMISSION INTENTS, HYDRATED THE SAME WAY AND FOR THE SAME REASON
        # AS `cancel_states`. A writer that did not know an intent's current
        # state would accept a duplicate PREPARED, a transition for an
        # unknown identity, a stale `prev_state` or a changed broker order
        # id -- each of which replay refuses, leaving a journal no process
        # can resume. Copied, not aliased. A replayed state that is not a
        # `JournalState` member is refused rather than defaulted: a guess
        # here would let an illegal append through.
        self._submission_states: Dict[str, _SubmissionWriteState] = {}
        # F17 SLICE D. Each intent's durable PREPARED and the digest of its
        # framed payload, so an observation is bound to THIS journal's
        # content, quantity bound and timestamp floor -- never the caller's.
        # Kept beside `_submission_states` rather than inside it, so the
        # transition preconditions stay exactly what replay checks.
        self._submission_bindings: Dict[str, Tuple[PreparedRecord, str]] = {}
        for client_order_id, replayed in (submission_states or {}).items():
            state = getattr(replayed, "state", None)
            if not isinstance(state, JournalState):
                raise MutationJournalError(
                    f"cannot hydrate submission intent {client_order_id!r}: "
                    f"its replayed state {state!r} is not a JournalState "
                    f"member."
                )
            prepared = getattr(replayed, "prepared", None)
            digest = (prepared_digests or {}).get(client_order_id)
            if not isinstance(prepared, PreparedRecord) or digest is None:
                raise MutationJournalError(
                    f"cannot hydrate submission intent {client_order_id!r}: "
                    f"its replayed PREPARED and prepared digest are both "
                    f"required. Without them an observation could not be "
                    f"bound to this journal's PREPARED content."
                )
            self._submission_states[client_order_id] = _SubmissionWriteState(
                state=state,
                broker_order_id=getattr(replayed, "broker_order_id", None),
            )
            self._submission_bindings[client_order_id] = (prepared, digest)
        # F17 SLICE D. Which intents hold each broker order id through
        # TRANSITIONS -- a SET per id, because legacy journals may hold one
        # id on several intents and collapsing them to one owner would
        # misreport who holds it. Derived from the states just hydrated, and
        # extended only after a transition is durable.
        self._transition_holders: Dict[str, set] = {}
        for client_order_id, held in self._submission_states.items():
            if held.broker_order_id is not None:
                self._transition_holders.setdefault(
                    held.broker_order_id, set()).add(client_order_id)
        # The submission-observation family: latest summary plus the
        # PERMANENT ownership index. Hydrated from replay like every family
        # above, immutable, and replaced only after a durable append.
        if type(submission_observations) is not SubmissionObservationState:
            raise MutationJournalError(
                "submission_observations must be a SubmissionObservationState "
                "from the verified replay.")
        self._submission_observations: SubmissionObservationState = (
            submission_observations)
        # F17 S1 STAGE 1. The check-only determination family: latest
        # summary plus its candidate history. Hydrated from replay like every
        # family above, immutable, replaced only after a durable append, and
        # never consulted by any other family's accept/refuse rule.
        if type(submission_determinations) is not \
                SubmissionDeterminationState:
            raise MutationJournalError(
                "submission_determinations must be a "
                "SubmissionDeterminationState from the verified replay.")
        self._submission_determinations: SubmissionDeterminationState = (
            submission_determinations)
        # FULL D8. client_order_id -> the journal position (record seq) of
        # that intent's ACKNOWLEDGED transition (owning_ack_seq). A
        # per-intent MAP of past positions, never a counter: nothing here
        # allocates or advances a sequence (`_next_seq` is the only one).
        # Hydrated from replay; extended only inside the transition
        # publication helper, before commit (R-W1).
        self._ack_position_by_cid: Dict[str, int] = dict(
            submission_ack_seqs or {})
        # The D8 family (epochs, passes, targets), hydrated from replay.
        if d8_state is None:
            d8_state = EMPTY_D8_STATE
        if type(d8_state) is not D8JournalState:
            raise MutationJournalError(
                "d8_state must be a D8JournalState from the verified replay.")
        self._d8_state: D8JournalState = d8_state
        # THIS PROCESS's epoch. NEVER HYDRATED: a resumed writer has none,
        # and the new process must open its own (Gate A §3.4 step 5).
        self._epoch: Optional[ProcessEpochOpenedRecord] = None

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
        """
        The writer's lifecycle state, read UNDER THE WRITER LOCK.

        R-W1 OD-1 (owner-approved). Every state transition happens under
        this lock, and a successful append is ARMED only while it holds
        it, so this read never returns a transient ARMED: an ARMED it
        returns is an abandoned append.

        WAITING CONTRACT. The read waits for any append in progress,
        including its write and durability barrier. On slow or hung
        storage that wait is unbounded, and it is NOT covered by any
        mutation-lease or authorisation timeout: those bound only their
        own lock acquisition. Callers needing a bound must not rely on
        this read for it.

        NOT RE-ENTRANT. The writer lock is a plain `threading.Lock`.
        Reading this property while the same thread holds the writer lock
        deadlocks. No code in this module does so, and no supported
        caller can be holding the writer lock: it is private, taken only
        by this module, and released before every append returns.
        CE-3 (OD-4, B-SNAPSHOT): every record is snapshotted to exact
        library types, or refused, BEFORE the lock, so no caller-defined
        code can run while it is held and re-enter it.
        """
        with self._lock:
            return self._state

    @property
    def durability_unresolved(self) -> bool:
        """
        True iff an append by this writer object may have changed bytes
        without committing (ARMED) or failed during write/barrier
        (POISONED). False proves only that no such append is pending in
        THIS object now; only a fresh verified replay decides the file.
        """
        with self._lock:
            return (self._state is WriterState.ARMED
                    or self._state is WriterState.POISONED)

    @property
    def next_seq(self) -> int:
        return self._next_seq

    @property
    def accepted_risk_trip(self) -> Optional[RiskTripAcceptedRecord]:
        """
        The durably accepted risk trip this journal holds, or None.

        READ-ONLY, AND THE ONLY SOURCE OF THAT ANSWER. The value is set in
        exactly two places: from the verified replay at resume, and after
        `append_risk_trip_accepted_at_next_seq` made a record durable. So
        the object returned here is either the replayed record or the
        record this writer itself appended. Liquidation authorisation
        (circuit-breaker L2-C) checks provenance by IDENTITY against this
        value, so a record a caller built from the same facts is refused.

        Read under the append lock so it never observes a half-finished
        append. It grants nothing: no append, no broker and no permit
        follows from reading it.
        """
        with self._lock:
            return self._risk_trip

    @property
    def liquidation_attempt(self) -> Optional[LiquidationPreparedRecord]:
        """
        The durable liquidation PREPARED this journal holds, or None.

        READ-ONLY. Set only from verified replay at resume, or after
        `append_liquidation_prepared_at_next_seq` made a record durable. It
        is OUTSTANDING INTENT, not permission: no resend follows from it.
        """
        with self._lock:
            return self._liquidation_attempt

    @property
    def liquidation_outcome(self) -> Optional[LiquidationOutcomeRecord]:
        """
        The durable outcome recorded for the liquidation attempt, or None.

        READ-ONLY. Set only from verified replay at resume, or after
        `append_liquidation_outcome_at_next_seq` made a record durable. No
        outcome clears the attempt's debt or makes a new attempt eligible.
        """
        with self._lock:
            return self._liquidation_outcome

    @property
    def liquidation_recovery_observations(
            self) -> Tuple[LiquidationRecoveryObservationRecord, ...]:
        """
        The latest durable recovery observation per attributed close order.

        READ-ONLY EVIDENCE. Set only from verified replay at resume, or
        after `append_liquidation_recovery_observation_at_next_seq` made a
        record durable. Latest by SEQUENCE, never by status. No member --
        not even every order observed `filled` -- clears the attempt's
        debt, restores authority, releases the reservation or re-arms.
        """
        with self._lock:
            return self._liquidation_recovery

    @property
    def submission_observations(self) -> SubmissionObservationState:
        """
        The submission-observation family as durably recorded: the latest
        observation per intent and the permanent ownership index.

        READ-ONLY EVIDENCE. Set only from verified replay at resume, or
        after `append_submission_observation_at_next_seq` made a record
        durable. Nothing in it is debt, permission or resolution.
        """
        with self._lock:
            return self._submission_observations

    @property
    def submission_determinations(self) -> SubmissionDeterminationState:
        """
        The check-only submission-determination family as durably recorded:
        the latest determination per intent and its candidate history.

        READ-ONLY EVIDENCE (F17 S1 Stage 1). Set only from verified replay at
        resume, or after `append_submission_determination_at_next_seq` made a
        record durable. Nothing in it is ownership, debt, permission,
        resolution or release.
        """
        with self._lock:
            return self._submission_determinations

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
               fd: int, next_seq: int,
               cancel_states: Optional[Mapping[str, Any]] = None,
               risk_baselines: Any = None,
               risk_trip: Optional[RiskTripAcceptedRecord] = None,
               liquidation_attempt: Optional[LiquidationPreparedRecord] = None,
               liquidation_outcome: Optional[LiquidationOutcomeRecord] = None,
               liquidation_recovery: Tuple[
                   LiquidationRecoveryObservationRecord, ...] = (),
               submission_states: Optional[Mapping[str, Any]] = None,
               prepared_digests: Optional[Mapping[str, str]] = None,
               submission_observations: Optional[
                   SubmissionObservationState] = None,
               submission_determinations: Optional[
                   SubmissionDeterminationState] = None,
               submission_ack_seqs: Optional[Mapping[str, int]] = None,
               d8_state: Optional[D8JournalState] = None,
               ) -> "MutationJournalWriter":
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
          * *next_seq* is the verified last sequence plus one;
          * *cancel_states* is that same replay's reconstruction, so the
            adopted writer knows which cancellations already exist and where
            they stand. Passed HERE rather than set afterwards for the
            reason given in `__init__`: there must be no moment at which an
            adopted writer would accept a duplicate PREPARED;
          * *submission_states* is that same replay's `intents`, for the
            same reason. It is REQUIRED here, not defaulted: an adopted
            journal may hold submission intents, and a writer adopted
            without them would believe it holds none. An empty mapping is
            the explicit answer for a journal with no intents.
          * *prepared_digests* and *submission_observations* are that same
            replay's PREPARED digests and observation family state (F17
            Slice D). REQUIRED for the same reason: a writer adopted without
            the ownership history would accept an observation or transition
            replay refuses.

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
        if submission_states is None:
            raise MutationJournalError(
                "submission_states is required to adopt a journal: pass the "
                "verified replay's intents (an empty mapping if it has "
                "none). Adopting without them would let this writer accept "
                "appends replay refuses."
            )
        if prepared_digests is None or submission_observations is None:
            raise MutationJournalError(
                "prepared_digests and submission_observations are required "
                "to adopt a journal: pass the verified replay's values "
                "(empty if it has none). Adopting without the observation "
                "ownership history would let this writer accept appends "
                "replay refuses."
            )
        # F17 S1 STAGE 1. Checked AFTER the families above, so an adoption
        # missing an earlier family is refused for that family first.
        if submission_determinations is None:
            raise MutationJournalError(
                "submission_determinations is required to adopt a journal: "
                "pass the verified replay's value (empty if it has none). "
                "Adopting without the determination candidate history would "
                "let this writer accept determinations replay refuses."
            )
        return cls(path=path, mode=mode, fingerprint=fingerprint, fd=fd,
                   next_seq=next_seq, cancel_states=cancel_states,
                   risk_baselines=risk_baselines, risk_trip=risk_trip,
                   liquidation_attempt=liquidation_attempt,
                   liquidation_outcome=liquidation_outcome,
                   liquidation_recovery=liquidation_recovery,
                   submission_states=submission_states,
                   prepared_digests=prepared_digests,
                   submission_observations=submission_observations,
                   submission_determinations=submission_determinations,
                   submission_ack_seqs=submission_ack_seqs,
                   d8_state=d8_state)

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

    def _commit_locked(self, seq: int) -> None:
        """
        R-W1: ARMED -> READY. Lock held. The ONLY post-construction store
        of READY, and the LAST statement of every append critical section,
        after the sequence advance and every family publication. If it
        is never reached -- any exception or interrupt anywhere after the
        arm -- the writer stays ARMED and refuses every later append.
        """
        if self._state is not WriterState.ARMED \
                or self._next_seq != seq + 1:
            self._poison()
            raise MutationJournalError(
                f"append commit refused for {self._path!r}: the writer is "
                f"{self._state.value} with next sequence {self._next_seq}, "
                f"which does not match the append of sequence {seq}. The "
                f"writer is POISONED.")
        self._state = WriterState.READY

    def _require_ready(self) -> None:
        if self._state is WriterState.POISONED:
            raise JournalPoisonedError(
                f"journal writer for {self._path!r} is POISONED after an "
                f"ambiguous durability failure and refuses further appends. "
                f"Bytes may already be on disk, so retrying could add a "
                f"second physical record for one sequence number. Only "
                f"close and a VERIFIED reopen (F17-3c) can clear this."
            )
        if self._state is WriterState.ARMED:
            raise JournalPoisonedError(
                f"journal writer for {self._path!r} is ARMED: an earlier "
                f"append may have changed bytes but never committed its "
                f"publication, so this writer's sequence and family state "
                f"are not authoritative. THIS append did not start. Only "
                f"close and a VERIFIED reopen can continue."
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

        THE LOCK IS TAKEN HERE AND THE WORK IS DONE IN
        `_append_payload_locked`. The split exists so the cancel appends can
        run their semantic checks and this append inside ONE critical
        section: `threading.Lock` is not reentrant, so a caller holding it
        could not call this method, and re-acquiring would deadlock.
        Converting to an `RLock` to dodge that was rejected -- reentrancy
        would let a future edit nest appends without noticing -- and so was
        duplicating the framing and barrier, which would be a second place
        for durability rules to drift.
        """
        # R-W1 CE-3: exact input snapshot, before the lock.
        payload = _rw1_canonical_payload(payload)
        with self._lock:
            self._append_payload_locked(payload, seq)
            self._commit_locked(seq)  # R-W1

    def _append_payload_locked(self, payload: Mapping[str, Any],
                               seq: int) -> None:
        """
        The append critical section itself. CALLER MUST HOLD `self._lock`.

        Byte-for-byte the work `_append_payload` has always done; only the
        acquisition moved out. Nothing here may acquire the lock again.
        """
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
        # ONE GUARD FROM THE FIRST BYTE TO THE SEQUENCE ADVANCE. Once a
        # write has begun, bytes may be durable, so ANY exception before the
        # sequence advances -- a write or barrier failure, or an interrupt
        # landing between the barrier returning and the advance -- POISONS
        # the writer. Left READY with a stale `_next_seq`, the next append
        # would reuse a sequence the file already holds, and the next replay
        # would refuse the journal. Everything above this point writes
        # nothing and stays non-poisoning.
        # R-W1 PRE-ARM: the last statement before the first byte. From
        # here until `_commit_locked` the writer refuses every append, and
        # no handler below -- including `_poison` -- is load-bearing.
        self._state = WriterState.ARMED
        try:
            self._write_all(fd, line)
            _durability_barrier(fd)
            # Only after durability succeeds.
            self._next_seq = seq + 1
        except BaseException:
            self._poison()
            raise

    # -- public API -----------------------------------------------------

    def append_prepared(self, record: PreparedRecord) -> None:
        """
        Append one PREPARED record.

        Returns only when the line is durable. A raise means the caller must
        not treat the record as recorded. A record replay would refuse --
        malformed, or a second PREPARED for a known identity -- is refused
        here first, with nothing written and the writer still READY.
        """
        # R-W1 CE-3: exact input snapshot, before the lock.
        record = _rw1_canonical_record(record, PreparedRecord)
        payload = serialize_prepared(record)
        with self._lock:
            self._require_ready()
            self._require_submission_prepared_locked(record, payload)
            digest = submission_prepared_digest(payload)
            self._append_payload_locked(payload, record.seq)
            self._publish_submission_prepared_locked(record, digest)
            self._commit_locked(record.seq)  # R-W1

    def append_transition(self, record: TransitionRecord) -> None:
        """
        Append one transition record.

        Returns only when the line is durable. A transition replay would
        refuse -- an illegal edge, an unknown identity, a stale or forged
        `prev_state`, a changed broker order id -- is refused here first,
        with nothing written and the writer still READY.
        """
        # R-W1 CE-3: exact input snapshot, before the lock.
        record = _rw1_canonical_record(record, TransitionRecord)
        payload = serialize_transition(record)
        with self._lock:
            self._require_ready()
            current = self._require_submission_transition_locked(
                record, payload)
            self._append_payload_locked(payload, record.seq)
            self._publish_submission_transition_locked(record, current)
            self._commit_locked(record.seq)  # R-W1

    # -- atomic appends: this journal assigns the sequence ---------------
    #
    # THE PRODUCTION APPEND PATH, AND THE REASON IT EXISTS. The four methods
    # above take a record whose `seq` the caller asserts is already current.
    # That contract is exact and is still the right one for a caller holding
    # a specific sequence -- but it forces business code to READ `next_seq`,
    # build a record, and append later, with the journal free to move in
    # between. Two threads that read the same value both build valid records
    # and one of them is then refused, losing a legitimate operation to
    # nothing but timing. Both order-submitting threads in this application
    # reach one shared writer, so that is reachable, not theoretical.
    #
    # These methods close it by moving the allocation inside the lock that
    # already orders every append: the sequence is taken, the record is
    # finalised, serialised, written and made durable without the lock ever
    # being released, so no other caller can take the number in between.
    #
    # THE INCOMING `seq` IS REPLACED, NEVER CONSULTED. There is deliberately
    # no `if record.seq == SEQ_UNASSIGNED` branch: a method whose contract is
    # "the journal assigns the sequence" must behave identically whatever the
    # caller passed, or callers would start encoding meaning into a value
    # this layer promises to ignore.
    #
    # ONE SEQUENCE FOR EVERY FAMILY. All four share `self._next_seq`; there
    # is no submit counter and no cancel counter, because a journal has one
    # durable order and two of them could not be reconciled.

    def append_prepared_at_next_seq(self, record: PreparedRecord
                                    ) -> PreparedRecord:
        """
        Append one PREPARED record at this journal's next sequence.

        Returns the DURABLE record -- the one actually written, carrying the
        sequence this journal assigned. Callers should use the returned value
        from here on; the record they passed in is unchanged, because
        `_replace` builds a new one rather than mutating.

        Raises:
            JournalRecordError: the record is malformed.
            MutationJournalError: the writer is not ready.
            JournalDurabilityError: the write or the barrier failed; the
                writer is POISONED.
        """
        # R-W1 CE-3: exact input snapshot, before the lock.
        record = _rw1_canonical_record(record, PreparedRecord)
        with self._lock:
            self._require_ready()
            record = record._replace(seq=self._next_seq)
            payload = serialize_prepared(record)
            self._require_submission_prepared_locked(record, payload)
            digest = submission_prepared_digest(payload)
            self._append_payload_locked(payload, record.seq)
            self._publish_submission_prepared_locked(record, digest)
            self._commit_locked(record.seq)  # R-W1
            return record

    def append_transition_at_next_seq(self, record: TransitionRecord
                                      ) -> TransitionRecord:
        """
        Append one submission transition at this journal's next sequence.

        Returns the durable record. See `append_prepared_at_next_seq`. Every
        check the exact-sequence form makes is made here too, inside the
        same critical section.
        """
        # R-W1 CE-3: exact input snapshot, before the lock.
        record = _rw1_canonical_record(record, TransitionRecord)
        with self._lock:
            self._require_ready()
            record = record._replace(seq=self._next_seq)
            payload = serialize_transition(record)
            current = self._require_submission_transition_locked(
                record, payload)
            self._append_payload_locked(payload, record.seq)
            self._publish_submission_transition_locked(record, current)
            self._commit_locked(record.seq)  # R-W1
            return record

    # -- submission preconditions ---------------------------------------
    #
    # THE WRITER REFUSES WHAT REPLAY WOULD REFUSE, BEFORE ANY BYTE. Replay
    # never repairs: a submission record it cannot fold makes the whole
    # journal unreadable. These checks are shared by both append forms of
    # each record so the two can never drift apart, run under the append
    # lock, and raise `MutationJournalError` -- a caller's mistake, not a
    # durability failure, so nothing is written, no sequence is consumed and
    # the writer stays READY. Tracked state advances only in the publish
    # helpers, which run after the durable append returned.

    def _require_submission_prepared_locked(
            self, record: PreparedRecord, payload: Mapping[str, Any]
            ) -> None:
        """
        Every precondition for a submission PREPARED. Lock must be held.
        """
        # The record layer's own deserializer -- the code replay runs --
        # decides whether these stored primitives are a valid PREPARED.
        deserialize_prepared(payload)
        if record.client_order_id in self._submission_states:
            known = self._submission_states[record.client_order_id]
            raise MutationJournalError(
                f"submission intent {record.client_order_id!r} is already "
                f"recorded in this journal (state {known.state.value}). A "
                f"second PREPARED for one identity is what replay refuses to "
                f"read, so it is refused here while the journal is still "
                f"readable."
            )

    def _publish_submission_prepared_locked(
            self, record: PreparedRecord, digest: str) -> None:
        """
        Record that this intent now exists, with its durable PREPARED and the
        digest of the payload just framed. Lock must be held; called only
        after the durable append returned.
        """
        self._submission_states[record.client_order_id] = (
            _SubmissionWriteState(state=JournalState.PREPARED,
                                  broker_order_id=None))
        self._submission_bindings[record.client_order_id] = (record, digest)

    def _require_submission_transition_locked(
            self, record: TransitionRecord, payload: Mapping[str, Any]
            ) -> "_SubmissionWriteState":
        """
        Every precondition for a submission transition, returning the state
        it moves from. Lock must be held.
        """
        # Edge legality, the ACKNOWLEDGED broker-id rule and field formats:
        # decided by the record layer's own deserializer, exactly as replay
        # decides them. A record built without `new_transition_record` gets
        # no easier path to the file.
        deserialize_transition(payload)
        current = self._submission_states.get(record.client_order_id)
        if current is None:
            raise MutationJournalError(
                f"submission intent {record.client_order_id!r} has no "
                f"PREPARED record in this journal, so there is no intent for "
                f"this transition to describe."
            )
        if record.prev_state is not current.state:
            raise MutationJournalError(
                f"submission intent {record.client_order_id!r} is currently "
                f"{current.state.value}, but this transition claims a "
                f"previous state of {record.prev_state.value}. A stale or "
                f"forged predecessor is refused rather than written."
            )
        if (current.broker_order_id is not None
                and record.broker_order_id is not None
                and record.broker_order_id != current.broker_order_id):
            raise MutationJournalError(
                f"submission intent {record.client_order_id!r} already has "
                f"broker order id {current.broker_order_id!r}; this "
                f"transition names {record.broker_order_id!r}. A broker "
                f"order id is immutable once known."
            )
        # F17 SLICE D. The SHARED ownership rule, transition side: a
        # transition may not assign an id other than one this intent's
        # observation reserved (R1), nor one another intent's observation
        # reserved (R3). Transition-versus-transition duplicates across
        # intents stay accepted -- legacy behaviour, unchanged here.
        observations = self._submission_observations
        error = broker_ownership_error(
            intent_id=record.client_order_id,
            broker_order_id=record.broker_order_id,
            source=OwnershipSource.TRANSITION,
            transition_broker_order_id=current.broker_order_id,
            transition_holders=self._transition_holders,
            observation_owners=observations.owners,
            observation_reservations=observations.reservations)
        if error is not None:
            raise MutationJournalError(
                f"submission transition for {record.client_order_id!r} "
                f"refused before any byte was written: {error}")
        return current

    def _publish_submission_transition_locked(
            self, record: TransitionRecord,
            current: "_SubmissionWriteState") -> None:
        """
        Advance the intent to the state just made durable. Lock must be
        held; called only after the durable append returned. The broker
        order id carries forward exactly as replay carries it.
        """
        broker_order_id = record.broker_order_id or current.broker_order_id
        self._submission_states[record.client_order_id] = (
            _SubmissionWriteState(state=record.state,
                                  broker_order_id=broker_order_id))
        if broker_order_id is not None:
            self._transition_holders.setdefault(
                broker_order_id, set()).add(record.client_order_id)
        # FULL D8: owning_ack_seq. Stored inside this helper, which runs
        # before `_commit_locked`, so it is covered by R-W1.
        if record.state is JournalState.ACKNOWLEDGED:
            self._ack_position_by_cid[record.client_order_id] = record.seq

    # -- cancellation records -------------------------------------------
    #
    # SEPARATE METHODS, NOT UNION DISPATCH ON `append_prepared`. A
    # cancellation and a submission are different records with different
    # contextual preconditions, and one entry point taking either would make
    # the call site the only place the difference is visible. These also
    # carry a check the submit pair does not need: a submission's identity
    # is derived from the intent, while a cancellation's identity and
    # journal context are supplied, so the writer has to check what the
    # caller claims about this journal. Both families share the
    # duplicate-PREPARED, known-identity and current-predecessor checks.
    #
    # NOTHING HERE REACHES A BROKER. No client, no lookup, no permit, no
    # authority, no lease. These record what a caller intends to do and what
    # it observed; doing it is a different layer's job and does not exist
    # yet.

    def append_cancel_prepared(self, record: CancelPreparedRecord) -> None:
        """
        Append one durable cancellation PREPARED record.

        WHAT THE CALLER GETS: when this returns, the record is on the device
        and a later replay will reconstruct it. A raise means the caller must
        not treat the cancellation as recorded, and -- once a boundary exists
        -- must not attempt it.

        WHY THE WRITER RE-CHECKS WHAT THE RECORD ALREADY CARRIES. The record
        layer proves the record CLAIMS a PAPER mode and a well-formed
        fingerprint. Only the writer can prove the claim matches THIS open
        journal, because only the writer holds the header identity it was
        opened with. Those two facts are independent, and a record that is
        internally perfect can still belong to another account or another
        destination.

        Raises:
            JournalRecordError: the record is malformed. Raised by the
                serializer, before the lock and before any byte.
            MutationJournalError: the writer is not ready, the record does
                not belong to this journal, the cancellation is already
                known, or the sequence has moved. The journal is untouched
                and the writer stays READY -- a caller's mistake is not a
                durability failure and must not poison anything.
            JournalDurabilityError: the write or the barrier failed. The
                writer is POISONED.
        """
        # Structural validation first, deliberately OUTSIDE the lock: a
        # malformed record should not make a well-formed one wait, and this
        # raises before anything can be observed.
        # R-W1 CE-3: exact input snapshot, before the lock.
        record = _rw1_canonical_record(record, CancelPreparedRecord)
        payload = serialize_cancel_prepared(record)

        with self._lock:
            self._require_ready()
            self._require_journal_context(
                mode=record.mode,
                fingerprint=record.account_fingerprint,
                what="cancellation PREPARED",
            )

            self._require_cancel_prepared_locked(record)
            self._append_payload_locked(payload, record.seq)
            self._publish_cancel_prepared_locked(record)
            self._commit_locked(record.seq)  # R-W1

    def append_cancel_prepared_at_next_seq(self, record: CancelPreparedRecord
                                           ) -> CancelPreparedRecord:
        """
        Append one cancellation PREPARED at this journal's next sequence.

        Every check the exact-sequence form makes is made here too, in the
        same order and inside the same critical section -- the only
        difference is who chooses the sequence. Returns the durable record.

        Serialisation happens under the lock rather than before it, because
        the payload cannot be built until the sequence is known. That is a
        deliberate trade: the atomic path gives up "a malformed record fails
        before contention" to gain "no valid append fails on timing".
        """
        # R-W1 CE-3: exact input snapshot, before the lock.
        record = _rw1_canonical_record(record, CancelPreparedRecord)
        with self._lock:
            self._require_ready()
            record = record._replace(seq=self._next_seq)
            payload = serialize_cancel_prepared(record)
            self._require_cancel_prepared_locked(record)
            self._append_payload_locked(payload, record.seq)
            self._publish_cancel_prepared_locked(record)
            self._commit_locked(record.seq)  # R-W1
            return record

    def _require_cancel_prepared_locked(
            self, record: CancelPreparedRecord) -> None:
        """
        Every precondition for a cancellation PREPARED. Lock must be held.

        Shared by both append forms so the two can never drift into
        disagreeing about what a cancellation may claim about this journal.
        """
        self._require_journal_context(
            mode=record.mode,
            fingerprint=record.account_fingerprint,
            what="cancellation PREPARED",
        )

        # NOT IDEMPOTENT, ON PURPOSE. Replay treats a second PREPARED
        # for one `cancel_id` as an integrity failure, so accepting one
        # here -- even byte-identical -- would durably create a journal
        # this build cannot read back. A repeat is a caller bug, and the
        # honest answer is to refuse it while the journal is still good.
        # FULL D8: a target any D8 record names is never cancelled again by
        # the legacy path (no second DELETE across the two families).
        if record.target_broker_order_id in self._d8_state.targets:
            raise MutationJournalError(
                f"cancellation {record.cancel_id!r} names a target that a D8 "
                f"shutdown attempt already holds. Refused before any byte.")
        if record.cancel_id in self._cancel_states:
            known = self._cancel_states[record.cancel_id]
            raise MutationJournalError(
                f"cancellation {record.cancel_id!r} is already recorded "
                f"in this journal (target "
                f"{known.target_broker_order_id!r}, state "
                f"{known.state.value}). A second PREPARED for one "
                f"cancellation id is what replay refuses to read, so it "
                f"is refused here while the journal is still readable."
            )

    def _publish_cancel_prepared_locked(
            self, record: CancelPreparedRecord) -> None:
        """
        Record that this cancellation now exists. Lock must be held.

        CALLED ONLY AFTER THE DURABLE APPEND RETURNED, and only from inside
        the critical section that performed it. Publishing after the lock is
        released would leave a window in which a second caller sees no
        PREPARED for this identity, takes the next sequence and writes a
        duplicate -- which replay then refuses, leaving a journal no process
        can resume.
        """
        self._cancel_states[record.cancel_id] = _CancelWriteState(
            target_broker_order_id=record.target_broker_order_id,
            state=CancelJournalState.PREPARED,
        )

    def append_cancel_transition(self, record: CancelTransitionRecord) -> None:
        """
        Append one durable outcome for a cancellation already PREPARED here.

        THE JOURNAL CONTEXT IS INHERITED, NOT REPEATED. A
        `CancelTransitionRecord` carries no mode and no account fingerprint,
        which is not an omission to work around: the transition is bound to
        this journal THROUGH its `cancel_id`, whose PREPARED already proved
        the binding under this same lock. Re-stating the account on every
        outcome would create a second copy that could disagree with the
        first, and the only way to check it would be against the same writer
        field the PREPARED was checked against.

        ONE OUTCOME, AND THE TABLE SAYS SO. `CANCEL_LEGAL_TRANSITIONS` gives
        PREPARED four successors and every other state none, so a
        cancellation that has been answered cannot be answered again. That
        is read from the record layer's table rather than re-asserted here,
        so widening the graph later is one edit in one place.

        Raises:
            JournalRecordError: malformed record, from the serializer.
            MutationJournalError: writer not ready, unknown cancellation,
                target mismatch, stale `prev_state`, illegal edge, or a
                moved sequence. Journal untouched, writer stays READY.
            JournalDurabilityError: write or barrier failed; writer POISONED.
        """
        # R-W1 CE-3: exact input snapshot, before the lock.
        record = _rw1_canonical_record(record, CancelTransitionRecord)
        payload = serialize_cancel_transition(record)

        with self._lock:
            self._require_ready()
            current = self._require_cancel_transition_locked(record)
            self._append_payload_locked(payload, record.seq)
            self._publish_cancel_transition_locked(record, current)
            self._commit_locked(record.seq)  # R-W1

    def append_cancel_transition_at_next_seq(
            self, record: CancelTransitionRecord) -> CancelTransitionRecord:
        """
        Append one cancellation outcome at this journal's next sequence.

        Identical preconditions to the exact-sequence form, in the same
        order and the same critical section. Returns the durable record.
        """
        # R-W1 CE-3: exact input snapshot, before the lock.
        record = _rw1_canonical_record(record, CancelTransitionRecord)
        with self._lock:
            self._require_ready()
            record = record._replace(seq=self._next_seq)
            payload = serialize_cancel_transition(record)
            current = self._require_cancel_transition_locked(record)
            self._append_payload_locked(payload, record.seq)
            self._publish_cancel_transition_locked(record, current)
            self._commit_locked(record.seq)  # R-W1
            return record

    def _require_cancel_transition_locked(
            self, record: CancelTransitionRecord) -> "_CancelWriteState":
        """
        Every precondition for a cancellation outcome, returning the state it
        moves from. Lock must be held. Shared by both append forms.
        """
        current = self._cancel_states.get(record.cancel_id)
        if current is None:
            raise MutationJournalError(
                f"cancellation {record.cancel_id!r} has no PREPARED "
                f"record in this journal, so there is no attempt for "
                f"this outcome to describe. An outcome that precedes "
                f"its commitment is exactly what write-before-send "
                f"exists to prevent."
            )

        if record.target_broker_order_id != current.target_broker_order_id:
            raise MutationJournalError(
                f"cancellation {record.cancel_id!r} was prepared against "
                f"broker order {current.target_broker_order_id!r}, but "
                f"this outcome names {record.target_broker_order_id!r}. "
                f"The target is not re-resolved and never corrected: a "
                f"mismatch means the caller is describing a different "
                f"order than the one this cancellation committed to."
            )

        if record.prev_state is not current.state:
            raise MutationJournalError(
                f"cancellation {record.cancel_id!r} is currently "
                f"{current.state.value}, but this outcome claims a "
                f"previous state of {record.prev_state.value}. There is "
                f"no last-write-wins here: a stale view must be refused "
                f"rather than overwrite what is already durable."
            )

        if record.state not in CANCEL_LEGAL_TRANSITIONS[current.state]:
            allowed = sorted(
                s.value for s in CANCEL_LEGAL_TRANSITIONS[current.state])
            raise MutationJournalError(
                f"cancellation {record.cancel_id!r} cannot move from "
                f"{current.state.value} to {record.state.value}. Legal "
                f"next states from {current.state.value}: "
                f"{allowed or 'none -- it is settled'}."
            )
        return current

    def _publish_cancel_transition_locked(
            self, record: CancelTransitionRecord,
            current: "_CancelWriteState") -> None:
        """
        Durable first, then remembered -- same order, same reason as the
        PREPARED publication. Lock must be held.
        """
        self._cancel_states[record.cancel_id] = _CancelWriteState(
            target_broker_order_id=current.target_broker_order_id,
            state=record.state,
        )

    def append_risk_baseline_at_next_seq(
            self, record: RiskBaselineRecord) -> RiskBaselineRecord:
        """
        Append one durable circuit-breaker risk baseline at the next seq.

        ATOMIC FORM ONLY. There is deliberately no exact-sequence primitive
        for this family: nothing needs to choose a baseline's sequence, and
        every extra append method is surface the scope census must pin.

        THE SUCCESSOR RULE IS THE RECORD LAYER'S, NOT A COPY. The writer
        refuses exactly what replay would refuse -- a second INITIAL, a
        session or week that does not move forward, a peak that does not
        rise -- because appending one would durably create a journal no
        process can read back.

        A BASELINE IS NOT MUTATION DEBT, and nothing here touches cancel or
        submission state. Returns the durable record.

        Raises:
            JournalRecordError: malformed record, from the serializer.
            MutationJournalError: writer not ready, wrong journal context, or
                a successor replay would reject. Journal untouched, writer
                stays READY.
            JournalDurabilityError: write or barrier failed; writer POISONED.
        """
        # R-W1 CE-3: exact input snapshot, before the lock.
        record = _rw1_canonical_record(record, RiskBaselineRecord)
        with self._lock:
            self._require_ready()
            record = record._replace(seq=self._next_seq)
            payload = serialize_risk_baseline(record)
            self._require_journal_context(
                mode=record.mode,
                fingerprint=record.account_fingerprint,
                what="risk baseline",
            )
            error = risk_baseline_successor_error(self._risk_baselines,
                                                  record)
            if error is not None:
                raise MutationJournalError(
                    f"risk baseline refused before any byte was written: "
                    f"{error}")
            self._append_payload_locked(payload, record.seq)
            # Durable first, then remembered -- the cancel family's order.
            self._risk_baselines = apply_risk_baseline(self._risk_baselines,
                                                       record)
            self._commit_locked(record.seq)  # R-W1
            return record

    def append_risk_trip_accepted_at_next_seq(
            self, record: RiskTripAcceptedRecord) -> RiskTripAcceptedRecord:
        """
        Durably accept one circuit-breaker trip at the next seq.

        ATOMIC FORM ONLY, like the baseline family. The successor rule is the
        record layer's `risk_trip_successor_error`, the one replay applies:
        while an accepted trip is unresolved -- and nothing resolves one yet
        -- any second record is refused, identical or not.

        NOT MUTATION DEBT, and nothing here touches submission, cancel or
        baseline state. Returns the durable record.

        Raises:
            JournalRecordError: malformed record, from the serializer.
            MutationJournalError: writer not ready, wrong journal context, or
                an accepted trip already exists. Journal untouched, writer
                stays READY.
            JournalDurabilityError: write or barrier failed; writer POISONED.
        """
        # R-W1 CE-3: exact input snapshot, before the lock.
        record = _rw1_canonical_record(record, RiskTripAcceptedRecord)
        with self._lock:
            self._require_ready()
            record = record._replace(seq=self._next_seq)
            payload = serialize_risk_trip_accepted(record)
            require_risk_trip_key_matches(record)
            self._require_journal_context(
                mode=record.mode,
                fingerprint=record.account_fingerprint,
                what="accepted risk trip",
            )
            error = risk_trip_successor_error(self._risk_trip, record)
            if error is not None:
                raise MutationJournalError(
                    f"accepted risk trip refused before any byte was "
                    f"written: {error}")
            self._append_payload_locked(payload, record.seq)
            # Durable first, then remembered.
            self._risk_trip = record
            self._commit_locked(record.seq)  # R-W1
            return record

    def append_liquidation_prepared_at_next_seq(
            self, record: LiquidationPreparedRecord
            ) -> LiquidationPreparedRecord:
        """
        Durably record ONE liquidation attempt's intent at the next seq.

        ATOMIC, UNDER THE ONE APPEND LOCK -- the same lock every other
        family takes, so no second lock exists and eligibility cannot be
        decided by one thread while another appends. Every check below runs
        against THIS writer's authoritative state, under that lock:

            READY -> next seq assigned -> full record validation (PAPER
            only) -> attempt id is the digest of its facts -> journal
            account and mode -> bound to THIS writer's durable accepted
            trip (key, seq, exact HALT status) -> no attempt already
            durable -> append + durability barrier -> publish

        ONE ATTEMPT PER ACCEPTED TRIP PER JOURNAL. Two runtimes that share
        this writer cannot both reserve one: the second finds the first
        under the same lock. A separately opened journal on the same file
        is refused by the existing exclusive file lock.

        Pre-write refusal writes nothing, consumes no sequence and publishes
        nothing. A write or barrier failure POISONS the writer (existing
        semantics) and publishes nothing; bytes may be on disk, so only a
        verified reopen can say what happened -- never a retry here.

        NOT PERMISSION TO SEND, AND NOT IDEMPOTENCY. Once durable, the
        attempt is outstanding: replay treats its broker outcome as unknown
        even if no broker call ever followed.

        Raises:
            JournalRecordError: malformed record, from the serializer.
            MutationJournalError: writer not READY, wrong journal context,
                id not derived from its facts, no or mismatched accepted
                trip, or an attempt already durable. Journal untouched.
            JournalDurabilityError: write or barrier failed; writer POISONED.
        """
        # R-W1 CE-3: exact input snapshot, before the lock.
        record = _rw1_canonical_record(record, LiquidationPreparedRecord)
        with self._lock:
            self._require_ready()
            record = record._replace(seq=self._next_seq)
            payload = serialize_liquidation_prepared(record)
            require_liquidation_attempt_id_matches(record)
            self._require_journal_context(
                mode=record.mode,
                fingerprint=record.account_fingerprint,
                what="liquidation prepared",
            )
            error = liquidation_prepared_error(
                self._risk_trip, self._liquidation_attempt, record)
            if error is not None:
                raise MutationJournalError(
                    f"liquidation PREPARED refused before any byte was "
                    f"written: {error}")
            try:
                self._append_payload_locked(payload, record.seq)
                # Durable first, then published.
                self._liquidation_attempt = record
                self._commit_locked(record.seq)  # R-W1
            except BaseException:
                # FAIL CLOSED BETWEEN DURABILITY AND PUBLICATION. The helper
                # advances `_next_seq` only after the barrier, so an advanced
                # sequence means the PREPARED may be durable. If it was not
                # published, this writer would otherwise stay READY and grant
                # a second reservation for the same trip: POISON it, so only
                # a verified reopen -- which finds the durable row -- can
                # continue. A refusal before any write leaves `_next_seq`
                # unchanged and the writer READY; a write or barrier failure
                # was already poisoned by the helper.
                if self._next_seq != record.seq \
                        and self._liquidation_attempt is not record:
                    self._poison()
                raise
            return record

    def append_liquidation_outcome_at_next_seq(
            self, record: LiquidationOutcomeRecord
            ) -> LiquidationOutcomeRecord:
        """
        Durably record the ONE outcome of the durable liquidation attempt.

        ATOMIC, UNDER THE ONE APPEND LOCK, against THIS writer's state:

            READY -> next seq assigned -> full record validation (PAPER
            only) -> journal account and mode -> bound to THIS writer's
            durable PREPARED (attempt, PREPARED seq, trip key and seq,
            exact HALT) -> no outcome already durable -> append + barrier
            -> publish

        PREPARED -> EXACTLY ONE OUTCOME. A second, identical or
        conflicting, is refused. NO OUTCOME CLEARS DEBT: the PREPARED stays
        the reservation, no new attempt becomes eligible, and nothing here
        re-arms anything.

        Pre-write refusal writes nothing, consumes no sequence, publishes
        nothing and leaves the writer READY. Once a write may have begun,
        the shared helper poisons on any failure before the sequence
        advances; and a failure after durability but before publication
        poisons here -- so a writer that may hold a durable outcome it has
        not published can never accept a second one.

        Raises:
            JournalRecordError: malformed record, from the serializer.
            MutationJournalError: writer not READY, wrong journal context,
                no or mismatched PREPARED, or an outcome already durable.
            JournalDurabilityError: write or barrier failed; writer POISONED.
        """
        # R-W1 CE-3: exact input snapshot, before the lock.
        record = _rw1_canonical_record(record, LiquidationOutcomeRecord)
        with self._lock:
            self._require_ready()
            record = record._replace(seq=self._next_seq)
            payload = serialize_liquidation_outcome(record)
            self._require_journal_context(
                mode=record.mode,
                fingerprint=record.account_fingerprint,
                what="liquidation outcome",
            )
            error = liquidation_outcome_error(
                self._liquidation_attempt, self._liquidation_outcome, record)
            if error is not None:
                raise MutationJournalError(
                    f"liquidation outcome refused before any byte was "
                    f"written: {error}")
            try:
                self._append_payload_locked(payload, record.seq)
                # Durable first, then published.
                self._liquidation_outcome = record
                self._commit_locked(record.seq)  # R-W1
            except BaseException:
                # FAIL CLOSED BETWEEN DURABILITY AND PUBLICATION, exactly as
                # for the PREPARED: an advanced sequence means the outcome
                # may be durable, and an unpublished durable outcome must
                # not leave this writer READY to accept another.
                if self._next_seq != record.seq \
                        and self._liquidation_outcome is not record:
                    self._poison()
                raise
            return record

    def append_liquidation_recovery_observation_at_next_seq(
            self, record: LiquidationRecoveryObservationRecord
            ) -> LiquidationRecoveryObservationRecord:
        """
        Durably record ONE read-only lookup of ONE attributed close order.

        ATOMIC, UNDER THE ONE APPEND LOCK, against THIS writer's state:

            READY -> next seq assigned -> full record validation (PAPER
            only) -> journal account and mode -> bound to THIS writer's
            durable PREPARED and its durable ACKNOWLEDGED outcome -> the
            order is exactly one SUCCEEDED entry of that outcome (and, on
            FOUND, the same symbol) -> not timestamped before the outcome ->
            append + barrier -> publish the latest-per-order summary

        REPEATABLE, NEVER RESOLVING. A later read of the same order is new
        evidence at a new sequence; nothing is deduplicated, overwritten on
        disk or assumed monotonic. No observation -- whatever the status --
        clears debt, restores authority, releases the reservation, changes
        HALT or makes a new attempt eligible.

        Pre-write refusal writes nothing, consumes no sequence, publishes
        nothing and leaves the writer READY. Once a write may have begun,
        the shared helper poisons on any failure before the sequence
        advances; and a failure after durability but before publication
        poisons here, so no READY writer holds a stale summary after an
        append that may be durable.

        Raises:
            JournalRecordError: malformed record, from the serializer.
            MutationJournalError: writer not READY, wrong journal context,
                no or mismatched PREPARED or outcome, or an order the
                outcome does not attribute. Journal untouched.
            JournalDurabilityError: write or barrier failed; writer POISONED.
        """
        # R-W1 CE-3: exact input snapshot, before the lock.
        record = _rw1_canonical_record(
            record, LiquidationRecoveryObservationRecord)
        with self._lock:
            self._require_ready()
            record = record._replace(seq=self._next_seq)
            payload = serialize_liquidation_recovery(record)
            self._require_journal_context(
                mode=record.mode,
                fingerprint=record.account_fingerprint,
                what="liquidation recovery observation",
            )
            error = liquidation_recovery_error(
                self._liquidation_attempt, self._liquidation_outcome, record)
            if error is not None:
                raise MutationJournalError(
                    f"liquidation recovery observation refused before any "
                    f"byte was written: {error}")
            published = apply_liquidation_recovery(
                self._liquidation_recovery, record)
            try:
                self._append_payload_locked(payload, record.seq)
                # Durable first, then published.
                self._liquidation_recovery = published
                self._commit_locked(record.seq)  # R-W1
            except BaseException:
                # FAIL CLOSED BETWEEN DURABILITY AND PUBLICATION, as for the
                # outcome: an advanced sequence means the observation may be
                # durable, and a READY writer must never hold a summary that
                # replay of its own file would contradict.
                if self._next_seq != record.seq \
                        and self._liquidation_recovery is not published:
                    self._poison()
                raise
            return record

    def append_submission_observation_at_next_seq(
            self, record: SubmissionRecoveryObservationRecord
            ) -> SubmissionRecoveryObservationRecord:
        """
        Durably record ONE read-only lookup of ONE submission obligation
        (F17 Slice D). EVIDENCE ONLY, NON-RESOLVING, UNWIRED.

        ATOMIC, UNDER THE ONE APPEND LOCK, against THIS writer's state --
        never a caller-supplied replay:

            READY -> next seq assigned -> full field-domain validation ->
            journal account and mode -> bound to THIS writer's durable
            PREPARED (sequence AND content digest), current blocking state,
            time floor, quantity bounds -> the shared ownership rule for the
            attributed id and any check-only candidate -> next family state
            built, UNPUBLISHED -> the shared framing and complete-frame
            length check -> write + barrier -> publish

        No observation changes an intent's state, a debt tuple, HALT or
        authority. Pre-write refusal -- semantic or size -- writes nothing,
        consumes no sequence, publishes nothing and leaves the writer READY.
        Once a write may have begun the shared helper poisons on failure,
        and a failure after durability but before publication poisons here.

        Raises:
            MutationJournalError: malformed record (field-specific message),
                writer not READY, wrong journal context, no or mismatched
                PREPARED, ineligible state, ownership conflict, or a framed
                line over `MAX_RECORD_BYTES`. Journal untouched.
            JournalDurabilityError: write or barrier failed; POISONED.
        """
        # R-W1 CE-3: exact input snapshot, before the lock.
        record = _rw1_canonical_record(
            record, SubmissionRecoveryObservationRecord)
        with self._lock:
            self._require_ready()
            record = record._replace(seq=self._next_seq)
            try:
                payload = serialize_submission_observation(record)
            except JournalRecordError as exc:
                raise MutationJournalError(
                    f"submission observation refused before any byte was "
                    f"written: {exc}") from exc
            self._require_journal_context(
                mode=record.mode,
                fingerprint=record.account_fingerprint,
                what="submission observation",
            )
            held = self._submission_states.get(record.client_order_id)
            prepared, digest = self._submission_bindings.get(
                record.client_order_id, (None, None))
            error = submission_observation_error(
                prepared=prepared, prepared_digest=digest,
                current_state=None if held is None else held.state,
                record=record)
            observations = self._submission_observations
            for claimed in (record.broker_order_id,
                            record.candidate_broker_order_id):
                if error is None:
                    error = broker_ownership_error(
                        intent_id=record.client_order_id,
                        broker_order_id=claimed,
                        source=OwnershipSource.OBSERVATION,
                        transition_broker_order_id=held.broker_order_id,
                        transition_holders=self._transition_holders,
                        observation_owners=observations.owners,
                        observation_reservations=observations.reservations)
            if error is not None:
                raise MutationJournalError(
                    f"submission observation refused before any byte was "
                    f"written: {error}")
            published = apply_submission_observation(observations, record)
            try:
                self._append_payload_locked(payload, record.seq)
                # Durable first, then published.
                self._submission_observations = published
                self._commit_locked(record.seq)  # R-W1
            except BaseException:
                # FAIL CLOSED BETWEEN DURABILITY AND PUBLICATION. An advanced
                # sequence means the record may be durable, and a READY
                # writer must never hold ownership history that replay of
                # its own file would contradict.
                if self._next_seq != record.seq \
                        and self._submission_observations is not published:
                    self._poison()
                raise
            return record

    def append_submission_determination_at_next_seq(
            self, record: SubmissionDeterminationRecord
            ) -> SubmissionDeterminationRecord:
        """
        Durably record ONE check-only submission determination (F17 S1
        Stage 1). EVIDENCE ONLY, NON-DISCHARGING, UNWIRED.

        ATOMIC, UNDER THE ONE APPEND LOCK, against THIS writer's state --
        never a caller-supplied replay:

            READY -> next seq assigned -> full field-domain validation ->
            `submission_determination_error` (journal context, PREPARED
            binding, state, the UNCHANGED ownership rule on the candidate,
            liquidation creators, candidate history, cancellation-reference
            snapshot, sweep disclosure) -> next family state built,
            UNPUBLISHED -> framing and length check -> write + barrier ->
            publish

        No determination changes an intent's state, a debt tuple, any
        ownership index, HALT or authority. Pre-write refusal writes nothing,
        consumes no sequence, publishes nothing and leaves the writer READY.
        A failure after durability but before publication poisons.

        Raises:
            MutationJournalError: malformed record, writer not READY, or a
                refused check (its reason token is in the message). Journal
                untouched.
            JournalDurabilityError: write or barrier failed; POISONED.
        """
        # R-W1 CE-3: exact input snapshot, before the lock.
        record = _rw1_canonical_record(record, SubmissionDeterminationRecord)
        with self._lock:
            self._require_ready()
            record = record._replace(seq=self._next_seq)
            try:
                payload = serialize_submission_determination(record)
            except JournalRecordError as exc:
                raise MutationJournalError(
                    f"submission determination refused before any byte was "
                    f"written (record_invalid): {exc}") from exc
            held = self._submission_states.get(record.client_order_id)
            prepared, digest = self._submission_bindings.get(
                record.client_order_id, (None, None))
            determinations = self._submission_determinations
            refusal = submission_determination_error(
                record=record,
                journal_fingerprint=self._fingerprint,
                journal_mode=self._mode,
                prepared=prepared, prepared_digest=digest,
                current_state=None if held is None else held.state,
                transition_broker_order_id=(
                    None if held is None else held.broker_order_id),
                transition_holders=self._transition_holders,
                observations=self._submission_observations,
                determinations=determinations,
                cancel_targets={cancel_id: entry.target_broker_order_id
                                for cancel_id, entry
                                in self._cancel_states.items()},
                liquidation_created=liquidation_created_order_ids(
                    self._liquidation_outcome, self._liquidation_recovery),
                liquidation_sweep=liquidation_sweep_present(
                    self._liquidation_attempt))
            if refusal is not None:
                reason, message = refusal
                raise MutationJournalError(
                    f"submission determination refused before any byte was "
                    f"written ({reason.value}): {message}")
            published = apply_submission_determination(determinations,
                                                        record)
            try:
                self._append_payload_locked(payload, record.seq)
                # Durable first, then published.
                self._submission_determinations = published
                self._commit_locked(record.seq)  # R-W1
            except BaseException:
                # FAIL CLOSED BETWEEN DURABILITY AND PUBLICATION, exactly as
                # the observation append does.
                if self._next_seq != record.seq \
                        and self._submission_determinations is not published:
                    self._poison()
                raise
            return record


    # -- FULL D8: epoch and shutdown-cancellation records ------------------
    #
    # EIGHT APPENDS, EACH THE UNCHANGED R-W1 TEMPLATE: CE-3 snapshot before
    # L7; then READY -> seq -> serialize -> every precondition (shared pure
    # rule `d8_record_error`, identical to replay's) -> the next family state
    # built UNPUBLISHED -> ARM + write + barrier -> publish -> commit last.
    # Any refusal before the arm writes nothing and leaves the writer READY.

    def try_read_state(self, *, timeout: float) -> Optional[WriterState]:
        """
        DIAGNOSTIC. One bounded acquisition of the writer lock; the state, or
        None if it was not acquired within *timeout*. Never a permission or
        evidence predicate. `0 < timeout < inf`.
        """
        if type(timeout) not in (int, float) or isinstance(timeout, bool) \
                or not (0.0 < float(timeout) < float("inf")):
            raise ValueError("timeout must satisfy 0 < timeout < inf")
        if not self._lock.acquire(timeout=float(timeout)):
            return None
        try:
            return self._state
        finally:
            self._lock.release()

    def _d8_context_locked(self) -> D8OwnershipContext:
        intents = {
            cid: (held.state, held.broker_order_id,
                  self._submission_bindings[cid][0].seq)
            for cid, held in self._submission_states.items()}
        return D8OwnershipContext(
            header_fingerprint=self._fingerprint, header_mode=self._mode,
            intents=intents, ack_seqs=dict(self._ack_position_by_cid),
            legacy_cancel_targets=frozenset(
                c.target_broker_order_id
                for c in self._cancel_states.values()),
            transition_holders=self._transition_holders,
            observations=self._submission_observations,
            liquidation_present=self._liquidation_attempt is not None)

    def d8_inventory_snapshot(self):
        """
        The journal-only D8 selection snapshot, under the writer lock, from
        a READY writer with THIS process's epoch. No broker listing, no
        absence claim. Refuses (private `D8SnapshotRefused`) otherwise; the
        READY and epoch checks and the read share ONE lock hold.
        """
        with self._lock:
            if self._state is not WriterState.READY:
                raise D8SnapshotRefused(
                    "D8 selection snapshot refused: the writer is %s "
                    "(nothing read; replay decides)" % self._state.value,
                    epoch_absent=False, writer_state=self._state.value)
            if self._epoch is None:
                raise D8SnapshotRefused(
                    "D8 selection snapshot refused: this process opened no "
                    "epoch (nothing read)", epoch_absent=True,
                    writer_state=self._state.value)
            return d8_inventory(self._d8_state, self._d8_context_locked(),
                                self._next_seq)

    def _require_d8_locked(self, record, what: str) -> D8JournalState:
        """Every D8 precondition; returns the UNPUBLISHED next state."""
        if type(record) is not ProcessEpochOpenedRecord:
            if self._epoch is None \
                    or record.process_epoch != self._epoch.process_epoch:
                raise MutationJournalError(
                    f"{what} refused before any byte was written: it does "
                    f"not carry this process's opened epoch.")
        if hasattr(record, "account_fingerprint"):
            self._require_journal_context(
                mode=record.mode, fingerprint=record.account_fingerprint,
                what=what)
        error = d8_pass_digest_error(record) or d8_record_error(
            self._d8_state, record, self._d8_context_locked())
        if error is not None:
            raise MutationJournalError(
                f"{what} refused before any byte was written: {error}")
        return apply_d8_record(self._d8_state, record)

    def append_process_epoch_opened_at_next_seq(
            self, record: ProcessEpochOpenedRecord, *,
            expected_next_seq: int) -> ProcessEpochOpenedRecord:
        """
        Durably open THIS process's epoch (startup step 7a). At most one per
        writer; refused before any byte unless the journal has not advanced
        since the verified startup replay (`expected_next_seq`).
        """
        record = _rw1_canonical_record(record, ProcessEpochOpenedRecord)
        with self._lock:
            self._require_ready()
            if type(expected_next_seq) is not int \
                    or self._next_seq != expected_next_seq:
                raise MutationJournalError(
                    "process epoch refused before any byte was written: the "
                    "journal advanced since the startup replay.")
            if self._epoch is not None:
                raise MutationJournalError(
                    "process epoch refused before any byte was written: this "
                    "writer already opened an epoch.")
            record = record._replace(seq=self._next_seq)
            payload = serialize_process_epoch_opened(record)
            published = self._require_d8_locked(record, "process epoch")
            self._append_payload_locked(payload, record.seq)
            self._d8_state = published
            self._epoch = record
            self._commit_locked(record.seq)  # R-W1
            return record

    def append_d8_pass_opened_at_next_seq(
            self, record: D8PassOpenedRecord) -> D8PassOpenedRecord:
        """Durably append one `d8_pass_opened_v1` (R-W1 template)."""
        record = _rw1_canonical_record(record, D8PassOpenedRecord)
        with self._lock:
            self._require_ready()
            record = record._replace(seq=self._next_seq)
            payload = serialize_d8_pass_opened(record)
            published = self._require_d8_locked(record, "D8 pass opened")
            self._append_payload_locked(payload, record.seq)
            self._d8_state = published
            self._commit_locked(record.seq)  # R-W1
            return record

    def append_d8_pass_not_run_at_next_seq(
            self, *, operation_id: str, reason, recorded_at
    ) -> Optional[D8PassNotRunRecord]:
        """
        Durably append one `d8_pass_not_run_v1` for THIS process's epoch,
        or return None having written NOTHING when this process opened no
        epoch (R-20: an in-memory outcome only).

        ONE LOCK HOLD. The epoch is read, bound into the record and the
        record appended under the same writer lock, so there is no
        check-then-use gap and no caller ever reads writer epoch state.
        Every other precondition is the R-W1 template's.
        """
        # R-W1: every CALLER-supplied value is snapshotted and validated
        # before the lock. The draft's epoch is a canonical placeholder that
        # is ALWAYS replaced under the lock by this writer's own epoch.
        draft = _rw1_canonical_record(D8PassNotRunRecord(
            journal_schema=JOURNAL_SCHEMA, seq=1,
            process_epoch=_D8_EPOCH_PLACEHOLDER,
            operation_id=operation_id, reason=reason,
            recorded_at=recorded_at), D8PassNotRunRecord)
        with self._lock:
            self._require_ready()
            if self._epoch is None:
                return None
            record = draft._replace(process_epoch=self._epoch.process_epoch)
            record = record._replace(seq=self._next_seq)
            payload = serialize_d8_pass_not_run(record)
            published = self._require_d8_locked(record, "D8 pass not run")
            self._append_payload_locked(payload, record.seq)
            self._d8_state = published
            self._commit_locked(record.seq)  # R-W1
            return record

    def append_d8_target_admitted_at_next_seq(
            self, record: D8TargetAdmittedRecord) -> D8TargetAdmittedRecord:
        """Durably append one `d8_target_admitted_v1` (R-W1 template)."""
        record = _rw1_canonical_record(record, D8TargetAdmittedRecord)
        with self._lock:
            self._require_ready()
            record = record._replace(seq=self._next_seq)
            payload = serialize_d8_target_admitted(record)
            published = self._require_d8_locked(record, "D8 target admitted")
            self._append_payload_locked(payload, record.seq)
            self._d8_state = published
            self._commit_locked(record.seq)  # R-W1
            return record

    def append_d8_target_skip_at_next_seq(
            self, record: D8TargetSkipRecord) -> D8TargetSkipRecord:
        """Durably append one `d8_target_skip_v1` (R-W1 template)."""
        record = _rw1_canonical_record(record, D8TargetSkipRecord)
        with self._lock:
            self._require_ready()
            record = record._replace(seq=self._next_seq)
            payload = serialize_d8_target_skip(record)
            published = self._require_d8_locked(record, "D8 target skip")
            self._append_payload_locked(payload, record.seq)
            self._d8_state = published
            self._commit_locked(record.seq)  # R-W1
            return record

    def append_d8_cancel_prepared_at_next_seq(
            self, record: D8CancelPreparedRecord) -> D8CancelPreparedRecord:
        """Durably append one `d8_cancel_prepared_v1` (R-W1 template)."""
        record = _rw1_canonical_record(record, D8CancelPreparedRecord)
        with self._lock:
            self._require_ready()
            record = record._replace(seq=self._next_seq)
            payload = serialize_d8_cancel_prepared(record)
            published = self._require_d8_locked(record, "D8 cancel PREPARED")
            self._append_payload_locked(payload, record.seq)
            self._d8_state = published
            self._commit_locked(record.seq)  # R-W1
            return record

    def append_d8_cancel_transition_at_next_seq(
            self, record: D8CancelTransitionRecord) -> D8CancelTransitionRecord:
        """Durably append one `d8_cancel_transition_v1` (R-W1 template)."""
        record = _rw1_canonical_record(record, D8CancelTransitionRecord)
        with self._lock:
            self._require_ready()
            record = record._replace(seq=self._next_seq)
            payload = serialize_d8_cancel_transition(record)
            published = self._require_d8_locked(record, "D8 cancel transition")
            self._append_payload_locked(payload, record.seq)
            self._d8_state = published
            self._commit_locked(record.seq)  # R-W1
            return record

    def append_d8_pass_closed_at_next_seq(
            self, record: D8PassClosedRecord) -> D8PassClosedRecord:
        """Durably append one `d8_pass_closed_v1` (R-W1 template)."""
        record = _rw1_canonical_record(record, D8PassClosedRecord)
        with self._lock:
            self._require_ready()
            record = record._replace(seq=self._next_seq)
            payload = serialize_d8_pass_closed(record)
            published = self._require_d8_locked(record, "D8 pass closed")
            self._append_payload_locked(payload, record.seq)
            self._d8_state = published
            self._commit_locked(record.seq)  # R-W1
            return record

    def _require_journal_context(self, *, mode: JournalMode,
                                 fingerprint: str, what: str) -> None:
        """
        Require a record to belong to THIS open journal. Lock must be held.

        THE ACCOUNT IS COMPARED BY FINGERPRINT, and the writer holds no raw
        account id to compare instead -- `create` derives the fingerprint
        and keeps only that. So no message here can leak an account number,
        and neither value is printed: saying WHICH account mismatched adds
        nothing an operator can act on, and the fingerprint is not something
        to scatter through logs.

        MODE IS COMPARED BY IDENTITY, which became possible only once the
        duplicate `JournalMode` classes were consolidated. Before that the
        runtime's mode and the record layer's were different classes with
        equal values, and this check would have refused every correct call
        with an error whose type name matched.
        """
        if mode is not self._mode:
            raise MutationJournalError(
                f"this journal is {self._mode.value}, but the {what} record "
                f"is {getattr(mode, 'value', mode)!r}. A record is never "
                f"rewritten to match the journal it was handed to: the "
                f"disagreement means the caller's view of the destination "
                f"has diverged, and PAPER and LIVE are the one distinction "
                f"this system must never blur."
            )
        if fingerprint != self._fingerprint:
            raise MutationJournalError(
                f"the {what} record's account fingerprint does not match "
                f"this journal's. The journal is bound to one account, and "
                f"a record from another belongs in that account's journal, "
                f"not appended here. Neither fingerprint is printed."
            )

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
            # R-W1: close never erases unresolved durability.
            if self._state is not WriterState.POISONED \
                    and self._state is not WriterState.ARMED:
                self._state = WriterState.CLOSED

    def __enter__(self) -> "MutationJournalWriter":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()
