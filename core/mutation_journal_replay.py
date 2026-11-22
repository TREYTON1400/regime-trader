"""
mutation_journal_replay.py

Verified reopen and replay of an existing mutation journal (audit F17-3c).

WHAT THIS OWNS. Deciding whether an existing journal's LOCAL EVIDENCE can be
trusted enough to resume appending, and reconstructing what that evidence
says. Physical framing, strict JSON, canonical bytes, checksums, schema and
environment binding, journal-wide sequence continuity, semantic
deserialization, identity consistency and transition legality -- then handing
the same locked descriptor to F17-3b's writer.

THE INVARIANT. Stated as what the bytes actually support, which is narrower
than "this is the complete history of this account's orders":

    An existing journal becomes appendable only if EVERY physical byte of the
    CURRENT JOURNAL IMAGE, from offset zero through the final accepted
    record, has been validated; the file's LENGTH WAS UNCHANGED across the
    whole read window; and one exclusive flock has been held continuously
    from before the first read through adoption by the resumed writer.

All three parts are load-bearing. A contiguous verified prefix is what stops
an implementation quietly skipping a record it could not parse. Length
stability is what stops a file that moved under us being reported as a
complete shorter journal. Continuous ownership is what stops a cooperating
process writing between verification and use, which would make the
verification a lie. A verify-then-reopen sequence is a check-then-use race,
the same class of defect the F17-3b review found in `close()`, so it is
structurally excluded here rather than merely avoided.

WHAT REPLAY DOES NOT PROVE. Every one of these was demonstrated or reasoned
through in review, and none of them is closed by this module:

  * NOT A COMPLETE HISTORY. If whole records were lost before replay began
    and left a shorter journal that is internally consistent, nothing here
    can tell. Sequence numbers are self-describing, so a truncated journal
    is indistinguishable from a shorter one; detecting it would need an
    anchor outside the file, and there is none. "Verified" means the image
    read was coherent, never that it is all there ever was.
  * NOT A SNAPSHOT. `flock` is ADVISORY -- a process that never asks for the
    lock is not stopped by it. The length check catches truncation and
    growth during the read window, and framing plus checksums catch a
    concurrent writer whose bytes no longer verify. A writer that
    deliberately preserves the file's length AND writes valid canonical
    records with correct checksums and continuing sequence numbers is
    outside the guarantee: review produced exactly such a blend of two
    journal versions and replay accepted it. Solving that needs a snapshot
    primitive the OS does not offer for regular files, and this module does
    not pretend to have one.
  * NOT AUTHENTICATION -- see "CORRUPTION IS DETECTED, NEVER REPAIRED"
    below. A digest with no secret is recomputable by anyone who can
    rewrite the record it covers.
  * NOT DURABILITY EVIDENCE. Replay reads bytes. It makes no claim about
    which `fsync` or `F_FULLFSYNC` calls completed when the journal was
    written, and a surviving header is not proof that the directory entry
    was ever made durable.

REPLAY NEVER MODIFIES THE JOURNAL. It does not truncate, rewrite, repair, or
skip. The journal is authority evidence about orders that may exist at a
broker, and the moment it is most tempting to "clean up" a damaged tail is
exactly the moment an operator most needs the bytes.

WHAT THIS DOES NOT OWN.

  * THE BROKER. Nothing here contacts Alpaca, decides broker truth,
    reconciles an order, or authorises a submission. It reports local facts.
  * SUBMISSION PERMISSION. There is deliberately no `safe_to_submit`,
    `may_submit`, `resubmit` or equivalent on any result type. A replayed
    PREPARED means "may or may not have been submitted" -- see F17-3a's
    dual-reading rule -- and F17-5 must carry first-submit permission as
    process-local control flow, never derived from replayed state.
  * RECONCILIATION AND SYMBOL LOCKS. F17-5 and F17-7.

CORRUPTION IS DETECTED, NEVER REPAIRED. The checksum is a truncated SHA-256
with no secret: it detects ACCIDENTAL corruption, not malicious tampering.
Anyone able to rewrite a record can rewrite its checksum too, and nothing
here claims otherwise.
"""
from __future__ import annotations

import errno
import fcntl
import json
import os
import stat as stat_module
from types import MappingProxyType
from typing import Any, Mapping, NamedTuple, Optional, Tuple

from core.mutation_journal import (
    CHECKSUM_HEX_LENGTH,
    DEFAULT_JOURNAL_ROOT,
    FIRST_RECORD_SEQ,
    HEADER_SEQ,
    JOURNAL_FILE_MODE,
    JOURNAL_SCHEMA,
    MAX_RECORD_BYTES,
    JournalLockError,
    JournalMode,
    MutationJournalError,
    MutationJournalWriter,
    account_fingerprint,
    canonical_bytes,
    d8_pass_digest_error,
    payload_checksum,
    require_liquidation_attempt_id_matches,
    require_risk_trip_key_matches,
    resolve_paths,
    submission_prepared_digest,
)
from core.mutation_journal_record import (
    RECONCILIATION_STATES,
    TERMINAL_STATES,
    CANCEL_LEGAL_TRANSITIONS,
    CancelJournalState,
    CancelPreparedRecord,
    EMPTY_RISK_BASELINES,
    JournalState,
    PreparedRecord,
    JournalRecordError,
    RiskBaselineState,
    apply_risk_baseline,
    deserialize_cancel_prepared,
    deserialize_cancel_transition,
    deserialize_liquidation_outcome,
    deserialize_liquidation_prepared,
    deserialize_liquidation_recovery,
    deserialize_prepared,
    deserialize_risk_baseline,
    deserialize_risk_trip_accepted,
    risk_trip_successor_error,
    liquidation_outcome_error,
    liquidation_prepared_error,
    liquidation_recovery_error,
    apply_liquidation_recovery,
    LiquidationOutcomeRecord,
    LiquidationPreparedRecord,
    LiquidationRecoveryObservationRecord,
    RiskTripAcceptedRecord,
    deserialize_transition,
    prepared_records_conflict,
    EMPTY_SUBMISSION_OBSERVATIONS,
    OwnershipSource,
    SubmissionObservationState,
    apply_submission_observation,
    broker_ownership_error,
    deserialize_submission_observation,
    submission_observation_error,
    EMPTY_SUBMISSION_DETERMINATIONS,
    SubmissionDeterminationState,
    apply_submission_determination,
    deserialize_submission_determination,
    liquidation_created_order_ids,
    liquidation_sweep_present,
    submission_determination_error,
    D8_DESERIALIZERS,
    EMPTY_D8_STATE,
    D8JournalState,
    D8OwnershipContext,
    ProcessEpochOpenedRecord,
    apply_d8_record,
    d8_blocking_attempt_ids,
    d8_inventory,
    d8_record_error,
)
from core.order_intent import CLIENT_ORDER_ID_SCHEMA, OrderIntentError

__all__ = [
    "JournalReplayError",
    "JournalNotFoundError",
    "JournalIntegrityError",
    "JournalEnvironmentError",
    "JournalTailDamageError",
    "TailDamage",
    "IntentReplayState",
    "CancelReplayState",
    "CANCEL_RECONCILIATION_STATES",
    "ReplayResult",
    "ResumedJournal",
    "ENVELOPE_KEYS",
    "HEADER_KEYS",
    "resume_journal",
    "replay_inventory",
]


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------

class JournalReplayError(MutationJournalError):
    """Base for every refusal to trust an existing journal."""


class JournalNotFoundError(JournalReplayError):
    """
    No journal FILE exists at the resolved path. Nothing else.

    THE ONLY REPLAY OUTCOME FROM WHICH CREATION MAY BECOME REACHABLE, which
    is the entire reason this type exists. Before it, absence was reported
    as a plain `JournalReplayError` -- the base class of this family -- and
    so was indistinguishable BY TYPE from nine other conditions: a symlinked
    journal, one owned by another uid, one with a second hard link, a FIFO,
    a wrong file mode, a file replaced or removed after opening, any
    non-ENOENT open failure such as EACCES or EMFILE, and a `mode` argument
    that is not a `JournalMode` at all. Because `JournalIntegrityError`,
    `JournalEnvironmentError` and `JournalTailDamageError` all SUBCLASS the
    base, catching it would additionally have swallowed a corrupt journal,
    another account's journal and a torn tail.

    A caller deciding "may I create a new journal here?" on any of those
    would answer yes on evidence that says the opposite. Design review
    reproduced every one of them.

    NARROWED TO ABSENCE, DELIBERATELY. It is raised at exactly one site --
    `errno == ENOENT` from the journal's own `os.open` -- and nothing else
    is translated into it. In particular a directory that cannot be opened,
    a journal that disappears AFTER it was opened, and a permission failure
    are NOT absence: "could not inspect" must never be read as "does not
    exist".

    Subclassing `JournalReplayError` keeps `MutationJournalError` the single
    catchable root this module documents, so every existing caller is
    unaffected. Callers that must distinguish absence should catch THIS type
    and never match on message text.
    """


class JournalIntegrityError(JournalReplayError):
    """
    The journal's bytes do not form a trustworthy record.

    Framing, canonical bytes, JSON, checksum, schema, sequence, semantics,
    identity or transition legality failed somewhere other than a torn final
    fragment. Nothing is repaired and nothing is skipped: a journal whose
    account of in-flight orders is untrustworthy is more dangerous than no
    journal, because it would licence decisions on false evidence.
    """


class JournalEnvironmentError(JournalReplayError):
    """
    The journal is bound to a different environment than this process.

    Wrong mode, wrong account fingerprint, or a fingerprint that cannot be
    verified. Deliberately NOT recoverable and deliberately without any
    override: replaying a paper journal against a live account, or one
    account's journal against another, is the outcome the binding exists to
    prevent. Migration, if it is ever needed, is a separate explicit tool.
    """


class JournalTailDamageError(JournalReplayError):
    """
    The journal ends in an incomplete final fragment.

    Consistent with a crash during an append: F17-3b writes one framed line
    ending in a newline within a single write loop, so a missing final
    newline is explained by an interrupted write and is NOT explained by a
    completed one.

    THE JOURNAL IS NOT APPENDABLE AND IS NOT MODIFIED. `damage` carries the
    offset and byte count so an operator can inspect the bytes; `verified`
    carries what the prefix established. Restoring append requires a
    deliberate, operator-authorised step outside this module -- there is no
    truncation here, automatic or otherwise.
    """

    def __init__(self, message: str, *, damage: "TailDamage",
                 verified: Optional["ReplayResult"] = None) -> None:
        super().__init__(message)
        self.damage = damage
        self.verified = verified


# ---------------------------------------------------------------------------
# Physical contract
# ---------------------------------------------------------------------------

#: Exact envelope keys F17-3b emits. Neither missing nor extra is tolerated.
ENVELOPE_KEYS: frozenset = frozenset({"checksum", "payload"})

#: Exact header payload keys F17-3b emits. The header is written by the
#: writer directly rather than through an F17-3a serializer, so F17-3c owns
#: its validation and cannot delegate it.
HEADER_KEYS: frozenset = frozenset({
    "journal_schema", "id_schema", "record_type", "mode",
    "account_fingerprint", "seq",
})

_HEX = frozenset("0123456789abcdef")


# ---------------------------------------------------------------------------
# Result types -- immutable
# ---------------------------------------------------------------------------

class TailDamage(NamedTuple):
    """An incomplete final fragment. Bytes are described, never touched."""

    offset: int
    byte_count: int
    reason: str


class IntentReplayState(NamedTuple):
    """
    One intent's reconstructed local state.

    NOTHING HERE IS SUBMISSION PERMISSION. `state` is what the journal
    records; whether anything may be sent is F17-5's decision, made from
    process-local control flow rather than from this object.
    """

    client_order_id: str
    prepared: PreparedRecord
    state: JournalState
    broker_order_id: Optional[str]
    last_seq: int
    transition_count: int


#: Cancel states whose truth is NOT ESTABLISHED and which therefore remain an
#: outstanding reconciliation obligation.
#:
#: LISTED EXPLICITLY, NEVER DERIVED FROM THE TRANSITION GRAPH. Under the
#: current graph the states with outgoing edges are exactly these five, and
#: that coincidence is precisely why deriving the set would be a defect no
#: test could see: the first edge added for any other reason would silently
#: widen or narrow what blocks startup. Writing the five states out is the
#: only honest form.
#:
#: `ACKNOWLEDGED` and `REJECTED` are PRESENT although the MUTATION is
#: settled: the venue definitively accepted or definitively refused the
#: cancellation request, and neither says the target order can no longer
#: fill -- an accepted cancel can sit in `pending_cancel` and still fill.
#: They owe the same target read as an ambiguous attempt -- see
#: `CancelReplayState`.
CANCEL_RECONCILIATION_STATES: frozenset = frozenset({
    CancelJournalState.PREPARED,
    CancelJournalState.ACKNOWLEDGED,
    CancelJournalState.REJECTED,
    CancelJournalState.AMBIGUOUS,
    CancelJournalState.UNRESOLVED,
})


class CancelReplayState(NamedTuple):
    """
    One cancellation mutation's reconstructed local state.

    MUTATION HISTORY ONLY, AND THE OMISSIONS ARE THE CONTRACT. This records
    what the journal says about the CANCELLATION REQUEST: which target it
    named, under which account and mode, and how far the mutation got. It
    records nothing about the TARGET ORDER, because the journal contains
    nothing about it -- there is no `target_terminal`, no `order_cancelled`,
    no `retry_allowed`, no `remaining_qty` and no `filled_qty`, and none may
    be added from these records. Establishing what happened to the target is
    a READ against that order, and it belongs to a reconciliation slice that
    does not exist.

    `state is ACKNOWLEDGED` therefore means the venue accepted the REQUEST,
    never that the order is dead. An order can sit in `pending_cancel` and
    still fill.

    IMMUTABLE, like `IntentReplayState`, so a caller cannot edit reconstructed
    history instead of appending a record to the journal.
    """

    cancel_id: str
    #: The venue's id for the order this cancellation names. Fixed by the
    #: PREPARED record and immutable thereafter; every later transition must
    #: repeat it exactly.
    target_broker_order_id: str
    #: Provenance carried by the PREPARED record and cross-checked against
    #: the journal header at fold time.
    account_fingerprint: str
    mode: str
    state: CancelJournalState
    prepared_seq: int
    last_seq: int
    transition_count: int
    last_observation: Optional[object] = None


class ReplayResult(NamedTuple):
    """
    What an existing journal's verified bytes establish.

    Read-only by construction: `intents` is a `MappingProxyType` and every
    other field is a scalar or tuple, so a caller cannot mutate reconstructed
    authority without writing a new journal transition. The journal is the
    authority; this is a read of it.

    There is deliberately no writer field here -- see `ResumedJournal` -- so a
    result carrying tail damage cannot also carry a usable writer.
    """

    journal_schema: int
    id_schema: str
    mode: JournalMode
    account_fingerprint: str
    last_seq: int
    next_seq: int
    intents: Mapping[str, IntentReplayState]
    reconciliation: Tuple[str, ...]
    terminal: Tuple[str, ...]
    acknowledged: Tuple[str, ...]
    #: Reconstructed CANCELLATION mutations, keyed by `cancel_id`. Appended
    #: with a default so every existing constructor -- production and test --
    #: keeps working unchanged, and a journal with no cancel records produces
    #: an empty mapping rather than a new failure mode.
    cancel_states: Mapping[str, "CancelReplayState"] = MappingProxyType({})
    #: The `cancel_id`s whose MUTATION outcome is unresolved.
    #:
    #: A SEPARATE TUPLE FROM `reconciliation`, DELIBERATELY. That one is
    #: consumed by `MutationReplayEligibilityGate` and surfaced as
    #: `blocking_client_order_ids`, whose contract says those strings
    #: "address real broker orders". A `cancel_id` does not -- it is a
    #: journal-local correlation id the venue never sees -- so mixing the two
    #: would make that field's own documentation false. See
    #: `mutation_reconciliation_required` for the combined question, and the
    #: slice notes for why the gate does not consume this yet.
    cancel_reconciliation: Tuple[str, ...] = ()
    #: The latest durable circuit-breaker risk baseline of each kind.
    #:
    #: NOT MUTATION DEBT, AND DELIBERATELY ABSENT FROM EVERY BLOCKING TUPLE.
    #: A baseline describes a measurement reference, not a broker request,
    #: so it can never make `mutation_reconciliation_required` true. Appended
    #: with a default for the same backward-compatibility reason as
    #: `cancel_states`.
    risk_baselines: RiskBaselineState = EMPTY_RISK_BASELINES
    #: The unresolved durably ACCEPTED circuit-breaker trip, if any. This is
    #: the durable HALT. NOT MUTATION DEBT and absent from every blocking
    #: tuple: it says the account is risk-halted, not that a broker request
    #: is outstanding. Defaulted for the same compatibility reason as above.
    accepted_risk_trip: Optional[RiskTripAcceptedRecord] = None
    #: The durable liquidation PREPARED for that trip, if any. Its existence
    #: is reported separately from whether it is outstanding, below.
    liquidation_attempt: Optional[LiquidationPreparedRecord] = None
    #: The `attempt_id`s whose liquidation outcome is UNKNOWN. MUTATION DEBT.
    #:
    #: Every durable PREPARED is outstanding: no outcome record exists yet,
    #: and a crash after the PREPARED leaves the broker outcome unknown even
    #: if no broker call followed. A third family, in its own tuple, because
    #: an attempt id is journal-local correlation and addresses no broker
    #: order. Defaulted for the same compatibility reason as above.
    liquidation_reconciliation: Tuple[str, ...] = ()
    #: The ONE recorded outcome of that attempt, if any. Reported beside the
    #: attempt, never in place of it: an outcome does not remove the attempt
    #: from `liquidation_reconciliation` -- ACKNOWLEDGED (even empty or
    #: partial), REJECTED and AMBIGUOUS all leave it outstanding.
    liquidation_outcome: Optional[LiquidationOutcomeRecord] = None
    #: The LATEST durable recovery observation per attributed close order,
    #: sorted by order id. Latest by SEQUENCE, never by status; earlier
    #: reads stay on disk and are not copied here, so this is bounded by the
    #: outcome's SUCCEEDED entries (at most `MAX_LIQUIDATION_OBSERVATIONS`).
    #: EVIDENCE ONLY: reported beside the attempt, it never removes it from
    #: `liquidation_reconciliation` -- not even when every attributed order
    #: was observed terminal. Defaulted for the same compatibility reason.
    liquidation_recovery_observations: Tuple[
        LiquidationRecoveryObservationRecord, ...] = ()
    #: F17 SLICE D. The submission-observation family: the LATEST durable
    #: observation per intent (a bounded diagnostic summary) plus the
    #: PERMANENT broker-id ownership index, which no later record removes.
    #: EVIDENCE ONLY -- never debt, never resolution, and absent from every
    #: blocking tuple. Defaulted for the same compatibility reason as above.
    submission_observations: SubmissionObservationState = (
        EMPTY_SUBMISSION_OBSERVATIONS)
    #: The content digest of each intent's PREPARED, derived from the
    #: verified on-disk payload. Binding evidence for observations; nothing
    #: else reads it. Defaulted for the same compatibility reason.
    prepared_digests: Mapping[str, str] = MappingProxyType({})
    #: F17 S1 STAGE 1. The CHECK-ONLY determination family: the latest
    #: determination per intent plus its candidate history. EVIDENCE ONLY --
    #: never ownership, never debt, never resolution or release, and absent
    #: from every blocking tuple. Defaulted for the same compatibility reason.
    submission_determinations: SubmissionDeterminationState = (
        EMPTY_SUBMISSION_DETERMINATIONS)
    #: FULL D8 (appended after every existing field, all defaulted, so old
    #: positional and keyword constructors keep their meaning). Every
    #: `process_epoch_opened_v1`, in sequence order. Never blocking.
    process_epochs: Tuple[ProcessEpochOpenedRecord, ...] = ()
    #: Opened D8 passes by operation id (evidence; never blocking).
    d8_operations: Mapping[str, Any] = MappingProxyType({})
    #: D8 per-target state by broker order id (evidence).
    d8_targets: Mapping[str, Any] = MappingProxyType({})
    #: D8 attempt id -> target broker order id.
    d8_attempts: Mapping[str, str] = MappingProxyType({})
    #: The attempt ids of EVERY durable `d8_cancel_prepared_v1`, in any
    #: state. MUTATION DEBT, blocking FOREVER (C-3); no discharge exists.
    d8_cancel_reconciliation: Tuple[str, ...] = ()
    #: Sequence of each intent's ACKNOWLEDGED transition (owning_ack_seq).
    submission_ack_seqs: Mapping[str, int] = MappingProxyType({})
    #: The whole D8 family state, for writer hydration and parity.
    d8_state: D8JournalState = EMPTY_D8_STATE

    @property
    def mutation_reconciliation_required(self) -> bool:
        """
        Does ANY mutation identity -- submission, cancellation or
        liquidation -- still owe a reconciliation?

        THE COMBINED QUESTION, ANSWERED IN ONE PLACE. Any one family's
        unresolved outcome is enough, and no family's settled state can make
        another's unresolved one look safe: this is an OR, never a vote. The
        accepted risk trip is NOT part of it -- that is HALT state.
        """
        return (bool(self.reconciliation) or bool(self.cancel_reconciliation)
                or bool(self.liquidation_reconciliation)
                or bool(self.d8_cancel_reconciliation))


class ResumedJournal(NamedTuple):
    """
    A fully verified journal and the writer that has adopted it.

    Only produced when replay found no damage of any kind. Tail damage
    raises `JournalTailDamageError` instead, so this pairing cannot represent
    "damaged but usable".
    """

    result: ReplayResult
    writer: MutationJournalWriter


# ---------------------------------------------------------------------------
# Strict JSON
# ---------------------------------------------------------------------------

def _strict_json_object(text: str, where: str) -> dict:
    """
    Parse exactly one JSON OBJECT, strictly.

    Ordinary `json.loads` is not safe for authority evidence, and each gap is
    real rather than theoretical:

      * DUPLICATE KEYS are accepted silently, last one winning -- so
        `{"seq":2,"seq":9}` would parse as 9 with no complaint. The
        `object_pairs_hook` below rejects duplicates at EVERY nesting level,
        envelope, payload and observation alike.
      * `NaN`, `Infinity` and `-Infinity` are accepted, though none is valid
        JSON and F17-3b can never emit them (`allow_nan=False`).
      * A bare array, string or number parses happily, so a non-object line
        would slip through without the explicit type check.

    Trailing garbage is already rejected by `json.loads` itself.
    """
    def _pairs(pairs):
        seen = set()
        duplicates = set()
        for key, _ in pairs:
            if key in seen:
                duplicates.add(key)
            seen.add(key)
        if duplicates:
            raise JournalIntegrityError(
                f"{where}: duplicate JSON key(s) {sorted(duplicates)}. A "
                f"duplicate key is silently resolved by ordinary parsers, so "
                f"the file would say one thing and the reader believe "
                f"another."
            )
        return dict(pairs)

    def _constant(token):
        raise JournalIntegrityError(
            f"{where}: non-standard JSON constant {token!r}. F17-3b writes "
            f"with allow_nan=False and can never emit one."
        )

    try:
        value = json.loads(text, object_pairs_hook=_pairs,
                           parse_constant=_constant)
    except JournalReplayError:
        raise
    except ValueError as exc:
        raise JournalIntegrityError(f"{where}: malformed JSON ({exc}).") from exc

    if not isinstance(value, dict):
        raise JournalIntegrityError(
            f"{where}: physical record is a {type(value).__name__}, not a "
            f"JSON object."
        )
    return value


# ---------------------------------------------------------------------------
# Streaming physical reader
# ---------------------------------------------------------------------------

def _iter_physical_lines(fd: int):
    """
    Yield `(offset, line_bytes)` for each newline-terminated record, then a
    final `(offset, fragment)` with no newline if the file ends mid-record.

    STREAMING, using absolute-offset `os.pread`, for two reasons. The file
    is never read whole into one buffer, so a corrupt journal cannot force a
    single enormous allocation; and `pread` does not disturb the append
    offset of an `O_APPEND` descriptor, which is what lets the SAME locked
    fd be read here and written by the resumed writer afterwards.

    Buffering here is bounded: a record without a newline within
    `MAX_RECORD_BYTES` is refused rather than accumulated, so a corrupt file
    with no newline at all cannot exhaust memory.

    THIS READER IS BOUNDED PER LINE; REPLAY AS A WHOLE IS BOUNDED PER
    INTENT. An earlier revision collected every verified payload and folded
    the collection afterwards, so peak memory grew with the RECORD count --
    measured at roughly 6.25x the journal's size on disk. `_fold_record`
    now folds each payload as it is read and discards it, so what stays
    live is the per-intent state the result must hold anyway. Measured on
    2000 intents carrying the full six-record legal chain: peak fell from
    19182 KiB to 1775 KiB against a retained result of 1504 KiB, with
    runtime unchanged.

    THAT IS A CONSTANT FACTOR, NOT AN ASYMPTOTIC CHANGE, and claiming
    otherwise would overstate it. F17-3a's `LEGAL_TRANSITIONS` is acyclic
    with a longest path of five, so one intent contributes at most six
    accepted records and `records <= 6 * intents + 1` always holds.

    NOTHING HERE IS CONSTANT-MEMORY REPLAY. Peak is O(intents), and
    O(intents) is itself UNBOUNDED over a long-lived journal -- the design
    audit measured roughly 770 bytes per retained intent, so a million
    lifetime intents would cost on the order of 770 MB. There is
    deliberately NO ceiling on journal bytes, record count or intent count:
    inventing one would be a capacity policy rather than an optimisation.
    Journal rotation and terminal-intent archival are the real answers and
    are deferred, because both change what the journal is evidence OF.

    Yields:
        (offset, payload_bytes, terminated) -- `terminated` False only for a
        trailing fragment at EOF.
    """
    offset = 0
    buffer = b""
    buffer_start = 0
    while True:
        chunk = os.pread(fd, MAX_RECORD_BYTES, offset)
        if not chunk:
            break
        offset += len(chunk)
        buffer += chunk
        while True:
            index = buffer.find(b"\n")
            if index < 0:
                break
            yield buffer_start, buffer[:index + 1], True
            consumed = index + 1
            buffer_start += consumed
            buffer = buffer[consumed:]
        if len(buffer) > MAX_RECORD_BYTES:
            raise JournalIntegrityError(
                f"physical record at offset {buffer_start} exceeds "
                f"{MAX_RECORD_BYTES} bytes without a newline. Refusing "
                f"rather than buffering an unbounded line."
            )
    if buffer:
        yield buffer_start, buffer, False


# ---------------------------------------------------------------------------
# Physical line validation
# ---------------------------------------------------------------------------

def _verify_physical_line(raw: bytes, offset: int) -> dict:
    """
    Validate one complete physical line and return its payload.

    Order is pinned: size, ASCII, newline, strict JSON, envelope keys,
    checksum shape, canonical bytes, then checksum value. Each step assumes
    the previous one held.

    CANONICAL BYTES ARE PART OF THE CONTRACT. The parsed envelope is
    re-serialised with F17-3b's own canonicaliser and must equal the stored
    bytes exactly. F17-3b is the only authorised writer and emits canonical
    bytes only, so a semantically equivalent but differently-spelled line
    means the file was written by something else -- which is precisely the
    thing worth failing on. It is also free: sorted keys and
    shortest-round-trip float repr make the round trip byte-stable.
    """
    if len(raw) > MAX_RECORD_BYTES:
        raise JournalIntegrityError(
            f"physical record at offset {offset} is {len(raw)} bytes, over "
            f"the {MAX_RECORD_BYTES} ceiling."
        )
    if not raw.endswith(b"\n"):
        raise JournalIntegrityError(
            f"physical record at offset {offset} is not newline-terminated."
        )
    try:
        text = raw[:-1].decode("ascii")
    except UnicodeDecodeError as exc:
        raise JournalIntegrityError(
            f"physical record at offset {offset} is not ASCII ({exc}). "
            f"F17-3b writes with ensure_ascii=True."
        ) from exc

    envelope = _strict_json_object(text, f"envelope at offset {offset}")

    keys = set(envelope)
    if keys != ENVELOPE_KEYS:
        raise JournalIntegrityError(
            f"envelope at offset {offset} has keys {sorted(keys)}, expected "
            f"exactly {sorted(ENVELOPE_KEYS)}."
        )

    checksum = envelope["checksum"]
    if (not isinstance(checksum, str)
            or len(checksum) != CHECKSUM_HEX_LENGTH
            or not set(checksum) <= _HEX):
        raise JournalIntegrityError(
            f"envelope at offset {offset} has a malformed checksum "
            f"{checksum!r}; expected {CHECKSUM_HEX_LENGTH} lowercase hex "
            f"characters."
        )

    payload = envelope["payload"]
    if not isinstance(payload, dict):
        raise JournalIntegrityError(
            f"envelope at offset {offset} has a non-object payload."
        )

    if canonical_bytes(envelope) + b"\n" != raw:
        raise JournalIntegrityError(
            f"physical record at offset {offset} is not in F17-3b's "
            f"canonical byte form. It may be semantically equivalent, but "
            f"F17-3b is the only authorised writer and emits canonical bytes "
            f"only, so a differently-spelled line means the journal was "
            f"written by something else."
        )

    expected = payload_checksum(payload)
    if checksum != expected:
        raise JournalIntegrityError(
            f"CHECKSUM MISMATCH at offset {offset}: stored {checksum!r}, "
            f"computed {expected!r}. The record is refused, never repaired "
            f"and never recomputed. (This detects accidental corruption, not "
            f"tampering: the digest carries no secret.)"
        )
    return payload


def _verify_sequence(payload: Mapping[str, Any], expected: int,
                     offset: int) -> int:
    """Require `seq` to be exactly *expected*."""
    seq = payload.get("seq")
    if isinstance(seq, bool) or not isinstance(seq, int):
        raise JournalIntegrityError(
            f"record at offset {offset} has seq {seq!r}, which is not an "
            f"int."
        )
    if seq <= 0:
        raise JournalIntegrityError(
            f"record at offset {offset} has seq {seq}, which must be > 0."
        )
    if seq != expected:
        raise JournalIntegrityError(
            f"SEQUENCE BREAK at offset {offset}: expected seq {expected}, "
            f"found {seq}. A duplicate, gap, decrease or reorder means a "
            f"record was lost, repeated or moved; the sequence is never "
            f"silently renumbered."
        )
    return seq


def _verify_header(payload: Mapping[str, Any], *, mode: JournalMode,
                   expected_fingerprint: str) -> None:
    """
    Validate the first record and bind it to this environment.

    A fingerprint of `None` matches NOTHING. It is compared explicitly rather
    than by equality of whole headers, because two headers with a `None`
    fingerprint compare equal -- the trap F17-3a's review flagged, and the
    one that would silently let an unverified journal through.
    """
    keys = set(payload)
    if keys != HEADER_KEYS:
        raise JournalIntegrityError(
            f"header has keys {sorted(keys)}, expected exactly "
            f"{sorted(HEADER_KEYS)}."
        )
    if payload["record_type"] != "header":
        raise JournalIntegrityError(
            f"first record has record_type {payload['record_type']!r}, "
            f"expected 'header'."
        )
    if payload["seq"] != HEADER_SEQ:
        raise JournalIntegrityError(
            f"header has seq {payload['seq']!r}, expected {HEADER_SEQ}."
        )
    if payload["journal_schema"] != JOURNAL_SCHEMA:
        raise JournalIntegrityError(
            f"header journal_schema is {payload['journal_schema']!r}, but "
            f"this build understands only {JOURNAL_SCHEMA}. An unknown or "
            f"newer schema fails closed: reading fields whose meaning may "
            f"have changed would be a guess."
        )
    if payload["id_schema"] != CLIENT_ORDER_ID_SCHEMA:
        raise JournalIntegrityError(
            f"header id_schema is {payload['id_schema']!r}, but this build "
            f"encodes identities as {CLIENT_ORDER_ID_SCHEMA!r}."
        )

    stored_mode = payload["mode"]
    if stored_mode != mode.value:
        raise JournalEnvironmentError(
            f"journal is bound to mode {stored_mode!r} but this process is "
            f"{mode.value!r}. Refusing: replaying a paper journal against a "
            f"live account, or the reverse, is exactly what this binding "
            f"exists to prevent. There is no override."
        )

    stored_fingerprint = payload["account_fingerprint"]
    if stored_fingerprint is None or not isinstance(stored_fingerprint, str) \
            or not stored_fingerprint:
        raise JournalEnvironmentError(
            "journal header carries no account fingerprint, so its account "
            "identity is UNVERIFIED. An absent fingerprint matches nothing."
        )
    if stored_fingerprint != expected_fingerprint:
        raise JournalEnvironmentError(
            "journal is bound to a different account than this process "
            "(fingerprint mismatch). Refusing: one account's journal is not "
            "evidence about another's orders. There is no override."
        )


# ---------------------------------------------------------------------------
# Semantic replay
# ---------------------------------------------------------------------------

#: Semantic-validation families raised by the layers below this one, both
#: `ValueError` subclasses and therefore OUTSIDE this module's family.
#:
#: TWO LAYERS, NOT ONE, AND THAT WAS THE DEFECT. F17-3a raises
#: `JournalRecordError` for record-level problems, but its deserializers also
#: reconstruct the intent identity through F17-2, which raises
#: `OrderIntentError` -- so a corrupt `trade_id` or an out-of-range `ordinal`
#: in stored bytes escaped as an exception no caller of this module has any
#: reason to catch. An earlier revision caught only the first of these and
#: review reproduced the escape from journal bytes.
#:
#: Named explicitly rather than catching `Exception` or bare `ValueError`: a
#: `TypeError` or `KeyError` from this module's own logic is a bug in F17-3c,
#: not corruption in the file, and must not be relabelled as corruption.
_SEMANTIC_ERRORS = (JournalRecordError, OrderIntentError)


def _deserialize(deserializer, payload, offset: int, what: str):
    """
    Run an F17-3a deserializer and keep its refusal inside this family.

    Every refusal from the record and identity layers is re-raised as an
    integrity failure with the byte offset and the record kind attached, so a
    caller that catches this module's documented family cannot be surprised
    by a `ValueError` from two layers down. The original is chained, so
    nothing about the diagnosis is lost.
    """
    try:
        return deserializer(payload)
    except _SEMANTIC_ERRORS as exc:
        raise JournalIntegrityError(
            f"{what} record at offset {offset} is not a valid F17-3a "
            f"record: {type(exc).__name__}: {exc}"
        ) from exc


def _fold_risk_baseline(baselines: list, payload: Mapping[str, Any],
                        offset: int, *, header_fingerprint: str,
                        header_mode_value: str) -> None:
    """
    Fold one `risk_baseline` record into the one-element *baselines* holder.

    PROVENANCE FIRST, exactly as for `cancel_prepared`: the record repeats
    the account fingerprint and mode so a spliced or foreign record is caught
    by the first layer that holds both it and the header.

    THE SUCCESSOR RULE IS THE RECORD LAYER'S `apply_risk_baseline`, the same
    function the writer uses before appending. A session or week that does
    not move forward, a peak that does not rise, or a second INITIAL is an
    integrity failure, never "the newer record wins".
    """
    record = _deserialize(deserialize_risk_baseline, payload, offset,
                          "risk_baseline")
    if record.account_fingerprint != header_fingerprint:
        raise JournalIntegrityError(
            f"risk_baseline at offset {offset} carries an account "
            f"fingerprint that does not match this journal's header. A "
            f"baseline naming another account is refused.")
    if record.mode.value != header_mode_value:
        raise JournalIntegrityError(
            f"risk_baseline at offset {offset} claims mode "
            f"{record.mode.value!r}, but this journal's header is "
            f"{header_mode_value!r}.")
    try:
        baselines[0] = apply_risk_baseline(baselines[0], record)
    except JournalRecordError as exc:
        raise JournalIntegrityError(
            f"risk_baseline at offset {offset} cannot follow the history "
            f"before it: {exc}") from exc


def _fold_risk_trip_accepted(trips: list, payload: Mapping[str, Any],
                             offset: int, *, header_fingerprint: str,
                             header_mode_value: str) -> None:
    """
    Fold one `risk_trip_accepted` record into the one-element *trips* holder.

    Provenance first, as for every per-record family. The successor rule is
    the record layer's `risk_trip_successor_error`, the one the writer
    applies: a second accepted trip -- duplicate or conflicting -- is an
    integrity failure, never "the newer record wins".
    """
    record = _deserialize(deserialize_risk_trip_accepted, payload, offset,
                          "risk_trip_accepted")
    try:
        require_risk_trip_key_matches(record)
    except MutationJournalError as exc:
        raise JournalIntegrityError(
            f"risk_trip_accepted at offset {offset}: {exc}") from exc
    if record.account_fingerprint != header_fingerprint:
        raise JournalIntegrityError(
            f"risk_trip_accepted at offset {offset} carries an account "
            f"fingerprint that does not match this journal's header.")
    if record.mode.value != header_mode_value:
        raise JournalIntegrityError(
            f"risk_trip_accepted at offset {offset} claims mode "
            f"{record.mode.value!r}, but this journal's header is "
            f"{header_mode_value!r}.")
    error = risk_trip_successor_error(trips[0], record)
    if error is not None:
        raise JournalIntegrityError(
            f"risk_trip_accepted at offset {offset} cannot follow the "
            f"history before it: {error}")
    trips[0] = record


def _fold_liquidation_prepared(attempts: list, trips: list,
                               payload: Mapping[str, Any], offset: int, *,
                               header_fingerprint: str,
                               header_mode_value: str) -> None:
    """
    Fold one `liquidation_prepared` record into the one-element *attempts*
    holder, against the accepted trip already folded into *trips*.

    Provenance first, then the record layer's `liquidation_prepared_error`
    -- the exact rule the writer applies -- so the trip must already be
    folded (it precedes its PREPARED), and a second PREPARED, identical or
    conflicting, is an integrity failure rather than "the newer one wins".
    """
    record = _deserialize(deserialize_liquidation_prepared, payload, offset,
                          "liquidation_prepared")
    try:
        require_liquidation_attempt_id_matches(record)
    except MutationJournalError as exc:
        raise JournalIntegrityError(
            f"liquidation_prepared at offset {offset}: {exc}") from exc
    if record.account_fingerprint != header_fingerprint:
        raise JournalIntegrityError(
            f"liquidation_prepared at offset {offset} carries an account "
            f"fingerprint that does not match this journal's header.")
    if record.mode.value != header_mode_value:
        raise JournalIntegrityError(
            f"liquidation_prepared at offset {offset} claims mode "
            f"{record.mode.value!r}, but this journal's header is "
            f"{header_mode_value!r}.")
    error = liquidation_prepared_error(trips[0], attempts[0], record)
    if error is not None:
        raise JournalIntegrityError(
            f"liquidation_prepared at offset {offset} cannot follow the "
            f"history before it: {error}")
    attempts[0] = record


def _fold_liquidation_outcome(outcomes: list, attempts: list,
                              payload: Mapping[str, Any], offset: int, *,
                              header_fingerprint: str,
                              header_mode_value: str) -> None:
    """
    Fold one `liquidation_outcome` record against the PREPARED already
    folded into *attempts*, using the writer's own successor rule: the
    PREPARED must precede it, and a second outcome -- identical or
    conflicting -- is an integrity failure.
    """
    record = _deserialize(deserialize_liquidation_outcome, payload, offset,
                          "liquidation_outcome")
    if record.account_fingerprint != header_fingerprint:
        raise JournalIntegrityError(
            f"liquidation_outcome at offset {offset} carries an account "
            f"fingerprint that does not match this journal's header.")
    if record.mode.value != header_mode_value:
        raise JournalIntegrityError(
            f"liquidation_outcome at offset {offset} claims mode "
            f"{record.mode.value!r}, but this journal's header is "
            f"{header_mode_value!r}.")
    error = liquidation_outcome_error(attempts[0], outcomes[0], record)
    if error is not None:
        raise JournalIntegrityError(
            f"liquidation_outcome at offset {offset} cannot follow the "
            f"history before it: {error}")
    outcomes[0] = record


def _fold_liquidation_recovery(recoveries: list, attempts: list,
                               outcomes: list, payload: Mapping[str, Any],
                               offset: int, *, header_fingerprint: str,
                               header_mode_value: str) -> None:
    """
    Fold one `liquidation_recovery_observation` against the PREPARED and
    outcome already folded, using the writer's own rule
    (`liquidation_recovery_error`): both must precede it, and the order
    must be one SUCCEEDED entry of that outcome. Repeated observations of
    one order are legal history; the holder keeps only the latest per
    order, and nothing folded here touches debt.
    """
    record = _deserialize(deserialize_liquidation_recovery, payload, offset,
                          "liquidation_recovery_observation")
    if record.account_fingerprint != header_fingerprint:
        raise JournalIntegrityError(
            f"liquidation_recovery_observation at offset {offset} carries an "
            f"account fingerprint that does not match this journal's header.")
    if record.mode.value != header_mode_value:
        raise JournalIntegrityError(
            f"liquidation_recovery_observation at offset {offset} claims "
            f"mode {record.mode.value!r}, but this journal's header is "
            f"{header_mode_value!r}.")
    error = liquidation_recovery_error(attempts[0], outcomes[0], record)
    if error is not None:
        raise JournalIntegrityError(
            f"liquidation_recovery_observation at offset {offset} cannot "
            f"follow the history before it: {error}")
    recoveries[0] = apply_liquidation_recovery(recoveries[0], record)


def _fold_submission_observation(observations: list, intents: dict,
                                 digests: dict, holders: dict,
                                 payload: Mapping[str, Any], offset: int, *,
                                 header_fingerprint: str,
                                 header_mode_value: str) -> None:
    """
    Fold one `submission_recovery_observation` (F17 Slice D).

    Provenance first, then the SAME pure rules the writer applies --
    `submission_observation_error` against the intent as folded so far and
    `broker_ownership_error` for the attributed id and any check-only
    candidate. The intent itself is NEVER touched: no state, broker id,
    sequence or debt changes. Only the family state advances.
    """
    record = _deserialize(deserialize_submission_observation, payload,
                          offset, "submission_recovery_observation")
    if record.account_fingerprint != header_fingerprint:
        raise JournalIntegrityError(
            f"submission_recovery_observation at offset {offset} carries an "
            f"account fingerprint that does not match this journal's header.")
    if record.mode.value != header_mode_value:
        raise JournalIntegrityError(
            f"submission_recovery_observation at offset {offset} claims mode "
            f"{record.mode.value!r}, but this journal's header is "
            f"{header_mode_value!r}.")
    current = intents.get(record.client_order_id)
    error = submission_observation_error(
        prepared=None if current is None else current.prepared,
        prepared_digest=digests.get(record.client_order_id),
        current_state=None if current is None else current.state,
        record=record)
    observed = observations[0]
    for claimed in (record.broker_order_id, record.candidate_broker_order_id):
        if error is None:
            error = broker_ownership_error(
                intent_id=record.client_order_id,
                broker_order_id=claimed,
                source=OwnershipSource.OBSERVATION,
                transition_broker_order_id=current.broker_order_id,
                transition_holders=holders,
                observation_owners=observed.owners,
                observation_reservations=observed.reservations)
    if error is not None:
        raise JournalIntegrityError(
            f"submission_recovery_observation at offset {offset} cannot "
            f"follow the history before it: {error}")
    try:
        observations[0] = apply_submission_observation(observed, record)
    except JournalRecordError as exc:
        raise JournalIntegrityError(
            f"submission_recovery_observation at offset {offset}: {exc}"
        ) from exc


def _fold_submission_determination(determinations: list, intents: dict,
                                   digests: dict, holders: dict,
                                   observations: list, cancels: dict,
                                   attempts: list, outcomes: list,
                                   recoveries: list,
                                   payload: Mapping[str, Any], offset: int,
                                   *, header_fingerprint: str,
                                   header_mode_value: str) -> None:
    """
    Fold one `submission_determination` (F17 S1 Stage 1).

    The SAME pure rule the writer applies -- `submission_determination_error`
    -- against the history folded so far, in file order. The intent itself
    is NEVER touched: no state, broker id, sequence, debt or ownership
    changes. Only the determination family state advances.
    """
    record = _deserialize(deserialize_submission_determination, payload,
                          offset, "submission_determination")
    current = intents.get(record.client_order_id)
    refusal = submission_determination_error(
        record=record,
        journal_fingerprint=header_fingerprint,
        journal_mode=JournalMode(header_mode_value),
        prepared=None if current is None else current.prepared,
        prepared_digest=digests.get(record.client_order_id),
        current_state=None if current is None else current.state,
        transition_broker_order_id=(
            None if current is None else current.broker_order_id),
        transition_holders=holders,
        observations=observations[0],
        determinations=determinations[0],
        cancel_targets={cancel_id: entry.target_broker_order_id
                        for cancel_id, entry in cancels.items()},
        liquidation_created=liquidation_created_order_ids(
            outcomes[0], recoveries[0]),
        liquidation_sweep=liquidation_sweep_present(attempts[0]))
    if refusal is not None:
        reason, message = refusal
        raise JournalIntegrityError(
            f"submission_determination at offset {offset} cannot follow the "
            f"history before it ({reason.value}): {message}")
    try:
        determinations[0] = apply_submission_determination(
            determinations[0], record)
    except JournalRecordError as exc:
        raise JournalIntegrityError(
            f"submission_determination at offset {offset}: {exc}") from exc


def _fold_cancel_prepared(cancels: dict, payload: Mapping[str, Any],
                          offset: int, *, header_fingerprint: str,
                          header_mode_value: str,
                          d8_targets: Optional[Mapping[str, Any]] = None
                          ) -> None:
    """
    Fold one `cancel_prepared` record, or raise.

    PROVENANCE IS CROSS-CHECKED HERE, AND THIS IS THE EARLIEST PLACE IT CAN
    BE. The record repeats `account_fingerprint` and `mode` specifically so a
    reader can catch a record that does not belong to the journal holding it,
    and replay is the first layer that holds BOTH the record and the header.
    Deferring the comparison to a future writer would leave the repeated
    fields inert for every byte already on disk -- which is precisely the
    case a journal exists to police. A mismatch is corruption or a
    cross-account splice, and either way nothing downstream may proceed.

    COMPARED BY WIRE VALUE, NOT BY ENUM IDENTITY. `JournalMode` is defined
    twice in this codebase -- once here in the record layer and once in the
    storage layer -- as two distinct classes with equal members. Replay holds
    the storage layer's; the record carries the record layer's. Comparing
    `.value` strings sidesteps that entirely and needs no consolidation,
    which is why this slice does not touch the duplication.
    """
    record = _deserialize(deserialize_cancel_prepared, payload,
                          offset, "cancel_prepared")
    if record.account_fingerprint != header_fingerprint:
        raise JournalIntegrityError(
            f"cancel_prepared at offset {offset} carries account "
            f"fingerprint {record.account_fingerprint!r}, but this journal's "
            f"header binds it to {header_fingerprint!r}. A cancellation "
            f"record naming a different account is refused: the record "
            f"repeats provenance so exactly this can be caught."
        )
    if record.mode.value != header_mode_value:
        raise JournalIntegrityError(
            f"cancel_prepared at offset {offset} claims mode "
            f"{record.mode.value!r}, but this journal's header is "
            f"{header_mode_value!r}."
        )
    if d8_targets and record.target_broker_order_id in d8_targets:
        raise JournalIntegrityError(
            f"cancel_prepared at offset {offset} names a target a D8 "
            f"shutdown attempt already holds (legacy/D8 conflict).")
    existing = cancels.get(record.cancel_id)
    if existing is not None:
        raise JournalIntegrityError(
            f"DUPLICATE cancel_prepared for {record.cancel_id!r} at offset "
            f"{offset} (already prepared at seq {existing.prepared_seq} "
            f"against target {existing.target_broker_order_id!r}, this one "
            f"names {record.target_broker_order_id!r}). Refused whether or "
            f"not the two agree: a second PREPARED asserts that a second "
            f"cancellation was prepared under an identity that already had "
            f"one, and collapsing that would hide duplicate-mutation "
            f"evidence. There is no reopen."
        )
    cancels[record.cancel_id] = CancelReplayState(
        cancel_id=record.cancel_id,
        target_broker_order_id=record.target_broker_order_id,
        account_fingerprint=record.account_fingerprint,
        mode=record.mode.value,
        state=CancelJournalState.PREPARED,
        prepared_seq=record.seq,
        last_seq=record.seq,
        transition_count=0,
    )


def _fold_cancel_transition(cancels: dict, payload: Mapping[str, Any],
                            offset: int) -> None:
    """
    Fold one `cancel_transition` record, or raise.

    THREE INDEPENDENT CHECKS, AND EACH CATCHES A DIFFERENT CORRUPTION. The
    identity must already be prepared -- an outcome for a cancellation this
    journal never committed to is not history, it is a fabricated one. The
    target must match the PREPARED record's exactly, which is the reason that
    field is repeated on every transition rather than being looked up. And
    `prev_state` must equal the state replay actually holds, so a stale or
    forked outcome cannot be applied as though it followed.

    The record layer already refuses an illegal PAIR; this refuses an illegal
    PLACE for a legal pair, which is a different fact and not implied by it.
    """
    record = _deserialize(deserialize_cancel_transition, payload,
                          offset, "cancel_transition")
    current = cancels.get(record.cancel_id)
    if current is None:
        raise JournalIntegrityError(
            f"cancel_transition at offset {offset} names {record.cancel_id!r}, "
            f"which has no cancel_prepared in this journal. An outcome "
            f"without a durable commitment is refused rather than "
            f"synthesised: nothing here may invent the PREPARED that would "
            f"make it legal."
        )
    if record.target_broker_order_id != current.target_broker_order_id:
        raise JournalIntegrityError(
            f"cancel_transition at offset {offset} for {record.cancel_id!r} "
            f"names target {record.target_broker_order_id!r}, but its "
            f"cancel_prepared named {current.target_broker_order_id!r}. A "
            f"cancellation's target is immutable once prepared."
        )
    if record.prev_state is not current.state:
        raise JournalIntegrityError(
            f"cancel_transition at offset {offset} for {record.cancel_id!r} "
            f"claims a previous state of {record.prev_state.value!r}, but "
            f"replay holds {current.state.value!r}. Never repaired toward "
            f"what probably happened: a stale or forked outcome is refused."
        )
    if record.state not in CANCEL_LEGAL_TRANSITIONS[current.state]:
        raise JournalIntegrityError(
            f"cancel_transition at offset {offset} for {record.cancel_id!r} "
            f"moves {current.state.value} -> {record.state.value}, which is "
            f"not a legal cancellation transition."
        )
    cancels[record.cancel_id] = current._replace(
        state=record.state,
        last_seq=record.seq,
        transition_count=current.transition_count + 1,
        last_observation=record.last_observation,
    )


def _d8_replay_context(intents: dict, ack_seqs: dict, cancels: dict,
                       holders: Optional[dict], observations,
                       liquidation_present: bool, *,
                       header_fingerprint: str,
                       header_mode_value: str) -> D8OwnershipContext:
    """The D8 ownership context from replay's own accumulators."""
    return D8OwnershipContext(
        header_fingerprint=header_fingerprint,
        header_mode=JournalMode(header_mode_value),
        intents={cid: (s.state, s.broker_order_id, s.prepared.seq)
                 for cid, s in intents.items()},
        ack_seqs=dict(ack_seqs),
        legacy_cancel_targets=frozenset(
            c.target_broker_order_id for c in cancels.values()),
        transition_holders={} if holders is None else holders,
        observations=observations,
        liquidation_present=liquidation_present)


def replay_inventory(result: "ReplayResult", *, as_of_seq: int):
    """
    PARITY: the D8 selection a writer at *as_of_seq* would compute, from a
    verified `ReplayResult` alone. Same predicate code as the writer.
    """
    holders: dict = {}
    for cid, s in result.intents.items():
        if s.broker_order_id is not None:
            holders.setdefault(s.broker_order_id, set()).add(cid)
    ctx = D8OwnershipContext(
        header_fingerprint=result.account_fingerprint,
        header_mode=result.mode,
        intents={cid: (s.state, s.broker_order_id, s.prepared.seq)
                 for cid, s in result.intents.items()},
        ack_seqs=dict(result.submission_ack_seqs),
        legacy_cancel_targets=frozenset(
            c.target_broker_order_id for c in result.cancel_states.values()),
        transition_holders=holders,
        observations=result.submission_observations,
        liquidation_present=result.liquidation_attempt is not None)
    return d8_inventory(result.d8_state, ctx, as_of_seq)


def _fold_record(intents: dict, payload: Mapping[str, Any],
                 offset: int, *, cancels: dict,
                 header_fingerprint: str,
                 header_mode_value: str,
                 baselines: Optional[list] = None,
                 trips: Optional[list] = None,
                 attempts: Optional[list] = None,
                 outcomes: Optional[list] = None,
                 recoveries: Optional[list] = None,
                 digests: Optional[dict] = None,
                 holders: Optional[dict] = None,
                 observations: Optional[list] = None,
                 determinations: Optional[list] = None,
                 d8: Optional[list] = None,
                 ack_seqs: Optional[dict] = None) -> None:
    """
    Fold ONE verified payload into *intents*, in place, then forget it.

    FOLDED AS SOON AS IT IS READ, WHICH IS THE WHOLE POINT. An earlier
    revision verified every physical line first, kept each parsed payload in
    a list, and folded the list afterwards. The list bought nothing: no step
    below reads a later record and none re-reads an earlier one, so the only
    cross-record state is `intents` itself. What it cost was a copy of the
    whole journal's parsed payloads held live at once -- measured at roughly
    12.8x the retained result for a journal of six-record intents, and 19.4x
    when those records carried maximal diagnostic observations, none of
    which is retained.

    THE STATE GRAPH BOUNDS THIS, SO STATE THE BENEFIT HONESTLY. F17-3a's
    `LEGAL_TRANSITIONS` is acyclic with a longest path of five, so one
    intent contributes at most six accepted records and a journal's record
    count can never exceed `6 * intents + 1`. Removing the list is therefore
    a large CONSTANT-FACTOR saving, not a change of growth class: peak was
    O(records) and is now dominated by the per-intent state that the result
    must hold anyway. Anything claiming an asymptotic improvement would be
    overstating it.

    Every semantic check is delegated to F17-3a's deserializers, which
    already enforce strict keys, identity cross-check, numeric and timestamp
    semantics, and transition legality. Doing it twice, differently, is how
    two validators drift apart.

    PHYSICAL DUPLICATION IS NEVER IDEMPOTENCE. F17-3a's
    `transitions_are_identical` answers an API question -- do two objects
    make the same claim -- and correctly ignores diagnostics. This is a
    different question: why does the FILE contain the claim twice? The
    writer allocates a fresh seq per append and never rewrites, so a second
    physical record asserting an existing fact is new authoritative history
    claiming something that did not happen. Collapsing it would hide exactly
    the duplicate-submission evidence F17 exists to surface.

    DETECTED FROM THE MAP ALONE, WITH NO STORED HISTORY. A duplicate
    PREPARED is a key already present. A duplicate TRANSITION cannot pass
    either: because the graph is acyclic, no state is ever revisited, so a
    repeated `(prev_state, state)` edge finds the reconstructed state
    already advanced and fails the `prev_state` match. That reasoning
    depends on acyclicity, which the replay suite pins with a traversal
    rather than a hard-coded copy.

    Mutates *intents* in place and returns None. The accumulator is a local
    of `resume_journal`, never exposed, and abandoned on any failure.
    """
    record_type = payload.get("record_type")

    if record_type == "header":
        raise JournalIntegrityError(
            f"a second header appears at offset {offset}. A journal has "
            f"exactly one, and it is the first record."
        )

    if record_type == "prepared":
        record = _deserialize(deserialize_prepared, payload,
                              offset, "prepared")
        existing = intents.get(record.client_order_id)
        if existing is not None:
            conflict = prepared_records_conflict(existing.prepared, record)
            raise JournalIntegrityError(
                f"DUPLICATE PREPARED for {record.client_order_id!r} at "
                f"offset {offset} (conflicting immutable fields: "
                f"{conflict}). Refused whether or not the two records "
                f"agree: a second physical PREPARED asserts that a "
                f"second broker order was prepared under an identity "
                f"that already had one, and collapsing that would hide "
                f"duplicate-submission evidence."
            )
        intents[record.client_order_id] = IntentReplayState(
            client_order_id=record.client_order_id,
            prepared=record,
            state=JournalState.PREPARED,
            broker_order_id=None,
            last_seq=record.seq,
            transition_count=0,
        )
        if digests is not None:
            # From the VERIFIED ON-DISK payload, never re-serialised from
            # the record: the binding is to what the file holds.
            digests[record.client_order_id] = submission_prepared_digest(
                payload)
        return

    if record_type == "transition":
        record = _deserialize(deserialize_transition, payload,
                              offset, "transition")
        current = intents.get(record.client_order_id)
        if current is None:
            raise JournalIntegrityError(
                f"transition at offset {offset} refers to "
                f"{record.client_order_id!r}, which has no PREPARED "
                f"record earlier in the journal."
            )
        if record.prev_state is not current.state:
            raise JournalIntegrityError(
                f"transition at offset {offset} claims prev_state "
                f"{record.prev_state.name}, but the reconstructed state "
                f"of {record.client_order_id!r} is "
                f"{current.state.name}. Never repaired toward what "
                f"probably happened."
            )
        if (current.broker_order_id is not None
                and record.broker_order_id is not None
                and record.broker_order_id != current.broker_order_id):
            raise JournalIntegrityError(
                f"transition at offset {offset} changes the broker order "
                f"id of {record.client_order_id!r} from "
                f"{current.broker_order_id!r} to "
                f"{record.broker_order_id!r}. A broker order id is "
                f"immutable once known."
            )
        # F17 SLICE D: the shared ownership rule, transition side (R1/R3),
        # in file order -- so an observation that came first binds the
        # transition exactly as it binds the writer.
        observed = (EMPTY_SUBMISSION_OBSERVATIONS if observations is None
                    else observations[0])
        error = broker_ownership_error(
            intent_id=record.client_order_id,
            broker_order_id=record.broker_order_id,
            source=OwnershipSource.TRANSITION,
            transition_broker_order_id=current.broker_order_id,
            transition_holders={} if holders is None else holders,
            observation_owners=observed.owners,
            observation_reservations=observed.reservations)
        if error is not None:
            raise JournalIntegrityError(
                f"transition at offset {offset} conflicts with recorded "
                f"observation ownership: {error}")
        broker_order_id = record.broker_order_id or current.broker_order_id
        intents[record.client_order_id] = current._replace(
            state=record.state,
            broker_order_id=broker_order_id,
            last_seq=record.seq,
            transition_count=current.transition_count + 1,
        )
        if holders is not None and broker_order_id is not None:
            holders.setdefault(broker_order_id, set()).add(
                record.client_order_id)
        if ack_seqs is not None and record.state is JournalState.ACKNOWLEDGED:
            ack_seqs[record.client_order_id] = record.seq
        return

    if record_type == "cancel_prepared":
        _fold_cancel_prepared(cancels, payload, offset,
                              header_fingerprint=header_fingerprint,
                              header_mode_value=header_mode_value,
                              d8_targets=(None if d8 is None
                                          else d8[0].targets))
        return

    if record_type == "cancel_transition":
        _fold_cancel_transition(cancels, payload, offset)
        return

    if record_type == "risk_baseline":
        if baselines is None:
            # A caller that did not ask for baselines must not have one
            # silently dropped on the floor.
            raise JournalIntegrityError(
                f"risk_baseline at offset {offset} cannot be folded: no "
                f"baseline accumulator was supplied.")
        _fold_risk_baseline(baselines, payload, offset,
                            header_fingerprint=header_fingerprint,
                            header_mode_value=header_mode_value)
        return

    if record_type == "risk_trip_accepted":
        if trips is None:
            raise JournalIntegrityError(
                f"risk_trip_accepted at offset {offset} cannot be folded: no "
                f"accepted-trip accumulator was supplied.")
        _fold_risk_trip_accepted(trips, payload, offset,
                                 header_fingerprint=header_fingerprint,
                                 header_mode_value=header_mode_value)
        return

    if record_type == "liquidation_prepared":
        if trips is None or attempts is None:
            raise JournalIntegrityError(
                f"liquidation_prepared at offset {offset} cannot be folded: "
                f"no accepted-trip or attempt accumulator was supplied.")
        _fold_liquidation_prepared(attempts, trips, payload, offset,
                                   header_fingerprint=header_fingerprint,
                                   header_mode_value=header_mode_value)
        return

    if record_type == "liquidation_outcome":
        if attempts is None or outcomes is None:
            raise JournalIntegrityError(
                f"liquidation_outcome at offset {offset} cannot be folded: "
                f"no attempt or outcome accumulator was supplied.")
        _fold_liquidation_outcome(outcomes, attempts, payload, offset,
                                  header_fingerprint=header_fingerprint,
                                  header_mode_value=header_mode_value)
        return

    if record_type == "liquidation_recovery_observation":
        if attempts is None or outcomes is None or recoveries is None:
            raise JournalIntegrityError(
                f"liquidation_recovery_observation at offset {offset} cannot "
                f"be folded: no attempt, outcome or recovery accumulator was "
                f"supplied.")
        _fold_liquidation_recovery(recoveries, attempts, outcomes, payload,
                                   offset,
                                   header_fingerprint=header_fingerprint,
                                   header_mode_value=header_mode_value)
        return

    if record_type == "submission_recovery_observation":
        if digests is None or holders is None or observations is None:
            raise JournalIntegrityError(
                f"submission_recovery_observation at offset {offset} cannot "
                f"be folded: no digest, holder or observation accumulator "
                f"was supplied.")
        _fold_submission_observation(
            observations, intents, digests, holders, payload, offset,
            header_fingerprint=header_fingerprint,
            header_mode_value=header_mode_value)
        return

    if record_type == "submission_determination":
        if digests is None or holders is None or observations is None \
                or determinations is None or attempts is None \
                or outcomes is None or recoveries is None:
            raise JournalIntegrityError(
                f"submission_determination at offset {offset} cannot be "
                f"folded: a required accumulator was not supplied.")
        _fold_submission_determination(
            determinations, intents, digests, holders, observations,
            cancels, attempts, outcomes, recoveries, payload, offset,
            header_fingerprint=header_fingerprint,
            header_mode_value=header_mode_value)
        return

    if record_type in D8_DESERIALIZERS:
        # FULL D8. Dispatched by EXACT name; any other spelling (a `_v2`
        # included) still reaches the unknown-type refusal below.
        if d8 is None or ack_seqs is None:
            raise JournalIntegrityError(
                f"{record_type} at offset {offset} cannot be folded: no D8 "
                f"accumulator was supplied.")
        record = _deserialize(D8_DESERIALIZERS[record_type], payload,
                              offset, record_type)
        ctx = _d8_replay_context(
            intents, ack_seqs, cancels, holders,
            EMPTY_SUBMISSION_OBSERVATIONS if observations is None
            else observations[0],
            attempts is not None and attempts[0] is not None,
            header_fingerprint=header_fingerprint,
            header_mode_value=header_mode_value)
        error = d8_pass_digest_error(record) or d8_record_error(
            d8[0], record, ctx)
        if error is not None:
            raise JournalIntegrityError(
                f"{record_type} at offset {offset} refused: {error}")
        d8[0] = apply_d8_record(d8[0], record)
        return

    # UNCHANGED, AND STILL THE LAST WORD. Two known types were added above by
    # NAME; nothing became permissive, and an unrecognised record_type still
    # fails closed rather than being skipped.
    raise JournalIntegrityError(
        f"record at offset {offset} has unknown record_type "
        f"{record_type!r}."
    )


# ---------------------------------------------------------------------------
# File safety on reopen
# ---------------------------------------------------------------------------

def _open_existing(dir_fd: int, filename: str, journal_path: str) -> int:
    """
    Open the existing journal relative to the validated directory fd.

    No `O_CREAT` and no `O_EXCL` -- this path must never create. `O_NOFOLLOW`
    still refuses a symlink at the final component, and the descent that
    produced *dir_fd* has already refused one at every owned parent, so no
    component of the path can redirect. Nothing is re-resolved by name after
    this point.

    `O_RDWR` RATHER THAN `O_WRONLY`, AND THAT IS THE POINT. Replay must read
    the file and the resumed writer must append to it, and both must happen
    through the SAME descriptor so the exclusive lock is never released in
    between. A write-only descriptor cannot be `pread`, so it would force
    either a second fd or a close-and-reopen -- and a reopen is exactly the
    check-then-use window this design exists to close. `O_APPEND` is kept so
    the writer's appends stay atomic with respect to the file offset, and
    `pread` uses absolute offsets, so reading here cannot disturb them.
    """
    flags = (os.O_RDWR | os.O_APPEND
             | getattr(os, "O_NOFOLLOW", 0)
             | getattr(os, "O_CLOEXEC", 0))
    try:
        return os.open(filename, flags, dir_fd=dir_fd)
    except OSError as exc:
        if exc.errno == errno.ENOENT:
            # The ONE site. See `JournalNotFoundError`: the narrow type is
            # what lets a caller tell absence from every other refusal
            # without reading messages.
            raise JournalNotFoundError(
                f"no journal exists at {journal_path!r} to resume."
            ) from exc
        if exc.errno in (errno.ELOOP, errno.ENOTDIR):
            raise JournalReplayError(
                f"journal path {journal_path!r} is a symlink or not a "
                f"regular path. Refusing: a link could silently redirect "
                f"trading intent."
            ) from exc
        raise JournalReplayError(
            f"could not open journal {journal_path!r}: {exc}"
        ) from exc


def _require_regular_file(fd: int, journal_path: str, st=None) -> None:
    """
    Refuse anything that is not a regular file.

    A FIFO, socket or device at the journal path is not a journal, and
    treating one as such would mean reading trading history from whatever
    another process chose to feed us.
    """
    st = os.fstat(fd) if st is None else st
    if not stat_module.S_ISREG(st.st_mode):
        raise JournalReplayError(
            f"journal {journal_path!r} is not a regular file "
            f"(mode {st.st_mode:#o})."
        )


def _require_stable_size(fd: int, expected: int, journal_path: str,
                         when: str) -> None:
    """
    Require the file's length to be unchanged since replay began.

    WHY THIS EXISTS. `flock` is ADVISORY: a process that never asks for the
    lock is not stopped by it. Review demonstrated the consequence -- a
    41-record journal truncated to 10 by an outside process DURING the read
    loop was accepted as a complete 10-record journal, and a writer was
    adopted at the shortened sequence, silently discarding thirty-one
    records and the reconciliation obligations they carried. That is the
    exact evidence loss F17 exists to prevent, so it fails closed.

    A CHANGE IN EITHER DIRECTION IS A REFUSAL, and deliberately not a torn
    tail: a torn tail is a story about a crash that happened before this
    process opened the file, while a length that moves under an exclusive
    lock is a story about a live writer nobody knows about. Neither the
    file nor the sequence is touched, and nothing is retried.

    WHAT IT DOES NOT PROVE -- see the module docstring's residual
    limitations. Length stability cannot detect a same-length in-place
    overwrite, and it says nothing at all about damage that predates the
    first read.
    """
    actual = os.fstat(fd).st_size
    if actual != expected:
        direction = "grew" if actual > expected else "shrank"
        raise JournalIntegrityError(
            f"journal {journal_path!r} FILE SIZE CHANGED DURING REPLAY "
            f"({when}): it {direction} from {expected} to {actual} bytes "
            f"while this process held an exclusive lock. Refusing: `flock` "
            f"is advisory, so some process is writing the journal without "
            f"asking, and the image just verified is not the file. This is "
            f"NOT treated as a torn tail, nothing is truncated or repaired, "
            f"and replay is not retried."
        )


def _verify_file_identity(fd: int, dir_fd: int, filename: str,
                          journal_path: str) -> None:
    """
    Establish that the locked descriptor is the file the name refers to.

    Checked FROM THE DESCRIPTOR, which is the only thing the lock actually
    protects. A regular file, mode 0600, owned by this user, with exactly one
    link -- a second hard link is a second name for the journal and defeats
    any reasoning about it by path. Then `fstat(fd)` is compared against
    `stat(filename, dir_fd=...)`: equal device and inode prove the name still
    resolves to the object we hold. Unequal, or absent, means the journal was
    renamed, replaced or unlinked after opening.

    Nothing is repaired. An existing journal's permissions are never changed.
    """
    st = os.fstat(fd)
    _require_regular_file(fd, journal_path, st=st)
    mode = st.st_mode & 0o777
    if mode != JOURNAL_FILE_MODE:
        raise JournalReplayError(
            f"journal {journal_path!r} has mode {mode:#o}, expected "
            f"{JOURNAL_FILE_MODE:#o}. Refusing rather than changing the "
            f"permissions of a journal this process did not create."
        )
    if st.st_uid != os.getuid():
        raise JournalReplayError(
            f"journal {journal_path!r} is owned by uid {st.st_uid}, not "
            f"{os.getuid()}. A journal owned by another user is not evidence "
            f"about this account's trading."
        )
    if st.st_nlink != 1:
        raise JournalReplayError(
            f"journal {journal_path!r} has {st.st_nlink} hard links. "
            f"Refusing: a second name for the journal defeats every "
            f"guarantee made about the path."
        )

    try:
        by_name = os.stat(filename, dir_fd=dir_fd)
    except OSError as exc:
        raise JournalReplayError(
            f"journal {journal_path!r} disappeared after it was opened "
            f"({exc})."
        ) from exc
    if (by_name.st_dev, by_name.st_ino) != (st.st_dev, st.st_ino):
        raise JournalReplayError(
            f"journal {journal_path!r} was replaced after it was opened: the "
            f"name now refers to a different file. The descriptor is the "
            f"authority, and it no longer matches the path."
        )


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def resume_journal(*, mode: JournalMode, account_id: str,
                   path: Optional[str] = None,
                   root: str = DEFAULT_JOURNAL_ROOT,
                   base: Optional[str] = None) -> ResumedJournal:
    """
    Verify an existing journal and resume appending to it.

    The ONE entry point, and it either returns a fully verified journal with
    a writer that has adopted it, or raises. There is no mode in which it
    returns a usable writer alongside damage.

    Ownership is continuous: the exclusive lock is taken before the first
    byte is read and is still held, on the same descriptor, when the writer
    is handed it. Nothing is re-opened by name in between.

    Args:
        mode: PAPER or LIVE. Must match the journal's header exactly.
        account_id: Stable account identity, e.g.
            `AlpacaClient.account_identity()`.
        path: Override for the journal path.
        root: Runtime root for the default path.
        base: Ownership boundary; see `MutationJournalWriter.create`.

    Returns:
        ResumedJournal: the verified result and the resumed writer.

    Raises:
        MutationJournalError: THE ONE ROOT TO CATCH. Every refusal below is
            a subclass of it, and some refusals are only that -- the
            directory descent's symlink, mode and ownership refusals come
            from F17-3b and are raised as plain `MutationJournalError`. A
            caller that catches `JournalReplayError` alone therefore misses
            them, and misses `JournalLockError` too, since that is a sibling
            rather than a subclass. This docstring said otherwise before
            review; the hierarchy is left as it is and the contract is
            stated truthfully instead.
        JournalNotFoundError: no journal file exists at the resolved path,
            and ONLY that. Every other refusal below is a different type, so
            a caller deciding whether it may create a journal can catch this
            one narrowly.
        JournalEnvironmentError: mode or account binding does not match.
        JournalTailDamageError: the journal ends in an incomplete fragment.
        JournalIntegrityError: any other verification failure, including
            semantic refusals from F17-3a/F17-2 (re-raised, chained) and a
            file whose length changed during the read window.
        JournalLockError: another process owns the journal.
        JournalReplayError: the journal is missing, replaced, or unsafe.
        OSError: propagated unchanged for a genuine device-level failure,
            such as `EIO` from `pread`. A read that fails is never quietly
            read as end-of-file.
    """
    if not isinstance(mode, JournalMode):
        raise JournalReplayError(
            f"mode must be a JournalMode member, got {mode!r}."
        )
    expected_fingerprint = account_fingerprint(mode, account_id)

    journal_path, directory, filename, base, components = resolve_paths(
        mode=mode, path=path, root=root, base=base)

    dir_fd = MutationJournalWriter._descend_owned(base, components)
    fd = None
    adopted = False
    try:
        fd = _open_existing(dir_fd, filename, journal_path)
        # BEFORE the lock, because `flock` on a FIFO or a device fails with
        # ENOTSUP, and that would be reported as "another writer owns the
        # journal" -- a true refusal for an entirely wrong reason. Costs one
        # `fstat` on a descriptor already held; the full identity check still
        # runs after the lock, where it belongs.
        _require_regular_file(fd, journal_path)
        # Ownership BEFORE the first read, and never released until either
        # the writer adopts it or this function fails.
        MutationJournalWriter._acquire_lock(fd, journal_path)
        _verify_file_identity(fd, dir_fd, filename, journal_path)
        # THE LENGTH REPLAY IS ABOUT TO VERIFY, sampled from the locked
        # descriptor before the first byte is read. Everything below is a
        # statement about the image of this size; `_require_stable_size`
        # re-checks it after the read and again before adoption.
        initial_size = os.fstat(fd).st_size

        header_payload = None
        #: THE ACCUMULATOR, and the only cross-record semantic state. A
        #: plain local dict: nothing outside this function ever sees it, no
        #: callback receives it, and on any failure it is simply abandoned.
        #: Replay has no external side effects, so there is nothing to roll
        #: back.
        intents: dict = {}
        #: Cancellation mutations, folded alongside submissions from the ONE
        #: global sequence. A separate accumulator, not a separate stream:
        #: the two families share the journal's ordering and must never leak
        #: into each other's map.
        cancels: dict = {}
        #: Risk baselines: a one-element holder so the fold can replace the
        #: immutable state in place. Same lifetime rules as `cancels`.
        baselines: list = [EMPTY_RISK_BASELINES]
        #: The accepted risk trip, if any: a one-element holder likewise.
        trips: list = [None]
        attempts: list = [None]
        outcomes: list = [None]
        recoveries: list = [()]
        #: F17 Slice D: PREPARED digests, transition holder SETS per broker
        #: id (legacy duplicates keep every holder), and the observation
        #: family state. Same lifetime rules as `cancels`.
        digests: dict = {}
        holders: dict = {}
        observations: list = [EMPTY_SUBMISSION_OBSERVATIONS]
        #: F17 S1 Stage 1: the check-only determination family state.
        determinations: list = [EMPTY_SUBMISSION_DETERMINATIONS]
        #: FULL D8: the family state and each intent's ACK sequence.
        d8: list = [EMPTY_D8_STATE]
        ack_seqs: dict = {}
        expected_seq = HEADER_SEQ
        last_seq = 0
        tail: Optional[TailDamage] = None

        for offset, raw, terminated in _iter_physical_lines(fd):
            if not terminated:
                # The ONLY recoverable shape, and only because F17-3b writes
                # the newline inside the same write loop as the record: a
                # missing final newline is explained by an interrupted
                # append and is not explained by a completed one. Everything
                # before it has already validated, or we would not be here.
                tail = TailDamage(
                    offset=offset, byte_count=len(raw),
                    reason="final fragment is not newline-terminated")
                break

            payload = _verify_physical_line(raw, offset)
            last_seq = _verify_sequence(payload, expected_seq, offset)
            expected_seq += 1

            if header_payload is None:
                _verify_header(payload, mode=mode,
                               expected_fingerprint=expected_fingerprint)
                header_payload = payload
            else:
                # FOLDED HERE, AND THE PAYLOAD IS THEN UNREACHABLE. The
                # precedence wrapper exists because this used to run AFTER
                # the post-read size check: a concurrent truncation can
                # imitate a semantic break exactly, and reporting the
                # imitation instead of the truncation would tell an
                # operator to inspect bytes that are fine. Applied to the
                # SEMANTIC path only -- physical-line failures already
                # raise from inside this loop today and their precedence is
                # deliberately left alone.
                try:
                    _fold_record(
                        intents, payload, offset, cancels=cancels,
                        header_fingerprint=expected_fingerprint,
                        header_mode_value=mode.value,
                        baselines=baselines, trips=trips,
                        attempts=attempts, outcomes=outcomes,
                        recoveries=recoveries, digests=digests,
                        holders=holders, observations=observations,
                        determinations=determinations,
                        d8=d8, ack_seqs=ack_seqs)
                except MutationJournalError:
                    _require_stable_size(fd, initial_size, journal_path,
                                         "after the physical read pass")
                    raise

        # IMMEDIATELY AFTER THE LAST READ, and before anything is classified.
        # Placed here on purpose: a file that moved under us must be reported
        # as such, never as an empty journal, a missing header or a torn
        # tail, all of which a concurrent truncation can imitate exactly.
        _require_stable_size(fd, initial_size, journal_path,
                             "after the physical read pass")

        if header_payload is None:
            if tail is not None:
                raise JournalIntegrityError(
                    f"journal {journal_path!r} ends in an incomplete first "
                    f"record at offset {tail.offset}: there is no verified, "
                    f"environment-bound prefix, so nothing about this file "
                    f"can be trusted. A torn header is not recoverable tail "
                    f"damage."
                )
            raise JournalIntegrityError(
                f"journal {journal_path!r} is empty, so it carries no "
                f"verified header and no environment binding and cannot be "
                f"resumed. Why it is empty is not established by these "
                f"bytes -- interrupted creation, truncation and operator "
                f"error all look identical here -- so nothing is inferred "
                f"about the cause."
            )

        result = ReplayResult(
            journal_schema=header_payload["journal_schema"],
            id_schema=header_payload["id_schema"],
            mode=mode,
            account_fingerprint=header_payload["account_fingerprint"],
            last_seq=last_seq,
            next_seq=last_seq + 1,
            intents=MappingProxyType(dict(intents)),
            reconciliation=tuple(sorted(
                cid for cid, s in intents.items()
                if s.state in RECONCILIATION_STATES)),
            terminal=tuple(sorted(
                cid for cid, s in intents.items()
                if s.state in TERMINAL_STATES)),
            acknowledged=tuple(sorted(
                cid for cid, s in intents.items()
                if s.state is JournalState.ACKNOWLEDGED)),
            cancel_states=MappingProxyType(dict(cancels)),
            cancel_reconciliation=tuple(sorted(
                cid for cid, c in cancels.items()
                if c.state in CANCEL_RECONCILIATION_STATES)),
            risk_baselines=baselines[0],
            accepted_risk_trip=trips[0],
            liquidation_attempt=attempts[0],
            liquidation_reconciliation=(
                () if attempts[0] is None else (attempts[0].attempt_id,)),
            liquidation_outcome=outcomes[0],
            liquidation_recovery_observations=recoveries[0],
            submission_observations=observations[0],
            prepared_digests=MappingProxyType(dict(digests)),
            submission_determinations=determinations[0],
            process_epochs=d8[0].epochs,
            d8_operations=d8[0].operations,
            d8_targets=d8[0].targets,
            d8_attempts=d8[0].attempts,
            d8_cancel_reconciliation=d8_blocking_attempt_ids(d8[0]),
            submission_ack_seqs=MappingProxyType(dict(ack_seqs)),
            d8_state=d8[0],
        )

        if tail is not None:
            raise JournalTailDamageError(
                f"journal {journal_path!r} ends in an incomplete record at "
                f"offset {tail.offset} ({tail.byte_count} bytes). The "
                f"verified prefix is intact, but the journal is NOT "
                f"appendable and has NOT been modified: the bytes are "
                f"preserved for inspection, and restoring append requires a "
                f"deliberate operator-authorised step.",
                damage=tail, verified=result)

        # Again, as late as the handoff allows. The window between this
        # check and adoption is a few instructions with no I/O in it; it
        # cannot be closed entirely, and the module docstring says so
        # rather than implying otherwise.
        _require_stable_size(fd, initial_size, journal_path,
                             "before writer adoption")

        writer = MutationJournalWriter._adopt(
            path=journal_path, mode=mode,
            fingerprint=result.account_fingerprint,
            fd=fd, next_seq=result.next_seq,
            # The adopted writer inherits what this replay reconstructed
            # about cancellations, exactly as it already inherits the
            # fingerprint and the next sequence from the same result. Without
            # it a resumed process would not know a cancellation is already
            # PREPARED and could append a duplicate the next replay refuses.
            cancel_states=result.cancel_states,
            # And the latest risk baselines, for the same reason: a writer
            # that did not know the current peak would append a lower one
            # the next replay refuses.
            risk_baselines=result.risk_baselines,
            # And the unresolved accepted risk trip, so a resumed writer
            # refuses a second acceptance replay would refuse to read.
            risk_trip=result.accepted_risk_trip,
            # And the durable liquidation attempt, so a resumed writer
            # refuses a second PREPARED for the same trip.
            liquidation_attempt=result.liquidation_attempt,
            # And its recorded outcome, so a resumed writer refuses another.
            liquidation_outcome=result.liquidation_outcome,
            # And the latest recovery evidence, so the resumed writer's view
            # equals this replay's. Evidence only; it enforces nothing.
            liquidation_recovery=result.liquidation_recovery_observations,
            # And every submission intent's reconstructed state and broker
            # order id, so a resumed writer refuses a duplicate PREPARED, an
            # unknown identity, a stale predecessor or a changed broker id
            # -- each of which the next replay would refuse to read.
            submission_states=result.intents,
            # F17 Slice D: the PREPARED digests and the observation family
            # -- including the PERMANENT ownership index -- so a resumed
            # writer refuses exactly the observations and transitions the
            # next replay would refuse.
            prepared_digests=result.prepared_digests,
            submission_observations=result.submission_observations,
            # F17 S1 Stage 1: the determination family, so a resumed writer
            # refuses exactly the determinations the next replay refuses.
            submission_determinations=result.submission_determinations,
            # FULL D8: ACK sequences and the D8 family, so a resumed writer
            # refuses exactly the D8 records the next replay refuses. The
            # writer's own epoch is deliberately NOT hydrated.
            submission_ack_seqs=result.submission_ack_seqs,
            d8_state=result.d8_state)
        adopted = True
        return ResumedJournal(result=result, writer=writer)

    finally:
        # The writer owns the fd and its lock once adoption succeeds; on
        # every other path the lock is released and nothing was written.
        if fd is not None and not adopted:
            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
            except OSError:
                pass
            try:
                os.close(fd)
            except OSError:
                pass
        try:
            os.close(dir_fd)
        except OSError:
            pass
