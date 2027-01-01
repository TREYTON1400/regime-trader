"""
journal_identity.py -- the pure journal-identity leaf (F12 S3 boundary
correction).

OWNS exactly four things that both the journal layer and its read-only
neighbours need, and nothing else:

  * `JournalMode`, the trading destination a journal is bound to;
  * the account-fingerprint domain separator and length;
  * `fingerprint_digest`, the digest primitive over an ALREADY-VALIDATED
    (mode, account id) pair;
  * `JournalProvenanceBinding` (F12 S4), an immutable DESCRIPTION of one
    journal session's identity -- four scalars, no capability.

WHY A LEAF. `core.mutation_journal` re-exports these and keeps the public,
validating `account_fingerprint`. But importing the writer module loads the
record model and order-intent layer with it, and broker-facing modules
(`alpaca_client`) and observation modules (`portfolio_snapshot`) must never
reach that layer (the import-graph censuses in the journal, record,
order-intent, order-lookup and SDK-retry tests). This module imports ONLY the
standard library, so a broker-facing provenance check can derive the same
fingerprint without acquiring any journal capability.

ONE DERIVATION. The algorithm lives here and nowhere else:

    sha256(utf-8 "regime-trader/mutation-journal/v1|{mode.value}|{account_id}")
    lowercase hex, first 32 characters

The account id is hashed exactly as given -- surrounding whitespace is NOT
trimmed. `fingerprint_digest` performs NO validation: callers validate first
(`mutation_journal.account_fingerprint` raises `MutationJournalError` with
its existing messages; the client and snapshot refuse non-PAPER and blank
identities before calling it).

Builtin `hash()` is never used (it is randomised per process) and no salt is
applied (a random salt would change across restarts; a fixed one would only
be a longer domain separator).
"""
from __future__ import annotations

import hashlib
from enum import Enum

__all__ = [
    "JournalMode",
    "FINGERPRINT_DOMAIN",
    "FINGERPRINT_HEX_LENGTH",
    "fingerprint_digest",
    "JournalProvenanceBinding",
]


class JournalMode(Enum):
    """Trading destination a journal is bound to."""

    PAPER = "paper"
    LIVE = "live"


#: Domain separator for the account fingerprint. Present so the digest can
#: never collide with any other use of the same account id, and versioned so
#: a future change is a deliberate namespace change rather than a silent one.
FINGERPRINT_DOMAIN: str = "regime-trader/mutation-journal/v1"

#: 128 bits, far more than namespace separation needs and short enough to
#: read in a header.
FINGERPRINT_HEX_LENGTH: int = 32


def fingerprint_digest(mode: JournalMode, account_id: str) -> str:
    """The fingerprint digest of an already-validated mode and account id.

    No validation is performed here; see the module docstring."""
    material = f"{FINGERPRINT_DOMAIN}|{mode.value}|{account_id}".encode("utf-8")
    return hashlib.sha256(material).hexdigest()[:FINGERPRINT_HEX_LENGTH]


_HEX = frozenset("0123456789abcdef")


def _require_fingerprint(name: str, value: object) -> str:
    if value is None:
        raise TypeError("replay absent: %s is None" % name)
    if type(value) is not str:
        raise TypeError("%s must be a str, got %s" % (name, type(value).__name__))
    if len(value) != FINGERPRINT_HEX_LENGTH or not set(value) <= _HEX:
        raise ValueError("%s is not a %d-character lowercase hex fingerprint"
                         % (name, FINGERPRINT_HEX_LENGTH))
    return value


def _require_mode(name: str, value: object) -> JournalMode:
    if value is None:
        raise TypeError("replay absent: %s is None" % name)
    if type(value) is not JournalMode:
        raise TypeError("%s must be a JournalMode, got %s"
                        % (name, type(value).__name__))
    return value


class JournalProvenanceBinding:
    """Identity facts of one journal session, read once: the writer's mode
    and fingerprint and the verified replay's mode and account fingerprint.

    A DESCRIPTION, NOT A CAPABILITY. It holds no writer, replay, session,
    lock or callable, and grants no mutation, lease or journal authority.
    Four scalars, validated at construction, immutable afterwards. It does
    not require PAPER: it truthfully describes whatever journal it was read
    from, and PAPER is enforced where it is verified
    (`portfolio_snapshot.verify_inventory_provenance`).

    Deliberately NOT a tuple, NamedTuple or Enum (so the journal input
    allowlist does not admit it), unhashable, and not serialisable.
    """

    __slots__ = ("writer_mode", "writer_fingerprint",
                 "replay_mode", "replay_account_fingerprint")

    def __init__(self, *, writer_mode, writer_fingerprint,
                 replay_mode, replay_account_fingerprint) -> None:
        wm = _require_mode("writer_mode", writer_mode)
        wf = _require_fingerprint("writer_fingerprint", writer_fingerprint)
        rm = _require_mode("replay_mode", replay_mode)
        rf = _require_fingerprint("replay_account_fingerprint",
                                  replay_account_fingerprint)
        if wm is not rm:
            raise ValueError("writer and replay disagree on journal mode")
        if wf != rf:
            raise ValueError("writer and replay disagree on account fingerprint")
        object.__setattr__(self, "writer_mode", wm)
        object.__setattr__(self, "writer_fingerprint", wf)
        object.__setattr__(self, "replay_mode", rm)
        object.__setattr__(self, "replay_account_fingerprint", rf)

    def __setattr__(self, name, value):
        raise AttributeError("JournalProvenanceBinding is immutable")

    def __delattr__(self, name):
        raise AttributeError("JournalProvenanceBinding is immutable")

    def __eq__(self, other):
        if type(other) is not JournalProvenanceBinding:
            return NotImplemented
        return (self.writer_mode is other.writer_mode
                and self.writer_fingerprint == other.writer_fingerprint
                and self.replay_mode is other.replay_mode
                and self.replay_account_fingerprint
                == other.replay_account_fingerprint)

    __hash__ = None

    def __copy__(self):
        return self

    def __deepcopy__(self, memo):
        return self

    def __reduce__(self):
        raise TypeError("JournalProvenanceBinding is not serialisable")

    def __reduce_ex__(self, protocol):
        raise TypeError("JournalProvenanceBinding is not serialisable")

    def __repr__(self) -> str:
        return ("JournalProvenanceBinding(mode=%s, fingerprint=%s...)"
                % (self.writer_mode.value, self.writer_fingerprint[:8]))
