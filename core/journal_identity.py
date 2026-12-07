"""
journal_identity.py -- the pure journal-identity leaf (F12 S3 boundary
correction).

OWNS exactly three things that both the journal layer and its read-only
neighbours need, and nothing else:

  * `JournalMode`, the trading destination a journal is bound to;
  * the account-fingerprint domain separator and length;
  * `fingerprint_digest`, the digest primitive over an ALREADY-VALIDATED
    (mode, account id) pair.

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
