"""
core/risk_trip_coordinator.py -- circuit-breaker L2-B: durable trip acceptance.

THE ONE RULE. No circuit-breaker trip is consumed before it is DURABLY
ACCEPTED. This coordinator is the sole production owner of
`CircuitBreaker.peek_trip` and `CircuitBreaker.consume_trip`, and it calls
them in exactly this order, under one lock:

  1. if an accepted trip already exists (this process, or replayed from the
     journal), do nothing -- that durable record is the authority;
  2. peek the pending in-memory trip; none, nothing to do;
  3. build a `risk_trip_accepted` record keyed by the deterministic source
     trip key, and append it through the journal's own writer;
  4. ONLY AFTER the append is durable, consume the latch, and require the
     consumed event to be the very one that was accepted.

An append failure consumes nothing: the latch stays pending and the breaker
stays HALTED. A consume that does not return the accepted event raises; the
durable record is never rolled back and never written twice.

AN ACCEPTED TRIP IS THE DURABLE HALT, NOT A BROKER ACTION. Nothing here holds
a broker client, an executor, a mutation lease or any liquidation capability,
and nothing here clears a halt. On restart the replayed record restores the
shared breaker to HALTED before anything can admit new exposure.
"""
from __future__ import annotations

import datetime as _datetime
import threading
from typing import Any, Callable, Optional

from core.mutation_journal import (
    require_risk_trip_key_matches,
    risk_trip_source_key,
)
from core.mutation_journal_record import (
    JOURNAL_SCHEMA,
    SEQ_UNASSIGNED,
    JournalMode,
    RiskTripAcceptedRecord,
    RiskTripStatus,
    risk_trip_successor_error,
    serialize_risk_trip_accepted,
)
from core.risk_manager import CircuitBreakerStatus, TripEvent

__all__ = [
    "RiskTripAcceptanceError",
    "RiskTripIntegrityError",
    "JournalTripStore",
    "EphemeralTripStore",
    "trip_store_for",
    "RiskTripCoordinator",
]


class RiskTripAcceptanceError(RuntimeError):
    """The trip could not be durably accepted. It is still pending."""


class RiskTripIntegrityError(RuntimeError):
    """
    The trip WAS durably accepted, but consuming the latch did not return
    the accepted event. The durable record remains authoritative.
    """


class JournalTripStore:
    """Accepted trips, appended to the mutation journal. Seeded from replay."""

    persistent = True

    def __init__(self, *, writer: Any,
                 replayed: Optional[RiskTripAcceptedRecord]) -> None:
        self._writer = writer
        self.accepted = replayed

    @property
    def fingerprint(self) -> str:
        return self._writer.fingerprint

    @property
    def mode(self) -> JournalMode:
        return self._writer.mode

    def append(self, record: RiskTripAcceptedRecord) -> RiskTripAcceptedRecord:
        durable = self._writer.append_risk_trip_accepted_at_next_seq(record)
        self.accepted = durable
        return durable


class EphemeralTripStore:
    """
    Accepted trips for DRY-RUN. Never persists anything.

    Seeded from the durable history, so a durably halted account is halted
    in a dry run too, but an acceptance made during a dry run stays in this
    object. The record and successor rules are the journal's own.
    """

    persistent = False

    def __init__(self, *, fingerprint: str, mode: JournalMode,
                 seed: Optional[RiskTripAcceptedRecord] = None) -> None:
        self.fingerprint = fingerprint
        self.mode = mode
        self.accepted = seed
        self._next_seq = 1

    def append(self, record: RiskTripAcceptedRecord) -> RiskTripAcceptedRecord:
        record = record._replace(seq=self._next_seq)
        serialize_risk_trip_accepted(record)          # full validation
        require_risk_trip_key_matches(record)
        if record.mode is not self.mode \
                or record.account_fingerprint != self.fingerprint:
            raise RiskTripAcceptanceError(
                "dry-run accepted trip does not match this store's journal "
                "provenance.")
        error = risk_trip_successor_error(self.accepted, record)
        if error is not None:
            raise RiskTripAcceptanceError(error)
        self._next_seq += 1
        self.accepted = record
        return record


def trip_store_for(session: Any, *, dry_run: bool):
    """
    The store a coordinator should use for *session*: the journal's own
    writer, or -- in dry-run -- an ephemeral store seeded read-only from the
    replayed accepted trip. The writer is never appended to in dry-run.
    """
    replayed = getattr(session.replay, "accepted_risk_trip", None)
    if dry_run:
        return EphemeralTripStore(fingerprint=session.writer.fingerprint,
                                  mode=session.writer.mode, seed=replayed)
    return JournalTripStore(writer=session.writer, replayed=replayed)


def _utc_now() -> _datetime.datetime:
    return _datetime.datetime.now(_datetime.timezone.utc)


class RiskTripCoordinator:
    """
    Sole owner of the breaker's trip latch. Synchronous; no thread.

    `accept_pending_trip()` is the only operation that touches the latch.
    `restore_durable_halt()` re-applies a replayed acceptance to the breaker
    at startup. There is no operation that clears a halt.
    """

    def __init__(self, *, circuit_breaker: Any, store: Any,
                 clock: Callable[[], _datetime.datetime] = _utc_now) -> None:
        self._breaker = circuit_breaker
        self._store = store
        self._clock = clock
        self._lock = threading.Lock()
        self._accepted: Optional[RiskTripAcceptedRecord] = store.accepted

    @property
    def accepted_trip(self) -> Optional[RiskTripAcceptedRecord]:
        """The unresolved durably accepted trip, if any."""
        with self._lock:
            return self._accepted

    def restore_durable_halt(self) -> bool:
        """
        Restore the breaker from a replayed acceptance. True if one existed.

        Creates no pending trip and consumes nothing: the durable record is
        already the authority.
        """
        with self._lock:
            if self._accepted is None:
                return False
            self._breaker.restore_halted_from_replay(
                CircuitBreakerStatus(self._accepted.status.value))
            return True

    def accept_pending_trip(self) -> Optional[TripEvent]:
        """
        Durably accept the pending trip, then consume it.

        Returns the consumed event, or None when there is nothing to accept
        (no pending trip, breaker not halted, or a trip already accepted).

        Raises:
            RiskTripAcceptanceError: the durable append failed. Nothing was
                consumed; the trip is still pending.
            RiskTripIntegrityError: the append succeeded but the consumed
                event is not the accepted one. The record stands.
        """
        with self._lock:
            if self._accepted is not None:
                return None
            if not self._breaker.is_halted():
                return None
            pending = self._breaker.peek_trip()
            if pending is None:
                return None
            try:
                record = self._record_for(pending)
                durable = self._store.append(record)
            except Exception as exc:
                raise RiskTripAcceptanceError(
                    f"the circuit-breaker trip could not be durably accepted "
                    f"({type(exc).__name__}); it remains pending and the "
                    f"breaker remains halted.") from exc
            self._accepted = durable
            consumed = self._breaker.consume_trip()
            if consumed is not pending:
                raise RiskTripIntegrityError(
                    "the trip was durably accepted, but consuming the latch "
                    "did not return the accepted event. The durable record "
                    "remains authoritative.")
            return consumed

    def _record_for(self, trip: TripEvent) -> RiskTripAcceptedRecord:
        status = RiskTripStatus(trip.status.value)
        facts = dict(account_fingerprint=self._store.fingerprint,
                     mode=self._store.mode, status=status,
                     daily_dd=trip.daily_dd, weekly_dd=trip.weekly_dd,
                     peak_dd=trip.peak_dd, trip_at=trip.at)
        return RiskTripAcceptedRecord(
            journal_schema=JOURNAL_SCHEMA,
            source_trip_key=risk_trip_source_key(**facts),
            status=status,
            daily_dd=float(trip.daily_dd), weekly_dd=float(trip.weekly_dd),
            peak_dd=float(trip.peak_dd), trip_at=trip.at,
            trip_seq=trip.trip_seq,
            account_fingerprint=facts["account_fingerprint"],
            mode=facts["mode"], accepted_at=self._clock(),
            seq=SEQ_UNASSIGNED)
