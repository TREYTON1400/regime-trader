"""
tests/test_cancel_boundary.py -- F17: the unwired cancellation boundary.

WHAT THIS SLICE LANDS. `CancelBoundary` sequences one protected
cancellation: read the target, refuse unless it is live, write the intent
durably, take the one-shot permission, spend it, and call the injected
mutation callable exactly once with the target that permission handed
back. Nothing in production constructs one -- a census below pins ZERO
production callers.

THE PROPERTY THESE TESTS EXIST FOR is a chain, not a check:

    lookup.broker_order_id -> PREPARED target -> permit target
                           -> consume return -> mutation argument

Each link is proven three ways: behaviourally with recording stubs, and
structurally with an AST guard so a future edit cannot quietly source the
mutation target from somewhere else, and by mutation in the campaign that
accompanies this file.

WHAT THESE TESTS DELIBERATELY DO NOT CLAIM. The boundary holds no lease
and no authority, so nothing here proves that a lease was held, that
authority is revoked on ambiguity, or that no later mutation can enter.
Those are the future caller's and are recorded as outstanding. The
attempt-ownership tests below exercise the CONTRACT a caller must honour
using a caller-shaped closure; they are not evidence that any production
caller honours it, because none exists.

Offline: no broker, no network, real journal under `tmp_path`, real
permit registry, stub lookup and mutation callables, no sleeps.
"""
from __future__ import annotations

import ast
import datetime as dt
import json
import pathlib
import uuid

import pytest

from core.cancel_boundary import (
    CANCEL_REJECTED_STATUSES,
    CancelBoundary,
    CancelBoundaryError,
    CancelDisposition,
    CancelOutcome,
    CancelTargetDisposition,
    CancelTargetLookup,
)
from core.cancel_permit import CancelPermitError, CancelPermitRegistry, CancelPermitState
from core.mutation_journal_record import CancelJournalState, Observation
from tests.conftest import journal_session

MODULE = "core/cancel_boundary.py"

NOW = dt.datetime(2026, 9, 17, 12, 0, 0, tzinfo=dt.timezone.utc)
#: The order the CALLER asks about, and the canonical id the READ returns.
#: Deliberately different so any use of the caller's value downstream is a
#: visible failure rather than a coincidence.
O_CALLER = "a1b2c3d4-5e6f-4a7b-8c9d-0e1f2a3b4c5d"
O_CANON = "bbbbbbbb-cccc-4ddd-8eee-ffffffffffff"
O_OTHER = "11111111-2222-4333-8444-555555555555"


def _source(relpath=MODULE):
    return pathlib.Path(relpath).read_text()


def _tree(relpath=MODULE):
    return ast.parse(_source(relpath))


class _Broker:
    """
    Records every cancellation the boundary asks for.

    RECORDS RATHER THAN VERIFIES, so a test asserts the exact argument
    instead of the stub deciding what "correct" means. `raises` makes it
    fail the way a venue would.
    """

    def __init__(self, raises=None):
        self.calls = []
        self._raises = raises

    def __call__(self, target_broker_order_id):
        self.calls.append(target_broker_order_id)
        if self._raises is not None:
            raise self._raises

    @property
    def count(self):
        return len(self.calls)


class _Lookup:
    """A stub read. Records what it was asked, answers what it was told."""

    def __init__(self, result):
        self.asked = []
        self._result = result

    def __call__(self, target_broker_order_id):
        self.asked.append(target_broker_order_id)
        return self._result


class _Boom(Exception):
    """A venue-shaped failure: a status, and nothing this module imports."""

    def __init__(self, status=None, code=None):
        super().__init__("boom")
        self.status_code = status
        if code is not None:
            self.code = code


def _active(target=O_CANON):
    return CancelTargetLookup(
        disposition=CancelTargetDisposition.ACTIVE, broker_order_id=target)


def _boundary(session, registry=None):
    return CancelBoundary(session, registry or CancelPermitRegistry())


def _records(path, kind=None):
    out = []
    for line in pathlib.Path(path).read_text().splitlines():
        payload = json.loads(line).get("payload", {})
        if kind is None or payload.get("record_type") == kind:
            out.append(payload)
    return out


# ===========================================================================
# 1-8  CONSTRUCTION
# ===========================================================================

class TestConstruction:

    def test_01_a_paper_session_is_accepted(self, tmp_path):
        with journal_session(tmp_path) as session:
            assert _boundary(session) is not None

    def test_02_a_live_journal_is_refused(self, tmp_path):
        """
        THE ONLY LIVE DEFENCE THIS SLICE HAS. No protected caller exists
        yet, so the client-mode guard that will eventually sit in front of
        this object protects nothing today. A journal-mode gate costs no
        broker import and fails closed at construction rather than at the
        send.

        A REAL LIVE SESSION, NOT A PROXY. Substituting a stand-in writer
        does not reach this gate at all -- `session.validate()` refuses a
        writer that is not exactly a `MutationJournalWriter`, so the proxy
        is rejected one check earlier and the PAPER rule goes untested. The
        journal below is genuinely mode-live, in a temp directory, with no
        broker and no network.
        """
        from core.mutation_journal import JournalMode
        from core.mutation_journal_session import open_journal_session

        live = open_journal_session(
            mode=JournalMode.LIVE, account_id="acct-test-0001",
            base=str(tmp_path),
            path=str(tmp_path / "mj" / "live" / "journal.jsonl"),
            allow_create=True)
        try:
            assert live.writer.mode is JournalMode.LIVE
            with pytest.raises(CancelBoundaryError, match="PAPER"):
                CancelBoundary(live, CancelPermitRegistry())
        finally:
            live.close()

    def test_03_a_session_subclass_is_refused(self, tmp_path):
        """
        EXACT TYPE, NOT `isinstance`. A NamedTuple subclass satisfies
        `isinstance` while being free to carry any origin and replay its
        author chose, and this object is about to write durable bytes
        through the writer that session holds.
        """
        from core.mutation_journal_session import JournalSession

        class Sneaky(JournalSession):
            pass

        with journal_session(tmp_path) as session:
            fake = Sneaky(session.writer, session.origin, session.replay)
            with pytest.raises(CancelBoundaryError, match="exactly a"):
                CancelBoundary(fake, CancelPermitRegistry())

    def test_04_a_non_session_is_refused(self, tmp_path):
        for bad in (None, "session", 42, object()):
            with pytest.raises(CancelBoundaryError):
                CancelBoundary(bad, CancelPermitRegistry())

    def test_05_a_non_registry_is_refused(self, tmp_path):
        with journal_session(tmp_path) as session:
            for bad in (None, "registry", 42, object()):
                with pytest.raises(CancelBoundaryError, match="registry"):
                    CancelBoundary(session, bad)

    def test_06_the_boundary_creates_no_registry_of_its_own(self, tmp_path):
        """
        A private registry would forget every consumed identity when the
        boundary went out of scope, and a spent cancellation could be
        permitted again.
        """
        with journal_session(tmp_path) as session:
            registry = CancelPermitRegistry()
            b = _boundary(session, registry)
            assert b._registry is registry

    def test_07_the_boundary_holds_only_what_it_was_given(self, tmp_path):
        with journal_session(tmp_path) as session:
            held = {k: type(v).__name__
                    for k, v in vars(_boundary(session)).items()}
            assert set(held) == {"_session", "_registry", "_logger"}

    def test_08_the_constructor_opens_no_journal(self):
        """No provisioner, no path handling, no resume."""
        src = _source()
        tree = _tree()
        called = {n.func.attr for n in ast.walk(tree)
                  if isinstance(n, ast.Call)
                  and isinstance(n.func, ast.Attribute)}
        for forbidden in ("create", "resume_journal", "open_journal_session",
                          "default_journal_path", "mkdir", "open"):
            assert forbidden not in called, forbidden
        assert "provisioning" not in src


# ===========================================================================
# 9-16  NEUTRAL LOOKUP CONTRACT
# ===========================================================================

class TestLookupContract:

    def test_09_the_dispositions_are_exactly_five(self):
        assert [d.value for d in CancelTargetDisposition] == [
            "active", "terminal", "absent", "inconclusive",
            "permanent_failure"]

    def test_10_the_lookup_value_carries_only_neutral_facts(self):
        assert CancelTargetLookup._fields == (
            "disposition", "broker_order_id", "observation")

    def test_11_a_foreign_lookup_object_is_refused(self, tmp_path):
        """
        EXACT TYPE. The callable is injected, so its result is an input; a
        duck-typed stand-in carries no evidence that a read produced it.
        """
        class Lookalike:
            disposition = CancelTargetDisposition.ACTIVE
            broker_order_id = O_CANON
            observation = None

        with journal_session(tmp_path) as session:
            broker = _Broker()
            with pytest.raises(CancelBoundaryError, match="CancelTargetLookup"):
                _boundary(session).cancel(
                    target_broker_order_id=O_CALLER, now=NOW,
                    lookup=_Lookup(Lookalike()), mutate=broker)
            assert broker.count == 0
            assert _records(session.writer.path, "cancel_prepared") == []

    def test_12_a_foreign_disposition_is_refused(self, tmp_path):
        with journal_session(tmp_path) as session:
            bad = CancelTargetLookup(disposition="active",
                                     broker_order_id=O_CANON)
            broker = _Broker()
            with pytest.raises(CancelBoundaryError, match="disposition"):
                _boundary(session).cancel(
                    target_broker_order_id=O_CALLER, now=NOW,
                    lookup=_Lookup(bad), mutate=broker)
            assert broker.count == 0

    @pytest.mark.parametrize("disposition", [
        CancelTargetDisposition.ACTIVE, CancelTargetDisposition.TERMINAL])
    def test_13_a_named_disposition_must_carry_an_id(self, tmp_path,
                                                     disposition):
        """
        A result claiming the order was READ must say under which canonical
        id. Without one there is nothing to write into the record, and the
        head of the target chain would be missing.
        """
        with journal_session(tmp_path) as session:
            bad = CancelTargetLookup(disposition=disposition,
                                     broker_order_id=None)
            broker = _Broker()
            with pytest.raises(CancelBoundaryError, match="names no order"):
                _boundary(session).cancel(
                    target_broker_order_id=O_CALLER, now=NOW,
                    lookup=_Lookup(bad), mutate=broker)
            assert broker.count == 0

    @pytest.mark.parametrize("disposition", [
        CancelTargetDisposition.ABSENT,
        CancelTargetDisposition.INCONCLUSIVE,
        CancelTargetDisposition.PERMANENT_FAILURE])
    def test_14_an_unnamed_disposition_must_carry_no_id(self, tmp_path,
                                                        disposition):
        """
        Nothing was established about a specific order, so naming one would
        be evidence the read does not have.
        """
        with journal_session(tmp_path) as session:
            bad = CancelTargetLookup(disposition=disposition,
                                     broker_order_id=O_CANON)
            broker = _Broker()
            with pytest.raises(CancelBoundaryError, match="carries a broker"):
                _boundary(session).cancel(
                    target_broker_order_id=O_CALLER, now=NOW,
                    lookup=_Lookup(bad), mutate=broker)
            assert broker.count == 0

    @pytest.mark.parametrize("bad_id", [
        "not-a-uuid", "", "BBBBBBBB-CCCC-4DDD-8EEE-FFFFFFFFFFFF",
        "{bbbbbbbb-cccc-4ddd-8eee-ffffffffffff}",
        "urn:uuid:bbbbbbbb-cccc-4ddd-8eee-ffffffffffff",
        "bbbbbbbbcccc4ddd8eeeffffffffffff", 42, None, b"bytes",
        uuid.UUID(O_CANON),
    ])
    def test_15_an_active_lookup_with_a_bad_id_is_refused(self, tmp_path,
                                                          bad_id):
        with journal_session(tmp_path) as session:
            bad = CancelTargetLookup(
                disposition=CancelTargetDisposition.ACTIVE,
                broker_order_id=bad_id)
            broker = _Broker()
            with pytest.raises(CancelBoundaryError):
                _boundary(session).cancel(
                    target_broker_order_id=O_CALLER, now=NOW,
                    lookup=_Lookup(bad), mutate=broker)
            assert broker.count == 0
            assert _records(session.writer.path, "cancel_prepared") == []

    def test_16_a_foreign_observation_is_refused(self, tmp_path):
        with journal_session(tmp_path) as session:
            bad = CancelTargetLookup(
                disposition=CancelTargetDisposition.ACTIVE,
                broker_order_id=O_CANON, observation="note")
            with pytest.raises(CancelBoundaryError, match="Observation"):
                _boundary(session).cancel(
                    target_broker_order_id=O_CALLER, now=NOW,
                    lookup=_Lookup(bad), mutate=_Broker())


# ===========================================================================
# 17-24  NO-OPERATION PATHS
# ===========================================================================

NO_OP = [
    (CancelTargetDisposition.TERMINAL, CancelDisposition.TARGET_TERMINAL,
     O_CANON),
    (CancelTargetDisposition.ABSENT, CancelDisposition.TARGET_ABSENT, None),
    (CancelTargetDisposition.INCONCLUSIVE,
     CancelDisposition.LOOKUP_INCONCLUSIVE, None),
    (CancelTargetDisposition.PERMANENT_FAILURE,
     CancelDisposition.LOOKUP_PERMANENT_FAILURE, None),
]


class TestNoOperationPaths:

    @pytest.mark.parametrize("found,expected,ident", NO_OP)
    def test_17_nothing_is_created(self, tmp_path, found, expected, ident):
        """
        NO OPERATION MEANS NO IDENTITY. There is no cancellation to record,
        so there is no `cancel_id` to mint, nothing durable to write and no
        permission to take -- minting one anyway would burn an operation
        identity for an action that never existed.
        """
        with journal_session(tmp_path) as session:
            registry = CancelPermitRegistry()
            broker = _Broker()
            lookup = _Lookup(CancelTargetLookup(disposition=found,
                                                broker_order_id=ident))
            out = _boundary(session, registry).cancel(
                target_broker_order_id=O_CALLER, now=NOW,
                lookup=lookup, mutate=broker)

            assert out.disposition is expected
            assert out.state is None
            assert out.cancel_id is None
            assert out.exception is None
            assert broker.count == 0
            assert lookup.asked == [O_CALLER], "exactly one read"
            assert _records(session.writer.path, "cancel_prepared") == []
            assert _records(session.writer.path, "cancel_transition") == []
            assert registry._entries == {}

    def test_18_absent_is_not_terminality(self, tmp_path):
        """
        THE RULE THIS SLICE MUST NOT BREAK. The contract that would make a
        by-id absence mean "the order is gone" has not been verified, so
        ABSENT reports only that a read said nothing was found. It is a
        different disposition from TERMINAL, and nothing in the result can
        be read as saying the order is dead.
        """
        with journal_session(tmp_path) as session:
            out = _boundary(session).cancel(
                target_broker_order_id=O_CALLER, now=NOW,
                lookup=_Lookup(CancelTargetLookup(
                    disposition=CancelTargetDisposition.ABSENT)),
                mutate=_Broker())
            assert out.disposition is CancelDisposition.TARGET_ABSENT
            assert out.disposition is not CancelDisposition.TARGET_TERMINAL
            assert out.state is None

    def test_19_a_terminal_target_reports_its_canonical_id(self, tmp_path):
        with journal_session(tmp_path) as session:
            out = _boundary(session).cancel(
                target_broker_order_id=O_CALLER, now=NOW,
                lookup=_Lookup(CancelTargetLookup(
                    disposition=CancelTargetDisposition.TERMINAL,
                    broker_order_id=O_CANON)),
                mutate=_Broker())
            assert out.target_broker_order_id == O_CANON

    def test_20_an_unidentified_result_reports_what_was_asked(self, tmp_path):
        """No canonical id was established, so the requested one is all
        there honestly is to report."""
        with journal_session(tmp_path) as session:
            out = _boundary(session).cancel(
                target_broker_order_id=O_CALLER, now=NOW,
                lookup=_Lookup(CancelTargetLookup(
                    disposition=CancelTargetDisposition.INCONCLUSIVE)),
                mutate=_Broker())
            assert out.target_broker_order_id == O_CALLER

    def test_21_the_lookup_observation_survives(self, tmp_path):
        obs = Observation(http_status=503, broker_code=None,
                          exception_type="Timeout", note="read failed")
        with journal_session(tmp_path) as session:
            out = _boundary(session).cancel(
                target_broker_order_id=O_CALLER, now=NOW,
                lookup=_Lookup(CancelTargetLookup(
                    disposition=CancelTargetDisposition.INCONCLUSIVE,
                    observation=obs)),
                mutate=_Broker())
            assert out.observation is obs


# ===========================================================================
# 22-32  THE TARGET CHAIN
# ===========================================================================

class TestTargetMutationBinding:
    """
    THE PRIMARY GATE. Every link is asserted against the SAME value, and
    the caller's own argument is deliberately a different uuid so that any
    downstream use of it is a visible failure rather than a coincidence.
    """

    def test_22_the_chain_holds_end_to_end(self, tmp_path):
        with journal_session(tmp_path) as session:
            registry = CancelPermitRegistry()
            broker = _Broker()
            out = _boundary(session, registry).cancel(
                target_broker_order_id=O_CALLER, now=NOW,
                lookup=_Lookup(_active(O_CANON)), mutate=broker)

            prepared = _records(session.writer.path, "cancel_prepared")
            transition = _records(session.writer.path, "cancel_transition")
            assert len(prepared) == 1 and len(transition) == 1

            # lookup -> PREPARED -> transition -> outcome -> broker
            assert prepared[0]["target_broker_order_id"] == O_CANON
            assert transition[0]["target_broker_order_id"] == O_CANON
            assert out.target_broker_order_id == O_CANON
            assert broker.calls == [O_CANON]

    def test_23_the_caller_target_never_reaches_the_broker(self, tmp_path):
        with journal_session(tmp_path) as session:
            broker = _Broker()
            _boundary(session).cancel(
                target_broker_order_id=O_CALLER, now=NOW,
                lookup=_Lookup(_active(O_CANON)), mutate=broker)
            assert O_CALLER not in broker.calls
            assert broker.calls == [O_CANON]

    def test_24_the_permit_is_bound_to_the_durable_target(self, tmp_path):
        """
        The grant must be sourced from the record that was persisted, not
        from a local holding the same value -- so the permission is
        mechanically tied to the durable intent.
        """
        with journal_session(tmp_path) as session:
            registry = CancelPermitRegistry()
            seen = {}
            real_grant = registry.grant

            def grant(*, cancel_id, target_broker_order_id):
                seen["cancel_id"] = cancel_id
                seen["target"] = target_broker_order_id
                return real_grant(cancel_id=cancel_id,
                                  target_broker_order_id=target_broker_order_id)

            registry.grant = grant
            out = _boundary(session, registry).cancel(
                target_broker_order_id=O_CALLER, now=NOW,
                lookup=_Lookup(_active(O_CANON)), mutate=_Broker())

            prepared = _records(session.writer.path, "cancel_prepared")[0]
            assert seen["target"] == prepared["target_broker_order_id"]
            assert seen["cancel_id"] == prepared["cancel_id"] == out.cancel_id

    def test_25_the_broker_argument_is_the_consume_return(self, tmp_path):
        with journal_session(tmp_path) as session:
            registry = CancelPermitRegistry()
            returned = []
            real_consume = registry.consume_before_cancel

            def consume(permit):
                value = real_consume(permit)
                returned.append(value)
                return value

            registry.consume_before_cancel = consume
            broker = _Broker()
            _boundary(session, registry).cancel(
                target_broker_order_id=O_CALLER, now=NOW,
                lookup=_Lookup(_active(O_CANON)), mutate=broker)
            assert returned == [O_CANON]
            assert broker.calls == returned

    def test_26_every_identity_matches(self, tmp_path):
        with journal_session(tmp_path) as session:
            registry = CancelPermitRegistry()
            out = _boundary(session, registry).cancel(
                target_broker_order_id=O_CALLER, now=NOW,
                lookup=_Lookup(_active(O_CANON)), mutate=_Broker())
            prepared = _records(session.writer.path, "cancel_prepared")[0]
            transition = _records(session.writer.path, "cancel_transition")[0]
            assert (prepared["cancel_id"] == transition["cancel_id"]
                    == out.cancel_id)
            assert registry.state(out.cancel_id) is CancelPermitState.CONSUMED


# ===========================================================================
# 27-35  ORDERING
# ===========================================================================

class TestOrdering:

    def _recorded(self, session, registry, broker, lookup):
        """
        Wrap the REAL collaborators so the sequence asserted is the sequence
        that really happened against a real journal and a real registry. A
        fake writer would accept anything and make the ordering vacuous.
        """
        events = []
        writer = session.writer
        real_prepared = writer.append_cancel_prepared_at_next_seq
        real_transition = writer.append_cancel_transition_at_next_seq
        real_grant = registry.grant
        real_consume = registry.consume_before_cancel

        def prepared(record):
            events.append("append_prepared")
            return real_prepared(record)

        def transition(record):
            events.append("append_transition")
            return real_transition(record)

        def grant(**kw):
            events.append("grant")
            return real_grant(**kw)

        def consume(permit):
            events.append("consume")
            return real_consume(permit)

        def look(target):
            events.append("lookup")
            return lookup(target)

        def mutate(target):
            events.append("mutate")
            return broker(target)

        writer.append_cancel_prepared_at_next_seq = prepared
        writer.append_cancel_transition_at_next_seq = transition
        registry.grant = grant
        registry.consume_before_cancel = consume
        return events, look, mutate

    def test_27_the_full_order_is_fixed(self, tmp_path):
        with journal_session(tmp_path) as session:
            registry = CancelPermitRegistry()
            events, look, mutate = self._recorded(
                session, registry, _Broker(), _Lookup(_active(O_CANON)))
            _boundary(session, registry).cancel(
                target_broker_order_id=O_CALLER, now=NOW,
                lookup=look, mutate=mutate)
            assert events == ["lookup", "append_prepared", "grant",
                              "consume", "mutate", "append_transition"]

    def test_28_durable_prepared_precedes_the_grant(self, tmp_path):
        with journal_session(tmp_path) as session:
            registry = CancelPermitRegistry()
            events, look, mutate = self._recorded(
                session, registry, _Broker(), _Lookup(_active(O_CANON)))
            _boundary(session, registry).cancel(
                target_broker_order_id=O_CALLER, now=NOW,
                lookup=look, mutate=mutate)
            assert events.index("append_prepared") < events.index("grant")

    def test_29_consume_precedes_the_mutation(self, tmp_path):
        with journal_session(tmp_path) as session:
            registry = CancelPermitRegistry()
            events, look, mutate = self._recorded(
                session, registry, _Broker(), _Lookup(_active(O_CANON)))
            _boundary(session, registry).cancel(
                target_broker_order_id=O_CALLER, now=NOW,
                lookup=look, mutate=mutate)
            assert events.index("consume") < events.index("mutate")

    def test_30_the_permit_is_consumed_at_broker_entry(self, tmp_path):
        """
        Correlated by identity at the exact instant the callable runs, not
        inferred afterwards: the permission must already be spent while the
        request is in flight.
        """
        with journal_session(tmp_path) as session:
            registry = CancelPermitRegistry()
            seen = {}

            def mutate(target):
                ids = [p["cancel_id"] for p in
                       _records(session.writer.path, "cancel_prepared")]
                seen["prepared_ids"] = ids
                seen["states"] = {i: registry.state(i) for i in ids}

            _boundary(session, registry).cancel(
                target_broker_order_id=O_CALLER, now=NOW,
                lookup=_Lookup(_active(O_CANON)), mutate=mutate)

            assert len(seen["prepared_ids"]) == 1, "write-before-action"
            assert list(seen["states"].values()) == [
                CancelPermitState.CONSUMED]

    def test_31_the_transition_follows_the_mutation(self, tmp_path):
        with journal_session(tmp_path) as session:
            registry = CancelPermitRegistry()
            at_entry = {}

            def mutate(target):
                at_entry["transitions"] = len(
                    _records(session.writer.path, "cancel_transition"))

            _boundary(session, registry).cancel(
                target_broker_order_id=O_CALLER, now=NOW,
                lookup=_Lookup(_active(O_CANON)), mutate=mutate)
            assert at_entry["transitions"] == 0
            assert len(_records(session.writer.path,
                                "cancel_transition")) == 1

    def test_32_exactly_one_read_and_no_read_after_the_write(self, tmp_path):
        """
        No read-after-write. An accepted request is not a cancelled order,
        and establishing what became of the target is reconciliation's --
        doing it here would lengthen a process-wide critical section for
        evidence nothing yet consumes.
        """
        with journal_session(tmp_path) as session:
            lookup = _Lookup(_active(O_CANON))
            _boundary(session).cancel(
                target_broker_order_id=O_CALLER, now=NOW,
                lookup=lookup, mutate=_Broker())
            assert lookup.asked == [O_CALLER]


# ===========================================================================
# 33-44  OUTCOMES
# ===========================================================================

class TestOutcomes:

    def test_33_a_returning_callable_acknowledges(self, tmp_path):
        with journal_session(tmp_path) as session:
            out = _boundary(session).cancel(
                target_broker_order_id=O_CALLER, now=NOW,
                lookup=_Lookup(_active(O_CANON)), mutate=_Broker())
            assert out.disposition is CancelDisposition.MUTATED
            assert out.state is CancelJournalState.ACKNOWLEDGED
            assert out.exception is None
            rows = _records(session.writer.path, "cancel_transition")
            assert rows[0]["state"] == "acknowledged"
            assert rows[0]["prev_state"] == "prepared"

    def test_34_acknowledged_claims_nothing_about_the_order(self):
        """
        ACK MEANS THE REQUEST WAS ACCEPTED, NOT THAT THE ORDER IS DEAD. An
        order can sit in `pending_cancel` and still fill. The result type
        must expose nothing from which terminality or a licence to
        resubmit could be read.
        """
        fields = set(CancelOutcome._fields)
        for forbidden in ("target_terminal", "cancelled", "canceled",
                          "retry_safe", "safe_to_resubmit", "terminal",
                          "may_retry", "resend"):
            assert forbidden not in fields, forbidden
        public = {n for n in dir(CancelOutcome) if not n.startswith("_")}
        assert not (public - set(CancelOutcome._fields) - {"count", "index"})

    @pytest.mark.parametrize("status", sorted(CANCEL_REJECTED_STATUSES))
    def test_35_definitive_statuses_are_rejected(self, tmp_path, status):
        with journal_session(tmp_path) as session:
            broker = _Broker(raises=_Boom(status=status))
            out = _boundary(session).cancel(
                target_broker_order_id=O_CALLER, now=NOW,
                lookup=_Lookup(_active(O_CANON)), mutate=broker)
            assert out.state is CancelJournalState.REJECTED
            assert broker.count == 1
            assert _records(session.writer.path,
                            "cancel_transition")[0]["state"] == "rejected"

    @pytest.mark.parametrize("status", [404, 409, 429, 500, 502, 503, 504])
    def test_36_everything_else_is_ambiguous(self, tmp_path, status):
        """
        404 INCLUDED, AND THAT IS THE POINT. For a mutation a lost or
        unclear answer does not mean the mutation was lost: a 404 does not
        prove the order is absent, cancelled or unable to fill.
        """
        with journal_session(tmp_path) as session:
            broker = _Broker(raises=_Boom(status=status))
            out = _boundary(session).cancel(
                target_broker_order_id=O_CALLER, now=NOW,
                lookup=_Lookup(_active(O_CANON)), mutate=broker)
            assert out.state is CancelJournalState.AMBIGUOUS
            assert broker.count == 1

    def test_37_a_404_is_not_absence_or_terminality(self, tmp_path):
        with journal_session(tmp_path) as session:
            out = _boundary(session).cancel(
                target_broker_order_id=O_CALLER, now=NOW,
                lookup=_Lookup(_active(O_CANON)),
                mutate=_Broker(raises=_Boom(status=404)))
            assert out.state is CancelJournalState.AMBIGUOUS
            assert out.disposition is CancelDisposition.MUTATED
            assert out.disposition is not CancelDisposition.TARGET_ABSENT
            assert out.disposition is not CancelDisposition.TARGET_TERMINAL

    @pytest.mark.parametrize("exc", [
        TimeoutError("timed out"), ConnectionResetError("reset"),
        OSError("transport"), RuntimeError("unrecognised"),
    ])
    def test_38_a_statusless_failure_is_ambiguous(self, tmp_path, exc):
        with journal_session(tmp_path) as session:
            out = _boundary(session).cancel(
                target_broker_order_id=O_CALLER, now=NOW,
                lookup=_Lookup(_active(O_CANON)), mutate=_Broker(raises=exc))
            assert out.state is CancelJournalState.AMBIGUOUS
            assert out.exception is exc

    def test_39_a_base_exception_after_entry_is_ambiguous(self, tmp_path):
        """
        `BaseException`, not `Exception`. A KeyboardInterrupt landing after
        the callable was entered leaves the outcome exactly as unknown as a
        timeout does.
        """
        with journal_session(tmp_path) as session:
            out = _boundary(session).cancel(
                target_broker_order_id=O_CALLER, now=NOW,
                lookup=_Lookup(_active(O_CANON)),
                mutate=_Broker(raises=KeyboardInterrupt()))
            assert out.state is CancelJournalState.AMBIGUOUS
            assert isinstance(out.exception, KeyboardInterrupt)

    def test_40_unresolved_is_never_emitted(self, tmp_path):
        """
        UNRESOLVED means "reconciliation was attempted and established
        nothing". No boundary can honestly write it, because the boundary
        performs no reconciliation.
        """
        cases = [None] + [_Boom(status=s) for s in
                          (400, 401, 403, 404, 409, 422, 429, 500)]
        for index, raises in enumerate(cases):
            # one journal per case: `journal_session` holds an exclusive
            # flock for its lifetime, and the directory must already exist.
            root = tmp_path / f"case{index}"
            root.mkdir()
            with journal_session(root) as session:
                out = _boundary(session).cancel(
                    target_broker_order_id=O_CALLER, now=NOW,
                    lookup=_Lookup(_active(O_CANON)),
                    mutate=_Broker(raises=raises))
                assert out.state is not CancelJournalState.UNRESOLVED
                rows = _records(session.writer.path, "cancel_transition")
                assert rows[0]["state"] != "unresolved"
        assert "UNRESOLVED" not in _source()

    def test_41_the_observation_records_the_status(self, tmp_path):
        with journal_session(tmp_path) as session:
            out = _boundary(session).cancel(
                target_broker_order_id=O_CALLER, now=NOW,
                lookup=_Lookup(_active(O_CANON)),
                mutate=_Broker(raises=_Boom(status=503, code=40310000)))
            assert out.observation.http_status == 503
            assert out.observation.broker_code == 40310000
            assert out.observation.exception_type == "_Boom"

    def test_42_the_note_is_bounded_and_not_the_message(self, tmp_path):
        """A diagnostic must never be able to carry an unbounded broker
        body into the journal."""
        with journal_session(tmp_path) as session:
            out = _boundary(session).cancel(
                target_broker_order_id=O_CALLER, now=NOW,
                lookup=_Lookup(_active(O_CANON)),
                mutate=_Broker(raises=_Boom(status=500)))
            assert len(out.observation.note) <= 200
            assert "boom" not in out.observation.note


# ===========================================================================
# 43-49  ONE ATTEMPT, AND FAILURE PATHS
# ===========================================================================

class TestOneAttempt:

    @pytest.mark.parametrize("raises", [
        None, _Boom(status=400), _Boom(status=404), _Boom(status=429),
        _Boom(status=500), TimeoutError("t"), ConnectionResetError("r"),
        KeyboardInterrupt(),
    ])
    def test_43_the_callable_runs_at_most_once(self, tmp_path, raises):
        with journal_session(tmp_path) as session:
            broker = _Broker(raises=raises)
            _boundary(session).cancel(
                target_broker_order_id=O_CALLER, now=NOW,
                lookup=_Lookup(_active(O_CANON)), mutate=broker)
            assert broker.count == 1

    def test_44_no_loop_encloses_the_mutation(self):
        """Structural companion: a retry cannot be added without this
        failing, even if a behavioural test happened to miss it."""
        tree = _tree()
        fn = [n for n in ast.walk(tree)
              if isinstance(n, ast.FunctionDef) and n.name == "cancel"][0]
        for node in ast.walk(fn):
            if isinstance(node, (ast.For, ast.While)):
                pytest.fail("a loop encloses the cancellation flow")
        calls = [n for n in ast.walk(fn)
                 if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                 and n.func.id == "mutate"]
        assert len(calls) == 1, "exactly one mutation call site"

    def test_45_a_prepared_failure_reaches_no_broker(self, tmp_path,
                                                    monkeypatch):
        with journal_session(tmp_path) as session:
            registry = CancelPermitRegistry()
            broker = _Broker()

            def boom(record):
                raise RuntimeError("durability")

            session.writer.append_cancel_prepared_at_next_seq = boom
            with pytest.raises(RuntimeError, match="durability"):
                _boundary(session, registry).cancel(
                    target_broker_order_id=O_CALLER, now=NOW,
                    lookup=_Lookup(_active(O_CANON)), mutate=broker)
            assert broker.count == 0
            assert registry._entries == {}, "no permission was created"

    def test_46_a_grant_failure_leaves_prepared_and_no_broker(self, tmp_path):
        """
        The durable record stands as a reconciliation obligation; nothing
        was sent, and nothing is cleaned up -- a cleanup here would be a
        re-permission path.
        """
        with journal_session(tmp_path) as session:
            registry = CancelPermitRegistry()
            broker = _Broker()

            def boom(**kw):
                raise CancelPermitError("refused", cancel_id=kw["cancel_id"],
                                        target_broker_order_id=kw[
                                            "target_broker_order_id"],
                                        state=CancelPermitState.UNKNOWN)

            registry.grant = boom
            with pytest.raises(CancelPermitError):
                _boundary(session, registry).cancel(
                    target_broker_order_id=O_CALLER, now=NOW,
                    lookup=_Lookup(_active(O_CANON)), mutate=broker)
            assert broker.count == 0
            assert len(_records(session.writer.path, "cancel_prepared")) == 1
            assert _records(session.writer.path, "cancel_transition") == []

    def test_47_a_consume_failure_reaches_no_broker(self, tmp_path):
        with journal_session(tmp_path) as session:
            registry = CancelPermitRegistry()
            broker = _Broker()

            def boom(permit):
                raise CancelPermitError(
                    "spent", cancel_id=permit.cancel_id,
                    target_broker_order_id=permit.target_broker_order_id,
                    state=CancelPermitState.CONSUMED)

            registry.consume_before_cancel = boom
            with pytest.raises(CancelPermitError):
                _boundary(session, registry).cancel(
                    target_broker_order_id=O_CALLER, now=NOW,
                    lookup=_Lookup(_active(O_CANON)), mutate=broker)
            assert broker.count == 0
            assert len(_records(session.writer.path, "cancel_prepared")) == 1

    def test_48_a_post_send_transition_failure_propagates(self, tmp_path):
        """
        THE CASE THE CALLER MUST BE ABLE TO TELL APART. The callable was
        entered, so the venue may already have acted, and the outcome write
        then failed. The original failure is re-raised untouched: nothing
        is swallowed, retried, or rewritten into a success.
        """
        with journal_session(tmp_path) as session:
            broker = _Broker()

            def boom(record):
                raise RuntimeError("transition durability")

            session.writer.append_cancel_transition_at_next_seq = boom
            with pytest.raises(RuntimeError, match="transition durability"):
                _boundary(session).cancel(
                    target_broker_order_id=O_CALLER, now=NOW,
                    lookup=_Lookup(_active(O_CANON)), mutate=broker)
            assert broker.count == 1, "the mutation was entered exactly once"

    def test_49_a_post_send_failure_is_not_rewritten_after_an_error(
            self, tmp_path):
        with journal_session(tmp_path) as session:
            broker = _Broker(raises=_Boom(status=500))

            def boom(record):
                raise RuntimeError("transition durability")

            session.writer.append_cancel_transition_at_next_seq = boom
            with pytest.raises(RuntimeError, match="transition durability"):
                _boundary(session).cancel(
                    target_broker_order_id=O_CALLER, now=NOW,
                    lookup=_Lookup(_active(O_CANON)), mutate=broker)
            assert broker.count == 1


# ===========================================================================
# 50-55  ATTEMPT OWNERSHIP (CONTRACT, NOT INTEGRATION)
# ===========================================================================

class TestAttemptOwnershipContract:
    """
    THE CONTRACT A FUTURE CALLER MUST HONOUR, exercised with a
    caller-shaped closure. These tests are NOT evidence that any
    production caller honours it -- none exists. They exist because the
    boundary cannot itself tell "permission spent but never sent" from
    "sent and the outcome write failed": both leave the same durable state
    and the same exception type, so only the callable can say, on entry,
    in the caller's own frame.
    """

    def test_50_the_flag_survives_a_post_entry_failure(self, tmp_path):
        with journal_session(tmp_path) as session:
            attempted = False

            def mutate(target):
                nonlocal attempted
                attempted = True
                raise RuntimeError("after entry")

            def boom(record):
                raise RuntimeError("transition durability")

            session.writer.append_cancel_transition_at_next_seq = boom
            with pytest.raises(RuntimeError):
                _boundary(session).cancel(
                    target_broker_order_id=O_CALLER, now=NOW,
                    lookup=_Lookup(_active(O_CANON)), mutate=mutate)
            assert attempted is True, (
                "the caller must still be able to see the venue was reached")

    def test_51_the_flag_stays_false_before_entry(self, tmp_path):
        with journal_session(tmp_path) as session:
            registry = CancelPermitRegistry()
            attempted = False

            def mutate(target):
                nonlocal attempted
                attempted = True

            def boom(permit):
                raise CancelPermitError(
                    "spent", cancel_id=permit.cancel_id,
                    target_broker_order_id=permit.target_broker_order_id,
                    state=CancelPermitState.CONSUMED)

            registry.consume_before_cancel = boom
            with pytest.raises(CancelPermitError):
                _boundary(session, registry).cancel(
                    target_broker_order_id=O_CALLER, now=NOW,
                    lookup=_Lookup(_active(O_CANON)), mutate=mutate)
            assert attempted is False, (
                "nothing was sent, so the caller must not treat it as sent")

    def test_52_the_flag_flips_before_the_broker_call(self, tmp_path):
        with journal_session(tmp_path) as session:
            events = []

            def mutate(target):
                events.append("attempted")
                events.append("broker_entry")

            _boundary(session).cancel(
                target_broker_order_id=O_CALLER, now=NOW,
                lookup=_Lookup(_active(O_CANON)), mutate=mutate)
            assert events == ["attempted", "broker_entry"]

    def test_53_the_boundary_owns_no_attempt_flag(self):
        """
        A local in a frame that raises is invisible to the caller that owns
        revocation, so the boundary must not keep one and must not be read
        as providing that evidence.
        """
        tree = _tree()
        assigned = {t.id for n in ast.walk(tree)
                    if isinstance(n, ast.Assign)
                    for t in n.targets if isinstance(t, ast.Name)}
        for forbidden in ("cancel_attempted", "broker_attempted",
                          "attempted", "mutation_attempted"):
            assert forbidden not in assigned, forbidden

    def test_54_the_boundary_holds_no_authority_or_lease(self):
        tree = _tree()
        names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
        attrs = {n.attr for n in ast.walk(tree)
                 if isinstance(n, ast.Attribute)}
        for forbidden in ("MutationAuthority", "MutationHaltError", "revoke",
                          "require_allowed", "MutationLeaseManager",
                          "MutationLease", "acquire"):
            assert forbidden not in (names | attrs), forbidden

    def test_55_the_module_defers_authority_and_lease_honestly(self):
        """
        Documentation is load-bearing here: a reader must not take an
        unwired boundary for a protected path. The module has to say what
        it does not own.
        """
        src = _source().lower()
        assert "lease" in src and "authority" in src
        for claim in ("authority revoked", "process halted",
                      "lease acquired", "lease is held",
                      "no later mutation can enter"):
            assert claim not in src, claim


# ===========================================================================
# 56-62  DATAFLOW AND LAYERING GUARDS
# ===========================================================================

def _cancel_fn():
    return [n for n in ast.walk(_tree())
            if isinstance(n, ast.FunctionDef) and n.name == "cancel"][0]


class TestDataflowGuards:

    def test_56_the_consume_result_is_the_mutation_argument(self):
        """
        THE STRUCTURAL HALF OF THE TARGET GATE. A behavioural test proves
        the values agree today; this proves the code cannot source the
        mutation target from anywhere else tomorrow.
        """
        fn = _cancel_fn()
        consume_assigns = [
            n for n in ast.walk(fn)
            if isinstance(n, ast.Assign) and isinstance(n.value, ast.Call)
            and isinstance(n.value.func, ast.Attribute)
            and n.value.func.attr == "consume_before_cancel"]
        assert len(consume_assigns) == 1, "exactly one consume call site"
        targets = consume_assigns[0].targets
        assert len(targets) == 1 and isinstance(targets[0], ast.Name)
        bound = targets[0].id

        # the name is assigned exactly once and never rebound
        rebinds = [t.id for n in ast.walk(fn) if isinstance(n, ast.Assign)
                   for t in n.targets
                   if isinstance(t, ast.Name) and t.id == bound]
        assert rebinds == [bound], "the consume result must not be rebound"

        calls = [n for n in ast.walk(fn)
                 if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                 and n.func.id == "mutate"]
        assert len(calls) == 1
        args = calls[0].args
        assert len(args) == 1 and isinstance(args[0], ast.Name)
        assert args[0].id == bound, (
            f"the mutation target must be {bound!r}, got "
            f"{ast.unparse(args[0])!r}")
        assert not calls[0].keywords

    def test_57_nothing_runs_between_consume_and_the_mutation(self):
        """
        The right must be gone while the request is in flight, so the gap
        is kept to nothing: no read, no journal write, no branch, no
        transform.
        """
        fn = _cancel_fn()
        body = fn.body
        idx = [i for i, s in enumerate(body)
               if isinstance(s, ast.Assign) and isinstance(s.value, ast.Call)
               and isinstance(s.value.func, ast.Attribute)
               and s.value.func.attr == "consume_before_cancel"]
        assert len(idx) == 1
        following = body[idx[0] + 1]
        assert isinstance(following, ast.Try), (
            "the mutation must immediately follow the consume")
        first = following.body[0]
        assert isinstance(first, ast.Expr) and isinstance(first.value,
                                                          ast.Call)
        assert first.value.func.id == "mutate"

    def test_58_the_grant_is_sourced_from_the_durable_record(self):
        """
        STRUCTURAL, NOT BEHAVIOURAL EQUALITY. The values coincide, so a
        test that only compared them would pass against a grant sourced
        from a local. Both arguments must be attributes of the record the
        writer returned.
        """
        fn = _cancel_fn()
        grants = [n for n in ast.walk(fn)
                  if isinstance(n, ast.Call)
                  and isinstance(n.func, ast.Attribute)
                  and n.func.attr == "grant"]
        assert len(grants) == 1
        kw = {k.arg: k.value for k in grants[0].keywords}
        assert set(kw) == {"cancel_id", "target_broker_order_id"}
        for arg, value in kw.items():
            assert isinstance(value, ast.Attribute), ast.unparse(value)
            assert isinstance(value.value, ast.Name)
            assert value.value.id == "prepared", ast.unparse(value)
        assert kw["cancel_id"].attr == "cancel_id"
        assert kw["target_broker_order_id"].attr == "target_broker_order_id"
        assert not grants[0].args, "keyword-only, so no transposition"

    def test_59_the_prepared_target_is_the_lookup_canonical_id(self):
        fn = _cancel_fn()
        drafts = [n for n in ast.walk(fn)
                  if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                  and n.func.id == "CancelPreparedRecord"]
        assert len(drafts) == 1
        kw = {k.arg: k.value for k in drafts[0].keywords}
        target = kw["target_broker_order_id"]
        assert isinstance(target, ast.Attribute)
        assert isinstance(target.value, ast.Name) and target.value.id == "found"
        assert target.attr == "broker_order_id"

    def test_60_the_boundary_has_no_broker_dependency(self):
        tree = _tree()
        mods = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                mods |= {a.name for a in node.names}
            elif isinstance(node, ast.ImportFrom) and node.module:
                mods.add(node.module)
        assert mods == {"__future__", "uuid", "enum", "typing",
                        "core.cancel_permit", "core.mutation_journal_record",
                        "core.mutation_journal_session"}, sorted(mods)

        names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
        attrs = {n.attr for n in ast.walk(tree)
                 if isinstance(n, ast.Attribute)}
        for forbidden in ("AlpacaClient", "BrokerOrderLookupResult",
                          "OrderLookupOutcome", "cancel_order",
                          "cancel_order_by_id", "cancel_all_orders",
                          "liquidate_all", "requests", "socket"):
            assert forbidden not in (names | attrs), forbidden

    def test_61_the_boundary_uses_only_three_durable_record_symbols(self):
        """
        Serialization, durability and transition legality stay with the
        writer. A second implementation of any of them is how two builds
        start disagreeing about what is on disk.
        """
        src = _source()
        for forbidden in ("serialize_cancel_prepared",
                          "deserialize_cancel_prepared",
                          "serialize_cancel_transition",
                          "deserialize_cancel_transition",
                          "CANCEL_PREPARED_KEYS", "CANCEL_TRANSITION_KEYS",
                          "CANCEL_LEGAL_TRANSITIONS",
                          "cancel_legal_transitions"):
            assert forbidden not in src, forbidden

    def test_62_no_replay_or_writer_module_dependency(self):
        tree = _tree()
        mods = {n.module for n in ast.walk(tree)
                if isinstance(n, ast.ImportFrom) and n.module}
        for forbidden in ("core.mutation_journal",
                          "core.mutation_journal_replay",
                          "core.mutation_replay_gate",
                          "core.submission_boundary", "core.order_executor",
                          "core.mutation_runtime", "core.orchestrator"):
            assert forbidden not in mods, forbidden


# ===========================================================================
# 63-68  IDENTITY, SURFACE AND UNWIRED CENSUS
# ===========================================================================

class TestCancelId:

    def test_63_an_id_is_minted_only_for_a_real_operation(self, tmp_path,
                                                          monkeypatch):
        """
        Minting at entry would burn an operation identity for every read
        that decided nothing.
        """
        import core.cancel_boundary as B

        minted = []
        real = B._uuid.uuid4

        def counted():
            value = real()
            minted.append(value)
            return value

        monkeypatch.setattr(B._uuid, "uuid4", counted)

        with journal_session(tmp_path) as session:
            for found in (CancelTargetDisposition.TERMINAL,
                          CancelTargetDisposition.ABSENT,
                          CancelTargetDisposition.INCONCLUSIVE,
                          CancelTargetDisposition.PERMANENT_FAILURE):
                ident = (O_CANON if found is CancelTargetDisposition.TERMINAL
                         else None)
                _boundary(session).cancel(
                    target_broker_order_id=O_CALLER, now=NOW,
                    lookup=_Lookup(CancelTargetLookup(disposition=found,
                                                      broker_order_id=ident)),
                    mutate=_Broker())
            assert minted == [], "no identity for a non-operation"

            _boundary(session).cancel(
                target_broker_order_id=O_CALLER, now=NOW,
                lookup=_Lookup(_active(O_CANON)), mutate=_Broker())
            assert len(minted) == 1, "exactly one identity per operation"

    def test_64_the_id_is_canonical(self, tmp_path):
        with journal_session(tmp_path) as session:
            out = _boundary(session).cancel(
                target_broker_order_id=O_CALLER, now=NOW,
                lookup=_Lookup(_active(O_CANON)), mutate=_Broker())
            assert str(uuid.UUID(out.cancel_id)) == out.cancel_id


class TestSurface:

    def test_65_the_public_surface_is_pinned(self):
        import core.cancel_boundary as B
        assert B.__all__ == ["CancelTargetDisposition", "CancelTargetLookup",
                             "CancelDisposition", "CancelOutcome",
                             "CancelBoundaryError", "CancelBoundary"]
        public = sorted(n for n in dir(B.CancelBoundary)
                        if not n.startswith("_"))
        assert public == ["cancel"], public

    def test_66_the_result_dispositions_are_pinned(self):
        assert [d.value for d in CancelDisposition] == [
            "mutated", "target_terminal", "target_absent",
            "lookup_inconclusive", "lookup_permanent_failure"]

    def test_67_the_rejected_statuses_match_the_mutation_precedent(self):
        from core.submission_boundary import SUBMISSION_REJECTED_STATUSES
        assert CANCEL_REJECTED_STATUSES == SUBMISSION_REJECTED_STATUSES == \
            frozenset({400, 401, 403, 422})


class TestUnwired:

    SYMBOLS = ("CancelBoundary", "CancelTargetLookup",
               "CancelTargetDisposition", "CancelDisposition",
               "CancelOutcome", "CancelBoundaryError")

    #: The ONE production module outside the boundary allowed to name it.
    #: WAS THE EMPTY SET, and the change is a real architecture event rather
    #: than a widened allowlist: the composition root now BUILDS the
    #: boundary. Pinned by value, so a second referrer cannot arrive without
    #: this literal changing.
    SANCTIONED_REFERRERS = {"mutation_runtime.py"}

    #: What the composition root is allowed to name, and nothing more. It
    #: constructs; it does not interpret outcomes. Admitting the module
    #: wholesale would let it start reading `CancelDisposition` and deciding
    #: what a cancellation meant, which is the consumer role Slice B has yet
    #: to design.
    ROOT_MAY_NAME = {"CancelBoundary"}

    def test_68_only_the_composition_root_references_the_boundary(self):
        """
        WAS "zero production references", NOW "exactly one module, named,
        and only for construction". The distinction is the one that matters
        at this checkpoint: the boundary now has a production module that
        BUILDS it, and still has no module that CALLS it. Collapsing those
        two facts is how a real wiring slips past a census that reads as
        unchanged.

        Names and attributes, not only calls: a bound reference is exposure
        one statement before it is a call.
        """
        assert self.SANCTIONED_REFERRERS == {"mutation_runtime.py"}, \
            sorted(self.SANCTIONED_REFERRERS)
        offenders = []
        for f in sorted(pathlib.Path("core").glob("*.py")) + [
                pathlib.Path("main.py")]:
            if f.name == "cancel_boundary.py" or not f.exists():
                continue
            tree = ast.parse(f.read_text())
            names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
            attrs = {n.attr for n in ast.walk(tree)
                     if isinstance(n, ast.Attribute)}
            mods = set()
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.module:
                    mods.add(node.module)
                elif isinstance(node, ast.Import):
                    mods |= {a.name for a in node.names}
            named = {s for s in self.SYMBOLS if s in (names | attrs)}
            allowed = (self.ROOT_MAY_NAME
                       if f.name in self.SANCTIONED_REFERRERS else set())
            offenders += [(f.name, s) for s in sorted(named - allowed)]
            if ("core.cancel_boundary" in mods
                    and f.name not in self.SANCTIONED_REFERRERS):
                offenders.append((f.name, "import"))
        assert offenders == [], offenders

    def test_68b_no_production_module_calls_the_boundary(self):
        """
        THE PROPERTY THAT KEEPS THE VENUE OUT OF REACH, now that
        construction alone no longer proves it. `cancel()` is the only way
        this boundary reaches a broker callable, and nothing in production
        invokes it -- including the module that builds it. Construction and
        invocation are different facts and this slice depends on exactly
        that gap.
        """
        callers = []
        for f in sorted(pathlib.Path("core").glob("*.py")) + [
                pathlib.Path("main.py")]:
            if f.name == "cancel_boundary.py" or not f.exists():
                continue
            for node in ast.walk(ast.parse(f.read_text())):
                if (isinstance(node, ast.Call)
                        and isinstance(node.func, ast.Attribute)
                        and node.func.attr == "cancel"):
                    callers.append((f.name, node.lineno))
        assert callers == [], callers

    def test_69_the_runtime_constructs_exactly_one_boundary(self):
        """
        THE TRIPWIRE FIRED, AND THIS IS WHAT REPLACES IT. The previous
        version asserted the composition root built no boundary and said in
        its own docstring that it would fail deliberately when one landed.
        It has landed, so the assertion becomes the exact shape of what was
        built: ONE boundary, over the runtime's own session, holding the
        runtime's own registry.

        EXACTLY ONE, NOT AT LEAST ONE. A second construction would mean two
        permit registries' worth of state in one process, and a permit
        spent against one boundary would say nothing about the other.
        """
        tree = ast.parse(pathlib.Path("core/mutation_runtime.py").read_text())
        sites = [n for n in ast.walk(tree)
                 if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                 and n.func.id == "CancelBoundary"]
        assert len(sites) == 1, [n.lineno for n in sites]

        # THE ARGUMENTS ARE THE PAIRING, AND THE PAIRING IS THE POINT. A
        # boundary given some other session would write durable bytes
        # through a writer this runtime never classified; one given a
        # private registry would know nothing of what the process has
        # already spent. Both are read structurally rather than trusted.
        call = sites[0]
        assert call.keywords == [], "positional, matching the submission pair"
        args = [ast.unparse(a) for a in call.args]
        assert args == ["session", "cancel_registry"], args

        # AND THE REGISTRY IT IS HANDED IS THE ONE THE RUNTIME BUILT, not a
        # second one made at the call site.
        registry_sites = [n for n in ast.walk(tree)
                          if isinstance(n, ast.Call)
                          and isinstance(n.func, ast.Name)
                          and n.func.id == "CancelPermitRegistry"]
        assert len(registry_sites) == 1, [n.lineno for n in registry_sites]
        bound = [n for n in ast.walk(tree)
                 if isinstance(n, ast.Assign)
                 and isinstance(n.value, ast.Call)
                 and isinstance(n.value.func, ast.Name)
                 and n.value.func.id == "CancelPermitRegistry"
                 and [t.id for t in n.targets
                      if isinstance(t, ast.Name)] == ["cancel_registry"]]
        assert len(bound) == 1, "the registry the boundary receives"

    def test_69b_no_other_production_module_constructs_a_boundary(self):
        """
        ONE COMPOSITION ROOT, NOT ONE PER CALLER. A module that could build
        its own boundary could build one over any session it liked.
        """
        offenders = []
        for f in sorted(pathlib.Path("core").glob("*.py")) + [
                pathlib.Path("main.py")]:
            if f.name in ("cancel_boundary.py", "mutation_runtime.py") \
                    or not f.exists():
                continue
            for node in ast.walk(ast.parse(f.read_text())):
                if (isinstance(node, ast.Call)
                        and isinstance(node.func, ast.Name)
                        and node.func.id in ("CancelBoundary",
                                             "CancelPermitRegistry")):
                    offenders.append((f.name, node.func.id))
        assert offenders == [], offenders

    #: Who may name the registry type at all, and IN WHICH ROLE. Two modules
    #: now do, and a single shared allowlist would say they may each do what
    #: the other does -- which is exactly the permission that must not
    #: exist. The root may BUILD a registry and must never spend one; the
    #: boundary may spend one and must never build one.
    REGISTRY_ROLES = {"mutation_runtime.py": "constructs",
                      "cancel_boundary.py": "operates"}

    #: The operations that actually hand out and spend permission.
    PERMIT_OPERATIONS = ("grant", "consume_before_cancel")

    def test_70_the_registry_roles_are_separate_and_exact(self):
        """
        THE CENSUS CHANGED SHAPE, AND SAYING SO IS THE POINT. Before this
        slice the registry had exactly one production consumer. It now has
        two, in DIFFERENT ROLES, and collapsing them into one allowlist
        would admit the thing the ordering depends on: a composition root
        able to grant and consume permits would be able to authorise a
        cancellation with no durable PREPARED record behind it.
        """
        assert self.REGISTRY_ROLES == {"mutation_runtime.py": "constructs",
                                       "cancel_boundary.py": "operates"}, \
            self.REGISTRY_ROLES

        namers = []
        for f in sorted(pathlib.Path("core").glob("*.py")):
            if f.name == "cancel_permit.py":
                continue
            tree = ast.parse(f.read_text())
            names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
            if "CancelPermitRegistry" in names:
                namers.append(f.name)
        assert namers == sorted(self.REGISTRY_ROLES), namers

        for name, role in sorted(self.REGISTRY_ROLES.items()):
            tree = ast.parse(pathlib.Path("core", name).read_text())
            builds = [n for n in ast.walk(tree)
                      if isinstance(n, ast.Call)
                      and isinstance(n.func, ast.Name)
                      and n.func.id == "CancelPermitRegistry"]
            operates = [n.func.attr for n in ast.walk(tree)
                        if isinstance(n, ast.Call)
                        and isinstance(n.func, ast.Attribute)
                        and n.func.attr in self.PERMIT_OPERATIONS]
            if role == "constructs":
                assert len(builds) == 1, (name, [n.lineno for n in builds])
                assert operates == [], (name, operates)
            else:
                assert builds == [], (name, [n.lineno for n in builds])
                assert sorted(set(operates)) == sorted(
                    self.PERMIT_OPERATIONS), (name, operates)
