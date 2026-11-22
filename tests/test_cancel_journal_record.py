"""
tests/test_cancel_journal_record.py — the durable CANCEL record (audit F17).

WHAT THIS PINS. One property dominates: **a cancellation record must never
be able to say something a cancellation does not know.** The submit record's
mandatory `side`, `order_type`, `time_in_force` and positive `qty`/`notional`
have no truthful value for an operation that submits nothing, so a cancel
represented there would have to fabricate them -- in the one artifact an
operator reads after a crash and a reconciler folds. The tests below pin the
separation structurally, not just by convention.

THE SECOND PROPERTY IS DOMAIN SEPARATION. A submit payload must not parse as
a cancel, and a cancel payload must not parse as a submit, in either
direction and regardless of how the `record_type` token is relabelled.

UNWIRED, AND NOT APPENDABLE. This slice adds datatypes and pure serializers.
`MutationJournalWriter` exposes only `append_prepared` and
`append_transition`, so no production path can persist a cancel record yet.
`TestUnwired` pins that, because an appendable-but-unreplayable durable
record is a restart hazard rather than progress.

Fully offline: no journal is created, no file is written, no broker is
contacted. Every test operates on records and plain dicts.
"""
import ast
import datetime as dt
import pathlib
import uuid

import pytest

import core.mutation_journal as J
import core.mutation_journal_record as R
from core.mutation_journal_record import (
    CANCEL_LEGAL_TRANSITIONS,
    CANCEL_PREPARED_KEYS,
    CANCEL_TRANSITION_KEYS,
    CancelJournalState,
    CancelPreparedRecord,
    CancelTransitionRecord,
    JOURNAL_SCHEMA,
    JournalMode,
    JournalRecordError,
    JournalState,
    Observation,
    cancel_legal_transitions,
    deserialize_cancel_prepared,
    deserialize_cancel_transition,
    serialize_cancel_prepared,
    serialize_cancel_transition,
)

CANCEL_ID = "3f2504e0-4f89-11d3-9a0c-0305e82c3301"
#: Deliberately contains hex LETTERS: an all-digit uuid is unchanged by
#: `.upper()`, which would make the canonical-spelling test vacuous.
TARGET_ID = "a1b2c3d4-5e6f-4a7b-8c9d-0e1f2a3b4c5d"
OTHER_ID = "99999999-8888-7777-6666-555555555555"
#: A real fingerprint, produced by the journal's own helper.
FP = J.account_fingerprint(J.JournalMode.PAPER, "acct-test-0001")
NOW = dt.datetime(2026, 9, 16, 12, 0, 0, tzinfo=dt.timezone.utc)
LATER = dt.datetime(2026, 9, 16, 12, 0, 1, tzinfo=dt.timezone.utc)


def prepared(**over):
    kw = dict(journal_schema=JOURNAL_SCHEMA, cancel_id=CANCEL_ID,
              target_broker_order_id=TARGET_ID, account_fingerprint=FP,
              mode=JournalMode.PAPER, created_at=NOW, seq=1)
    kw.update(over)
    return CancelPreparedRecord(**kw)


def transition(**over):
    kw = dict(journal_schema=JOURNAL_SCHEMA, cancel_id=CANCEL_ID,
              target_broker_order_id=TARGET_ID, seq=2,
              prev_state=CancelJournalState.PREPARED,
              state=CancelJournalState.ACKNOWLEDGED,
              transition_at=LATER, last_observation=None)
    kw.update(over)
    return CancelTransitionRecord(**kw)


# ---------------------------------------------------------------------------
# CP1-CP20  Cancel PREPARED
# ---------------------------------------------------------------------------

class TestCancelPrepared:
    def test_cp1_round_trip_is_exact(self):
        rec = prepared()
        payload = serialize_cancel_prepared(rec)
        assert payload["record_type"] == "cancel_prepared"
        assert deserialize_cancel_prepared(payload) == rec

    def test_cp1b_the_payload_key_set_is_exactly_declared(self):
        assert set(serialize_cancel_prepared(prepared())) == set(
            CANCEL_PREPARED_KEYS)

    @pytest.mark.parametrize("missing", sorted(CANCEL_PREPARED_KEYS))
    def test_cp2_cp7_every_missing_key_is_fatal(self, missing):
        """
        A MISSING KEY WOULD MEAN DEFAULTING PART OF AN IDENTITY. Covers
        cancel_id, target_broker_order_id, account provenance, mode,
        created_at, seq, journal_schema and record_type in one sweep.
        """
        payload = serialize_cancel_prepared(prepared())
        payload.pop(missing)
        with pytest.raises(JournalRecordError):
            deserialize_cancel_prepared(payload)

    def test_cp8_an_unknown_extra_key_is_fatal(self):
        payload = serialize_cancel_prepared(prepared())
        payload["surprise"] = 1
        with pytest.raises(JournalRecordError, match="cancel_prepared"):
            deserialize_cancel_prepared(payload)

    def test_cp9_a_wrong_record_type_is_refused(self):
        payload = serialize_cancel_prepared(prepared())
        payload["record_type"] = "prepared"
        with pytest.raises(JournalRecordError, match="cancel_prepared"):
            deserialize_cancel_prepared(payload)

    @pytest.mark.parametrize("bad", [
        "", "   ", "not-a-uuid", "3f2504e0-4f89-11d3-9a0c", 1, True, 1.5,
        b"3f2504e0-4f89-11d3-9a0c-0305e82c3301", None,
    ])
    def test_cp10_malformed_cancel_id_is_refused(self, bad):
        with pytest.raises(JournalRecordError, match="cancel_id"):
            serialize_cancel_prepared(prepared(cancel_id=bad))

    @pytest.mark.parametrize("bad", [
        "", "   ", "not-a-uuid", "11111111-2222-3333-4444", 1, True, None,
    ])
    def test_cp11_malformed_target_uuid_is_refused(self, bad):
        with pytest.raises(JournalRecordError,
                           match="target_broker_order_id"):
            serialize_cancel_prepared(prepared(target_broker_order_id=bad))

    @pytest.mark.parametrize("spelling", [
        TARGET_ID.upper(), "urn:uuid:" + TARGET_ID, "{" + TARGET_ID + "}",
    ])
    def test_cp12_a_noncanonical_uuid_spelling_is_refused(self, spelling):
        """
        TWO SPELLINGS MUST NOT BECOME TWO IDENTITIES. The stored text is
        what is checksummed and compared, so a non-canonical spelling is
        refused rather than silently rewritten.
        """
        with pytest.raises(JournalRecordError, match="CANONICAL"):
            serialize_cancel_prepared(
                prepared(target_broker_order_id=spelling))

    def test_cp12b_an_arbitrary_object_with_dunder_str_is_refused(self):
        class Sneaky:
            def __str__(self):
                return TARGET_ID

        with pytest.raises(JournalRecordError):
            serialize_cancel_prepared(
                prepared(target_broker_order_id=Sneaky()))

    def test_cp12c_a_str_subclass_is_refused(self):
        class S(str):
            pass

        with pytest.raises(JournalRecordError):
            serialize_cancel_prepared(
                prepared(target_broker_order_id=S(TARGET_ID)))

    @pytest.mark.parametrize("bad", [
        "", "   ", "not-hex", FP[:-1], FP + "a", FP.upper(), 1, True, None,
        " " + FP,
    ])
    def test_cp13_invalid_account_fingerprint_is_refused(self, bad):
        with pytest.raises(JournalRecordError, match="account_fingerprint"):
            serialize_cancel_prepared(prepared(account_fingerprint=bad))

    def test_cp14_live_mode_is_refused(self):
        """F17 protects PAPER only; a record must not be able to claim LIVE."""
        with pytest.raises(JournalRecordError, match="PAPER"):
            serialize_cancel_prepared(prepared(mode=JournalMode.LIVE))

    @pytest.mark.parametrize("bad", ["paper", "live", 1, True, None])
    def test_cp14b_a_raw_mode_value_is_not_a_mode(self, bad):
        with pytest.raises(JournalRecordError):
            serialize_cancel_prepared(prepared(mode=bad))

    @pytest.mark.parametrize("bad", [
        "2026-09-16T12:00:00", dt.datetime(2026, 9, 16, 12, 0), "nonsense",
        1, None, True,
    ])
    def test_cp15_a_bad_timestamp_is_refused(self, bad):
        with pytest.raises(JournalRecordError):
            serialize_cancel_prepared(prepared(created_at=bad))

    @pytest.mark.parametrize("bad", [0, -1, 1.5, True, "1", None])
    def test_cp16_a_bad_seq_is_refused(self, bad):
        with pytest.raises(JournalRecordError, match="seq"):
            serialize_cancel_prepared(prepared(seq=bad))

    def test_cp17_cp20_tampering_any_identity_field_changes_the_checksum(self):
        """
        CHECKSUM COVERAGE, PROVEN FIELD BY FIELD. `payload_checksum` digests
        the whole canonical payload, so this asserts the real mechanism
        rather than a hand-maintained field list.
        """
        base = serialize_cancel_prepared(prepared())
        digest = J.payload_checksum(base)
        for key, tampered in (
                ("cancel_id", OTHER_ID),
                ("target_broker_order_id", OTHER_ID),
                ("record_type", "prepared"),
                ("account_fingerprint", "0" * 32),
                ("mode", "live"),
                ("seq", 99),
                ("created_at", LATER.isoformat()),
                ("journal_schema", 2)):
            mutated = dict(base)
            mutated[key] = tampered
            assert J.payload_checksum(mutated) != digest, key

    def test_a_cancel_id_equal_to_the_target_is_refused(self):
        """
        Two different namespaces. Collapsing them would let a corrupted
        record read as self-consistent.
        """
        with pytest.raises(JournalRecordError, match="namespaces"):
            serialize_cancel_prepared(prepared(cancel_id=TARGET_ID))

    def test_a_non_record_is_refused(self):
        with pytest.raises(JournalRecordError):
            serialize_cancel_prepared({"cancel_id": CANCEL_ID})
        with pytest.raises(JournalRecordError):
            deserialize_cancel_prepared(["not", "a", "mapping"])


# ---------------------------------------------------------------------------
# CT1-CT20  Cancel transition
# ---------------------------------------------------------------------------

class TestCancelTransition:
    @pytest.mark.parametrize("state", [
        CancelJournalState.ACKNOWLEDGED,
        CancelJournalState.REJECTED,
        CancelJournalState.AMBIGUOUS,
        CancelJournalState.UNRESOLVED,
    ])
    def test_ct1_ct4_every_legal_outcome_round_trips(self, state):
        rec = transition(state=state)
        payload = serialize_cancel_transition(rec)
        assert payload["record_type"] == "cancel_transition"
        assert deserialize_cancel_transition(payload) == rec

    def test_a_bounded_observation_round_trips(self):
        obs = Observation(http_status=500, broker_code=None,
                          exception_type="APIError", note=None)
        rec = transition(state=CancelJournalState.AMBIGUOUS,
                         last_observation=obs)
        assert deserialize_cancel_transition(
            serialize_cancel_transition(rec)) == rec

    def test_ct_key_set_is_exactly_declared(self):
        assert set(serialize_cancel_transition(transition())) == set(
            CANCEL_TRANSITION_KEYS)

    @pytest.mark.parametrize("missing", sorted(CANCEL_TRANSITION_KEYS))
    def test_ct5_ct8_every_missing_key_is_fatal(self, missing):
        payload = serialize_cancel_transition(transition())
        payload.pop(missing)
        with pytest.raises(JournalRecordError):
            deserialize_cancel_transition(payload)

    @pytest.mark.parametrize("bad", ["prepared", "closed", "nope", None, 1])
    def test_ct9_ct10_an_unknown_state_value_fails_closed(self, bad):
        payload = serialize_cancel_transition(transition())
        payload["state"] = bad
        with pytest.raises(JournalRecordError):
            deserialize_cancel_transition(payload)

    def test_ct11_an_illegal_transition_pair_is_refused(self):
        """
        WAS "only PREPARED has outgoing edges". `AMBIGUOUS` now has two
        reviewed outgoing edges -- `UNRESOLVED` and `TARGET_RESOLVED` -- so
        the refusal below is no longer about a state having no successors
        at all. It is about THIS PAIR: `ACKNOWLEDGED` is not among them,
        and the record layer refuses every pair absent from
        `CANCEL_LEGAL_TRANSITIONS` for the exact current state rather than
        reasoning about which one looks plausible.

        THOSE EDGES ARE SCHEMA, NOT BEHAVIOUR. They exist so that the
        startup reconciler can discharge an outstanding target obligation
        on evidence; since the settled-cancel slice `ACKNOWLEDGED` and
        `REJECTED` share the same two edges, and none of the three may
        return to an answered-request state.
        """
        with pytest.raises(JournalRecordError, match="legal cancellation"):
            serialize_cancel_transition(transition(
                prev_state=CancelJournalState.AMBIGUOUS,
                state=CancelJournalState.ACKNOWLEDGED))

    def test_ct11b_prepared_to_prepared_is_refused(self):
        with pytest.raises(JournalRecordError, match="legal cancellation"):
            serialize_cancel_transition(transition(
                state=CancelJournalState.PREPARED))

    def test_ct12_an_extra_key_is_fatal(self):
        payload = serialize_cancel_transition(transition())
        payload["extra"] = True
        with pytest.raises(JournalRecordError):
            deserialize_cancel_transition(payload)

    def test_ct13_a_wrong_record_type_is_refused(self):
        payload = serialize_cancel_transition(transition())
        payload["record_type"] = "transition"
        with pytest.raises(JournalRecordError, match="cancel_transition"):
            deserialize_cancel_transition(payload)

    def test_ct14_ct17_tampering_changes_the_checksum(self):
        base = serialize_cancel_transition(transition())
        digest = J.payload_checksum(base)
        for key, tampered in (
                ("cancel_id", OTHER_ID),
                ("target_broker_order_id", OTHER_ID),
                ("seq", 77),
                ("record_type", "transition"),
                ("state", "rejected"),
                ("prev_state", "ambiguous"),
                ("transition_at", NOW.isoformat())):
            mutated = dict(base)
            mutated[key] = tampered
            assert J.payload_checksum(mutated) != digest, key

    def test_ct18_a_malformed_timestamp_is_refused(self):
        payload = serialize_cancel_transition(transition())
        payload["transition_at"] = "not-a-time"
        with pytest.raises(JournalRecordError):
            deserialize_cancel_transition(payload)

    def test_ct19_lookup_reported_absent_is_not_a_cancel_state(self):
        """
        EXCLUDED UNTIL THE PAPER PROBE PASSES. That state's reviewed
        evidence is a 404 plus code 40410000 on an exact CLIENT-ORDER-ID
        lookup; the by-id equivalent has not been probed, so it must not
        become a durable cancel outcome.
        """
        assert not hasattr(CancelJournalState, "LOOKUP_REPORTED_ABSENT")
        assert "lookup_reported_absent" not in {
            s.value for s in CancelJournalState}
        payload = serialize_cancel_transition(transition())
        payload["state"] = "lookup_reported_absent"
        with pytest.raises(JournalRecordError):
            deserialize_cancel_transition(payload)

    def test_ct20_closed_is_not_a_cancel_state(self):
        assert not hasattr(CancelJournalState, "CLOSED")
        payload = serialize_cancel_transition(transition())
        payload["state"] = "closed"
        with pytest.raises(JournalRecordError):
            deserialize_cancel_transition(payload)

    def test_the_transition_carries_no_broker_order_id_field(self):
        """A cancellation creates no broker order, so no field may imply one."""
        assert "broker_order_id" not in CancelTransitionRecord._fields
        assert "broker_order_id" not in CANCEL_TRANSITION_KEYS


# ---------------------------------------------------------------------------
# State model
# ---------------------------------------------------------------------------

class TestCancelStateModel:
    def test_the_enum_is_separate_from_the_submit_enum(self):
        assert CancelJournalState is not JournalState
        for member in CancelJournalState:
            assert not isinstance(member, JournalState)

    def test_the_six_states_are_exactly_these(self):
        """
        WAS FIVE. The reconciliation schema slice adds exactly one member,
        and pinning the set by value is what makes a sixth arrive as a
        reviewed decision rather than as a diff nobody read.
        """
        assert {s.value for s in CancelJournalState} == {
            "prepared", "acknowledged", "rejected", "ambiguous",
            "unresolved", "target_resolved"}

    def test_the_transition_graph_is_exactly_this(self):
        """
        WAS "only PREPARED has outgoing edges", then "the three states
        replay holds open may reach `TARGET_RESOLVED`". The settled-cancel
        slice widened the held-open set to five: `ACKNOWLEDGED` and
        `REJECTED` settle the REQUEST, never the target, so they owe the
        same target read and leave by the same two edges it can earn.

        EVERY STATE IS PINNED BY VALUE. A graph asserted only where it
        changed is a graph that can be widened anywhere else without anyone
        noticing, and this table is the whole of the durable legality
        contract.
        """
        T = cancel_legal_transitions
        assert T(CancelJournalState.PREPARED) == frozenset({
            CancelJournalState.ACKNOWLEDGED,
            CancelJournalState.REJECTED,
            CancelJournalState.AMBIGUOUS,
            CancelJournalState.UNRESOLVED,
            CancelJournalState.TARGET_RESOLVED,
        })
        # THE ANSWERED-REQUEST STATES, each pinned separately and exactly.
        # Neither may reach `AMBIGUOUS` (the request was answered), `PREPARED`
        # or the other answered state: only the target read may move them.
        assert T(CancelJournalState.ACKNOWLEDGED) == frozenset({
            CancelJournalState.UNRESOLVED,
            CancelJournalState.TARGET_RESOLVED,
        })
        assert T(CancelJournalState.REJECTED) == frozenset({
            CancelJournalState.UNRESOLVED,
            CancelJournalState.TARGET_RESOLVED,
        })
        assert T(CancelJournalState.AMBIGUOUS) == frozenset({
            CancelJournalState.UNRESOLVED,
            CancelJournalState.TARGET_RESOLVED,
        })
        # NO SELF-LOOP: a pass that establishes nothing writes nothing.
        assert T(CancelJournalState.UNRESOLVED) == frozenset({
            CancelJournalState.TARGET_RESOLVED,
        })

        # EMPTY BECAUSE IT IS ACTUALLY FINAL. Positive evidence that an
        # order can no longer fill is not something a later read withdraws.
        assert T(CancelJournalState.TARGET_RESOLVED) == frozenset()

    def test_no_cancel_terminal_set_is_exported(self):
        """
        Deriving terminality from "no outgoing edges" would read AMBIGUOUS
        as finished, which is the opposite of true. No such set exists.
        """
        for name in dir(R):
            if "CANCEL" in name.upper() and "TERMINAL" in name.upper():
                pytest.fail(f"a cancel terminal set was exported: {name}")

    def test_every_state_is_reachable_from_prepared_or_is_prepared(self):
        reachable = {CancelJournalState.PREPARED} | cancel_legal_transitions(
            CancelJournalState.PREPARED)
        assert reachable == set(CancelJournalState)


# ---------------------------------------------------------------------------
# X1-X6  Submit / cancel domain separation
# ---------------------------------------------------------------------------

class TestDomainSeparation:
    @staticmethod
    def _submit_payload():
        from tests.conftest import entry_intent
        rec = R.new_prepared_record(
            entry_intent(), symbol="SPY", side=R.JournalSide.BUY,
            order_type=R.JournalOrderType.LIMIT,
            time_in_force=R.JournalTimeInForce.DAY,
            qty=1.0, limit_price=100.0, created_at=NOW, seq=1)
        return R.serialize_prepared(rec)

    def test_x1_a_submit_prepared_cannot_parse_as_cancel_prepared(self):
        with pytest.raises(JournalRecordError):
            deserialize_cancel_prepared(self._submit_payload())

    def test_x2_a_cancel_prepared_cannot_parse_as_submit_prepared(self):
        with pytest.raises(JournalRecordError):
            R.deserialize_prepared(serialize_cancel_prepared(prepared()))

    def test_x3_a_submit_transition_cannot_parse_as_cancel_transition(self):
        submit = R.serialize_transition(R.new_transition_record(
            client_order_id="rt1-abcdefgh-en-1", seq=2,
            prev_state=JournalState.PREPARED, state=JournalState.ACKNOWLEDGED,
            transition_at=LATER, broker_order_id="b-1"))
        with pytest.raises(JournalRecordError):
            deserialize_cancel_transition(submit)

    def test_x4_a_cancel_transition_cannot_parse_as_submit_transition(self):
        with pytest.raises(JournalRecordError):
            R.deserialize_transition(serialize_cancel_transition(transition()))

    def test_x5_relabelling_record_type_alone_never_works(self):
        """
        Both directions, and both record families. Relabelling changes the
        canonical payload, so it also breaks the checksum.
        """
        cancel = serialize_cancel_prepared(prepared())
        relabelled = dict(cancel, record_type="prepared")
        with pytest.raises(JournalRecordError):
            R.deserialize_prepared(relabelled)
        assert J.payload_checksum(relabelled) != J.payload_checksum(cancel)

        submit = self._submit_payload()
        relabelled = dict(submit, record_type="cancel_prepared")
        with pytest.raises(JournalRecordError):
            deserialize_cancel_prepared(relabelled)

    def test_x6_same_cancel_id_different_target_is_a_different_record(self):
        a = serialize_cancel_prepared(prepared())
        b = serialize_cancel_prepared(prepared(target_broker_order_id=OTHER_ID))
        assert a["cancel_id"] == b["cancel_id"]
        assert a != b
        assert J.payload_checksum(a) != J.payload_checksum(b)

    def test_the_two_key_sets_are_disjoint_enough_to_never_collide(self):
        assert CANCEL_PREPARED_KEYS != R.PREPARED_KEYS
        assert CANCEL_TRANSITION_KEYS != R.TRANSITION_KEYS


# ---------------------------------------------------------------------------
# No fake submit semantics
# ---------------------------------------------------------------------------

class TestNoFakeSubmitFields:
    FORBIDDEN = ("side", "qty", "notional", "order_type", "time_in_force",
                 "limit_price", "client_order_id", "trade_id", "kind",
                 "ordinal", "symbol", "id_schema")

    @pytest.mark.parametrize("name", FORBIDDEN)
    def test_cancel_prepared_has_no_submission_field(self, name):
        assert name not in CancelPreparedRecord._fields, name
        assert name not in CANCEL_PREPARED_KEYS, name
        assert name not in serialize_cancel_prepared(prepared()), name

    @pytest.mark.parametrize("name", FORBIDDEN)
    def test_cancel_transition_has_no_submission_field(self, name):
        assert name not in CancelTransitionRecord._fields, name
        assert name not in CANCEL_TRANSITION_KEYS, name

    def test_no_synthetic_default_could_satisfy_the_submit_record(self):
        """
        THE REASON THE FAMILIES ARE SEPARATE, stated as a test. The submit
        record REQUIRES a side, an order type, a TIF and exactly one
        positive qty/notional -- none of which a cancellation has.
        """
        for field in ("side", "order_type", "time_in_force"):
            assert field in R.PREPARED_KEYS
        assert "qty" in R.PREPARED_KEYS and "notional" in R.PREPARED_KEYS


# ---------------------------------------------------------------------------
# Provenance
# ---------------------------------------------------------------------------

class TestProvenance:
    def test_p1_a_real_fingerprint_is_accepted(self):
        rec = prepared(account_fingerprint=J.account_fingerprint(
            J.JournalMode.PAPER, "another-account"))
        assert deserialize_cancel_prepared(
            serialize_cancel_prepared(rec)) == rec

    def test_the_record_stores_the_fingerprint_not_a_raw_account_id(self):
        """
        No new identity material. The journal header already binds an
        account by fingerprint; a cancel record repeats that derived value.
        """
        payload = serialize_cancel_prepared(prepared())
        assert payload["account_fingerprint"] == FP
        assert "acct-test-0001" not in str(payload)

    def test_the_fingerprint_length_matches_the_journal_helper(self):
        """The literal in the record module must not drift from its source."""
        assert R._FINGERPRINT_HEX_LENGTH == J.FINGERPRINT_HEX_LENGTH
        assert len(FP) == J.FINGERPRINT_HEX_LENGTH

    def test_a_different_account_produces_a_different_record(self):
        a = serialize_cancel_prepared(prepared())
        b = serialize_cancel_prepared(prepared(
            account_fingerprint=J.account_fingerprint(
                J.JournalMode.PAPER, "different")))
        assert J.payload_checksum(a) != J.payload_checksum(b)

    def test_mode_is_stored_explicitly_as_well_as_in_the_header(self):
        assert serialize_cancel_prepared(prepared())["mode"] == "paper"


# ---------------------------------------------------------------------------
# Unwired / isolation
# ---------------------------------------------------------------------------

class TestUnwired:
    NEW_SYMBOLS = ("CancelJournalState", "CancelPreparedRecord",
                   "CancelTransitionRecord", "CANCEL_LEGAL_TRANSITIONS",
                   "CANCEL_PREPARED_KEYS", "CANCEL_TRANSITION_KEYS",
                   "cancel_legal_transitions", "serialize_cancel_prepared",
                   "deserialize_cancel_prepared",
                   "serialize_cancel_transition",
                   "deserialize_cancel_transition")

    #: The storage layer itself, sanctioned for EVERY guarded symbol. These
    #: three own the record format: they serialize it, read it back and
    #: validate its transition graph, so a blanket sanction is what their
    #: role actually is. Replay came first -- it reconstructs history from
    #: bytes already on disk and cannot write one -- and the WRITER came
    #: second, only once every record it can emit was known to replay back.
    STORAGE_CONSUMERS = {"mutation_journal_record.py",
                         "mutation_journal_replay.py",
                         "mutation_journal.py"}

    #: EVERY OTHER CONSUMER IS NAMED PER SYMBOL, and that is the whole
    #: point of the change. A module that legitimately needs to BUILD a
    #: cancellation record does not thereby need to serialize one, to read
    #: the wire key sets, or to re-implement the transition graph -- and a
    #: global allowlist would have handed it all eleven the moment it
    #: needed three. The decision layer gets the three types it constructs
    #: and classifies with, and nothing else.
    #:
    #: `cancel_boundary.py` is the first such consumer: it builds a
    #: PREPARED record, builds the outcome record, and names the state it
    #: classified. Serialization, durability and transition legality stay
    #: with the writer, which is why the other eight remain closed to it.
    #: F17 SLICE B adds the first consumer OUTSIDE the boundary, and it
    #: gets exactly ONE symbol. `order_executor.py` branches on the state a
    #: cancellation resolved to; it builds no record, serializes nothing and
    #: cannot name the two record types. That the other ten stay closed to
    #: it is the whole value of the per-symbol form.
    #:
    #: THE STARTUP RECONCILER IS THE THIRD NON-STORAGE CONSUMER, and it is
    #: admitted to exactly TWO symbols rather than to the boundary's three.
    #: It appends cancellation OUTCOMES, so it builds a
    #: `CancelTransitionRecord` and names the state it moves to -- but it
    #: never opens a cancellation, so `CancelPreparedRecord` stays closed
    #: to it. That asymmetry is the guard doing its job: a module that can
    #: only ever describe an EXISTING obligation must not be able to
    #: manufacture a new one, and under a global allowlist admitting it
    #: would have handed it that power silently.
    SYMBOL_CONSUMERS = {
        "CancelPreparedRecord": {"cancel_boundary.py"},
        "CancelTransitionRecord": {"cancel_boundary.py",
                                   "cancel_reconciler.py"},
        "CancelJournalState": {"cancel_boundary.py", "order_executor.py",
                               "cancel_reconciler.py"},
    }

    def _sanctioned_for(self, symbol):
        """Every module allowed to name *symbol*, storage layer included."""
        return self.STORAGE_CONSUMERS | self.SYMBOL_CONSUMERS.get(symbol,
                                                                  set())

    def test_only_sanctioned_consumers_reference_the_cancel_record(self):
        """
        WAS a global module allowlist, NOW a per-symbol one, and the change
        is a TIGHTENING rather than a widening.

        Under the old shape a module was exempt from all eleven symbols the
        moment it was listed, so admitting the cancellation boundary -- which
        needs exactly three -- would silently have licensed it to serialize
        records, read the wire key sets and re-derive the transition graph.
        It needs none of those and must never grow them: the writer owns
        durability and legality, and a second implementation of either is
        how two builds start disagreeing about what is on disk.

        The guard did not weaken anywhere else. It still fails for the
        runtime, the executor, the submission boundary, the permit, the
        orchestrator and everything not named against the exact symbol.
        """
        import re
        def has_token(text, sym):     # identifier-exact (FULL D8 collision)
            return re.search(r"(?<![A-Za-z0-9_])%s(?![A-Za-z0-9_])"
                             % re.escape(sym), text) is not None
        # inline negative controls: a real token is still caught; a longer
        # identifier that merely CONTAINS it is not.
        assert has_token("x = CancelPreparedRecord(", "CancelPreparedRecord")
        assert has_token("m.CancelPreparedRecord", "CancelPreparedRecord")
        assert not has_token("D8CancelPreparedRecord", "CancelPreparedRecord")
        root = pathlib.Path("core")
        users = []
        for f in sorted(root.glob("*.py")):
            text = f.read_text()
            for sym in self.NEW_SYMBOLS:
                if has_token(text, sym) and \
                        f.name not in self._sanctioned_for(sym):
                    users.append((f.name, sym))
        assert users == [], users

    def test_the_boundary_is_sanctioned_for_exactly_three_symbols(self):
        """
        The sanction is pinned by VALUE, not merely exercised. Widening it
        later -- to a serializer, to the key sets, to the transition table
        -- has to be a visible edit to this list.
        """
        allowed = sorted(sym for sym in self.NEW_SYMBOLS
                         if "cancel_boundary.py" in self._sanctioned_for(sym))
        assert allowed == ["CancelJournalState", "CancelPreparedRecord",
                           "CancelTransitionRecord"], allowed

        forbidden = sorted(set(self.NEW_SYMBOLS) - set(allowed))
        assert forbidden == [
            "CANCEL_LEGAL_TRANSITIONS", "CANCEL_PREPARED_KEYS",
            "CANCEL_TRANSITION_KEYS", "cancel_legal_transitions",
            "deserialize_cancel_prepared", "deserialize_cancel_transition",
            "serialize_cancel_prepared", "serialize_cancel_transition",
        ], forbidden

    def test_the_storage_layer_keeps_every_symbol(self):
        """The three modules that own the format lost nothing."""
        for sym in self.NEW_SYMBOLS:
            assert self.STORAGE_CONSUMERS <= self._sanctioned_for(sym), sym

    def test_no_module_outside_the_map_may_name_any_symbol(self):
        """
        A census of who is sanctioned at all, pinned by value so a new name
        cannot be added without this assertion changing.

        IT JUST CHANGED, WHICH IS THE MECHANISM WORKING. The startup
        cancellation reconciler is the fifth sanctioned module and the
        third outside the storage layer. The list is still exhaustive and
        still by value: the runtime, the orchestrator, the submission
        boundary and the cancel permit remain unable to name any guarded
        symbol at all.
        """
        sanctioned = set(self.STORAGE_CONSUMERS)
        for allowed in self.SYMBOL_CONSUMERS.values():
            sanctioned |= allowed
        assert sanctioned == {"mutation_journal_record.py",
                              "mutation_journal_replay.py",
                              "mutation_journal.py",
                              "cancel_boundary.py",
                              "order_executor.py",
                              "cancel_reconciler.py"}, sorted(sanctioned)
        # PER-SYMBOL REACH STAYS PINNED TOO, so admitting a module for one
        # symbol can never quietly admit it for another. The reconciler
        # describes obligations and must never open one.
        assert self.SYMBOL_CONSUMERS["CancelPreparedRecord"] == {
            "cancel_boundary.py"}, "only the boundary may OPEN a cancellation"

    def test_the_permit_module_names_no_cancel_record_symbol(self):
        """
        SPELLED OUT SEPARATELY, because the permit sits next to the boundary
        and the temptation to let it "just build a record too" is exactly
        the drift this guard exists to stop. Admission control holds no
        durable record types.
        """
        text = pathlib.Path("core/cancel_permit.py").read_text()
        assert [s for s in self.NEW_SYMBOLS if s in text] == []

    def test_the_journal_writer_appends_cancel_records_through_two_methods(
            self):
        """
        WAS "the writer cannot append a cancel record". It can now, and the
        ordering that made it safe already happened: replay support landed
        first, so nothing this writer can emit is unreadable.

        What replaces the old assertion is narrower, not looser -- exactly
        four append methods, two per record family, and no generic append
        that would let an arbitrary payload reach the file.
        """
        public = [n for n in dir(J.MutationJournalWriter)
                  if n.startswith("append")]
        assert sorted(public) == [
            "append_cancel_prepared", "append_cancel_prepared_at_next_seq",
            "append_cancel_transition", "append_cancel_transition_at_next_seq",
            # FULL D8 (SC-8): the seven D8 atomic-only appends, R-W1 template,
            # each refusing before any byte unless it carries THIS epoch.
            "append_d8_cancel_prepared_at_next_seq",
            "append_d8_cancel_transition_at_next_seq",
            "append_d8_pass_closed_at_next_seq",
            "append_d8_pass_not_run_at_next_seq",
            "append_d8_pass_opened_at_next_seq",
            "append_d8_target_admitted_at_next_seq",
            "append_d8_target_skip_at_next_seq",
            # Circuit-breaker L2-D1: ONE atomic-only liquidation PREPARED.
            "append_liquidation_outcome_at_next_seq",
            "append_liquidation_prepared_at_next_seq",
            # Circuit-breaker L2-R1: ONE atomic-only, non-resolving recovery
            # observation append. No exact-sequence twin.
            "append_liquidation_recovery_observation_at_next_seq",
            "append_prepared", "append_prepared_at_next_seq",
            # FULL D8 (SC-8): startup step 7a epoch, at most one per writer.
            "append_process_epoch_opened_at_next_seq",
            # Circuit-breaker L0: ONE atomic-only method for the risk-baseline
            # family. No exact-sequence twin, and no generic append.
            "append_risk_baseline_at_next_seq",
            # Circuit-breaker L2-B: ONE atomic-only accepted-trip append.
            "append_risk_trip_accepted_at_next_seq",
            # F17 S1 Stage 1: ONE atomic-only, check-only, non-discharging
            # submission determination append. No exact-sequence twin.
            "append_submission_determination_at_next_seq",
            # F17 Slice D: ONE atomic-only, non-resolving submission
            # observation append. No exact-sequence twin.
            "append_submission_observation_at_next_seq",
            "append_transition", "append_transition_at_next_seq"], public
        assert "append" not in [n for n in dir(J.MutationJournalWriter)
                                if not n.startswith("_")]

    def test_replay_consumes_the_record_but_cannot_produce_one(self):
        """
        Replay now folds both cancel record types. It must do so through the
        record layer's own parsers rather than re-implementing them, and it
        must gain no ability to serialise or append one.
        """
        text = pathlib.Path("core/mutation_journal_replay.py").read_text()
        tree = ast.parse(text)
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                imported.update(a.name for a in node.names)
        assert "deserialize_cancel_prepared" in imported
        assert "deserialize_cancel_transition" in imported
        # CHECKED AS NAMES, NOT SUBSTRINGS: "deserialize_cancel_prepared"
        # CONTAINS "serialize_cancel_prepared", so a substring ban would
        # fail on the very import that makes replay correct.
        assert "serialize_cancel_prepared" not in imported
        assert "serialize_cancel_transition" not in imported
        assert "append_cancel" not in text

    def test_the_cancel_code_uses_no_order_intent_machinery(self):
        """
        The MODULE imports `order_intent` for the SUBMIT record, which this
        slice does not touch. What matters is that no cancel function or
        type reaches any of it.
        """
        tree = ast.parse(pathlib.Path(
            "core/mutation_journal_record.py").read_text())
        forbidden = ("OrderIntent", "IntentKind", "encode_client_order_id",
                     "new_intent", "CLIENT_ORDER_ID_SCHEMA")
        checked = 0
        for node in tree.body:
            name = getattr(node, "name", "")
            if not ("cancel" in name.lower() or "Cancel" in name):
                continue
            checked += 1
            dumped = ast.dump(node)
            for sym in forbidden:
                assert sym not in dumped, f"{name} references {sym}"
        assert checked >= 8, checked

    def test_no_cancel_intent_kind_was_added(self):
        from core.order_intent import IntentKind
        assert not hasattr(IntentKind, "CANCEL")
        assert "cancel" not in {k.value for k in IntentKind}

    def test_journal_schema_was_not_bumped(self):
        """Additive via record_type; the file envelope is unchanged."""
        assert JOURNAL_SCHEMA == 1
        assert J.JOURNAL_SCHEMA == 1

    def test_the_cancel_code_generates_no_uuid_and_stays_pure(self):
        """
        `uuid` IS IMPORTED FOR PARSING ONLY. The record layer validates
        canonical uuid TEXT; it must never MINT one. A generator here would
        put randomness (and, for uuid1, the host MAC and clock) inside a
        pure semantic model, and would also mean this module silently
        deciding an identity its caller is responsible for supplying.
        """
        src = pathlib.Path("core/mutation_journal_record.py").read_text()
        for generator in ("uuid1", "uuid3", "uuid4", "uuid5", "getnode"):
            assert generator not in src, generator
        tree = ast.parse(src)
        called = {n.func.attr for n in ast.walk(tree)
                  if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)}
        assert called & {"uuid1", "uuid3", "uuid4", "uuid5"} == set(), called

    def test_the_module_still_owns_no_integrity_algorithm(self):
        """
        Storage integrity belongs to `mutation_journal`, not here. Pinned
        alongside the cancel primitive because its provenance field is
        DERIVED by that layer, which makes the boundary easy to blur.
        """
        src = pathlib.Path("core/mutation_journal_record.py").read_text()
        for token in ("hashlib", "sha256", "md5", "crc32", "blake2"):
            assert token not in src.lower(), token
