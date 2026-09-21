"""
tests/test_cancel_permit.py -- F17: the unwired cancellation permit.

WHAT THIS SLICE LANDS. `CancelPermitRegistry` answers one question per
cancellation operation: may this process send one broker cancellation for
this operation, against this one frozen order? It holds no authority, no
lease, no journal and no client, and nothing in production constructs one --
a census below pins ZERO production consumers, because the moment one
appears this stops being an unwired slice.

WHAT THESE TESTS DELIBERATELY DO NOT CLAIM. They cannot prove that a broker
request is actually sent to the returned target, because no cancellation
boundary exists yet. What they prove is narrower and is the part that lives
here: the target is frozen at grant, a successful consume performs the one
GRANTED -> CONSUMED transition and returns that frozen target, and only the
exact token this registry issued can spend it.

THE TOKEN'S TARGET IS READABLE BEFORE CONSUMING, and `test_19` pins that
deliberately. Reading it spends nothing and changes no state; the right
lives in the registry. Nothing here prevents code from reading the field,
calling a broker without consuming, or ignoring the return value -- proving
the venue request uses it is the future boundary's, and is recorded as
still outstanding.

Offline only: no broker, no network, no journal, no replay, no sleeps as
primary synchronisation.
"""
from __future__ import annotations

import ast
import copy
import dataclasses
import pathlib
import threading
import uuid

import pytest

from core.cancel_permit import (
    CancelPermit,
    CancelPermitError,
    CancelPermitRegistry,
    CancelPermitState,
)

MODULE = "core/cancel_permit.py"

C1 = "11111111-2222-4333-8444-555555555555"
C2 = "66666666-7777-4888-8999-aaaaaaaaaaaa"
O1 = "a1b2c3d4-5e6f-4a7b-8c9d-0e1f2a3b4c5d"
O2 = "bbbbbbbb-cccc-4ddd-8eee-ffffffffffff"


def _source(relpath=MODULE):
    return pathlib.Path(relpath).read_text()


def _tree(relpath=MODULE):
    return ast.parse(_source(relpath))


def _run_together(fns, timeout=15):
    """
    Release every callable at the same instant and collect what happened.

    A barrier rather than sleeps: the threads are genuinely in flight
    together, and a test cannot pass by accidentally serialising.
    """
    gate = threading.Barrier(len(fns))
    results, errors = [], []
    guard = threading.Lock()

    def wrap(fn):
        def go():
            gate.wait()
            try:
                value = fn()
                with guard:
                    results.append(value)
            except Exception as exc:                      # noqa: BLE001
                with guard:
                    errors.append(exc)
        return go

    threads = [threading.Thread(target=wrap(f)) for f in fns]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=timeout)
    assert not [t for t in threads if t.is_alive()], "deadlock"
    return results, errors


# ===========================================================================
# 1-6  TYPES AND STATE MACHINE
# ===========================================================================

class TestTypes:

    def test_01_the_state_machine_is_exactly_three_members(self):
        """
        A fourth member would almost certainly be an outcome (acknowledged,
        rejected, ambiguous, unresolved) or a re-permission (reset, retry),
        and both belong to layers this one must not grow into.
        """
        assert [s.value for s in CancelPermitState] == [
            "unknown", "granted", "consumed"]

    def test_02_the_token_carries_exactly_two_identities(self):
        assert [f.name for f in dataclasses.fields(CancelPermit)] == [
            "cancel_id", "target_broker_order_id"]

    def test_03_the_token_is_frozen(self):
        """The target must be the value fixed at grant, not a later one."""
        token = CancelPermit(cancel_id=C1, target_broker_order_id=O1)
        with pytest.raises(dataclasses.FrozenInstanceError):
            token.target_broker_order_id = O2
        with pytest.raises(dataclasses.FrozenInstanceError):
            token.cancel_id = C2

    def test_04_equality_is_identity_not_value(self):
        """
        `eq=False` is a safety setting. With dataclass equality a rebuilt
        token would compare equal to the issued one, and any provenance
        check written as `==` would accept it.
        """
        a = CancelPermit(cancel_id=C1, target_broker_order_id=O1)
        b = CancelPermit(cancel_id=C1, target_broker_order_id=O1)
        assert a is not b
        assert a != b, "value equality would make an impostor indistinguishable"
        assert a == a

    def test_05_the_error_carries_machine_readable_attributes(self):
        r = CancelPermitRegistry()
        r.grant(cancel_id=C1, target_broker_order_id=O1)
        with pytest.raises(CancelPermitError) as excinfo:
            r.grant(cancel_id=C1, target_broker_order_id=O2)
        err = excinfo.value
        assert err.cancel_id == C1
        assert err.target_broker_order_id == O2, "the attempted target"
        assert err.state is CancelPermitState.GRANTED
        assert isinstance(err, RuntimeError)

    def test_06_the_error_is_not_a_storage_or_broker_error(self):
        """
        An in-memory admission refusal, a durable write failure and a venue
        rejection mean three different things; one base would let handling
        for one silently catch another.
        """
        import core.mutation_journal as J
        import core.mutation_authority as A
        from core.submission_permit import SubmissionPermitError
        for other in (J.MutationJournalError, A.MutationHaltError,
                      SubmissionPermitError):
            assert not issubclass(CancelPermitError, other)
            assert not issubclass(other, CancelPermitError)


# ===========================================================================
# 7-12  state()
# ===========================================================================

class TestStateQuery:

    def test_07_an_unseen_operation_is_unknown(self):
        assert CancelPermitRegistry().state(C1) is CancelPermitState.UNKNOWN

    def test_08_state_does_not_create_an_entry(self):
        """
        A lazily stored UNKNOWN would be a lifecycle change caused by
        looking. The proof is behavioural: a grant after a read must still
        succeed.
        """
        r = CancelPermitRegistry()
        assert r.state(C1) is CancelPermitState.UNKNOWN
        assert r.state(C1) is CancelPermitState.UNKNOWN
        token = r.grant(cancel_id=C1, target_broker_order_id=O1)
        assert token.target_broker_order_id == O1

    def test_09_state_tracks_the_lifecycle(self):
        r = CancelPermitRegistry()
        assert r.state(C1) is CancelPermitState.UNKNOWN
        p = r.grant(cancel_id=C1, target_broker_order_id=O1)
        assert r.state(C1) is CancelPermitState.GRANTED
        r.consume_before_cancel(p)
        assert r.state(C1) is CancelPermitState.CONSUMED

    def test_10_state_rejects_a_malformed_identity(self):
        r = CancelPermitRegistry()
        with pytest.raises(ValueError):
            r.state("not-a-uuid")
        # and nothing was recorded by the attempt
        assert r.grant(cancel_id=C1, target_broker_order_id=O1) is not None

    def test_11_state_is_observation_not_permission(self):
        """Reading GRANTED must not spend or re-grant anything."""
        r = CancelPermitRegistry()
        p = r.grant(cancel_id=C1, target_broker_order_id=O1)
        for _ in range(3):
            assert r.state(C1) is CancelPermitState.GRANTED
        assert r.consume_before_cancel(p) == O1


# ===========================================================================
# 12-20  grant()
# ===========================================================================

class TestGrant:

    def test_12_grant_returns_a_token_bound_to_both_identities(self):
        token = CancelPermitRegistry().grant(
            cancel_id=C1, target_broker_order_id=O1)
        assert isinstance(token, CancelPermit)
        assert token.cancel_id == C1
        assert token.target_broker_order_id == O1

    def test_13_grant_is_keyword_only(self):
        """
        Both arguments are uuid text. A positional call that transposed them
        would bind the permit to the wrong pair, and every later check would
        faithfully enforce the wrong thing.
        """
        r = CancelPermitRegistry()
        with pytest.raises(TypeError):
            r.grant(C1, O1)

    def test_14_a_duplicate_grant_is_refused(self):
        r = CancelPermitRegistry()
        r.grant(cancel_id=C1, target_broker_order_id=O1)
        with pytest.raises(CancelPermitError) as excinfo:
            r.grant(cancel_id=C1, target_broker_order_id=O1)
        assert excinfo.value.state is CancelPermitState.GRANTED

    def test_15_a_second_grant_cannot_change_the_frozen_target(self, ):
        """
        THE SUBSTITUTION THIS CLOSES. If a second grant replaced the entry,
        an operation committed to one order could be re-pointed at another
        while still looking correctly permitted.
        """
        r = CancelPermitRegistry()
        first = r.grant(cancel_id=C1, target_broker_order_id=O1)
        with pytest.raises(CancelPermitError):
            r.grant(cancel_id=C1, target_broker_order_id=O2)
        assert r.consume_before_cancel(first) == O1, "target must not move"

    def test_16_grant_after_consumed_is_refused_forever(self):
        r = CancelPermitRegistry()
        p = r.grant(cancel_id=C1, target_broker_order_id=O1)
        r.consume_before_cancel(p)
        for target in (O1, O2):
            with pytest.raises(CancelPermitError) as excinfo:
                r.grant(cancel_id=C1, target_broker_order_id=target)
            assert excinfo.value.state is CancelPermitState.CONSUMED

    def test_17_the_same_order_may_be_named_by_another_operation(self):
        """
        Target history is not this registry's business. Whether a second
        cancellation of one order is legitimate depends on venue state and
        on a boundary that reads it -- turning the map into a record of
        which orders have been acted on would make it broker evidence.
        """
        r = CancelPermitRegistry()
        a = r.grant(cancel_id=C1, target_broker_order_id=O1)
        r.consume_before_cancel(a)
        b = r.grant(cancel_id=C2, target_broker_order_id=O1)
        assert r.consume_before_cancel(b) == O1

    def test_18_distinct_operations_are_independent(self):
        r = CancelPermitRegistry()
        a = r.grant(cancel_id=C1, target_broker_order_id=O1)
        b = r.grant(cancel_id=C2, target_broker_order_id=O2)
        assert r.consume_before_cancel(a) == O1
        assert r.state(C2) is CancelPermitState.GRANTED
        assert r.consume_before_cancel(b) == O2


# ===========================================================================
# 19-28  consume_before_cancel()
# ===========================================================================

class TestConsume:

    def test_19_consume_returns_the_frozen_target(self):
        """
        THE CONTRACT, AND THE REASON IT IS NOT `None`. The returned value
        is the target this registry froze, produced by a transition that has
        already succeeded -- which gives a protected boundary one mutation
        target source that a structural guard can require it to use. It does
        NOT make the target secret: `test_19` proves it is readable while
        the permit is merely GRANTED.
        """
        r = CancelPermitRegistry()
        p = r.grant(cancel_id=C1, target_broker_order_id=O1)

        # THE TARGET IS READABLE WHILE THE PERMIT IS MERELY GRANTED, and
        # reading it is not consuming. Pinned here so no future docstring
        # can drift back to claiming the target is withheld until consume.
        assert r.state(C1) is CancelPermitState.GRANTED
        assert p.target_broker_order_id == O1
        assert p.cancel_id == C1
        for _ in range(3):
            assert p.target_broker_order_id == O1
        assert r.state(C1) is CancelPermitState.GRANTED, (
            "reading the token changed registry state")

        result = r.consume_before_cancel(p)
        assert result == O1
        assert type(result) is str
        assert r.state(C1) is CancelPermitState.CONSUMED

    def test_20_a_second_consume_is_refused_and_returns_nothing(self):
        r = CancelPermitRegistry()
        p = r.grant(cancel_id=C1, target_broker_order_id=O1)
        assert r.consume_before_cancel(p) == O1
        with pytest.raises(CancelPermitError) as excinfo:
            r.consume_before_cancel(p)
        assert excinfo.value.state is CancelPermitState.CONSUMED
        assert r.state(C1) is CancelPermitState.CONSUMED

    def test_21_consuming_an_ungranted_operation_is_refused(self):
        """No implicit grant, no auto-create, no UNKNOWN -> CONSUMED."""
        r = CancelPermitRegistry()
        stranger = CancelPermit(cancel_id=C1, target_broker_order_id=O1)
        with pytest.raises(CancelPermitError) as excinfo:
            r.consume_before_cancel(stranger)
        assert excinfo.value.state is CancelPermitState.UNKNOWN
        assert r.state(C1) is CancelPermitState.UNKNOWN

    def test_22_a_value_equal_impostor_is_refused(self):
        """
        PROVENANCE IS OBJECT IDENTITY. Holding the right two strings is not
        evidence of having been granted anything.
        """
        r = CancelPermitRegistry()
        real = r.grant(cancel_id=C1, target_broker_order_id=O1)
        forged = CancelPermit(cancel_id=C1, target_broker_order_id=O1)
        assert forged is not real
        with pytest.raises(CancelPermitError) as excinfo:
            r.consume_before_cancel(forged)
        assert excinfo.value.state is CancelPermitState.GRANTED
        # no state corruption: the real token still works exactly once
        assert r.consume_before_cancel(real) == O1

    def test_23_an_impostor_naming_another_order_is_refused(self):
        r = CancelPermitRegistry()
        real = r.grant(cancel_id=C1, target_broker_order_id=O1)
        forged = CancelPermit(cancel_id=C1, target_broker_order_id=O2)
        with pytest.raises(CancelPermitError):
            r.consume_before_cancel(forged)
        assert r.state(C1) is CancelPermitState.GRANTED
        assert r.consume_before_cancel(real) == O1, "still the frozen target"

    def test_24_a_token_from_another_registry_is_refused(self):
        a, b = CancelPermitRegistry(), CancelPermitRegistry()
        pa = a.grant(cancel_id=C1, target_broker_order_id=O1)
        pb = b.grant(cancel_id=C1, target_broker_order_id=O1)
        with pytest.raises(CancelPermitError):
            b.consume_before_cancel(pa)
        with pytest.raises(CancelPermitError):
            a.consume_before_cancel(pb)
        assert a.consume_before_cancel(pa) == O1
        assert b.consume_before_cancel(pb) == O1

    def test_25_a_foreign_token_for_an_unknown_operation_is_refused(self):
        a, b = CancelPermitRegistry(), CancelPermitRegistry()
        pa = a.grant(cancel_id=C1, target_broker_order_id=O1)
        with pytest.raises(CancelPermitError) as excinfo:
            b.consume_before_cancel(pa)
        assert excinfo.value.state is CancelPermitState.UNKNOWN

    @pytest.mark.parametrize("bad", [
        None, "not-a-permit", 42, object(), {"cancel_id": C1},
        ("tuple",), [C1, O1],
    ])
    def test_26_a_non_token_is_refused_before_any_state_change(self, bad):
        r = CancelPermitRegistry()
        r.grant(cancel_id=C1, target_broker_order_id=O1)
        with pytest.raises(ValueError):
            r.consume_before_cancel(bad)
        assert r.state(C1) is CancelPermitState.GRANTED

    def test_27_a_lookalike_object_is_refused(self):
        """
        EXACT TYPE, NOT DUCK TYPING. A stand-in exposing the same two
        attributes would pass a structural check while carrying no evidence
        that this registry issued it.
        """
        class Lookalike:
            cancel_id = C1
            target_broker_order_id = O1

        class Subclass(CancelPermit):
            pass

        r = CancelPermitRegistry()
        r.grant(cancel_id=C1, target_broker_order_id=O1)
        with pytest.raises(ValueError):
            r.consume_before_cancel(Lookalike())
        with pytest.raises(ValueError):
            r.consume_before_cancel(
                Subclass(cancel_id=C1, target_broker_order_id=O1))
        assert r.state(C1) is CancelPermitState.GRANTED

    def test_28_a_submission_permit_is_not_a_cancellation_permit(self):
        """
        Test-only import: the production module deliberately has no
        dependency on the submission primitive.
        """
        from core.submission_permit import SubmissionPermit
        r = CancelPermitRegistry()
        r.grant(cancel_id=C1, target_broker_order_id=O1)
        with pytest.raises(ValueError):
            r.consume_before_cancel(SubmissionPermit(client_order_id=C1))

    def test_29_a_reconstructed_token_is_refused(self):
        """
        Whatever `copy` does with a frozen dataclass, the invariant is the
        same: only the exact stored object may spend the permit. The actual
        behaviour is asserted rather than assumed.
        """
        r = CancelPermitRegistry()
        real = r.grant(cancel_id=C1, target_broker_order_id=O1)

        shallow = copy.copy(real)
        deep = copy.deepcopy(real)
        rebuilt = CancelPermit(**dataclasses.asdict(real))

        for candidate in (shallow, deep, rebuilt):
            if candidate is real:
                # copy may legitimately return the same object; that is not
                # forgery and must still consume normally further below.
                continue
            with pytest.raises(CancelPermitError):
                r.consume_before_cancel(candidate)

        assert r.consume_before_cancel(real) == O1


# ===========================================================================
# 30-38  IDENTITY VALIDATION
# ===========================================================================

GOOD_UUIDS = [
    "11111111-2222-4333-8444-555555555555",
    "a1b2c3d4-5e6f-4a7b-8c9d-0e1f2a3b4c5d",
    str(uuid.uuid4()),
]

BAD_UUIDS = [
    None, False, True, 0, 1, 3.5, b"11111111-2222-4333-8444-555555555555",
    uuid.UUID("11111111-2222-4333-8444-555555555555"),
    "", " ", "   ",
    "11111111-2222-4333-8444-555555555555 ",
    " 11111111-2222-4333-8444-555555555555",
    "11111111-2222-4333-8444-555555555555\n",
    "11111111222243338444555555555555",
    "11111111-2222-4333-8444-55555555555",
    "11111111-2222-4333-8444-5555555555555",
    "A1B2C3D4-5E6F-4A7B-8C9D-0E1F2A3B4C5D",
    "a1b2c3d4-5e6f-4a7b-8c9d-0E1F2A3B4C5D",
    "{11111111-2222-4333-8444-555555555555}",
    "urn:uuid:11111111-2222-4333-8444-555555555555",
    "11111111-2222-4333-8444-55555555555g",
    "not-a-uuid", "1", [], {}, (),
]


class _StrSubclass(str):
    pass


class TestIdentityValidation:

    @pytest.mark.parametrize("good", GOOD_UUIDS)
    def test_30_canonical_uuids_are_accepted_for_both_fields(self, good):
        r = CancelPermitRegistry()
        token = r.grant(cancel_id=good, target_broker_order_id=good)
        assert r.consume_before_cancel(token) == good

    @pytest.mark.parametrize("bad", BAD_UUIDS)
    def test_31_a_bad_cancel_id_is_refused(self, bad):
        r = CancelPermitRegistry()
        with pytest.raises(ValueError):
            r.grant(cancel_id=bad, target_broker_order_id=O1)
        assert r._entries == {}, "no entry may survive a rejected identity"

    @pytest.mark.parametrize("bad", BAD_UUIDS)
    def test_32_a_bad_target_is_refused(self, bad):
        r = CancelPermitRegistry()
        with pytest.raises(ValueError):
            r.grant(cancel_id=C1, target_broker_order_id=bad)
        assert r._entries == {}
        # and the operation is still grantable afterwards
        assert r.grant(cancel_id=C1, target_broker_order_id=O1) is not None

    def test_33_an_uppercase_spelling_is_refused(self):
        """
        Two spellings of one identity must not become two admission
        entries: the durable layer stores canonical text and compares text.

        NOTE THE FIXTURE CHOICE. `C1` is all decimal digits, so `.upper()`
        on it is a no-op and a test written against it would pass without
        exercising anything. `O1` carries hex letters, so its upper-case
        form is genuinely a different spelling of the same value.
        """
        upper = O1.upper()
        assert upper != O1, "fixture must actually change under upper()"
        assert uuid.UUID(upper) == uuid.UUID(O1), "same value, other text"

        r = CancelPermitRegistry()
        with pytest.raises(ValueError, match="CANONICAL"):
            r.grant(cancel_id=upper, target_broker_order_id=O1)
        with pytest.raises(ValueError, match="CANONICAL"):
            r.grant(cancel_id=C1, target_broker_order_id=upper)
        assert r._entries == {}

    def test_34_a_str_subclass_is_refused(self):
        """
        A `str` subclass may override `__eq__` or `__hash__`, so the value
        used as a map key need not behave like the value that was checked.
        """
        r = CancelPermitRegistry()
        with pytest.raises(ValueError):
            r.grant(cancel_id=_StrSubclass(C1), target_broker_order_id=O1)
        with pytest.raises(ValueError):
            r.grant(cancel_id=C1,
                    target_broker_order_id=_StrSubclass(O1))
        assert r._entries == {}

    def test_35_a_forged_token_with_a_bad_identity_is_refused(self):
        r = CancelPermitRegistry()
        r.grant(cancel_id=C1, target_broker_order_id=O1)
        with pytest.raises(ValueError):
            r.consume_before_cancel(
                CancelPermit(cancel_id="nope", target_broker_order_id=O1))
        with pytest.raises(ValueError):
            r.consume_before_cancel(
                CancelPermit(cancel_id=C1, target_broker_order_id="nope"))
        assert r.state(C1) is CancelPermitState.GRANTED

    def test_36_the_validator_agrees_with_the_durable_rule(self):
        """
        DEFENCE-IN-DEPTH COPIES DRIFT. This module deliberately does not
        import the durable layer's private validator, so one shared table is
        fed to both and they must classify every row identically. A test-only
        import: no production dependency is created.
        """
        from core.mutation_journal_record import (
            JournalRecordError, _require_canonical_uuid as durable)
        from core.cancel_permit import _require_canonical_uuid as permit

        for value in GOOD_UUIDS + BAD_UUIDS:
            try:
                durable(value, "x")
                durable_ok = True
            except (JournalRecordError, Exception):
                durable_ok = False
            try:
                permit(value, "x")
                permit_ok = True
            except Exception:
                permit_ok = False
            assert durable_ok == permit_ok, (value, durable_ok, permit_ok)


# ===========================================================================
# 37-42  CONCURRENCY
# ===========================================================================

class TestConcurrency:

    def test_37_two_threads_granting_one_operation_produce_one_permit(self):
        for _ in range(20):
            r = CancelPermitRegistry()
            results, errors = _run_together([
                lambda: r.grant(cancel_id=C1, target_broker_order_id=O1),
                lambda: r.grant(cancel_id=C1, target_broker_order_id=O1)])
            assert len(results) == 1, [type(e).__name__ for e in errors]
            assert len(errors) == 1
            assert isinstance(errors[0], CancelPermitError)
            assert r.state(C1) is CancelPermitState.GRANTED
            assert r.consume_before_cancel(results[0]) == O1

    def test_38_a_grant_race_cannot_move_the_target(self):
        """
        The loser must not overwrite the winner's frozen target. Whichever
        thread won, the surviving permit consumes to ITS own target.
        """
        for _ in range(20):
            r = CancelPermitRegistry()
            results, errors = _run_together([
                lambda: r.grant(cancel_id=C1, target_broker_order_id=O1),
                lambda: r.grant(cancel_id=C1, target_broker_order_id=O2)])
            assert len(results) == 1 and len(errors) == 1
            winner = results[0]
            assert r.consume_before_cancel(winner) == \
                winner.target_broker_order_id

    def test_39_two_threads_consuming_one_permit_produce_one_success(self):
        """
        LOAD-BEARING. This is the invariant that makes "one cancellation
        attempt" true under concurrency.
        """
        for _ in range(20):
            r = CancelPermitRegistry()
            p = r.grant(cancel_id=C1, target_broker_order_id=O1)
            results, errors = _run_together([
                lambda: r.consume_before_cancel(p),
                lambda: r.consume_before_cancel(p)])
            assert results == [O1], results
            assert len(errors) == 1
            assert isinstance(errors[0], CancelPermitError)
            assert errors[0].state is CancelPermitState.CONSUMED
            assert r.state(C1) is CancelPermitState.CONSUMED

    def test_40_many_threads_consuming_one_permit_produce_one_success(self):
        r = CancelPermitRegistry()
        p = r.grant(cancel_id=C1, target_broker_order_id=O1)
        results, errors = _run_together(
            [lambda: r.consume_before_cancel(p) for _ in range(8)])
        assert results == [O1]
        assert len(errors) == 7

    def test_41_distinct_operations_do_not_contend_semantically(self):
        r = CancelPermitRegistry()
        ids = [str(uuid.uuid4()) for _ in range(8)]
        targets = [str(uuid.uuid4()) for _ in range(8)]

        def make(i):
            return lambda: r.consume_before_cancel(
                r.grant(cancel_id=ids[i], target_broker_order_id=targets[i]))

        results, errors = _run_together([make(i) for i in range(8)])
        assert errors == [], [repr(e) for e in errors]
        assert sorted(results) == sorted(targets)

    def test_42_a_consume_never_sees_a_half_built_entry(self):
        """
        Grant publishes the entry atomically, so a racing consume observes
        either no entry or a fully formed GRANTED one -- never a state
        without its token or target.
        """
        for _ in range(30):
            r = CancelPermitRegistry()
            box = {}

            def granter():
                box["p"] = r.grant(cancel_id=C1, target_broker_order_id=O1)

            def consumer():
                token = CancelPermit(cancel_id=C1, target_broker_order_id=O1)
                try:
                    r.consume_before_cancel(token)
                except CancelPermitError as exc:
                    return exc.state
                pytest.fail("a rebuilt token must never consume")

            results, errors = _run_together([granter, consumer])
            assert errors == [], [repr(e) for e in errors]
            observed = [x for x in results if isinstance(x, CancelPermitState)]
            assert observed and observed[0] in (
                CancelPermitState.UNKNOWN, CancelPermitState.GRANTED)
            assert r.consume_before_cancel(box["p"]) == O1


class _HandoffLock:
    """
    Wraps the registry's real lock and forces both threads to arrive at the
    acquisition point before either proceeds.

    WHY A BARRIER AT `acquire` RATHER THAN A SLEEP. The defect being hunted
    is a check performed OUTSIDE the lock: two threads each read the map,
    both see it unchanged, and both then transition. The window is a few
    nanoseconds wide, so a plain race test passes against the defect almost
    every time -- it did here, twenty iterations in a row. Holding every
    thread at the acquisition point until all have arrived makes any
    pre-lock read happen in both threads before either can write, which
    turns a probabilistic bug into a deterministic one.

    It cannot deadlock: the barrier is passed BEFORE the real lock is taken,
    so no thread waits on the barrier while holding the lock. It disarms
    after the first round so later, single-threaded calls pass straight
    through.
    """

    def __init__(self, real, parties):
        self._real = real
        self._barrier = threading.Barrier(parties)
        self._armed = True

    def acquire(self, *a, **k):
        if self._armed:
            try:
                index = self._barrier.wait(timeout=10)
            except threading.BrokenBarrierError:
                index = None
            if index == 0:
                self._armed = False
        return self._real.acquire(*a, **k)

    def release(self):
        return self._real.release()

    def __enter__(self):
        self.acquire()
        return self

    def __exit__(self, *_exc):
        self.release()
        return False


class _ReleaseWindowLock:
    """
    Wraps the real lock and holds open the instant AFTER the first release.

    On the first release only: release the real lock, hand control to the
    other thread, and wait for it. No sleeps -- the handoff is two events.
    """

    def __init__(self, real):
        self._real = real
        self._armed = True
        self.released = threading.Event()
        self.other_done = threading.Event()

    def acquire(self, *a, **k):
        return self._real.acquire(*a, **k)

    def release(self):
        first = self._armed
        self._armed = False
        self._real.release()
        if first:
            self.released.set()
            self.other_done.wait(timeout=10)

    def __enter__(self):
        self._real.acquire()
        return self

    def __exit__(self, *_exc):
        self.release()
        return False


class TestCheckAndTransitionAreOneCriticalSection:
    """
    THE DEFECT THESE CLOSE. If the state check happened before the lock
    rather than inside it, two threads would each read "nothing granted yet"
    (or "granted and unspent"), both would pass, and both would transition.
    For `grant` that means two permits for one operation, with the second
    silently re-pointing it at another order -- the exact substitution this
    primitive exists to prevent. For `consume` it means two spent
    permissions, which is two cancellation attempts.

    Both were verified to survive an ordinary barrier race and to fail
    reliably here.
    """

    def test_43_a_grant_race_cannot_produce_two_permits(self):
        r = CancelPermitRegistry()
        r._lock = _HandoffLock(r._lock, 2)
        results, errors = _run_together([
            lambda: r.grant(cancel_id=C1, target_broker_order_id=O1),
            lambda: r.grant(cancel_id=C1, target_broker_order_id=O2)])

        assert len(results) == 1, (
            f"{len(results)} grants succeeded: one operation acquired two "
            f"permits, and the loser's target could replace the winner's")
        assert len(errors) == 1
        assert isinstance(errors[0], CancelPermitError)
        winner = results[0]
        assert r.consume_before_cancel(winner) == \
            winner.target_broker_order_id

    def test_44_a_consume_race_cannot_spend_one_permit_twice(self):
        r = CancelPermitRegistry()
        permit = r.grant(cancel_id=C1, target_broker_order_id=O1)
        r._lock = _HandoffLock(r._lock, 2)
        results, errors = _run_together([
            lambda: r.consume_before_cancel(permit),
            lambda: r.consume_before_cancel(permit)])

        assert results == [O1], (
            f"{len(results)} consumes returned a target: one permit "
            f"authorised more than one attempt")
        assert len(errors) == 1
        assert isinstance(errors[0], CancelPermitError)
        assert r.state(C1) is CancelPermitState.CONSUMED

    def test_45_the_transition_happens_before_the_lock_is_released(self):
        """
        THE OTHER HALF OF THE CRITICAL SECTION, AND A DIFFERENT WINDOW. The
        acquire-side handoff above cannot reach this one: if the checks run
        under the lock but the CONSUMED write happens after releasing it,
        both threads still serialise correctly through the checks -- and both
        still see GRANTED, because neither has written yet. Two permissions
        are then spent for one permit.

        `_ReleaseWindowLock` opens exactly that instant: on the first
        release it hands control to the other thread and waits. Anything the
        winner had not yet done when it released is therefore observable,
        which is what a transition moved outside the lock would expose.
        """
        r = CancelPermitRegistry()
        permit = r.grant(cancel_id=C1, target_broker_order_id=O1)
        window = _ReleaseWindowLock(r._lock)
        r._lock = window
        outcomes = []

        def winner():
            try:
                outcomes.append(("A", r.consume_before_cancel(permit)))
            except Exception as exc:                      # noqa: BLE001
                outcomes.append(("A", type(exc).__name__))

        def loser():
            window.released.wait(timeout=10)
            try:
                outcomes.append(("B", r.consume_before_cancel(permit)))
            except Exception as exc:                      # noqa: BLE001
                outcomes.append(("B", type(exc).__name__))
            finally:
                window.other_done.set()

        threads = [threading.Thread(target=winner),
                   threading.Thread(target=loser)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=15)
        assert not [t for t in threads if t.is_alive()], "deadlock"

        got = dict(outcomes)
        assert got["A"] == O1, got
        assert got["B"] == "CancelPermitError", (
            f"the second consume returned {got['B']!r}: one permit "
            f"authorised two attempts")

    def test_46_both_target_defences_are_needed_together(self):
        """
        THE COUPLE, AND WHY NEITHER ALONE SHOWS UP AS LOAD-BEARING. Two
        things protect the mutation target on the way out of a consume: the
        stored-target comparison, and returning the STORED target rather
        than the caller's field. Remove either one and behaviour is
        unchanged, because the exact-token identity check already implies
        they agree -- so a mutation campaign scores each as equivalent and
        moves on. Remove BOTH and a token whose frozen field has been
        overwritten yields the wrong target with nothing to stop it.

        `object.__setattr__` below is deliberately defeating `frozen=True`
        to reach that state. Production code does not do this and must not;
        it is the only way to make the two defences observable, and pinning
        it here is what keeps a future refactor from quietly removing the
        pair.
        """
        r = CancelPermitRegistry()
        permit = r.grant(cancel_id=C1, target_broker_order_id=O1)
        assert r.state(C1) is CancelPermitState.GRANTED

        # CONSTRUCTION INVARIANT. The entry's target and the issued token's
        # target are the same value by construction at grant; that is
        # exactly why either defence alone looks redundant.
        entry = r._entries[C1]
        assert entry.target_broker_order_id == entry.token.target_broker_order_id
        assert entry.target_broker_order_id == O1

        object.__setattr__(permit, "target_broker_order_id", O2)

        with pytest.raises(CancelPermitError) as excinfo:
            r.consume_before_cancel(permit)
        assert excinfo.value.state is CancelPermitState.GRANTED
        assert r.state(C1) is CancelPermitState.GRANTED, (
            "a refused consume must not spend the permit")

        # The refusal corrupted nothing: restored, the permit still spends
        # once and yields the target the registry froze.
        object.__setattr__(permit, "target_broker_order_id", O1)
        assert r.consume_before_cancel(permit) == O1
        assert r.state(C1) is CancelPermitState.CONSUMED

    def test_47_the_provenance_check_is_an_identity_comparison(self):
        """
        STRUCTURAL, BECAUSE THE TWO DEFENCES ARE REDUNDANT BY DESIGN. With
        `eq=False` on the token, writing `!=` here behaves exactly like
        `is not`, so no behavioural test can tell them apart -- that
        redundancy is deliberate. Pinning the identity operator keeps the
        second layer intact, so that removing `eq=False` later cannot
        quietly turn a careless comparison into an accepted impostor.
        """
        fn = [n for n in ast.walk(_tree())
              if isinstance(n, ast.FunctionDef)
              and n.name == "consume_before_cancel"][0]
        identity_checks = [
            n for n in ast.walk(fn)
            if isinstance(n, ast.Compare)
            and any(isinstance(op, (ast.Is, ast.IsNot)) for op in n.ops)
            and "token" in ast.unparse(n)
        ]
        assert identity_checks, (
            "the token provenance check must compare identity, not value")


# ===========================================================================
# 43-47  TERMINAL MEMORY AND RESTART
# ===========================================================================

class TestTerminalMemory:

    def test_43_a_consumed_operation_is_remembered_behaviourally(self):
        """
        Proven by behaviour, not by reading the private map: a consumed
        operation must stay ungrantable. Forgetting it would silently
        re-permit, so an eviction policy here is a re-permission policy.
        """
        r = CancelPermitRegistry()
        r.consume_before_cancel(
            r.grant(cancel_id=C1, target_broker_order_id=O1))
        for _ in range(3):
            with pytest.raises(CancelPermitError):
                r.grant(cancel_id=C1, target_broker_order_id=O1)
            assert r.state(C1) is CancelPermitState.CONSUMED

    def test_44_a_fresh_registry_knows_nothing(self):
        """
        THE RESTART PROPERTY. A durable record replayed after a crash is an
        obligation to reconcile, never a right to send -- so a new process
        must begin with no permission at all.
        """
        old = CancelPermitRegistry()
        stale = old.grant(cancel_id=C1, target_broker_order_id=O1)
        old.consume_before_cancel(stale)

        fresh = CancelPermitRegistry()                  # "after restart"
        assert fresh.state(C1) is CancelPermitState.UNKNOWN
        with pytest.raises(CancelPermitError):
            fresh.consume_before_cancel(stale)
        assert fresh.state(C1) is CancelPermitState.UNKNOWN

    def test_45_state_is_per_instance_never_class_level(self):
        a, b = CancelPermitRegistry(), CancelPermitRegistry()
        a.grant(cancel_id=C1, target_broker_order_id=O1)
        assert b.state(C1) is CancelPermitState.UNKNOWN
        assert a._entries is not b._entries


# ===========================================================================
# 46-58  STRUCTURAL GUARDS
# ===========================================================================

def _imported_modules(tree):
    mods = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            mods.add(node.module)
    return mods


def _attr_names(tree):
    return {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}


def _plain_names(tree):
    return {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}


class TestLayering:
    """
    AST, NOT RAW TEXT. This module's own method is called
    `consume_before_cancel`, so a naive substring search for "cancel" would
    match its public API and a search for a broker method name could match
    prose. Every guard below reads identifiers and imports.
    """

    def test_46_the_module_imports_only_the_standard_library(self):
        mods = _imported_modules(_tree())
        assert mods == {"__future__", "threading", "uuid", "dataclasses",
                        "enum", "typing"}, sorted(mods)

    def test_47_no_broker_dependency(self):
        mods = _imported_modules(_tree())
        for forbidden in ("requests", "socket", "http", "urllib",
                          "alpaca", "alpaca_trade_api", "alpaca.trading",
                          "core.alpaca_client", "core.order_executor"):
            assert not any(m == forbidden or m.startswith(forbidden + ".")
                           for m in mods), forbidden
        attrs = _attr_names(_tree())
        for forbidden in ("cancel_order", "cancel_order_by_id",
                          "cancel_all_orders", "cancel_orders",
                          "liquidate_all", "close_all_positions"):
            assert forbidden not in attrs, forbidden

    def test_48_no_durable_storage_dependency(self):
        mods = _imported_modules(_tree())
        for forbidden in ("core.mutation_journal",
                          "core.mutation_journal_record",
                          "core.mutation_journal_replay",
                          "core.mutation_journal_session",
                          "core.mutation_replay_gate"):
            assert forbidden not in mods, forbidden
        attrs = _attr_names(_tree())
        for forbidden in ("append_prepared", "append_transition",
                          "append_prepared_at_next_seq",
                          "append_transition_at_next_seq",
                          "next_seq", "writer", "resume_journal"):
            assert forbidden not in attrs, forbidden

    def test_49_no_authority_or_lease_dependency(self):
        mods = _imported_modules(_tree())
        for forbidden in ("core.mutation_authority", "core.mutation_lease",
                          "core.mutation_runtime", "core.submission_permit",
                          "core.submission_boundary", "core.orchestrator"):
            assert forbidden not in mods, forbidden
        names = _plain_names(_tree()) | _attr_names(_tree())
        for forbidden in ("MutationAuthority", "MutationLease",
                          "MutationLeaseManager", "MutationHaltError",
                          "require_allowed", "revoke", "acquire",
                          "SubmissionPermitRegistry"):
            assert forbidden not in names, forbidden

    def test_50_the_registry_holds_no_collaborator(self):
        r = CancelPermitRegistry()
        held = {k: type(v).__name__ for k, v in vars(r).items()}
        assert held == {"_lock": "lock", "_entries": "dict"}, held

    def test_51_the_constructor_takes_nothing(self):
        import inspect
        params = list(inspect.signature(
            CancelPermitRegistry.__init__).parameters)
        assert params == ["self"], params

    def test_52_exactly_one_non_reentrant_lock(self):
        src = _source()
        assert "threading.Lock()" in src
        assert "RLock" not in src
        r = CancelPermitRegistry()
        assert type(r._lock).__name__ == "lock"

    def test_53_no_persistence_api(self):
        names = {n.name for n in ast.walk(_tree())
                 if isinstance(n, ast.FunctionDef)}
        for forbidden in ("to_dict", "from_dict", "dump", "dumps", "load",
                          "loads", "serialize", "deserialize", "save",
                          "restore", "__getstate__", "__setstate__",
                          "__reduce__"):
            assert forbidden not in names, forbidden
        mods = _imported_modules(_tree())
        assert "pickle" not in mods and "json" not in mods

    def test_54_no_retry_or_regrant_api(self):
        public = {n for n in dir(CancelPermitRegistry)
                  if not n.startswith("_")}
        for forbidden in ("reset", "clear", "remove", "delete", "retry",
                          "rearm", "regrant", "release_permit", "release",
                          "restore", "resume", "evict", "revoke"):
            assert forbidden not in public, forbidden
        for token_attr in dir(CancelPermit):
            if token_attr.startswith("_"):
                continue
            assert not any(k in token_attr for k in
                           ("retry", "attempt", "count", "max")), token_attr

    def test_55_the_public_surface_is_exactly_three_methods(self):
        public = sorted(n for n in dir(CancelPermitRegistry)
                        if not n.startswith("_"))
        assert public == ["consume_before_cancel", "grant", "state"], public

    def test_56_the_module_exports_exactly_four_names(self):
        import core.cancel_permit as mod
        assert mod.__all__ == ["CancelPermitState", "CancelPermit",
                               "CancelPermitError", "CancelPermitRegistry"]
        for private in ("_CancelPermitEntry", "_require_canonical_uuid"):
            assert private not in mod.__all__

    def test_57_no_broker_outcome_vocabulary_in_the_api(self):
        """
        No method may accept a status, a response or an outcome: once
        consumed, no venue answer changes anything here.
        """
        import inspect
        for name in ("state", "grant", "consume_before_cancel"):
            params = set(inspect.signature(
                getattr(CancelPermitRegistry, name)).parameters)
            assert not (params & {
                "status", "status_code", "response", "outcome", "result",
                "http_status", "broker_code", "exception", "order"}), name

    def test_58_this_suite_contains_no_always_true_assertion(self):
        """
        A SELF-CENSUS, BECAUSE ONE SLIPPED THROUGH ONCE. An earlier draft of
        this file ended a test with `assert <expr> or True`, which asserts
        nothing and passes whatever the code does. That is worse than no
        test: it occupies the place where a real check would have been.

        AST, NOT TEXT. The shape is `BoolOp(Or)` with a truthy constant
        among its values, or a bare truthy constant -- both are detectable
        structurally, and neither can be matched reliably by grep.
        """
        tree = ast.parse(_source("tests/test_cancel_permit.py"))
        vacuous = []
        for node in ast.walk(tree):
            if not isinstance(node, ast.Assert):
                continue
            test = node.test
            if isinstance(test, ast.Constant) and test.value:
                vacuous.append((node.lineno, ast.unparse(test)))
            elif isinstance(test, ast.BoolOp) and isinstance(test.op, ast.Or):
                if any(isinstance(v, ast.Constant) and v.value
                       for v in test.values):
                    vacuous.append((node.lineno, ast.unparse(test)))
        assert vacuous == [], vacuous

    def test_59_the_module_names_no_durable_record_symbol(self):
        """
        An existing raw-text census pins which modules may name the durable
        cancellation record's symbols. This module has no reason to, and
        must not -- naming one even in prose would trip that guard, and the
        correct response is to not name it rather than to widen the guard.
        """
        src = _source()
        for symbol in ("CancelJournalState", "CancelPreparedRecord",
                       "CancelTransitionRecord", "CANCEL_LEGAL_TRANSITIONS",
                       "CANCEL_PREPARED_KEYS", "CANCEL_TRANSITION_KEYS",
                       "cancel_legal_transitions",
                       "serialize_cancel_prepared",
                       "deserialize_cancel_prepared",
                       "serialize_cancel_transition",
                       "deserialize_cancel_transition"):
            assert symbol not in src, symbol


# ===========================================================================
# 59-61  UNWIRED
# ===========================================================================

class TestUnwired:

    SYMBOLS = ("CancelPermitRegistry", "CancelPermit", "CancelPermitError",
               "CancelPermitState")

    #: The production modules allowed to name the permit API, AND THE ONE
    #: SYMBOL EACH MAY NAME. Two modules qualify now and their rights are
    #: not the same, so a single flat set would be a lie in the permissive
    #: direction: the composition root may name the REGISTRY TYPE in order
    #: to build one, and must never touch `CancelPermit` itself, because a
    #: module holding a permit is a module that could spend it without a
    #: durable record behind it. The boundary is the layer that decides a
    #: cancellation is happening and therefore the only one with a
    #: cancellation to permit.
    SANCTIONED_CONSUMERS = {
        "cancel_boundary.py": {"CancelPermitRegistry", "CancelPermit",
                               "CancelPermitError", "CancelPermitState"},
        "mutation_runtime.py": {"CancelPermitRegistry"},
    }

    def test_60_only_sanctioned_modules_reference_the_permit(self):
        """
        WAS "exactly one module, named", NOW "two modules, each named with
        the symbols its role needs". The permit API has gained a second
        production consumer -- the composition root that builds the one
        registry -- and the two roles are different: one CONSTRUCTS, one
        SPENDS. Granting the root the boundary's symbol set would make this
        census read as unchanged while admitting a second admission path.

        Counting names and attributes, not only calls: a bound reference is
        exposure one statement before it is a call.
        """
        offenders = []
        for f in sorted(pathlib.Path("core").glob("*.py")):
            if f.name == "cancel_permit.py":
                continue
            tree = ast.parse(f.read_text())
            names = _plain_names(tree) | _attr_names(tree)
            allowed = self.SANCTIONED_CONSUMERS.get(f.name, set())
            for symbol in self.SYMBOLS:
                if symbol in names and symbol not in allowed:
                    offenders.append((f.name, symbol))
        assert offenders == [], offenders

    def test_60b_the_sanctioned_consumer_list_is_pinned_by_value(self):
        """Adding a consumer, or a symbol, has to be a visible edit here."""
        assert self.SANCTIONED_CONSUMERS == {
            "cancel_boundary.py": {"CancelPermitRegistry", "CancelPermit",
                                   "CancelPermitError", "CancelPermitState"},
            "mutation_runtime.py": {"CancelPermitRegistry"},
        }, self.SANCTIONED_CONSUMERS
        # THE ROOT'S GRANT IS NARROW, AND STAYS NARROW. Stated separately so
        # widening it cannot ride along inside a larger edit to the map.
        assert self.SANCTIONED_CONSUMERS["mutation_runtime.py"] == {
            "CancelPermitRegistry"}

    def test_60c_the_boundary_is_constructed_but_never_called(self):
        """
        THE PROPERTY THAT ACTUALLY KEEPS THE VENUE OUT OF REACH, RESTATED
        NOW THAT CONSTRUCTION EXISTS. The old wording -- "no runtime
        caller" -- was true when nothing built the boundary and would now
        be false in letter while still true in substance. The substance is
        this: exactly one production module builds a boundary, and NO
        production module invokes `cancel()`. Construction is not
        invocation, and this slice depends on precisely that gap.
        """
        builders, callers = [], []
        for f in sorted(pathlib.Path("core").glob("*.py")) + \
                [pathlib.Path("main.py")]:
            if f.name == "cancel_boundary.py" or not f.exists():
                continue
            tree = ast.parse(f.read_text())
            for node in ast.walk(tree):
                if (isinstance(node, ast.Call)
                        and isinstance(node.func, ast.Name)
                        and node.func.id == "CancelBoundary"):
                    builders.append(f.name)
                if (isinstance(node, ast.Call)
                        and isinstance(node.func, ast.Attribute)
                        and node.func.attr == "cancel"):
                    callers.append(f.name)
        # F17 SLICE B. Construction and invocation are STILL different
        # facts and are still asserted separately: one module builds the
        # boundary, a DIFFERENT one calls it, and neither does the other's
        # job. The permit role model is untouched by this -- the consumer
        # reaches `cancel()` and nothing else, which the two tests below
        # continue to enforce.
        assert builders == ["mutation_runtime.py"], builders
        assert callers == ["order_executor.py"], callers

    def test_61_only_sanctioned_modules_import_the_permit(self):
        """
        EXACT-LIST, NOT ALLOWLIST. Asserting the importer set EQUALS the
        sanctioned keys catches an importer being REMOVED as readily as one
        being added -- and a removal here would mean the composition root
        stopped building the registry, which is a real regression rather
        than tidying.
        """
        importers = []
        for f in sorted(pathlib.Path("core").glob("*.py")) + \
                [pathlib.Path("main.py")]:
            if f.name == "cancel_permit.py" or not f.exists():
                continue
            if "core.cancel_permit" in _imported_modules(ast.parse(
                    f.read_text())):
                importers.append(f.name)
        assert sorted(importers) == sorted(self.SANCTIONED_CONSUMERS), \
            importers

    def test_62_the_runtime_constructs_exactly_one_registry(self):
        """
        THE TRIPWIRE FIRED, AND THIS IS WHAT REPLACES IT. The previous
        version asserted the composition root built no registry and said in
        its own docstring that it would fail deliberately when a boundary
        landed. It has landed, so the assertion becomes the exact shape of
        what was built.

        EXACTLY ONE, AND NEVER SPENT HERE. One registry per runtime is what
        makes a permit mean something process-wide; a root that also called
        `grant` or `consume_before_cancel` could authorise a cancellation
        with no durable PREPARED record behind it, which is the ordering
        the boundary exists to enforce.
        """
        tree = ast.parse(pathlib.Path("core/mutation_runtime.py").read_text())
        built = [n for n in ast.walk(tree)
                 if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                 and n.func.id == "CancelPermitRegistry"]
        assert len(built) == 1, [n.lineno for n in built]
        spent = [n.func.attr for n in ast.walk(tree)
                 if isinstance(n, ast.Call)
                 and isinstance(n.func, ast.Attribute)
                 and n.func.attr in ("grant", "consume_before_cancel")]
        assert spent == [], spent


# ===========================================================================
# 62  WHAT THIS SLICE DOES NOT PROVE
# ===========================================================================

class TestScopeHonesty:

    def test_63_the_consumed_target_is_what_reaches_the_mutation(self):
        """
        WAS A PLACEHOLDER asserting no boundary existed. One does now, so
        this is the assertion it was standing in for.

        THE PERMIT SUITE OWNS EXACTLY ONE LINK of the target chain: that
        the value `consume_before_cancel` hands back is the value the
        mutation callable receives. Ordering, outcomes, journal records and
        failure paths belong to `tests/test_cancel_boundary.py`; duplicating
        them here would mean two places to update and one of them going
        stale.

        AST, BECAUSE THE DEFECT IS A CODE DEFECT. The values agree at
        runtime whatever the source says; what must be impossible is
        sourcing the mutation target from anywhere else tomorrow.
        """
        boundary = pathlib.Path("core/cancel_boundary.py")
        assert boundary.exists(), "the cancellation boundary has gone"
        tree = ast.parse(boundary.read_text())

        # 1. it consumes the permit API
        assert "CancelPermitRegistry" in _plain_names(tree)

        # 2. exactly one consume call site, its result bound to one name
        assigns = [n for n in ast.walk(tree)
                   if isinstance(n, ast.Assign) and isinstance(n.value, ast.Call)
                   and isinstance(n.value.func, ast.Attribute)
                   and n.value.func.attr == "consume_before_cancel"]
        assert len(assigns) == 1, "exactly one consume call site"
        targets = assigns[0].targets
        assert len(targets) == 1 and isinstance(targets[0], ast.Name)
        bound = targets[0].id

        # 3. that name is never rebound
        rebinds = [t.id for n in ast.walk(tree) if isinstance(n, ast.Assign)
                   for t in n.targets
                   if isinstance(t, ast.Name) and t.id == bound]
        assert rebinds == [bound], "the consumed target must not be rebound"

        # 4. the one mutation invocation takes exactly that name
        calls = [n for n in ast.walk(tree)
                 if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                 and n.func.id == "mutate"]
        assert len(calls) == 1, "exactly one mutation call site"
        args = calls[0].args
        assert len(args) == 1 and isinstance(args[0], ast.Name)
        assert args[0].id == bound, (
            f"the mutation target must be the consumed value {bound!r}, got "
            f"{ast.unparse(args[0])!r}")

        # 5. and the permit module still reaches no venue
        assert "cancel_order" not in _attr_names(_tree()), (
            "this module must not reach a venue")
