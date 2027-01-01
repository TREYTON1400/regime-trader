"""
tests/test_order_intent.py -- audit F17-2, broker-order intent identity.

Offline, deterministic and pure. `core.order_intent` performs no I/O, so no
test here needs a broker, a network, a filesystem or a clock, and the guards
below PROVE that rather than assuming it.

WHAT F17-2 IS. A correlation identity for ONE INTENDED BROKER ORDER, finer
than `trade_id` (R2-B3b submits a second broker order under the same trade)
and coarser than a transport attempt (every retry of the same intended order
must keep the same identity).

WHAT IT IS NOT. Not an idempotency key. Alpaca's duplicate-client_order_id
semantics are UNDOCUMENTED and were deliberately not tested in the F17 paper
probe, and nothing in this module or these tests depends on them.

NOT WIRED. At F17-2 no production caller uses this module.
`TestNotWired` asserts that, so the step cannot drift into F17-3/F17-5 work
without a test failing.
"""
from __future__ import annotations

import ast
import pathlib
import re
import socket
import uuid

import pytest

from core.order_intent import (
    CLIENT_ORDER_ID_MAX_LENGTH,
    CLIENT_ORDER_ID_PATTERN,
    CLIENT_ORDER_ID_SCHEMA,
    MAX_ORDINAL,
    IntentKind,
    OrderIntent,
    OrderIntentError,
    encode_client_order_id,
    new_intent,
)
from tests import f17_tripwire as tw

# A fixed, canonical uuid4 text. Hardcoded rather than generated so every
# assertion below is reproducible byte-for-byte across runs and machines.
TRADE_A = "81753ae0-5dbc-4db3-97f9-1769a59f0b61"
TRADE_B = "3b4da4a7-ac85-4ea4-956c-6be08b548e17"
HEX_A = "81753ae05dbc4db397f91769a59f0b61"


def _repo_root() -> pathlib.Path:
    """Repository root, independent of the working directory."""
    return pathlib.Path(__file__).resolve().parent.parent


#: Modules that talk to the broker or drive order submission. None may reach
#: the identity or journal layer, directly or transitively. `alpaca_client`
#: is included despite its F17-3b account-identity accessor: supplying an
#: account UUID does not make it a journal consumer.
BROKER_FACING = (
    "order_executor", "orchestrator", "alpaca_client",
    "market_data", "risk_manager", "position_tracker",
)


def _core_import_graph() -> dict:
    """
    Direct `core.*` import edges for every module in `core/`, from the AST.

    Parsed rather than grepped: a name inside a comment or docstring is not
    an import, and a function-local import -- which this repository uses
    deliberately -- still is.
    """
    graph = {}
    for path in sorted((_repo_root() / "core").glob("*.py")):
        deps = set()
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.ImportFrom) and node.module:
                parts = node.module.split(".")
                if parts[0] == "core" and len(parts) > 1:
                    deps.add(parts[1])
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    parts = alias.name.split(".")
                    if parts[0] == "core" and len(parts) > 1:
                        deps.add(parts[1])
        graph[path.stem] = deps
    return graph


def _reachable(graph: dict, start: str) -> set:
    """Every core module reachable from *start*, transitively."""
    seen, stack = set(), [start]
    while stack:
        for dep in graph.get(stack.pop(), ()):
            if dep not in seen:
                seen.add(dep)
                stack.append(dep)
    return seen


# ---------------------------------------------------------------------------
# Offline guards
# ---------------------------------------------------------------------------

_RAW_CONNECT = socket.socket.connect
_RAW_CONNECT_EX = socket.socket.connect_ex


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    def _refuse(*_a, **_k):
        raise AssertionError("network access attempted in an offline test")
    monkeypatch.setattr(socket.socket, "connect", _refuse, raising=True)
    monkeypatch.setattr(socket.socket, "connect_ex", _refuse, raising=True)
    yield


class TestOfflineGuardPositiveControl:
    """The guard must be proven live, not assumed."""

    def test_guard_refuses_a_real_connect(self):
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            with pytest.raises(AssertionError, match="network access attempted"):
                sock.connect(("127.0.0.1", 9))
            with pytest.raises(AssertionError, match="network access attempted"):
                sock.connect_ex(("127.0.0.1", 9))
        finally:
            sock.close()

    def test_guard_is_installed_on_the_type(self):
        assert socket.socket.connect is not _RAW_CONNECT
        assert socket.socket.connect_ex is not _RAW_CONNECT_EX


# ---------------------------------------------------------------------------
# A / B / C -- determinism and distinctness
# ---------------------------------------------------------------------------

class TestDeterminismAndDistinctness:

    def test_01_same_inputs_give_same_identity_and_id(self):
        """A: identical inputs -> identical identity and client_order_id."""
        a = new_intent(TRADE_A, IntentKind.ENTRY, 1)
        b = new_intent(TRADE_A, IntentKind.ENTRY, 1)
        assert a == b
        assert encode_client_order_id(a) == encode_client_order_id(b)

    def test_02_encoding_is_stable_across_many_calls(self):
        """A: repeated encoding never drifts."""
        intent = new_intent(TRADE_A, IntentKind.ENTRY, 1)
        first = encode_client_order_id(intent)
        assert {encode_client_order_id(intent) for _ in range(50)} == {first}

    def test_03_exact_expected_shape(self):
        """The shape is pinned, not merely 'some string'."""
        intent = new_intent(TRADE_A, IntentKind.BOUNDED_BUY_RETRY, 1)
        assert encode_client_order_id(intent) == f"rt1-{HEX_A}-bq-1"

    def test_04_schema_prefix_present(self):
        intent = new_intent(TRADE_A, IntentKind.ENTRY, 1)
        assert encode_client_order_id(intent).startswith(
            CLIENT_ORDER_ID_SCHEMA + "-")

    def test_05_different_kind_gives_different_id(self):
        """B: kind participates in the identity."""
        ids = {
            encode_client_order_id(new_intent(TRADE_A, kind, 1))
            for kind in IntentKind
        }
        assert len(ids) == len(list(IntentKind))

    def test_06_different_ordinal_gives_different_id(self):
        """C: ordinal participates in the identity."""
        ids = {
            encode_client_order_id(
                new_intent(TRADE_A, IntentKind.REBALANCE_LEG, n))
            for n in range(1, 26)
        }
        assert len(ids) == 25

    def test_07_different_trade_gives_different_id(self):
        a = encode_client_order_id(new_intent(TRADE_A, IntentKind.ENTRY, 1))
        b = encode_client_order_id(new_intent(TRADE_B, IntentKind.ENTRY, 1))
        assert a != b

    def test_08_all_three_fields_are_load_bearing(self):
        """No two of the three fields determine the identity alone."""
        base = new_intent(TRADE_A, IntentKind.ENTRY, 1)
        variants = [
            new_intent(TRADE_B, IntentKind.ENTRY, 1),
            new_intent(TRADE_A, IntentKind.CLOSE, 1),
            new_intent(TRADE_A, IntentKind.ENTRY, 2),
        ]
        base_id = encode_client_order_id(base)
        for v in variants:
            assert encode_client_order_id(v) != base_id


# ---------------------------------------------------------------------------
# D / E / F -- the cases that motivated the model
# ---------------------------------------------------------------------------

class TestGranularityCases:

    def test_09_one_trade_spans_entry_and_bounded_retry(self):
        """
        D/E: the case `trade_id` alone cannot express. R2-B3b submits a
        genuinely new broker order under the SAME trade, and the two must be
        distinguishable.
        """
        entry = new_intent(TRADE_A, IntentKind.ENTRY, 1)
        retry = new_intent(TRADE_A, IntentKind.BOUNDED_BUY_RETRY, 1)
        assert entry.trade_id == retry.trade_id
        assert entry != retry
        assert encode_client_order_id(entry) != encode_client_order_id(retry)

    def test_10_market_retry_distinct_from_bounded_retry_and_entry(self):
        """Both retry paths are distinct from each other and from entry."""
        ids = {
            encode_client_order_id(new_intent(TRADE_A, k, 1))
            for k in (IntentKind.ENTRY,
                      IntentKind.BOUNDED_BUY_RETRY,
                      IntentKind.MARKET_RETRY)
        }
        assert len(ids) == 3

    def test_11_second_bounded_retry_is_a_new_intent(self):
        """A further retry under the same trade/kind advances the ordinal."""
        first = new_intent(TRADE_A, IntentKind.BOUNDED_BUY_RETRY, 1)
        second = new_intent(TRADE_A, IntentKind.BOUNDED_BUY_RETRY, 2)
        assert encode_client_order_id(first) != encode_client_order_id(second)

    def test_12_rebalance_legs_preserve_the_supplied_ordinals(self):
        """
        F: ten legs of one batch encode distinctly, and each id carries back
        the exact ordinal the CALLER supplied for that leg.

        WHAT THIS DOES AND DOES NOT CLAIM. F17-2 neither allocates nor
        determines rebalance ordering -- the caller owns assigning a leg its
        ordinal, and this module imposes no order. What is asserted here is
        only the property that belongs to this module: a supplied identity
        is preserved deterministically and distinctly.

        An earlier version of this test asserted
        `batch == sorted(set(batch), key=batch.index)`, which is identically
        true for any list of distinct elements -- sorting a set by
        first-occurrence index in the original list reconstructs that list.
        Since the line above it already asserted distinctness, the ordering
        assertion could only fail in a state already excluded: it was
        tautological, and worse, it advertised ordering coverage it did not
        provide. The assertions below are behavioural instead.
        """
        legs = list(range(1, 11))
        batch = [
            encode_client_order_id(
                new_intent(TRADE_A, IntentKind.REBALANCE_LEG, leg))
            for leg in legs
        ]

        # Ten legs, ten distinct identities.
        assert len(batch) == 10
        assert len(set(batch)) == 10

        # Each id corresponds to the ordinal supplied for THAT leg, and the
        # final encoded field is exactly that ordinal.
        for leg, encoded in zip(legs, batch):
            assert encoded.split("-")[-1] == str(leg)
            assert encoded == f"rt1-{HEX_A}-rb-{leg}"

        # Recreating the same sequence reproduces the same sequence of ids.
        again = [
            encode_client_order_id(
                new_intent(TRADE_A, IntentKind.REBALANCE_LEG, leg))
            for leg in legs
        ]
        assert again == batch

        # A REVERSED caller sequence yields the correspondingly reversed
        # identities -- the supplied order is carried through, never
        # silently normalised or re-sorted by this module.
        reversed_batch = [
            encode_client_order_id(
                new_intent(TRADE_A, IntentKind.REBALANCE_LEG, leg))
            for leg in reversed(legs)
        ]
        assert reversed_batch == list(reversed(batch))
        assert reversed_batch != batch
        assert [e.split("-")[-1] for e in reversed_batch] == \
            [str(leg) for leg in reversed(legs)]

    def test_13_transport_retries_reuse_one_identity(self):
        """
        The coarser-than-an-attempt half of the contract: an identity is
        minted once for an intended order and reused, so five transport
        attempts of the SAME order carry one id.
        """
        intent = new_intent(TRADE_A, IntentKind.ENTRY, 1)
        attempts = [encode_client_order_id(intent) for _ in range(5)]
        assert len(set(attempts)) == 1

    def test_14_every_audited_submission_path_has_a_kind(self):
        """All eight `submit_order` sites the F17 audit mapped are covered."""
        assert len(list(IntentKind)) == 8
        assert {k.value for k in IntentKind} == {
            "en", "br", "cl", "bq", "mr", "mo", "lo", "rb"}


# ---------------------------------------------------------------------------
# G / H / I -- output contract
# ---------------------------------------------------------------------------

class TestOutputContract:

    def test_15_matches_conservative_charset(self):
        """G: `^[a-z0-9-]+$` for every kind and a range of ordinals."""
        for kind in IntentKind:
            for ordinal in (1, 2, 9, 10, 99, 1000, MAX_ORDINAL):
                encoded = encode_client_order_id(
                    new_intent(TRADE_A, kind, ordinal))
                assert re.match(r"^[a-z0-9-]+$", encoded), encoded
                assert CLIENT_ORDER_ID_PATTERN.match(encoded)

    def test_16_within_length_ceiling(self):
        """H: <=128 characters, including the largest legal ordinal."""
        for kind in IntentKind:
            for ordinal in (1, MAX_ORDINAL):
                encoded = encode_client_order_id(
                    new_intent(TRADE_A, kind, ordinal))
                assert len(encoded) <= CLIENT_ORDER_ID_MAX_LENGTH

    def test_17_worst_case_length_is_far_inside_the_ceiling(self):
        """The bound is provable, not merely plausible."""
        worst = max(
            len(encode_client_order_id(new_intent(TRADE_A, k, MAX_ORDINAL)))
            for k in IntentKind
        )
        assert worst == 46
        assert worst < CLIENT_ORDER_ID_MAX_LENGTH

    def test_18_no_slash_and_no_uppercase_ever(self):
        """I: the F13-shaped hazard cannot enter the identifier."""
        for kind in IntentKind:
            encoded = encode_client_order_id(new_intent(TRADE_A, kind, 7))
            assert "/" not in encoded
            assert encoded == encoded.lower()

    def test_19_no_symbol_price_or_quantity_is_embedded(self):
        """
        I: nothing market-related is encodable, because the model has no
        field for it -- proven structurally, via the field names.
        """
        assert OrderIntent._fields == ("trade_id", "kind", "ordinal")
        encoded = encode_client_order_id(
            new_intent(TRADE_A, IntentKind.ENTRY, 1))
        for forbidden in ("btc", "usd", "eth", "sol", "spy", "buy", "sell"):
            assert forbidden not in encoded

    def test_20_uuid_hex_is_carried_whole(self):
        """Full 128 bits present: entropy is the uuid4's, undiminished."""
        encoded = encode_client_order_id(
            new_intent(TRADE_A, IntentKind.ENTRY, 1))
        assert HEX_A in encoded
        assert len(HEX_A) == 32
        assert uuid.UUID(hex=HEX_A) == uuid.UUID(TRADE_A)

    def test_21_hyphenated_uuid_is_not_used_in_the_output(self):
        """
        The separator must not appear inside a field, or the string becomes
        ambiguous to parse later.
        """
        encoded = encode_client_order_id(
            new_intent(TRADE_A, IntentKind.ENTRY, 1))
        assert TRADE_A not in encoded
        assert encoded.count("-") == 3


# ---------------------------------------------------------------------------
# J -- value-object semantics
# ---------------------------------------------------------------------------

class TestValueObjectSemantics:

    def test_22_equality_and_hash_are_stable(self):
        """J: usable as a dict/set key, which F17-3 will rely on."""
        a = new_intent(TRADE_A, IntentKind.ENTRY, 1)
        b = new_intent(TRADE_A, IntentKind.ENTRY, 1)
        assert a == b
        assert hash(a) == hash(b)
        assert len({a, b}) == 1
        assert {a: "x"}[b] == "x"

    def test_23_distinct_intents_are_distinct_keys(self):
        a = new_intent(TRADE_A, IntentKind.ENTRY, 1)
        b = new_intent(TRADE_A, IntentKind.BOUNDED_BUY_RETRY, 1)
        assert a != b
        assert len({a, b}) == 2

    def test_24_is_immutable(self):
        """An identity that could mutate post-submission is worse than none."""
        intent = new_intent(TRADE_A, IntentKind.ENTRY, 1)
        with pytest.raises(AttributeError):
            intent.ordinal = 2                      # type: ignore[misc]
        with pytest.raises(AttributeError):
            intent.trade_id = TRADE_B               # type: ignore[misc]

    def test_25_is_loggable_and_readable(self):
        intent = new_intent(TRADE_A, IntentKind.ENTRY, 1)
        text = repr(intent)
        assert "OrderIntent" in text
        assert TRADE_A in text
        assert "ENTRY" in text

    def test_26_decomposes_to_its_fields_but_is_not_json_ready(self):
        """
        The tuple/dict views expose the fields, but `kind` is an ENUM MEMBER
        in both -- so neither is directly JSON-encodable. Pinned here
        because F17-3 will serialise this object, and an earlier version of
        this test claimed it "serialises naturally as a tuple", which is
        false in the sense that matters.
        """
        import json

        intent = new_intent(TRADE_A, IntentKind.BOUNDED_BUY_RETRY, 3)

        # The fields are reachable...
        assert tuple(intent) == (TRADE_A, IntentKind.BOUNDED_BUY_RETRY, 3)
        assert intent._asdict()["ordinal"] == 3
        # ...but `kind` is the member itself, not a scalar.
        assert intent._asdict()["kind"] is IntentKind.BOUNDED_BUY_RETRY
        assert not isinstance(intent._asdict()["kind"], str)

        # So the naive encodings FAIL. This is the correction.
        with pytest.raises(TypeError, match="not JSON serializable"):
            json.dumps(tuple(intent))
        with pytest.raises(TypeError, match="not JSON serializable"):
            json.dumps(intent._asdict())

    def test_26b_explicit_value_mapping_is_what_f17_3_must_do(self):
        """
        The contract F17-3 has to implement: persist `kind.value`, and map
        `kind.value -> IntentKind` on the way back. No serialiser is
        provided by F17-2; this only pins that the round trip is possible.
        """
        import json

        intent = new_intent(TRADE_A, IntentKind.BOUNDED_BUY_RETRY, 3)

        payload = {
            "trade_id": intent.trade_id,
            "kind": intent.kind.value,          # NOT .name, NOT str(kind)
            "ordinal": intent.ordinal,
            "schema": CLIENT_ORDER_ID_SCHEMA,
        }
        encoded = json.dumps(payload)           # works, unlike the above
        restored_fields = json.loads(encoded)

        restored = new_intent(
            restored_fields["trade_id"],
            IntentKind(restored_fields["kind"]),
            restored_fields["ordinal"],
        )
        assert restored == intent
        assert encode_client_order_id(restored) == \
            encode_client_order_id(intent)

    def test_26c_name_based_serialisation_is_the_fragile_choice(self):
        """
        Why the contract names `kind.value`: the name-based forms carry the
        MEMBER NAME, which a rename would change while the encoded identity
        stayed the same. Value-based serialisation survives a rename;
        name-based does not.
        """
        intent = new_intent(TRADE_A, IntentKind.BOUNDED_BUY_RETRY, 3)
        assert intent.kind.value == "bq"
        assert intent.kind.name == "BOUNDED_BUY_RETRY"
        assert str(intent.kind) == "IntentKind.BOUNDED_BUY_RETRY"
        # The value is what the encoded identity is built from.
        assert encode_client_order_id(intent).split("-")[-2] == \
            intent.kind.value
        assert intent.kind.name not in encode_client_order_id(intent)


# ---------------------------------------------------------------------------
# K / L -- fail closed on bad input
# ---------------------------------------------------------------------------

class TestTradeIdValidation:

    def test_27_empty_trade_id_refused(self):
        """K"""
        with pytest.raises(OrderIntentError, match="empty string"):
            new_intent("", IntentKind.ENTRY, 1)

    @pytest.mark.parametrize("bad", [
        "not-a-uuid",
        "81753ae0-5dbc-4db3-97f9",                    # truncated
        "81753ae0-5dbc-4db3-97f9-1769a59f0b61-extra",
        "zzzzzzzz-5dbc-4db3-97f9-1769a59f0b61",       # non-hex
        "   ",
        "../../etc/passwd",
        "rt1-deadbeef-en-1",
    ])
    def test_28_malformed_trade_ids_refused(self, bad):
        """K: malformed input fails closed, never sanitised."""
        with pytest.raises(OrderIntentError):
            new_intent(bad, IntentKind.ENTRY, 1)

    @pytest.mark.parametrize("noncanonical", [
        "81753AE0-5DBC-4DB3-97F9-1769A59F0B61",        # uppercase
        "{81753ae0-5dbc-4db3-97f9-1769a59f0b61}",      # braced
        "urn:uuid:81753ae0-5dbc-4db3-97f9-1769a59f0b61",
        HEX_A,                                         # unhyphenated
    ])
    def test_29_noncanonical_uuids_refused_not_normalised(self, noncanonical):
        """
        These all PARSE as UUIDs. They are refused anyway, so two
        distinguishable trade_id strings can never collapse onto one
        broker-order identity.
        """
        with pytest.raises(OrderIntentError, match="CANONICAL"):
            new_intent(noncanonical, IntentKind.ENTRY, 1)

    @pytest.mark.parametrize("bad", [None, 123, 1.5, True, False,
                                     b"81753ae0", ["x"], {"x": 1},
                                     uuid.UUID(TRADE_A)])
    def test_30_non_string_trade_ids_refused(self, bad):
        """Including a real UUID OBJECT: no coercion, even from the right type."""
        with pytest.raises(OrderIntentError):
            new_intent(bad, IntentKind.ENTRY, 1)      # type: ignore[arg-type]

    def test_31_injection_attempt_cannot_reach_the_output(self):
        """An untrusted string cannot become a client_order_id."""
        hostile = "81753ae0-5dbc-4db3-97f9-1769a59f0b61/../../BTC/USD"
        with pytest.raises(OrderIntentError):
            new_intent(hostile, IntentKind.ENTRY, 1)
        with pytest.raises(OrderIntentError):
            encode_client_order_id(
                OrderIntent(trade_id=hostile, kind=IntentKind.ENTRY,
                            ordinal=1))


class TestKindValidation:

    @pytest.mark.parametrize("bad", ["en", "entry", None, 1, True,
                                     "ENTRY", object()])
    def test_32_non_member_kinds_refused(self, bad):
        """A raw token is refused even when it matches a member value."""
        with pytest.raises(OrderIntentError, match="IntentKind"):
            new_intent(TRADE_A, bad, 1)               # type: ignore[arg-type]


class TestOrdinalValidation:

    def test_33_zero_refused(self):
        """L"""
        with pytest.raises(OrderIntentError, match=">= 1"):
            new_intent(TRADE_A, IntentKind.ENTRY, 0)

    @pytest.mark.parametrize("bad", [-1, -1000])
    def test_34_negative_refused(self, bad):
        """L"""
        with pytest.raises(OrderIntentError, match=">= 1"):
            new_intent(TRADE_A, IntentKind.ENTRY, bad)

    @pytest.mark.parametrize("bad", [True, False])
    def test_35_bool_refused(self, bad):
        """
        L: `isinstance(True, int)` is True, so an unguarded check would
        accept True as ordinal 1 and alias two different intents.
        """
        with pytest.raises(OrderIntentError, match="boolean"):
            new_intent(TRADE_A, IntentKind.ENTRY, bad)

    @pytest.mark.parametrize("bad", [1.0, 2.5, "1", None, [1], object()])
    def test_36_non_int_refused(self, bad):
        """L: no coercion -- 1.0 and '1' must not become the ordinal 1."""
        with pytest.raises(OrderIntentError, match="positive int"):
            new_intent(TRADE_A, IntentKind.ENTRY, bad)  # type: ignore[arg-type]

    def test_37_oversized_ordinal_refused(self):
        """Keeps the encoded length provably bounded."""
        with pytest.raises(OrderIntentError, match="<="):
            new_intent(TRADE_A, IntentKind.ENTRY, MAX_ORDINAL + 1)

    def test_38_max_ordinal_itself_is_accepted(self):
        """Boundary is inclusive, and still encodes inside the ceiling."""
        encoded = encode_client_order_id(
            new_intent(TRADE_A, IntentKind.ENTRY, MAX_ORDINAL))
        assert encoded.endswith(f"-{MAX_ORDINAL}")
        assert len(encoded) <= CLIENT_ORDER_ID_MAX_LENGTH


class TestEncoderRevalidates:
    """
    `OrderIntent` is a NamedTuple, so `new_intent` can be bypassed. The
    encoder must not trust what it is handed.
    """

    @pytest.mark.parametrize("bad_intent", [
        OrderIntent(trade_id="", kind=IntentKind.ENTRY, ordinal=1),
        OrderIntent(trade_id="nope", kind=IntentKind.ENTRY, ordinal=1),
        OrderIntent(trade_id=TRADE_A, kind="en", ordinal=1),
        OrderIntent(trade_id=TRADE_A, kind=IntentKind.ENTRY, ordinal=0),
        OrderIntent(trade_id=TRADE_A, kind=IntentKind.ENTRY, ordinal=-5),
        OrderIntent(trade_id=TRADE_A, kind=IntentKind.ENTRY, ordinal=True),
        OrderIntent(trade_id=TRADE_A, kind=IntentKind.ENTRY, ordinal=1.0),
        OrderIntent(trade_id=TRADE_A, kind=IntentKind.ENTRY,
                    ordinal=MAX_ORDINAL + 1),
    ])
    def test_39_directly_built_bad_intents_refused_at_encode(self, bad_intent):
        with pytest.raises(OrderIntentError):
            encode_client_order_id(bad_intent)

    @pytest.mark.parametrize("bad", [None, "rt1-x-en-1", 42,
                                     (TRADE_A, IntentKind.ENTRY, 1)])
    def test_40_non_intent_input_refused(self, bad):
        """A plain tuple of the right shape is not an OrderIntent."""
        with pytest.raises(OrderIntentError, match="OrderIntent"):
            encode_client_order_id(bad)               # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# M / N / O / P -- purity
# ---------------------------------------------------------------------------

class TestPurity:

    def test_41_no_randomness_during_encoding(self, monkeypatch):
        """
        M: sensitivity control. Every random and uuid source is replaced
        with a raiser, so encoding cannot quietly draw entropy.
        """
        import random

        def _boom(*_a, **_k):
            raise AssertionError("randomness used during encoding")

        monkeypatch.setattr(uuid, "uuid4", _boom)
        monkeypatch.setattr(uuid, "uuid1", _boom)
        monkeypatch.setattr(random, "random", _boom)
        monkeypatch.setattr(random, "randint", _boom)
        monkeypatch.setattr("os.urandom", _boom)

        intent = new_intent(TRADE_A, IntentKind.ENTRY, 1)
        assert encode_client_order_id(intent) == f"rt1-{HEX_A}-en-1"

    def test_42_no_clock_during_encoding(self, monkeypatch):
        """The identity must not vary with time."""
        import time

        def _boom(*_a, **_k):
            raise AssertionError("clock used during encoding")

        monkeypatch.setattr(time, "time", _boom)
        monkeypatch.setattr(time, "monotonic", _boom)

        intent = new_intent(TRADE_A, IntentKind.CLOSE, 2)
        assert encode_client_order_id(intent) == f"rt1-{HEX_A}-cl-2"

    def test_43_sensitivity_control_for_the_randomness_guard(self, monkeypatch):
        """
        The guard in test_41 must be capable of firing, or that test proves
        nothing. Patch the same target and confirm a call does raise.
        """
        def _boom(*_a, **_k):
            raise AssertionError("randomness used during encoding")

        monkeypatch.setattr(uuid, "uuid4", _boom)
        with pytest.raises(AssertionError, match="randomness used"):
            uuid.uuid4()

    def test_44_production_module_imports_no_io_modules(self):
        """
        O/P: proven from the AST, not from behaviour. The module may import
        only `re`, `uuid`, `enum` and `typing`.
        """
        src = (_repo_root() / "core" / "order_intent.py").read_text()
        tree = ast.parse(src)
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(a.name.split(".")[0] for a in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
        assert imported <= {"re", "uuid", "enum", "typing", "__future__"}, (
            "unexpected imports: %s" % sorted(imported))
        for forbidden in ("os", "io", "socket", "requests", "pathlib",
                          "json", "time", "datetime", "random", "alpaca"):
            assert forbidden not in imported

    def test_45_module_has_no_import_side_effects(self):
        """
        P: importing the module fresh must do nothing observable and must
        not require any I/O.

        Loaded as an INDEPENDENT COPY under a throwaway name rather than
        with `importlib.reload`. Reload updates the real module's dict in
        place, which rebinds `IntentKind` to a new class object while the
        already-imported `new_intent` keeps validating against whatever
        that dict now holds -- so every later test comparing an
        old-class member would fail an `isinstance` check it should pass.
        That is a test-ordering dependency, not a production defect, and
        loading a separate copy avoids it entirely.
        """
        import importlib.util

        path = _repo_root() / "core" / "order_intent.py"
        spec = importlib.util.spec_from_file_location(
            "_f17_2_isolated_copy", path)
        assert spec is not None and spec.loader is not None
        fresh = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(fresh)          # the import happens here

        assert fresh.CLIENT_ORDER_ID_SCHEMA == "rt1"
        assert fresh.MAX_ORDINAL == MAX_ORDINAL
        assert fresh is not __import__(
            "core.order_intent", fromlist=["x"])

        # The real module is untouched: its members still validate.
        assert encode_client_order_id(
            new_intent(TRADE_A, IntentKind.ENTRY, 1)) == f"rt1-{HEX_A}-en-1"

    def test_46_no_module_level_mutable_state(self):
        """
        No counter, no registry. An identity module that remembered things
        would reuse identities across a restart -- F17-3 owns durability.
        """
        import core.order_intent as mod
        mutable = {
            name: value for name, value in vars(mod).items()
            if not name.startswith("__")
            and isinstance(value, (list, dict, set, bytearray))
        }
        assert mutable == {}, "module-level mutable state: %s" % sorted(mutable)

    def test_47_encoding_never_mutates_the_intent(self):
        intent = new_intent(TRADE_A, IntentKind.ENTRY, 1)
        before = tuple(intent)
        encode_client_order_id(intent)
        assert tuple(intent) == before


# ---------------------------------------------------------------------------
# No wiring -- F17-2 is pure and unused by production
# ---------------------------------------------------------------------------

class TestNotWired:
    """
    F17-2 adds an identity and wires it to NOTHING. These assertions pin
    that, so wiring cannot arrive without a deliberate test change.
    """

    #: Pure, unwired modules permitted to import the identity. Each pins its
    #: own no-wiring assertions.
    #:
    #: `mutation_journal_record` (F17-3a) MUST import it: `new_prepared_record`
    #: calls `encode_client_order_id` as the validation gate, which is the
    #: only thing preventing a directly-constructed `OrderIntent` from
    #: reaching a journal record.
    #:
    #: `mutation_journal` (F17-3b) MUST import it for one constant --
    #: `CLIENT_ORDER_ID_SCHEMA`, written into the journal header so a reader
    #: can tell which identity schema a stored record belongs to.
    #:
    #: `mutation_journal_replay` (F17-3c) MUST import it too: it reconstructs
    #: intent state from stored client order ids. It is equally unwired.
    #: `submission_boundary` (F17-5) MUST import it: it takes an
    #: `OrderIntent` and hands it to `new_prepared_record`, which derives the
    #: identity. It mints none and encodes none, and has zero production
    #: callers.
    PURE_UNWIRED_IMPORTERS = {"mutation_journal_record", "mutation_journal",
                              "mutation_journal_replay",
                              "submission_boundary"}

    #: The TWO modules F17-5 deliberately authorised to own and carry the
    #: identity, and no others.
    #:
    #: `orchestrator` MINTS the ENTRY intent at the decision boundary --
    #: after risk approval, inside the non-dry-run branch -- because that is
    #: the earliest point one logical trading decision is unambiguously
    #: known, and an identity minted below it cannot survive a caller
    #: re-entry.
    #:
    #: `order_executor` CONSUMES it: `submit_order` adopts `intent.trade_id`
    #: instead of minting one, and derives the two retry identities under
    #: that same trade_id.
    #:
    #: THIS IS NOT A GENERAL PERMISSION. Carrying an identity is not the
    #: same as SENDING one, and the assertions below keep the two apart: no
    #: `client_order_id` reaches a broker request, and neither module
    #: acquires the journal or the permit. Adding a module here is a
    #: deliberate scope decision, not a fix for a failing test.
    IDENTITY_OWNING_PRODUCTION = {"orchestrator", "order_executor"}

    #: F17-5 journal-session injection authorised exactly one module to
    #: name the `JournalSession` TYPE, so an already-open session can be
    #: handed to it. It obtains nothing and appends nothing.
    SESSION_HOLDING_PRODUCTION = {"order_executor"}

    #: The holder plus its only importer, which therefore reaches the layer
    #: transitively. `test_48c` pins that the orchestrator's own source
    #: names nothing from the journal layer.
    SESSION_REACHING_PRODUCTION = {"order_executor", "orchestrator"}

    def test_48_no_wired_production_module_reaches_order_intent(self):
        """
        The identity must not reach any module beyond the ones that own it
        -- DIRECTLY OR TRANSITIVELY.

        NARROWED BY F17-5, NOT RETIRED. Until F17-5 this forbade EVERY
        broker-facing module, which is what made it fire the moment stable
        identity ownership landed -- exactly as a scope tripwire should.
        What it guards is unchanged in kind: the identity must reach only
        code that was deliberately given it. Two modules were, so two are
        named, and every other broker-facing module is still forbidden.

        Checked on the IMPORT GRAPH rather than by substring, which closes
        the hole the earlier version had: a broker-facing module importing
        `mutation_journal` would have acquired `order_intent` indirectly
        while containing no occurrence of that name at all.
        """
        graph = _core_import_graph()
        permitted = self.PURE_UNWIRED_IMPORTERS | self.IDENTITY_OWNING_PRODUCTION

        direct = {name for name, deps in graph.items()
                  if "order_intent" in deps}
        assert direct <= permitted, (
            "order_intent is imported by unexpected production code: %s"
            % sorted(direct - permitted))

        # Still forbidden for every broker-facing module that was NOT given
        # the identity. `alpaca_client` is the one that matters most: it owns
        # the wire, and an identity reaching it is one import away from being
        # sent.
        for module in BROKER_FACING:
            if module in self.IDENTITY_OWNING_PRODUCTION:
                continue
            reach = _reachable(graph, module)
            assert "order_intent" not in reach, (
                "%s reaches order_intent via %s" % (module, sorted(reach)))

    def test_48c_owning_modules_carry_the_identity_but_never_send_it(self):
        """
        The other half of the narrowed guard: the two authorised modules may
        HOLD an identity and must not ENCODE or SEND one.

        This is what stops `test_48`'s new permission from becoming a licence
        to start client_order_id injection. F17-5 lands stable ownership
        only; encoding for submission is a separate, still-unstarted unit.
        """
        core = _repo_root() / "core"
        for module in sorted(self.IDENTITY_OWNING_PRODUCTION):
            src = (core / ("%s.py" % module)).read_text()
            # F17-6: naming the keyword for a revoke diagnostic is not
            # sending one; STAMPING is what stays impossible everywhere
            # outside `SubmissionBoundary`.
            tw.assert_never_stamps_client_order_id(src, module)
            assert "encode_client_order_id" not in src, module
            # CODE-ONLY: the protected-submit owner documents the
            # capabilities it deliberately does NOT hold, and a raw
            # substring ban would trip over that prose.
            assert "SubmissionPermitRegistry" not in tw.code_only(src), module
            # F17-5 injection: the session TYPE line is authorized in the
            # executor and nowhere else. F17-6 adds the four shared record
            # ENUMS to the protected-submit owner -- vocabulary for
            # describing a mutation, not capability for recording one; every
            # capability below stays forbidden in both modules.
            allowed = (["from core.mutation_journal_session import JournalSession"]
                       if module in self.SESSION_HOLDING_PRODUCTION else [])
            if "%s.py" % module == tw.PROTECTED_SUBMIT_OWNER:
                allowed = ["from core.mutation_journal_record import ("] + allowed
            assert [l.strip() for l in src.splitlines()
                    if "mutation_journal" in l] == allowed, module
            for forbidden in ("open_journal_session", "allow_create",
                              "append_prepared", "append_transition",
                              "resume_journal"):
                assert forbidden not in src, (module, forbidden)

    def test_48b_broker_facing_modules_reach_no_journal_layer(self):
        """
        The same graph, stated for the journal side: an execution module
        must not acquire the record model or the writer either.
        """
        graph = _core_import_graph()
        for module in BROKER_FACING:
            # F17-5: `order_executor` reaches the layer through the injected
            # session TYPE alone; `test_48c` pins that it is the only
            # reference and that no capability is used.
            if module in self.SESSION_REACHING_PRODUCTION:
                continue
            reach = _reachable(graph, module)
            for layer in ("mutation_journal", "mutation_journal_record"):
                assert layer not in reach, (
                    "%s reaches %s via %s" % (module, layer, sorted(reach)))

    def test_49b_the_request_site_census_is_not_vacuous(self):
        """Each mutation of the executor source moves the named-site map."""
        src = (_repo_root() / "core" / "order_executor.py").read_text()
        requests = {"LimitOrderRequest", "MarketOrderRequest"}
        assert _request_sites_by_method(ast.parse(src), requests) == \
            EXPECTED_REQUEST_SITES_BY_METHOD
        clamp_anchor = ("        return _ClampedReduction(send, evidence, "
                        "LimitOrderRequest(\n")
        probes = {
            # the reduction LIMIT substituted by a MARKET request
            "substituted": (clamp_anchor, clamp_anchor.replace(
                "LimitOrderRequest(", "MarketOrderRequest(")),
            # an identity keyword added to the reduction LIMIT
            "identity": ("            symbol=symbol,\n            qty=float(send),\n",
                         "            symbol=symbol,\n            qty=float(send),\n"
                         "            client_order_id=None,\n"),
            # a fifth site in an existing method
            "fifth": ("    def _lease_authority_state_value(self) -> Optional[str]:\n",
                      "    def _lease_authority_state_value(self) -> Optional[str]:\n"
                      "        LimitOrderRequest(symbol=1, qty=1, side=1, "
                      "time_in_force=1, limit_price=1)\n"),
        }
        for label, (anchor, replacement) in probes.items():
            assert src.count(anchor) == 1, label
            mutated = src.replace(anchor, replacement)
            assert mutated != src, label
            assert _request_sites_by_method(ast.parse(mutated), requests) != \
                EXPECTED_REQUEST_SITES_BY_METHOD, label

    def test_49_order_executor_still_sends_no_client_order_id(self):
        """
        NARROWED BY F17-5. The `"order_intent" not in src` half retired: the
        executor now imports the identity by design. What it was really
        guarding -- that no identity reaches the WIRE -- is asserted
        directly, and more strictly than a substring ban ever did: the check
        is on the broker request objects themselves.
        """
        src = (_repo_root() / "core" / "order_executor.py").read_text()
        # F17-6: naming the keyword for a revoke diagnostic is not sending
        # one. Stamping is what must stay impossible, and the request census
        # below proves no identity reaches the wire from this module.
        tw.assert_never_stamps_client_order_id(src, "core/order_executor.py")
        assert "encode_client_order_id" not in src

        tree = ast.parse(src)
        requests = {"LimitOrderRequest", "MarketOrderRequest", "StopOrderRequest",
                    "StopLimitOrderRequest", "TakeProfitRequest",
                    "StopLossRequest", "ReplaceOrderRequest"}
        built = 0
        for node in ast.walk(tree):
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                    and node.func.id in requests):
                built += 1
                for kw in node.keywords:
                    assert kw.arg not in ("client_order_id", "trade_id"), (
                        "%s at line %d carries %s"
                        % (node.func.id, node.lineno, kw.arg))
                # No identity can arrive unnamed either: no `**kwargs`
                # splat and no positional argument on any request.
                assert all(kw.arg is not None for kw in node.keywords), (
                    "%s at line %d splats keywords" % (node.func.id,
                                                       node.lineno))
                assert not node.args, ("%s at line %d has positional "
                                       "arguments" % (node.func.id,
                                                      node.lineno))
        # FOUR SINCE F17 LEGACY-SUBMISSION CONTAINMENT (bracket TakeProfit/
        # StopLoss/parent and the compat and rebalance requests retired).
        # Exact, so the census can neither lose its subjects nor gain an
        # unreviewed one.
        # THREE SINCE F17 CLOSE-POSITION CONTAINMENT: the retired
        # per-position close no longer builds a MarketOrderRequest.
        # FOUR SINCE F12 S4 (owner-authorised census correction): the
        # reviewed reduction LIMIT built inside the lease by
        # `_reduction_clamp_quantity`. Exact, and pinned by OWNING METHOD and
        # keyword shape below, so a moved, substituted or fifth site fails
        # here even when the total still reads four.
        assert built == 4, "request census moved (%d)" % built
        assert _request_sites_by_method(tree, requests) == \
            EXPECTED_REQUEST_SITES_BY_METHOD

    def test_50_journal_writer_exists_reconciler_does_not(self):
        """
        The boundary this test guards moved with F17-3b, and again with
        F17-3c.

        The writer, replay and the session that selects between them are
        now expected; RECONCILIATION is not. Keeping them named separately
        is what stops "the journal reads back, and a process can choose its
        authority" being mistaken for "something decides what to do about
        it".
        """
        core = _repo_root() / "core"
        assert (core / "mutation_journal.py").exists(), "F17-3b writer"
        assert (core / "mutation_journal_replay.py").exists(), "F17-3c replay"
        assert (core / "mutation_journal_session.py").exists(), (
            "the journal session bootstrap should exist by now")
        assert not (core / "order_reconciler.py").exists(), "F17-5"
        assert not (core / "symbol_lock.py").exists(), "F17-7"

        # The chain reconstructs and selects; it never decides to act.
        # Replay has exactly one consumer and the session has none, so the
        # layer still terminates in a leaf.
        graph = _core_import_graph()
        def consumers(target):
            return {n for n, deps in graph.items() if target in deps}
        assert consumers("mutation_journal_replay") == {
            "mutation_journal_session"}, sorted(consumers("mutation_journal_replay"))
        # F17-5: the session has exactly three consumers -- the executor,
        # which takes the TYPE only; the unwired submission boundary, which
        # appends through it; and the unwired replay gate, which only reads
        # `replay`. Pinned exactly, so a fourth cannot arrive unnoticed.
        # THE COMPOSITION ROOT IS A FOURTH, DELIBERATE CONSUMER -- but only
        # once it exists. `core/mutation_runtime.py` imports the session
        # module to name `JournalSession` for its own exact-type provenance
        # check, which the pushed tripwire model both authorises and
        # requires. Admitting it CONDITIONALLY is what keeps this census
        # honest about the leaf shape before the root is written, and
        # `tw.composition_root_exists()` is the one authority on that
        # question -- the same one `test_55` already uses.
        # THE CANCELLATION BOUNDARY IS THE NEXT NAMED CONSUMER. It imports
        # the session module for the same reason the submission boundary
        # does -- it appends durable records through the writer that
        # session carries -- and it is likewise unwired, with zero
        # production callers of its own. It imports `core.mutation_journal`
        # NOT AT ALL: `JournalMode` comes from the record module precisely
        # so this addition cannot become a route into the writer module.
        expected = {"order_executor", "submission_boundary",
                    "mutation_replay_gate", "cancel_boundary"}
        if tw.composition_root_exists():
            expected.add(pathlib.Path(tw.COMPOSITION_ROOT).stem)
        # THE PROVISIONING MODULE IS A FIFTH, DELIBERATE CONSUMER -- but
        # only once it exists. `core/mutation_journal_provisioning.py` is
        # the one production module permitted to CREATE a journal, so it
        # must name both the session factory and the writer's path and
        # fingerprint helpers. Admitted conditionally, through the same
        # authority `test_55` uses, so this census still pins the exact
        # consumer set on either side of that module being authored.
        if tw.provisioning_module_exists():
            expected.add(pathlib.Path(tw.PROVISIONING_MODULE).stem)
        if tw.bootstrap_module_exists():
            expected.add(pathlib.Path(tw.BOOTSTRAP_MODULE).stem)
        # CIRCUIT-BREAKER L2-C ADDS `liquidation_permit`. It imports the
        # session module only to require `type(session) is JournalSession`
        # on the session it reads FROM its owning runtime, and it only READS
        # the writer (mode, fingerprint, accepted_risk_trip) -- never appends
        # or closes, pinned in tests/test_liquidation_permit.py. It imports
        # `core.mutation_journal` not at all. Unconditional: it exists.
        expected.add("liquidation_permit")
        # CIRCUIT-BREAKER L2-D2B ADDS `liquidation_boundary`, on the same
        # terms as `liquidation_permit`: an exact-type check on the session
        # it reads FROM its owning runtime. Unlike the authoriser it DOES
        # append -- through exactly the two liquidation atomic APIs, pinned
        # in tests/test_journal_sequence_concurrency.py.
        expected.add("liquidation_boundary")
        # F17 ADDS `submission_observation_recorder`: an exact-type check on
        # the session it BORROWS, plus `JournalOrigin`. It never opens,
        # creates or closes one, and its only importer is the observation
        # command (pinned in tests/test_mutation_journal.py::test_75c).
        expected.add("submission_observation_recorder")
        # F17 OBSERVATION COMMAND (invocation contract REVISION 1, C7): the
        # explicitly invoked PAPER command opens the EXISTING journal with
        # `allow_create=False` for one recorder pass and closes it.
        expected.add("submission_observation_command")
        # F17 S1 Stage 1: the check-only determination pass and its command.
        expected.add("submission_determination")
        expected.add("submission_determination_command")
        assert consumers("mutation_journal_session") == expected, \
            sorted(consumers("mutation_journal_session"))

    def test_51_f17_remains_open(self):
        """
        F17-1's residual assertions still hold: mutations are not
        single-submit and nothing reconciles.
        """
        src = (_repo_root() / "core" / "alpaca_client.py").read_text()
        assert "F17 remains OPEN" in src


# ---------------------------------------------------------------------------
# F12 S4 (owner-authorised census correction): the broker request sites of
# `core/order_executor.py`, by OWNING OrderExecutor method and exact keyword
# shape. Mirrors the named-site D8 census in tests/test_intent_ownership.py
# (test_32 to test_32d), which remains the governing pin; this copy keeps
# test_49's own count honest.
# ---------------------------------------------------------------------------

_LIMIT_KW = ("symbol", "qty", "side", "time_in_force", "limit_price")
_MARKET_KW = ("symbol", "qty", "side", "time_in_force")

#: Exactly one constructor per method, four methods.
EXPECTED_REQUEST_SITES_BY_METHOD = {
    "submit_order": [("LimitOrderRequest", _LIMIT_KW)],
    "_submit_bounded_retry": [("LimitOrderRequest", _LIMIT_KW)],
    # the nested `_revalidated_market_request` factory
    "_submit_market_retry": [("MarketOrderRequest", _MARKET_KW)],
    # F12 S4: the reviewed reduction LIMIT, built inside the lease
    "_reduction_clamp_quantity": [("LimitOrderRequest", _LIMIT_KW)],
}


def _request_sites_by_method(tree, requests):
    """{outermost OrderExecutor method: [(constructor, keyword tuple)]}.
    A site outside `OrderExecutor` is keyed `<outside OrderExecutor>`."""
    sites = {}
    owned = set()
    for cls in tree.body:
        if not (isinstance(cls, ast.ClassDef) and cls.name == "OrderExecutor"):
            continue
        for fn in cls.body:
            if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            for node in ast.walk(fn):
                if (isinstance(node, ast.Call)
                        and isinstance(node.func, ast.Name)
                        and node.func.id in requests):
                    owned.add(id(node))
                    sites.setdefault(fn.name, []).append(
                        (node.func.id,
                         tuple(kw.arg for kw in node.keywords)))
    for node in ast.walk(tree):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id in requests and id(node) not in owned):
            sites.setdefault("<outside OrderExecutor>", []).append(
                (node.func.id, tuple(kw.arg for kw in node.keywords)))
    return sites
