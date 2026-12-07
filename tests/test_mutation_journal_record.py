"""
tests/test_mutation_journal_record.py -- audit F17-3a, journal record model.

Offline, deterministic and pure. `core.mutation_journal_record` performs no
I/O and reads no clock, so no test here needs a broker, a network, a
filesystem or a real timestamp -- and the guards below PROVE that from the
AST rather than assuming it.

WHAT F17-3a IS. The SEMANTIC model only: record shapes, the journal state
set, the legal transition graph, and pure translation to and from JSON
primitives.

WHAT IT IS NOT. It establishes NO durability. Nothing here writes anything,
so nothing here is persisted or fsynced -- that is F17-3b. Whole-journal
replay, gap detection and tail-damage classification are F17-3c.

NOT WIRED. `TestNotWired` pins that no production module uses this, so the
step cannot drift into F17-3b/3c or F17-5 without a test failing.
"""
from __future__ import annotations

import ast
import datetime as dt
import json
import pathlib
import socket

import pytest

from core.order_intent import (
    CLIENT_ORDER_ID_SCHEMA,
    IntentKind,
    OrderIntent,
    OrderIntentError,
    encode_client_order_id,
    new_intent,
)
from core.mutation_journal_record import (
    JOURNAL_SCHEMA,
    LEGAL_TRANSITIONS,
    MAX_OBSERVATION_TEXT,
    OBSERVATION_KEYS,
    PREPARED_KEYS,
    RECONCILIATION_STATES,
    TRANSITION_KEYS,
    TERMINAL_STATES,
    TRANSITION_EVIDENCE,
    JournalHeader,
    JournalMode,
    JournalOrderType,
    JournalRecordError,
    JournalSide,
    JournalState,
    JournalTimeInForce,
    Observation,
    PreparedRecord,
    TransitionRecord,
    deserialize_prepared,
    deserialize_transition,
    is_terminal,
    legal_transitions,
    new_prepared_record,
    new_transition_record,
    prepared_records_conflict,
    requires_reconciliation,
    serialize_prepared,
    serialize_transition,
    transitions_are_identical,
    transitions_conflict,
    verify_prepared_identity,
)

TRADE_A = "81753ae0-5dbc-4db3-97f9-1769a59f0b61"
TRADE_B = "3b4da4a7-ac85-4ea4-956c-6be08b548e17"
HEX_A = "81753ae05dbc4db397f91769a59f0b61"

# Fixed caller-supplied timestamps. The module never reads a clock, so these
# are literals and every assertion is reproducible byte-for-byte.
T0 = dt.datetime(2026, 9, 9, 6, 34, 40, 261220, tzinfo=dt.timezone.utc)
T1 = dt.datetime(2026, 9, 9, 6, 34, 40, 475367, tzinfo=dt.timezone.utc)


def _repo_root() -> pathlib.Path:
    """Repository root, independent of the working directory."""
    return pathlib.Path(__file__).resolve().parent.parent


#: Modules that talk to the broker or drive order submission. None of them
#: may reach the identity or journal layer, directly or through any chain of
#: intermediate imports.
#:
#: `alpaca_client` is on this list even though F17-3b gave it an
#: account-identity accessor: supplying an account UUID does not make it a
#: journal consumer, and it must still be unable to import one.
BROKER_FACING = (
    "order_executor", "orchestrator", "alpaca_client",
    "market_data", "risk_manager", "position_tracker",
)


def _core_import_graph(root: "pathlib.Path | None" = None) -> dict:
    """
    Direct `core.*` import edges for every module in `core/`, from the AST.

    Parsed rather than grepped, so a mention inside a comment or a docstring
    is not mistaken for an import, and a function-local import -- which this
    repository uses deliberately, e.g. `order_executor` importing
    `market_data` inside a method -- is still seen.
    """
    core = (root or _repo_root()) / "core"
    graph = {}
    for path in sorted(core.glob("*.py")):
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


def _intent(kind=IntentKind.ENTRY, ordinal=1, trade_id=TRADE_A):
    return new_intent(trade_id, kind, ordinal)


def _prepared(**overrides) -> PreparedRecord:
    """A valid limit-order PREPARED record, with overrides."""
    kwargs = dict(
        symbol="SPY",
        side=JournalSide.BUY,
        order_type=JournalOrderType.LIMIT,
        time_in_force=JournalTimeInForce.DAY,
        created_at=T0,
        seq=1,
        qty=10.0,
        limit_price=655.25,
    )
    intent = overrides.pop("intent", _intent())
    kwargs.update(overrides)
    return new_prepared_record(intent, **kwargs)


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
# A / B / C -- PREPARED construction and the F17-2 gate
# ---------------------------------------------------------------------------

class TestPreparedConstruction:

    def test_01_valid_record_constructs(self):
        """A"""
        rec = _prepared()
        assert rec.journal_schema == JOURNAL_SCHEMA
        assert rec.id_schema == CLIENT_ORDER_ID_SCHEMA
        assert rec.trade_id == TRADE_A
        assert rec.kind is IntentKind.ENTRY
        assert rec.ordinal == 1
        assert rec.symbol == "SPY"
        assert rec.side is JournalSide.BUY
        assert rec.qty == 10.0
        assert rec.notional is None
        assert rec.limit_price == 655.25

    def test_02_client_order_id_is_derived_internally(self):
        """C: the id equals F17-2's encoder output, not a caller value."""
        intent = _intent(IntentKind.BOUNDED_BUY_RETRY, 2)
        rec = _prepared(intent=intent)
        assert rec.client_order_id == encode_client_order_id(intent)
        assert rec.client_order_id == f"rt1-{HEX_A}-bq-2"

    def test_03_no_client_order_id_parameter_exists(self):
        """
        C: structural -- the API cannot accept a caller-supplied id, so no
        id can enter a record without passing the encoder's validation.
        """
        import inspect
        params = inspect.signature(new_prepared_record).parameters
        assert "client_order_id" not in params

    @pytest.mark.parametrize("bad_intent", [
        OrderIntent(trade_id="", kind=IntentKind.ENTRY, ordinal=1),
        OrderIntent(trade_id="nope", kind=IntentKind.ENTRY, ordinal=1),
        OrderIntent(trade_id=TRADE_A.upper(), kind=IntentKind.ENTRY,
                    ordinal=1),
        OrderIntent(trade_id=TRADE_A, kind="en", ordinal=1),
        OrderIntent(trade_id=TRADE_A, kind=IntentKind.ENTRY, ordinal=0),
        OrderIntent(trade_id=TRADE_A, kind=IntentKind.ENTRY, ordinal=True),
        OrderIntent(trade_id=TRADE_A, kind=IntentKind.ENTRY, ordinal=1.0),
    ])
    def test_04_malformed_intent_cannot_produce_a_record(self, bad_intent):
        """
        B: `OrderIntent` is a NamedTuple, so `new_intent` can be bypassed.
        The encoder gate must still refuse.
        """
        with pytest.raises(OrderIntentError):
            _prepared(intent=bad_intent)

    def test_05_non_intent_refused(self):
        with pytest.raises((OrderIntentError, JournalRecordError)):
            _prepared(intent=(TRADE_A, IntentKind.ENTRY, 1))

    def test_06_exactly_one_of_qty_notional(self):
        """K"""
        with pytest.raises(JournalRecordError, match="exactly one of qty"):
            _prepared(qty=None, notional=None)
        with pytest.raises(JournalRecordError, match="exactly one of qty"):
            _prepared(qty=10.0, notional=1000.0)

    def test_07_notional_only_record_is_valid(self):
        """The rebalance shape: notional, market order, no limit price."""
        rec = _prepared(qty=None, notional=1234.56,
                        order_type=JournalOrderType.MARKET,
                        limit_price=None)
        assert rec.qty is None
        assert rec.notional == 1234.56
        assert rec.limit_price is None

    def test_08_limit_requires_a_price(self):
        with pytest.raises(JournalRecordError, match="limit_price is required"):
            _prepared(order_type=JournalOrderType.LIMIT, limit_price=None)

    def test_09_market_forbids_a_price(self):
        with pytest.raises(JournalRecordError, match="must be None"):
            _prepared(order_type=JournalOrderType.MARKET, limit_price=100.0)

    @pytest.mark.parametrize("field,value", [
        ("side", "buy"), ("order_type", "limit"),
        ("time_in_force", "day"), ("side", None), ("order_type", 1),
    ])
    def test_10_raw_values_refused_for_typed_fields(self, field, value):
        with pytest.raises(JournalRecordError, match="member"):
            _prepared(**{field: value})

    @pytest.mark.parametrize("bad", ["", None, 123, True])
    def test_11_symbol_must_be_a_nonempty_str(self, bad):
        with pytest.raises(JournalRecordError, match="symbol"):
            _prepared(symbol=bad)

    def test_12_symbol_is_recorded_verbatim_including_slash(self):
        """
        The slash is fine HERE -- it is the identity string that must never
        carry one (F13's defect shape). The journal records the real symbol.
        """
        rec = _prepared(symbol="BTC/USD")
        assert rec.symbol == "BTC/USD"
        assert "/" not in rec.client_order_id


# ---------------------------------------------------------------------------
# L / M -- numeric representation
# ---------------------------------------------------------------------------

class TestNumericRepresentation:

    #: Venue minimums, real paper-account position quantities, prices and
    #: notionals -- the value classes this journal must round-trip.
    EXACT_VALUES = [
        1.2679e-05, 4.00272e-04, 9.594166e-03, 0.000303276,
        19.410251848, 27.776877601, 8.03051596, 0.5, 1e-09,
        12.0, 39568.0, 79136.0, 123456.789, 1e15,
    ]

    @pytest.mark.parametrize("value", EXACT_VALUES)
    def test_13_qty_round_trips_exactly_through_json(self, value):
        """L: float is the repo's numeric authority and JSON preserves it."""
        rec = _prepared(qty=value)
        payload = json.dumps(serialize_prepared(rec), allow_nan=False)
        back = deserialize_prepared(json.loads(payload))
        assert back.qty == value
        assert repr(back.qty) == repr(value)
        assert back == rec

    @pytest.mark.parametrize("value", [39568.0, 655.25, 0.01, 1e-09,
                                       123456.789])
    def test_14_limit_price_round_trips_exactly(self, value):
        rec = _prepared(limit_price=value)
        back = deserialize_prepared(
            json.loads(json.dumps(serialize_prepared(rec), allow_nan=False)))
        assert back.limit_price == value
        assert repr(back.limit_price) == repr(value)

    @pytest.mark.parametrize("value", [12.0, 1234.56, 100000.0])
    def test_15_notional_round_trips_exactly(self, value):
        rec = _prepared(qty=None, notional=value,
                        order_type=JournalOrderType.MARKET, limit_price=None)
        back = deserialize_prepared(
            json.loads(json.dumps(serialize_prepared(rec), allow_nan=False)))
        assert back.notional == value

    @pytest.mark.parametrize("field", ["qty", "limit_price"])
    @pytest.mark.parametrize("bad", [float("nan"), float("inf"),
                                     float("-inf")])
    def test_16_nan_and_infinity_refused(self, field, bad):
        """
        M: both are non-standard JSON (`json.dumps` emits bare
        NaN/Infinity), and every comparison against NaN is False, so a NaN
        quantity would pass downstream bounds checks while looking numeric.
        """
        with pytest.raises(JournalRecordError):
            _prepared(**{field: bad})

    @pytest.mark.parametrize("bad", [0, 0.0, -1.0, -0.5])
    def test_17_zero_and_negative_refused(self, bad):
        with pytest.raises(JournalRecordError, match="> 0"):
            _prepared(qty=bad)

    @pytest.mark.parametrize("bad", [True, False, "10", None, [10]])
    def test_18_non_numeric_qty_refused(self, bad):
        with pytest.raises(JournalRecordError):
            _prepared(qty=bad, notional=None)

    def test_19_int_quantity_is_accepted_and_stored_as_float(self):
        """A widening, not a lossy coercion -- and it still round-trips."""
        rec = _prepared(qty=10)
        assert rec.qty == 10.0
        assert isinstance(rec.qty, float)
        back = deserialize_prepared(json.loads(
            json.dumps(serialize_prepared(rec), allow_nan=False)))
        assert back.qty == 10.0

    def test_20_no_decimal_authority_was_introduced(self):
        """
        The repository stores quantities as float everywhere
        (`OrderRecord.qty: float`; no `core/` module imports Decimal). A
        second numeric authority here could make a journalled value differ
        from the value actually submitted.

        Asserted structurally, on imports and calls -- NOT on the word
        "Decimal", which appears in prose explaining why it is not used.
        """
        src = (_repo_root() / "core" / "mutation_journal_record.py").read_text()
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                assert not any(a.name.split(".")[0] == "decimal"
                               for a in node.names)
            elif isinstance(node, ast.ImportFrom):
                assert (node.module or "").split(".")[0] != "decimal"
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                assert node.func.id != "Decimal"
        # And the stored values really are JSON floats, not strings.
        payload = serialize_prepared(_prepared(qty=0.000303276))
        assert isinstance(payload["qty"], float)


# ---------------------------------------------------------------------------
# F / G / H / I / J / W -- serialization contract
# ---------------------------------------------------------------------------

class TestSerialization:

    def test_21_serialized_prepared_is_json_dumpable(self):
        """W: primitives only, no custom encoder, standard JSON."""
        payload = serialize_prepared(_prepared())
        text = json.dumps(payload, allow_nan=False)
        assert json.loads(text) == payload

    def test_22_serialized_transition_is_json_dumpable(self):
        """W"""
        tr = new_transition_record(
            client_order_id=_prepared().client_order_id, seq=2,
            prev_state=JournalState.PREPARED,
            state=JournalState.ACKNOWLEDGED,
            transition_at=T1, broker_order_id="f7ac6a29-3feb-48ce",
            last_observation=Observation(http_status=200, note="ok"))
        payload = serialize_transition(tr)
        assert json.loads(json.dumps(payload, allow_nan=False)) == payload

    def test_23_every_serialized_value_is_a_primitive(self):
        for payload in (serialize_prepared(_prepared()),
                        serialize_transition(new_transition_record(
                            client_order_id="x", seq=2,
                            prev_state=JournalState.PREPARED,
                            state=JournalState.AMBIGUOUS,
                            transition_at=T1))):
            for key, value in payload.items():
                assert isinstance(value, (str, int, float, dict, type(None))), \
                    (key, value)

    def test_24_kind_serialized_as_value(self):
        """F"""
        payload = serialize_prepared(
            _prepared(intent=_intent(IntentKind.BOUNDED_BUY_RETRY, 1)))
        assert payload["kind"] == "bq"

    def test_25_enum_names_never_appear_in_serialized_output(self):
        """
        G: honours F17-2's requirement -- a member RENAME must not change a
        stored record, and only the value survives one.
        """
        text = json.dumps(serialize_prepared(
            _prepared(intent=_intent(IntentKind.BOUNDED_BUY_RETRY, 1))))
        for forbidden in ("BOUNDED_BUY_RETRY", "IntentKind",
                          "JournalSide.", "JournalState.", "JournalOrderType",
                          "JournalTimeInForce", "BUY", "LIMIT", "DAY"):
            assert forbidden not in text, forbidden

    def test_26_transition_state_names_never_appear(self):
        """G, for the journal's own enums."""
        tr = new_transition_record(
            client_order_id="x", seq=2, prev_state=JournalState.PREPARED,
            state=JournalState.LOOKUP_REPORTED_ABSENT, transition_at=T1)
        text = json.dumps(serialize_transition(tr))
        assert "LOOKUP_REPORTED_ABSENT" not in text
        assert "lookup_reported_absent" in text

    def test_27_prepared_round_trips_identically(self):
        for kind in IntentKind:
            rec = _prepared(intent=_intent(kind, 3))
            back = deserialize_prepared(serialize_prepared(rec))
            assert back == rec

    def test_28_transition_round_trips_identically(self):
        tr = new_transition_record(
            client_order_id="x", seq=5,
            prev_state=JournalState.AMBIGUOUS,
            state=JournalState.UNRESOLVED, transition_at=T1,
            last_observation=Observation(http_status=504,
                                         exception_type="APIError"))
        assert deserialize_transition(serialize_transition(tr)) == tr

    def test_29_journal_schema_is_distinct_from_id_schema(self):
        """H: two independent versions, neither implying the other."""
        assert JOURNAL_SCHEMA == 1
        assert CLIENT_ORDER_ID_SCHEMA == "rt1"
        assert JOURNAL_SCHEMA != CLIENT_ORDER_ID_SCHEMA
        payload = serialize_prepared(_prepared())
        assert payload["journal_schema"] == JOURNAL_SCHEMA
        assert payload["id_schema"] == CLIENT_ORDER_ID_SCHEMA

    @pytest.mark.parametrize("bad", [2, 0, 99, -1, "1", None, True])
    def test_30_unknown_journal_schema_fails_closed(self, bad):
        """I"""
        payload = serialize_prepared(_prepared())
        payload["journal_schema"] = bad
        with pytest.raises(JournalRecordError, match="journal_schema"):
            deserialize_prepared(payload)

    @pytest.mark.parametrize("bad", ["rt2", "rt0", "", None, 1])
    def test_31_foreign_id_schema_fails_closed_and_is_not_a_mismatch(self,
                                                                     bad):
        """
        A record from a different identity schema cannot be identity-checked
        by this build, so it is refused as a SCHEMA problem rather than
        reported as a client_order_id mismatch.
        """
        payload = serialize_prepared(_prepared())
        payload["id_schema"] = bad
        with pytest.raises(JournalRecordError, match="id_schema"):
            deserialize_prepared(payload)

    @pytest.mark.parametrize("bad", ["zz", "entry", "", None, "EN"])
    def test_32_invalid_intent_kind_value_fails_closed(self, bad):
        """J"""
        payload = serialize_prepared(_prepared())
        payload["kind"] = bad
        with pytest.raises(JournalRecordError, match="IntentKind"):
            deserialize_prepared(payload)

    @pytest.mark.parametrize("key,bad", [
        ("side", "long"), ("order_type", "stop"),
        ("time_in_force", "ioc"), ("time_in_force", "fok"),
    ])
    def test_33_unknown_enum_values_fail_closed(self, key, bad):
        payload = serialize_prepared(_prepared())
        payload[key] = bad
        with pytest.raises(JournalRecordError, match=key):
            deserialize_prepared(payload)

    def test_34_wrong_record_type_fails_closed(self):
        payload = serialize_prepared(_prepared())
        payload["record_type"] = "transition"
        with pytest.raises(JournalRecordError, match="record_type"):
            deserialize_prepared(payload)
        tr_payload = serialize_transition(new_transition_record(
            client_order_id="x", seq=2, prev_state=JournalState.PREPARED,
            state=JournalState.AMBIGUOUS, transition_at=T1))
        tr_payload["record_type"] = "prepared"
        with pytest.raises(JournalRecordError, match="record_type"):
            deserialize_transition(tr_payload)

    def test_35_stored_qty_notional_and_price_invariants_rechecked(self):
        payload = serialize_prepared(_prepared())
        payload["notional"] = 100.0
        with pytest.raises(JournalRecordError, match="exactly one"):
            deserialize_prepared(payload)

        payload = serialize_prepared(_prepared())
        payload["limit_price"] = None
        with pytest.raises(JournalRecordError, match="LIMIT"):
            deserialize_prepared(payload)

    def test_36_non_mapping_input_refused(self):
        for bad in (None, "x", 1, ["a"]):
            with pytest.raises(JournalRecordError, match="mapping"):
                deserialize_prepared(bad)
            with pytest.raises(JournalRecordError, match="mapping"):
                deserialize_transition(bad)


# ---------------------------------------------------------------------------
# D / E -- identity cross-check
# ---------------------------------------------------------------------------

class TestIdentityCrossCheck:

    def test_37_reconstruction_matches_stored_id(self):
        """D"""
        for kind in IntentKind:
            for ordinal in (1, 2, 17):
                rec = _prepared(intent=_intent(kind, ordinal))
                assert verify_prepared_identity(rec) == rec.client_order_id

    def test_38_mismatched_stored_id_is_an_integrity_failure(self):
        """E"""
        rec = _prepared()
        tampered = rec._replace(
            client_order_id=rec.client_order_id.replace("-en-", "-cl-"))
        with pytest.raises(JournalRecordError, match="INTEGRITY FAILURE"):
            verify_prepared_identity(tampered)

    def test_39_mismatch_prefers_neither_value(self):
        """
        E: the message must name BOTH ids and repair neither, so a human can
        decide which side is wrong.
        """
        rec = _prepared()
        wrong = "rt1-" + "0" * 32 + "-en-1"
        with pytest.raises(JournalRecordError) as exc:
            verify_prepared_identity(rec._replace(client_order_id=wrong))
        text = str(exc.value)
        assert wrong in text
        assert rec.client_order_id in text
        assert "refused" in text

    @pytest.mark.parametrize("field,value", [
        ("trade_id", TRADE_B),
        ("kind", IntentKind.CLOSE),
        ("ordinal", 9),
    ])
    def test_40_tampering_any_identity_field_is_detected(self, field, value):
        """D/E: each of the three identity inputs is load-bearing."""
        rec = _prepared()
        with pytest.raises(JournalRecordError, match="INTEGRITY FAILURE"):
            verify_prepared_identity(rec._replace(**{field: value}))

    def test_41_serialization_runs_the_cross_check(self):
        rec = _prepared()
        with pytest.raises(JournalRecordError, match="INTEGRITY FAILURE"):
            serialize_prepared(rec._replace(ordinal=42))

    def test_42_deserialization_runs_the_cross_check(self):
        payload = serialize_prepared(_prepared())
        payload["ordinal"] = 42
        with pytest.raises(JournalRecordError, match="INTEGRITY FAILURE"):
            deserialize_prepared(payload)

    def test_43_malformed_identity_fields_fail_before_the_check(self):
        rec = _prepared()
        with pytest.raises(OrderIntentError):
            verify_prepared_identity(rec._replace(trade_id="not-a-uuid"))

    def test_44_non_record_input_refused(self):
        for bad in (None, "x", 1, (1, 2)):
            with pytest.raises(JournalRecordError, match="PreparedRecord"):
                verify_prepared_identity(bad)


# ---------------------------------------------------------------------------
# N / O -- time, and P/Q/R -- transitions
# ---------------------------------------------------------------------------

class TestTimeContract:

    def test_45_aware_utc_accepted(self):
        """N"""
        assert _prepared(created_at=T0).created_at == T0

    def test_46_zero_offset_non_utc_tzinfo_accepted(self):
        """Offset zero is the contract, not the tzinfo object's identity."""
        zero = dt.timezone(dt.timedelta(0), "Zulu")
        rec = _prepared(created_at=T0.astimezone(zero))
        assert rec.created_at.utcoffset() == dt.timedelta(0)

    def test_47_naive_datetime_refused_not_assumed_utc(self):
        """
        N: the repository's own `datetime.utcnow()` is naive and only
        conventionally UTC. Inheriting that convention into a record would
        make its meaning depend on the writer's habits.
        """
        with pytest.raises(JournalRecordError, match="timezone-aware"):
            _prepared(created_at=dt.datetime(2026, 9, 9, 6, 34, 40))

    def test_48_non_utc_offset_refused_not_converted(self):
        """N: refused rather than normalised."""
        eastern = dt.timezone(dt.timedelta(hours=-4))
        with pytest.raises(JournalRecordError, match="UTC offset zero"):
            _prepared(created_at=T0.astimezone(eastern))

    @pytest.mark.parametrize("bad", ["2026-09-09T06:34:40+00:00", None, 0])
    def test_49_non_datetime_refused_at_construction(self, bad):
        with pytest.raises(JournalRecordError, match="datetime"):
            _prepared(created_at=bad)

    def test_50_timestamp_serialises_with_explicit_offset(self):
        payload = serialize_prepared(_prepared(created_at=T0))
        assert payload["created_at"] == "2026-09-09T06:34:40.261220+00:00"
        assert payload["created_at"].endswith("+00:00")

    @pytest.mark.parametrize("bad", ["not-a-time", "2026-13-01T00:00:00+00:00",
                                     "2026-09-09T06:34:40", 1757400000, None])
    def test_51_unparseable_or_naive_stored_timestamp_fails_closed(self, bad):
        payload = serialize_prepared(_prepared())
        payload["created_at"] = bad
        with pytest.raises(JournalRecordError, match="created_at"):
            deserialize_prepared(payload)

    def test_52_ordering_never_depends_on_timestamps(self):
        """
        O: `seq` is authoritative for ordering. Two transitions differing
        ONLY in timestamp make the same authoritative claim, and a
        backwards-moving clock changes nothing.
        """
        common = dict(client_order_id="x", seq=2,
                      prev_state=JournalState.PREPARED,
                      state=JournalState.AMBIGUOUS)
        earlier = new_transition_record(transition_at=T0, **common)
        later = new_transition_record(transition_at=T1, **common)
        backwards = new_transition_record(
            transition_at=T0 - dt.timedelta(days=365), **common)
        assert transitions_are_identical(earlier, later)
        assert transitions_are_identical(earlier, backwards)
        assert not transitions_conflict(earlier, backwards)


class TestTransitionMatrix:

    def test_53_expected_legal_edges(self):
        """P: the reviewed graph, pinned exactly."""
        assert LEGAL_TRANSITIONS[JournalState.PREPARED] == frozenset({
            JournalState.ACKNOWLEDGED, JournalState.REJECTED,
            JournalState.AMBIGUOUS, JournalState.LOOKUP_REPORTED_ABSENT,
            JournalState.UNRESOLVED})
        assert LEGAL_TRANSITIONS[JournalState.AMBIGUOUS] == frozenset({
            JournalState.ACKNOWLEDGED, JournalState.LOOKUP_REPORTED_ABSENT,
            JournalState.UNRESOLVED})
        assert LEGAL_TRANSITIONS[JournalState.UNRESOLVED] == frozenset({
            JournalState.ACKNOWLEDGED, JournalState.LOOKUP_REPORTED_ABSENT})
        assert LEGAL_TRANSITIONS[JournalState.ACKNOWLEDGED] == frozenset({
            JournalState.CLOSED})

    def test_54_restart_reconciliation_edges_are_legal(self):
        """
        P: after a crash the new process never OBSERVED an ambiguous
        failure, so it must be able to record a reconciliation outcome
        straight from PREPARED without fabricating an AMBIGUOUS step.
        """
        for target in (JournalState.LOOKUP_REPORTED_ABSENT,
                       JournalState.UNRESOLVED):
            tr = new_transition_record(
                client_order_id="x", seq=2,
                prev_state=JournalState.PREPARED, state=target,
                transition_at=T1)
            assert tr.state is target

    def test_55_rejected_only_reachable_from_prepared(self):
        """
        REJECTED means "the venue refused the request; it was never
        applied". A lookup that FINDS an order with a rejected broker status
        is a different fact -- the order existed -- so it is
        ACKNOWLEDGED then CLOSED, not REJECTED.
        """
        assert JournalState.REJECTED in LEGAL_TRANSITIONS[
            JournalState.PREPARED]
        for origin in (JournalState.AMBIGUOUS, JournalState.UNRESOLVED,
                       JournalState.ACKNOWLEDGED):
            assert JournalState.REJECTED not in LEGAL_TRANSITIONS[origin]

    def test_56_acknowledged_has_exactly_one_edge(self):
        """
        An acknowledged order's disposition is R2-B3a's. Allowing
        ACKNOWLEDGED -> AMBIGUOUS/UNRESOLVED would merge "does an order
        exist at all" with "the order exists but its status is unreadable".
        """
        assert LEGAL_TRANSITIONS[JournalState.ACKNOWLEDGED] == frozenset(
            {JournalState.CLOSED})

    def test_57_terminal_states_have_no_outgoing_edges(self):
        """
        R / L: terminal is DERIVED from the graph, and after the absence-state
        correction only REJECTED and CLOSED qualify.

        LOOKUP_REPORTED_ABSENT was terminal in an earlier revision, which made
        it unfalsifiable: a later positive lookup could not be recorded. It is
        no longer terminal, and its non-resubmittability is documented rather
        than enforced by out-degree.
        """
        assert TERMINAL_STATES == frozenset({
            JournalState.REJECTED, JournalState.CLOSED})
        assert JournalState.LOOKUP_REPORTED_ABSENT not in TERMINAL_STATES
        for state in TERMINAL_STATES:
            assert LEGAL_TRANSITIONS[state] == frozenset()
            assert legal_transitions(state) == frozenset()

    @pytest.mark.parametrize("origin", sorted(
        (s for s in JournalState), key=lambda s: s.value))
    def test_58_illegal_edges_fail_loudly(self, origin):
        """Q: every unlisted edge raises, including self-edges."""
        for target in JournalState:
            if target in LEGAL_TRANSITIONS[origin]:
                continue
            with pytest.raises(JournalRecordError):
                new_transition_record(
                    client_order_id="x", seq=2, prev_state=origin,
                    state=target, transition_at=T1)

    def test_59_terminal_origin_message_says_so(self):
        with pytest.raises(JournalRecordError, match="terminal"):
            new_transition_record(
                client_order_id="x", seq=2,
                prev_state=JournalState.REJECTED,
                state=JournalState.ACKNOWLEDGED, transition_at=T1,
                broker_order_id="b")

    def test_60_stored_illegal_transition_fails_closed(self):
        payload = serialize_transition(new_transition_record(
            client_order_id="x", seq=2, prev_state=JournalState.PREPARED,
            state=JournalState.AMBIGUOUS, transition_at=T1))
        payload["prev_state"] = "closed"
        with pytest.raises(JournalRecordError):
            deserialize_transition(payload)

    def test_61_unknown_stored_state_fails_closed(self):
        payload = serialize_transition(new_transition_record(
            client_order_id="x", seq=2, prev_state=JournalState.PREPARED,
            state=JournalState.AMBIGUOUS, transition_at=T1))
        payload["state"] = "submitting"
        with pytest.raises(JournalRecordError, match="JournalState"):
            deserialize_transition(payload)

    def test_62_acknowledged_requires_a_broker_order_id(self):
        with pytest.raises(JournalRecordError, match="broker_order_id"):
            new_transition_record(
                client_order_id="x", seq=2,
                prev_state=JournalState.PREPARED,
                state=JournalState.ACKNOWLEDGED, transition_at=T1)

    def test_63_every_legal_edge_documents_its_evidence(self):
        edges = {(o, t) for o, targets in LEGAL_TRANSITIONS.items()
                 for t in targets}
        assert set(TRANSITION_EVIDENCE) == edges
        for text in TRANSITION_EVIDENCE.values():
            assert len(text) > 20

    def test_64_rejected_candidate_states_absent(self):
        """SUBMITTING / RECONCILED / TERMINAL were rejected by review."""
        values = {s.value for s in JournalState}
        assert len(values) == 7
        for absent in ("submitting", "reconciled", "terminal"):
            assert absent not in values

    def test_65_legal_transitions_covers_every_state(self):
        assert set(LEGAL_TRANSITIONS) == set(JournalState)

    def test_66_legal_transitions_rejects_non_members(self):
        for bad in ("prepared", None, 1):
            with pytest.raises(JournalRecordError, match="JournalState"):
                legal_transitions(bad)


# ---------------------------------------------------------------------------
# S / T -- classification
# ---------------------------------------------------------------------------

class TestClassification:

    def test_67_prepared_is_a_reconciliation_obligation(self):
        """S: never resumable, never a licence to resubmit."""
        assert requires_reconciliation(JournalState.PREPARED)
        assert not is_terminal(JournalState.PREPARED)

    def test_68_reconciliation_set_pinned(self):
        """
        M: LOOKUP_REPORTED_ABSENT IS an outstanding reconciliation obligation.

        A single non-strongly-consistent lookup does not establish the truth,
        so the intent still owes continued observation. Excluding it would
        make the state a silent dead end -- the very defect the terminality
        correction removes -- and would stop a later sweep from ever catching
        the GTC-orphan case.
        """
        assert RECONCILIATION_STATES == frozenset({
            JournalState.PREPARED, JournalState.AMBIGUOUS,
            JournalState.UNRESOLVED, JournalState.LOOKUP_REPORTED_ABSENT})
        assert requires_reconciliation(JournalState.LOOKUP_REPORTED_ABSENT)

    def test_69_acknowledged_is_in_neither_set(self):
        """
        T: explicitly pinned. Not a reconciliation obligation -- the order's
        existence is established -- and not terminal, because its
        disposition is still open. That disposition is R2-B3a's, and this
        gap is the boundary.
        """
        assert not requires_reconciliation(JournalState.ACKNOWLEDGED)
        assert not is_terminal(JournalState.ACKNOWLEDGED)
        assert JournalState.ACKNOWLEDGED not in RECONCILIATION_STATES
        assert JournalState.ACKNOWLEDGED not in TERMINAL_STATES

    def test_70_terminal_and_reconciliation_sets_are_disjoint(self):
        assert TERMINAL_STATES & RECONCILIATION_STATES == frozenset()

    def test_71_terminal_states_derived_from_the_table(self):
        """The two facts cannot drift, because one is computed."""
        assert TERMINAL_STATES == frozenset(
            s for s, onward in LEGAL_TRANSITIONS.items() if not onward)

    def test_72_predicates_reject_non_members(self):
        for bad in ("prepared", None, 1):
            with pytest.raises(JournalRecordError):
                is_terminal(bad)
            with pytest.raises(JournalRecordError):
                requires_reconciliation(bad)


# ---------------------------------------------------------------------------
# Absence-state correction -- the F17-3a review's blocking finding
# ---------------------------------------------------------------------------

class TestAbsenceStateCorrection:
    """
    An earlier revision named this state ABSENT_UNRESUBMITTED and made it
    TERMINAL, using terminality as the mechanism that prevented
    resubmission. That conflated two different properties and made a single
    lookup observation unfalsifiable: a later positive lookup could not be
    recorded, even though the repository documents the GTC-orphan path that
    reaches exactly that situation
    (`OrderExecutor._time_in_force_for`).
    """

    def test_113_old_state_no_longer_exists(self):
        """A: no alias is retained."""
        assert not hasattr(JournalState, "ABSENT_UNRESUBMITTED")
        assert "absent_unresubmitted" not in {s.value for s in JournalState}
        src = (_repo_root() / "core" / "mutation_journal_record.py").read_text()
        assert "ABSENT_UNRESUBMITTED" not in src

    def test_114_new_state_exists_with_epistemic_value(self):
        """B: the name and value scope the claim to the observation."""
        assert JournalState.LOOKUP_REPORTED_ABSENT.value == \
            "lookup_reported_absent"
        assert len(list(JournalState)) == 7

    def test_115_is_not_terminal(self):
        """C"""
        assert not is_terminal(JournalState.LOOKUP_REPORTED_ABSENT)
        assert LEGAL_TRANSITIONS[JournalState.LOOKUP_REPORTED_ABSENT] != \
            frozenset()

    def test_116_upward_edge_to_acknowledged_is_legal(self):
        """D/J: strictly stronger later evidence can correct the record."""
        assert LEGAL_TRANSITIONS[JournalState.LOOKUP_REPORTED_ABSENT] == \
            frozenset({JournalState.ACKNOWLEDGED})
        tr = new_transition_record(
            client_order_id="x", seq=9,
            prev_state=JournalState.LOOKUP_REPORTED_ABSENT,
            state=JournalState.ACKNOWLEDGED, transition_at=T1,
            broker_order_id="real-order-id")
        assert tr.state is JournalState.ACKNOWLEDGED
        assert tr.broker_order_id == "real-order-id"

    @pytest.mark.parametrize("forbidden", [
        JournalState.AMBIGUOUS,       # E
        JournalState.UNRESOLVED,      # F
        JournalState.REJECTED,        # G
        JournalState.PREPARED,        # H
        JournalState.CLOSED,
        JournalState.LOOKUP_REPORTED_ABSENT,
    ])
    def test_117_weaker_or_backward_edges_are_illegal(self, forbidden):
        """
        E/F/G/H: weaker or merely uncertain later evidence must not move the
        state backward and erase a definite observation.
        """
        with pytest.raises(JournalRecordError):
            new_transition_record(
                client_order_id="x", seq=9,
                prev_state=JournalState.LOOKUP_REPORTED_ABSENT,
                state=forbidden, transition_at=T1,
                broker_order_id="b")

    def test_118_correcting_transition_requires_a_broker_order_id(self):
        """I: the correction asserts an order exists, so it must name it."""
        with pytest.raises(JournalRecordError, match="broker_order_id"):
            new_transition_record(
                client_order_id="x", seq=9,
                prev_state=JournalState.LOOKUP_REPORTED_ABSENT,
                state=JournalState.ACKNOWLEDGED, transition_at=T1)

    def test_119_gtc_orphan_scenario_is_now_recordable(self):
        """
        J: the concrete scenario the review found unrecordable -- absence
        observed, then the real order surfaces.
        """
        absent = new_transition_record(
            client_order_id="x", seq=2, prev_state=JournalState.PREPARED,
            state=JournalState.LOOKUP_REPORTED_ABSENT, transition_at=T0,
            last_observation=Observation(http_status=404,
                                         broker_code=40410000))
        corrected = new_transition_record(
            client_order_id="x", seq=3,
            prev_state=absent.state, state=JournalState.ACKNOWLEDGED,
            transition_at=T1, broker_order_id="late-discovered")
        assert absent.state is JournalState.LOOKUP_REPORTED_ABSENT
        assert corrected.state is JournalState.ACKNOWLEDGED
        for tr in (absent, corrected):
            assert deserialize_transition(serialize_transition(tr)) == tr

    def test_120_non_resubmittable_is_documented_not_structural(self):
        """
        K: the refusal to resubmit lives in prose and in F17-5, NEVER in the
        shape of the graph. Terminality must not be the mechanism.
        """
        src = (_repo_root() / "core" / "mutation_journal_record.py").read_text()
        assert "NON-RESUBMITTABLE" in src
        assert "replacement submission is safe" in src
        # ...and the graph does NOT enforce it:
        assert not is_terminal(JournalState.LOOKUP_REPORTED_ABSENT)

    def test_121_all_three_inbound_edges_preserved(self):
        """The state is still reachable from every prior reconciliation point."""
        for origin in (JournalState.PREPARED, JournalState.AMBIGUOUS,
                       JournalState.UNRESOLVED):
            assert JournalState.LOOKUP_REPORTED_ABSENT in \
                LEGAL_TRANSITIONS[origin]

    def test_122_evidence_documented_for_the_new_edge(self):
        key = (JournalState.LOOKUP_REPORTED_ABSENT, JournalState.ACKNOWLEDGED)
        assert key in TRANSITION_EVIDENCE
        assert "STRICTLY STRONGER" in TRANSITION_EVIDENCE[key]


# ---------------------------------------------------------------------------
# Strict unknown-key policy
# ---------------------------------------------------------------------------

class TestStrictKeyPolicy:
    """
    Unknown keys are REFUSED, not ignored. A stray authoritative-looking
    field would otherwise be visible in the file while this module silently
    discarded it -- the one place the module previously departed from
    "corruption is detected, never repaired".
    """

    def _tr_payload(self):
        return serialize_transition(new_transition_record(
            client_order_id="x", seq=2, prev_state=JournalState.PREPARED,
            state=JournalState.AMBIGUOUS, transition_at=T1,
            last_observation=Observation(http_status=504, note="timeout")))

    def test_123_key_sets_are_exact_and_exported(self):
        assert PREPARED_KEYS == set(serialize_prepared(_prepared()).keys())
        assert TRANSITION_KEYS == set(self._tr_payload().keys())
        assert OBSERVATION_KEYS == set(
            self._tr_payload()["last_observation"].keys())

    @pytest.mark.parametrize("stray", [
        "broker_order_id",     # authoritative on a transition, not here
        "state",               # authoritative, wrong record type
        "prev_state",
        "checksum",            # a 3b/3c concern leaking in
        "qty_2",
        "totally_unknown",
    ])
    def test_124_unknown_key_on_prepared_fails_closed(self, stray):
        payload = serialize_prepared(_prepared())
        payload[stray] = "surprise"
        with pytest.raises(JournalRecordError, match="unexpected key"):
            deserialize_prepared(payload)

    @pytest.mark.parametrize("stray", [
        "qty",                 # sizing authority, wrong record type
        "client_order_id_2",
        "limit_price",
        "id_schema",           # not carried on transitions
        "totally_unknown",
    ])
    def test_125_unknown_key_on_transition_fails_closed(self, stray):
        payload = self._tr_payload()
        payload[stray] = "surprise"
        with pytest.raises(JournalRecordError, match="unexpected key"):
            deserialize_transition(payload)

    @pytest.mark.parametrize("stray", ["state", "broker_order_id", "extra"])
    def test_126_unknown_key_on_observation_fails_closed(self, stray):
        payload = self._tr_payload()
        payload["last_observation"][stray] = "surprise"
        with pytest.raises(JournalRecordError, match="unexpected key"):
            deserialize_transition(payload)

    def test_127_error_names_record_type_and_offending_keys(self):
        payload = serialize_prepared(_prepared())
        payload["zzz_stray"] = 1
        with pytest.raises(JournalRecordError) as exc:
            deserialize_prepared(payload)
        text = str(exc.value)
        assert "prepared" in text
        assert "zzz_stray" in text

    @pytest.mark.parametrize("key", sorted(PREPARED_KEYS))
    def test_128_every_missing_prepared_key_fails_closed(self, key):
        payload = serialize_prepared(_prepared())
        del payload[key]
        with pytest.raises(JournalRecordError, match="missing required key"):
            deserialize_prepared(payload)

    @pytest.mark.parametrize("key", sorted(TRANSITION_KEYS))
    def test_129_every_missing_transition_key_fails_closed(self, key):
        payload = self._tr_payload()
        del payload[key]
        with pytest.raises(JournalRecordError, match="missing required key"):
            deserialize_transition(payload)

    def test_130_nullable_keys_must_be_present_as_null(self):
        """
        Optional VALUE is not optional KEY: `qty`/`notional`/`limit_price`
        and `broker_order_id`/`last_observation` must appear, even as null.
        """
        payload = serialize_prepared(_prepared())
        assert payload["notional"] is None
        deserialize_prepared(payload)          # present-as-null is fine
        del payload["notional"]
        with pytest.raises(JournalRecordError, match="missing required key"):
            deserialize_prepared(payload)

    def test_131_clean_payloads_still_round_trip(self):
        """The gate must not reject anything the serializer produces."""
        for kind in IntentKind:
            rec = _prepared(intent=_intent(kind, 2))
            assert deserialize_prepared(serialize_prepared(rec)) == rec
        tr = deserialize_transition(self._tr_payload())
        assert tr.state is JournalState.AMBIGUOUS


# ---------------------------------------------------------------------------
# U / V -- duplicate and conflict semantics
# ---------------------------------------------------------------------------

class TestDuplicateSemantics:

    def _tr(self, **over):
        kwargs = dict(client_order_id="x", seq=2,
                      prev_state=JournalState.PREPARED,
                      state=JournalState.AMBIGUOUS, transition_at=T1)
        kwargs.update(over)
        return new_transition_record(**kwargs)

    def test_73_identical_transitions_recognised(self):
        """U"""
        assert transitions_are_identical(self._tr(), self._tr())
        assert not transitions_conflict(self._tr(), self._tr())

    def test_74_diagnostic_wording_does_not_create_a_conflict(self):
        """
        U/V: `last_observation` is diagnostic. A reworded note must not look
        like a state conflict -- the trap the design review flagged.
        """
        a = self._tr(last_observation=Observation(note="gateway timeout"))
        b = self._tr(last_observation=Observation(note="504 from proxy"))
        assert transitions_are_identical(a, b)
        assert not transitions_conflict(a, b)

    def test_75_conflicting_state_at_one_seq_conflicts(self):
        """V"""
        a = self._tr(state=JournalState.AMBIGUOUS)
        b = self._tr(state=JournalState.ACKNOWLEDGED,
                     broker_order_id="broker-1")
        assert not transitions_are_identical(a, b)
        assert transitions_conflict(a, b)

    def test_76_conflicting_prev_state_conflicts(self):
        a = self._tr(prev_state=JournalState.PREPARED)
        b = self._tr(prev_state=JournalState.AMBIGUOUS,
                     state=JournalState.UNRESOLVED)
        assert not transitions_are_identical(a, b)
        assert transitions_conflict(a, b)

    def test_77_two_broker_order_ids_for_one_identity_conflict(self):
        """
        V: a broker order id, once known, is immutable. Two ids for one
        identity means the journal has two answers to "which order is this".
        """
        a = self._tr(state=JournalState.ACKNOWLEDGED,
                     broker_order_id="broker-1")
        b = self._tr(state=JournalState.ACKNOWLEDGED,
                     broker_order_id="broker-2")
        assert transitions_conflict(a, b)

    def test_78_different_intents_never_conflict(self):
        a = self._tr(client_order_id="x")
        b = self._tr(client_order_id="y", state=JournalState.ACKNOWLEDGED,
                     broker_order_id="b")
        assert not transitions_conflict(a, b)

    def test_79_different_seq_is_not_a_conflict(self):
        a = self._tr(seq=2)
        b = self._tr(seq=3)
        assert not transitions_are_identical(a, b)
        assert not transitions_conflict(a, b)

    def test_80_prepared_conflict_on_immutable_fields(self):
        """V: the reused-rebalance-batch shape."""
        a = _prepared(symbol="SPY")
        b = _prepared(symbol="QQQ")
        assert a.client_order_id == b.client_order_id
        assert prepared_records_conflict(a, b)

    @pytest.mark.parametrize("over", [
        {"symbol": "QQQ"}, {"side": JournalSide.SELL},
        {"qty": 11.0}, {"limit_price": 1.0},
        {"time_in_force": JournalTimeInForce.GTC},
    ])
    def test_81_each_immutable_field_is_load_bearing(self, over):
        assert prepared_records_conflict(_prepared(), _prepared(**over))

    def test_82_identical_prepared_records_do_not_conflict(self):
        """
        Indistinguishable from a duplicate write HERE; detecting that is
        F17-3c's job using `seq`.
        """
        assert not prepared_records_conflict(_prepared(), _prepared())

    def test_83_different_identities_never_conflict(self):
        a = _prepared()
        b = _prepared(intent=_intent(IntentKind.CLOSE, 1))
        assert a.client_order_id != b.client_order_id
        assert not prepared_records_conflict(a, b)

    def test_84_conflict_helpers_reject_wrong_types(self):
        rec, tr = _prepared(), self._tr()
        for bad in (None, "x", 1):
            with pytest.raises(JournalRecordError):
                transitions_are_identical(tr, bad)
            with pytest.raises(JournalRecordError):
                transitions_conflict(bad, tr)
            with pytest.raises(JournalRecordError):
                prepared_records_conflict(rec, bad)


# ---------------------------------------------------------------------------
# Observation bounds, seq contract, header model
# ---------------------------------------------------------------------------

class TestObservationBounds:

    def test_85_over_long_text_refused_not_truncated(self):
        long = "x" * (MAX_OBSERVATION_TEXT + 1)
        with pytest.raises(JournalRecordError, match="REFUSED"):
            new_transition_record(
                client_order_id="x", seq=2,
                prev_state=JournalState.PREPARED,
                state=JournalState.AMBIGUOUS, transition_at=T1,
                last_observation=Observation(note=long))

    def test_86_boundary_length_accepted(self):
        ok = "x" * MAX_OBSERVATION_TEXT
        tr = new_transition_record(
            client_order_id="x", seq=2, prev_state=JournalState.PREPARED,
            state=JournalState.AMBIGUOUS, transition_at=T1,
            last_observation=Observation(note=ok))
        assert tr.last_observation.note == ok

    def test_87_structured_absence_signal_is_representable(self):
        """The F17 probe's finding: 404 + Alpaca code 40410000."""
        tr = new_transition_record(
            client_order_id="x", seq=3, prev_state=JournalState.AMBIGUOUS,
            state=JournalState.LOOKUP_REPORTED_ABSENT, transition_at=T1,
            last_observation=Observation(http_status=404,
                                         broker_code=40410000))
        payload = serialize_transition(tr)
        assert payload["last_observation"]["broker_code"] == 40410000
        assert deserialize_transition(payload) == tr

    def test_88_non_observation_refused(self):
        with pytest.raises(JournalRecordError, match="Observation"):
            new_transition_record(
                client_order_id="x", seq=2,
                prev_state=JournalState.PREPARED,
                state=JournalState.AMBIGUOUS, transition_at=T1,
                last_observation={"note": "dict not accepted"})


class TestSequenceContract:

    def test_89_seq_is_a_positive_int(self):
        assert _prepared(seq=1).seq == 1
        assert _prepared(seq=97).seq == 97

    @pytest.mark.parametrize("bad", [0, -1, True, False, 1.0, "1", None])
    def test_90_invalid_seq_refused(self, bad):
        with pytest.raises(JournalRecordError, match="seq"):
            _prepared(seq=bad)
        with pytest.raises(JournalRecordError, match="seq"):
            new_transition_record(
                client_order_id="x", seq=bad,
                prev_state=JournalState.PREPARED,
                state=JournalState.AMBIGUOUS, transition_at=T1)

    def test_91_prepared_seq_is_not_pinned_to_one(self):
        """
        `seq` is JOURNAL-WIDE, not per-intent -- a deliberate deviation from
        the design question's framing. A journal-wide counter detects a
        record lost from the MIDDLE of the file, including a whole PREPARED
        record vanishing; a per-intent counter starting at 1 cannot detect a
        lost intent at all. So the 5th intent's PREPARED record may legally
        carry seq=9.
        """
        assert _prepared(seq=9).seq == 9

    def test_92_no_allocation_helper_exists(self):
        """Allocation is the writer's, under its lock (F17-3b)."""
        import core.mutation_journal_record as mod
        for forbidden in ("next_seq", "allocate_seq", "reserve_seq"):
            assert not hasattr(mod, forbidden)


class TestHeaderModel:

    def test_93_header_is_a_pure_value_type(self):
        h = JournalHeader(journal_schema=JOURNAL_SCHEMA,
                          id_schema=CLIENT_ORDER_ID_SCHEMA,
                          mode=JournalMode.PAPER)
        assert h.mode is JournalMode.PAPER
        assert h.account_fingerprint is None
        assert hash(h) == hash(h)

    def test_94_mode_alone_does_not_prove_account_identity(self):
        """
        Two different paper accounts share mode="paper", so a mode match is
        not an account match. The fingerprint field is Optional because the
        accessor does not exist yet: `AccountInfo` carries equity, cash,
        buying power and status but NOT account_number.
        """
        a = JournalHeader(JOURNAL_SCHEMA, CLIENT_ORDER_ID_SCHEMA,
                          JournalMode.PAPER, None)
        b = JournalHeader(JOURNAL_SCHEMA, CLIENT_ORDER_ID_SCHEMA,
                          JournalMode.PAPER, None)
        assert a == b          # indistinguishable...
        src = (_repo_root() / "core" / "alpaca_client.py").read_text()
        assert "account_number" not in src   # ...and no accessor exists yet

    def test_95_header_is_type_only_no_writer(self):
        import core.mutation_journal_record as mod
        for forbidden in ("write_header", "read_header", "verify_header",
                          "fingerprint_account"):
            assert not hasattr(mod, forbidden)


# ---------------------------------------------------------------------------
# X / Y / Z -- purity
# ---------------------------------------------------------------------------

class TestPurity:

    # `uuid` joined the allowlist with the cancel record primitive, which
    # validates canonical uuid TEXT for `cancel_id` and
    # `target_broker_order_id`. It is neither I/O, broker, clock nor hash:
    # only `uuid.UUID(...)` PARSING is used, never a generator -- `test_97`
    # bans the calls and the cancel suite pins that no uuid1/uuid4 appears.
    # F17 Slice D adds `types` for `MappingProxyType` -- the read-only
    # mapping that keeps the observation ownership index immutable. Pure
    # stdlib; no I/O, clock or broker reach.
    ALLOWED_IMPORTS = {"__future__", "datetime", "math", "enum", "typing",
                       "core", "uuid", "types"}

    def test_96_module_imports_no_io_or_broker_modules(self):
        """X/Y: proven from the AST, not from behaviour."""
        src = (_repo_root() / "core" / "mutation_journal_record.py").read_text()
        tree = ast.parse(src)
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(a.name.split(".")[0] for a in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
        assert imported <= self.ALLOWED_IMPORTS, sorted(imported)
        for forbidden in ("os", "io", "socket", "requests", "pathlib",
                          "json", "threading", "fcntl", "alpaca", "random",
                          "logging", "time", "sqlite3", "hashlib"):
            assert forbidden not in imported, forbidden

    def test_97_no_clock_call_and_no_io_call_in_source(self):
        """
        X: `datetime` is imported for TYPE VALIDATION, which is legitimate,
        so the AST test cannot simply ban it. This bans the CALLS instead.
        """
        src = (_repo_root() / "core" / "mutation_journal_record.py").read_text()
        tree = ast.parse(src)
        called = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                fn = node.func
                if isinstance(fn, ast.Attribute):
                    called.add(fn.attr)
                elif isinstance(fn, ast.Name):
                    called.add(fn.id)
        for forbidden in ("now", "utcnow", "today", "time", "monotonic",
                          "open", "fsync", "flock", "mkdir", "getenv",
                          "urandom", "system"):
            assert forbidden not in called, forbidden

    def test_98_no_checksum_algorithm_baked_in(self):
        """
        Checksums protect SERIALIZED STORAGE records and belong to
        F17-3b/3c, so the semantic model must not pick one.
        """
        src = (_repo_root() / "core" / "mutation_journal_record.py").read_text()
        for forbidden in ("crc32", "sha256", "md5", "blake2", "checksum",
                          "hashlib"):
            assert forbidden not in src.lower(), forbidden

    def test_99_no_module_level_mutable_state(self):
        """
        The transition tables are read-only mappings/frozensets. A mutable
        module global would make replay order-dependent.
        """
        import core.mutation_journal_record as mod
        mutable = {
            name for name, value in vars(mod).items()
            if not name.startswith("__")
            and isinstance(value, (list, set, bytearray))
        }
        assert mutable == set(), sorted(mutable)
        assert isinstance(TERMINAL_STATES, frozenset)
        assert isinstance(RECONCILIATION_STATES, frozenset)
        for onward in LEGAL_TRANSITIONS.values():
            assert isinstance(onward, frozenset)

    def test_100_import_has_no_side_effects(self):
        """
        Z: loaded as an INDEPENDENT COPY, not via importlib.reload, which
        would rebind the enums in the shared module dict and break
        isinstance checks in every later test (the F17-2 trap).
        """
        import importlib.util
        path = _repo_root() / "core" / "mutation_journal_record.py"
        spec = importlib.util.spec_from_file_location(
            "_f17_3a_isolated_copy", path)
        assert spec is not None and spec.loader is not None
        fresh = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(fresh)
        assert fresh.JOURNAL_SCHEMA == JOURNAL_SCHEMA
        # The real module is untouched.
        assert verify_prepared_identity(_prepared()) == \
            _prepared().client_order_id

    def test_101_records_are_immutable(self):
        rec, tr = _prepared(), new_transition_record(
            client_order_id="x", seq=2, prev_state=JournalState.PREPARED,
            state=JournalState.AMBIGUOUS, transition_at=T1)
        with pytest.raises(AttributeError):
            rec.qty = 1.0                      # type: ignore[misc]
        with pytest.raises(AttributeError):
            tr.state = JournalState.CLOSED     # type: ignore[misc]

    def test_102_serialization_never_mutates_its_input(self):
        rec = _prepared()
        before = tuple(rec)
        serialize_prepared(rec)
        assert tuple(rec) == before


# ---------------------------------------------------------------------------
# Sensitivity controls -- the tests that make the safety tests meaningful
# ---------------------------------------------------------------------------

class TestSensitivityControls:
    """
    Each control proves a safety gate is REACHABLE, so its test cannot pass
    against an inert implementation. The F17-1 and F17-2 reviews both found
    a gate whose test would have passed with the gate removed.
    """

    def test_103_identity_check_is_reachable(self, monkeypatch):
        """
        If `verify_prepared_identity` were a no-op, a tampered record would
        serialize happily. Prove the gate fires by neutering it and
        observing the difference.
        """
        import core.mutation_journal_record as mod
        tampered = _prepared()._replace(ordinal=42)

        with pytest.raises(JournalRecordError, match="INTEGRITY FAILURE"):
            mod.serialize_prepared(tampered)

        monkeypatch.setattr(mod, "verify_prepared_identity",
                            lambda record: record.client_order_id)
        payload = mod.serialize_prepared(tampered)
        assert payload["ordinal"] == 42, (
            "with the gate neutered the tampered record serialises, which "
            "is what test_41 would have missed if the gate were absent")

    def test_104_transition_matrix_is_reachable(self, monkeypatch):
        """
        If LEGAL_TRANSITIONS were permissive, illegal edges would be
        recorded. Prove the table is consulted.
        """
        import core.mutation_journal_record as mod

        with pytest.raises(JournalRecordError):
            mod.new_transition_record(
                client_order_id="x", seq=2,
                prev_state=JournalState.CLOSED,
                state=JournalState.AMBIGUOUS, transition_at=T1)

        permissive = {s: frozenset(JournalState) for s in JournalState}
        monkeypatch.setattr(mod, "LEGAL_TRANSITIONS", permissive)
        tr = mod.new_transition_record(
            client_order_id="x", seq=2, prev_state=JournalState.CLOSED,
            state=JournalState.AMBIGUOUS, transition_at=T1)
        assert tr.state is JournalState.AMBIGUOUS, (
            "with a permissive table the illegal edge is accepted, so "
            "test_58 is measuring the real table")

    def test_105_schema_gate_is_reachable(self, monkeypatch):
        import core.mutation_journal_record as mod
        payload = mod.serialize_prepared(_prepared())
        payload["journal_schema"] = 999
        with pytest.raises(JournalRecordError):
            mod.deserialize_prepared(payload)
        monkeypatch.setattr(mod, "JOURNAL_SCHEMA", 999)
        assert mod.deserialize_prepared(payload).seq == 1

    def test_105b_unknown_key_gate_is_reachable(self, monkeypatch):
        """
        If `_require_exact_keys` were a no-op, a stray authoritative-looking
        key would be silently dropped -- which is exactly the behaviour the
        review found and this correction removes.
        """
        import core.mutation_journal_record as mod
        payload = mod.serialize_prepared(_prepared())
        payload["broker_order_id"] = "sneaky"

        with pytest.raises(JournalRecordError, match="unexpected key"):
            mod.deserialize_prepared(payload)

        monkeypatch.setattr(mod, "_require_exact_keys",
                            lambda mapping, allowed, record_type: None)
        loaded = mod.deserialize_prepared(payload)
        assert loaded.qty == 10.0, (
            "with the gate neutered the stray key is silently dropped, which "
            "is what test_124 would have missed if the gate were absent")

    def test_105c_absence_state_terminality_gate_is_reachable(self,
                                                              monkeypatch):
        """
        If LOOKUP_REPORTED_ABSENT were made terminal again, the correcting
        transition would become unrecordable. Prove the tests measure the
        real table.
        """
        import core.mutation_journal_record as mod

        tr = mod.new_transition_record(
            client_order_id="x", seq=9,
            prev_state=JournalState.LOOKUP_REPORTED_ABSENT,
            state=JournalState.ACKNOWLEDGED, transition_at=T1,
            broker_order_id="b")
        assert tr.state is JournalState.ACKNOWLEDGED

        regressed = dict(mod.LEGAL_TRANSITIONS)
        regressed[JournalState.LOOKUP_REPORTED_ABSENT] = frozenset()
        monkeypatch.setattr(mod, "LEGAL_TRANSITIONS", regressed)
        with pytest.raises(JournalRecordError, match="terminal"):
            mod.new_transition_record(
                client_order_id="x", seq=9,
                prev_state=JournalState.LOOKUP_REPORTED_ABSENT,
                state=JournalState.ACKNOWLEDGED, transition_at=T1,
                broker_order_id="b")

    def test_106_numeric_finiteness_gate_is_reachable(self):
        """A NaN really does reach the validator rather than being cast."""
        with pytest.raises(JournalRecordError, match="NaN"):
            _prepared(qty=float("nan"))
        # And the reason it matters: NaN is not valid JSON.
        with pytest.raises(ValueError):
            json.dumps(float("nan"), allow_nan=False)


# ---------------------------------------------------------------------------
# No wiring
# ---------------------------------------------------------------------------

class TestNotWired:

    def test_107_only_sanctioned_modules_consume_the_record_model(self):
        """
        THE BOUNDARY MOVED WITH F17-3b, DELIBERATELY.

        Before F17-3b this asserted that NO production module imported the
        record model. The journal layer has two intended consumers now and
        no more: F17-3b's writer, which turns records into bytes, and
        F17-3c's replay, which turns bytes back into records. The check is
        on the IMPORT GRAPH, so a broker-facing module cannot acquire the
        record model indirectly through either of them.
        """
        graph = _core_import_graph()
        direct = {name for name, deps in graph.items()
                  if "mutation_journal_record" in deps}
        # F17-5 ADDS EXACTLY ONE, AND IT IS NOT BROKER-FACING. The unwired
        # submission boundary builds the records it appends, so it must name
        # the model. It reaches no broker: it takes an opaque mutation
        # callable and imports no client, which `test_59` in
        # tests/test_submission_boundary.py pins directly.
        # F17-6 ADDS `order_executor`, AND NARROWS WHAT THAT MEANS. The
        # protected initial submit must DESCRIBE its mutation to the boundary
        # -- side, order type, time-in-force -- and branch on the outcome
        # state it is handed back. Those four enums are shared vocabulary, not
        # journal capability: `test_108` pins that the executor imports those
        # four names and nothing else from this module, and that it can build
        # no record and append nothing.
        # THE CANCELLATION BOUNDARY IS THE FIFTH NAMED CONSUMER. It builds
        # a cancel PREPARED record and its outcome record, which is the same
        # relationship the submission boundary has to the submit records.
        # The narrower rule still applies on top of this one: a separate
        # per-symbol guard in `tests/test_cancel_journal_record.py` limits
        # it to three of the eleven cancel-specific symbols and keeps the
        # serializers, wire key sets and transition table closed to it.
        # THE STARTUP CANCELLATION RECONCILER IS THE SIXTH, AND IT IS THE
        # FIRST NON-BOUNDARY WRITER. It builds cancel OUTCOME records for
        # obligations replay handed it, so it must name the model -- but
        # the per-symbol guard in tests/test_cancel_journal_record.py
        # holds it to TWO of the eleven cancel symbols, and it is the one
        # consumer here that cannot name `CancelPreparedRecord` at all.
        # Describing an existing cancellation and opening a new one stay
        # different powers.
        # CIRCUIT-BREAKER L0 ADDS THE RISK-OFF WORKER, THE SEVENTH. It builds
        # risk-BASELINE records only -- no submission and no cancellation
        # symbol -- and imports no client: it reads equity through an
        # injected callable and cannot reach a broker mutator.
        # CIRCUIT-BREAKER L2-B ADDS THE TRIP COORDINATOR, THE EIGHTH. It
        # builds accepted-risk-trip records only and holds no client.
        # CIRCUIT-BREAKER L2-C ADDS `liquidation_permit`, THE NINTH, AND IT
        # BUILDS NO RECORD AT ALL. It names three vocabulary types --
        # `JournalMode`, `RiskTripAcceptedRecord`, `RiskTripStatus` -- to
        # type-check the durable accepted trip it reads from the writer.
        # tests/test_liquidation_permit.py pins those three names, no
        # serializer and no record construction.
        # CIRCUIT-BREAKER L2-D2B ADDS `liquidation_boundary`, THE TENTH. It
        # builds the liquidation PREPARED and outcome records it appends --
        # the relationship the submission and cancel boundaries have to
        # theirs -- and holds no client: the adapter is bound by bootstrap.
        # CIRCUIT-BREAKER L2-R2 ADDS `liquidation_recovery`, THE ELEVENTH.
        # Like the startup cancel reconciler, it is a read-only-toward-the-
        # broker writer: it builds ONLY non-resolving recovery observations
        # and calls ONLY the exact order lookup on its client.
        # F17 SLICE B ADDS `submission_recovery_observer`, THE TWELFTH, AND
        # IT BUILDS NO RECORD AT ALL. It names vocabulary -- `JournalState`,
        # `JournalMode`, `JournalOrderType`, `RECONCILIATION_STATES`,
        # `JournalRecordError` -- and the read-only `verify_prepared_identity`
        # check, to validate the obligations it observes. It imports no
        # serializer, no record constructor and no writer, appends nothing
        # and has zero production callers (pinned in
        # tests/test_submission_recovery_observer.py).
        # F17 ADDS `submission_observation_recorder`, THE THIRTEENTH. It
        # builds ONLY `SubmissionRecoveryObservationRecord` and uses only
        # the pure rules `serialize_submission_observation`,
        # `submission_observation_error`, `broker_ownership_error` and
        # `apply_submission_observation`, to pre-check each record with the
        # record layer's own rules before the writer re-checks it.
        assert direct == {"mutation_journal", "mutation_journal_replay",
                          "submission_boundary", "order_executor",
                          "cancel_boundary", "cancel_reconciler",
                          "risk_off_worker", "risk_trip_coordinator",
                          "liquidation_permit", "liquidation_boundary",
                          "liquidation_recovery",
                          "submission_recovery_observer",
                          "submission_observation_recorder",
                          # F17 S1 Stage 1: the check-only determination
                          # pass builds ONLY `SubmissionDeterminationRecord`
                          # and uses the pure determination rules; it holds
                          # no mutator and appends only its one record type.
                          "submission_determination",
                          # FULL D8: the shutdown coordinator builds ONLY the
                          # eight D8 record types it appends through the
                          # writer, and holds no client (lookup/mutate are
                          # injected callables).
                          "d8_shutdown"}, (
            "only the journal layer, the two mutation boundaries, the "
            "protected-submit owner and the startup reconciler may consume "
            "the record model; got %s" % sorted(direct))

        # F17-5: `order_executor` reaches the layer through the injected
        # session TYPE alone. `test_108` pins that it is the only reference
        # and that no journal capability is used from it.
        for module in BROKER_FACING:
            if module in ("order_executor", "orchestrator"):
                continue
            reach = _reachable(graph, module)
            assert "mutation_journal_record" not in reach, (
                "%s reaches the record model via %s" % (module, sorted(reach)))
            assert "mutation_journal" not in reach, (
                "%s reaches the journal writer via %s"
                % (module, sorted(reach)))

    def test_107b_writer_does_not_reach_the_order_path(self):
        """
        The reverse direction, which a one-way check would miss: the writer
        must not import an execution module either, or the journal layer
        would become a route INTO the order path.
        """
        graph = _core_import_graph()
        reach = _reachable(graph, "mutation_journal")
        for module in BROKER_FACING:
            assert module not in reach, (
                "the writer reaches %s via %s" % (module, sorted(reach)))
        # F12 S3 (owner-authorised, D1): the pure `journal_identity` leaf is
        # the ONE module admitted beside the record and intent layers. It
        # reaches no project module, so it cannot become a route from the
        # writer into execution; the BROKER_FACING loop above is unchanged.
        assert reach <= {"mutation_journal_record", "order_intent",
                         "journal_identity"}, sorted(reach)
        assert graph["journal_identity"] == set(), sorted(graph["journal_identity"])
        assert _reachable(graph, "journal_identity") == set()

    def test_108_order_executor_untouched(self):
        """
        NARROWED BY F17-5. `order_intent` now reaches the executor and the
        orchestrator by design: the decision layer names a trade and the
        executor adopts that name. Carrying an identity is not the same as
        RECORDING or SENDING one, so what this guards is unchanged -- the
        JOURNAL layer must still reach neither, and no client_order_id may
        reach a broker request.
        """
        src = (_repo_root() / "core" / "order_executor.py").read_text()
        # F17-6 REPLACES THE BLANKET `client_order_id=` BAN WITH THE THING
        # IT WAS STANDING IN FOR. The executor now names that keyword once,
        # passing the identity the BOUNDARY stamped to `revoke()` as
        # correlation evidence. What must stay impossible is the executor
        # STAMPING one, so the check is on assignment rather than on the
        # substring: `SubmissionBoundary` remains the only writer of this
        # field, and the executor reads it back or does without it.
        import ast as _ast
        for node in _ast.walk(_ast.parse(src)):
            if isinstance(node, _ast.Assign):
                for target in node.targets:
                    assert not (isinstance(target, _ast.Attribute)
                                and target.attr == "client_order_id"), (
                        "order_executor must never stamp a client_order_id; "
                        "line %d" % node.lineno)
        assert "encode_client_order_id" not in src
        assert [l.strip() for l in src.splitlines()
                if "mutation_journal" in l] == [
            "from core.mutation_journal_record import (",
            "from core.mutation_journal_session import JournalSession"], (
                "unexpected journal reference")
        # THE FOUR SHARED ENUMS, AND NOTHING THAT BUILDS A RECORD. F17-6 lets
        # the executor DESCRIBE a mutation to the boundary -- side, type,
        # time-in-force and the outcome state it branches on -- while the
        # boundary remains the only component that constructs or appends one.
        tree = ast.parse(src)
        imported = sorted(
            alias.name
            for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom)
            and node.module == "core.mutation_journal_record"
            for alias in node.names)
        # F17 SLICE B ADDS EXACTLY TWO MORE, AND BOTH ARE READS. The
        # executor branches on `CancelJournalState` to decide whether a
        # cancellation was ambiguous, and builds one `Observation` of
        # bounded broker evidence for the boundary to carry. Neither
        # constructs, appends or reaches a record: the list below is still
        # enums plus one value type, and the three bans beneath it are
        # unchanged.
        assert imported == ["CancelJournalState", "JournalOrderType",
                            "JournalSide", "JournalState",
                            "JournalTimeInForce", "Observation"], imported
        assert "new_prepared_record" not in src
        assert "PreparedRecord" not in src
        assert "TransitionRecord" not in src

    def test_109_writer_exists_replay_and_reconciler_do_not(self):
        """
        The F17-3/F17-5 boundaries, kept distinct rather than collapsed
        into one "nothing exists yet".

        F17-3b's writer and F17-3c's replay now EXIST by design.
        Reconciliation (F17-5) does not, and this is what keeps its arrival
        a deliberate act rather than a side effect of the journal becoming
        readable.
        """
        core = _repo_root() / "core"
        assert (core / "mutation_journal.py").exists(), (
            "the F17-3b writer should exist by now")
        assert (core / "mutation_journal_replay.py").exists(), (
            "the F17-3c replay should exist by now")
        assert not (core / "order_reconciler.py").exists(), "F17-5"
        assert not (core / "symbol_lock.py").exists(), "F17-7"

    def test_109b_writer_carries_no_replay_or_reconciliation(self):
        """
        Absence of a FILE is weak evidence on its own -- the capability
        could simply have been written inside the writer. Assert the
        capability is absent too.
        """
        src = (_repo_root() / "core" / "mutation_journal.py").read_text()
        for forbidden in ("def replay", "def reconcile", "readlines",
                          "def _read_last", "O_RDWR", "get_order_by_client_id",
                          "submit_order", "symbol_lock"):
            assert forbidden not in src, forbidden

    def test_110_no_journal_path_or_config_key(self):
        """
        No filesystem path and no config key were introduced.

        The forbidden tokens are chosen to be path-shaped rather than
        substrings of legitimate field names -- an earlier version used
        ".journal", which matches `record.journal_schema`.
        """
        src = (_repo_root() / "core" / "mutation_journal_record.py").read_text()
        for forbidden in (".jsonl", "journal_path", "journal_dir",
                          "state/", "/tmp", "os.path", "Path("):
            assert forbidden not in src, forbidden
        settings = (_repo_root() / "config" / "settings.yaml").read_text()
        assert "journal" not in settings.lower()

    def test_111_f17_remains_open(self):
        src = (_repo_root() / "core" / "alpaca_client.py").read_text()
        assert "F17 remains OPEN" in src

    def test_112_caller_obligations_documented(self):
        """Rebalance and bracket obligations are recorded, not enforced."""
        src = (_repo_root() / "core" / "mutation_journal_record.py").read_text()
        assert "fresh `trade_id` per rebalance" in src
        assert "bracket PARENT" in src
