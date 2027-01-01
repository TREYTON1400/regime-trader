"""
tests/test_intent_ownership.py -- F17-5: stable OrderIntent ownership.

Offline only. In-process fakes; an autouse guard hard-fails any socket.

WHAT THIS SLICE LANDS, AND WHAT IT DELIBERATELY DOES NOT. The identity of
one intended broker order is now MINTED BY THE DECISION LAYER and CONSUMED
by the executor. Nothing is encoded, journalled, permitted or sent: the
broker request bytes are byte-for-byte what they were before, and F17
remains OPEN.

WHY OWNERSHIP HAD TO MOVE. `submit_order` used to mint its own `trade_id`
on ENTRY. An identity born on entry cannot survive a caller that enters
twice: the second entry produces a second, unrelated name, and afterwards
nothing can tell one logical decision's two submissions apart. No such
re-entry exists in the tree today -- both callers invoke `submit_order`
exactly once per approved decision -- so this is a LATENT hazard closed
before it becomes live, and the prerequisite the F17 audit names before a
`client_order_id` may be derived from a `trade_id` at all.

THE DISTINCTION THIS FILE DOES NOT BLUR. Stable ownership makes two
economically equivalent decisions on successive bars DISTINGUISHABLE. It
does not, and must not, collapse them into one: successive bars carry fresh
data and an independent risk verdict, so they are genuinely new decisions.
Duplicate-submission is closed (audit F17-5, commit 0c8edce); duplicate
DECISION is a separate question and is not addressed here.

WHY THE NEGATIVE PROOFS MATTER MOST. Half of these tests assert that
something did NOT happen -- no internal mint, no fallback, no encode, no
journal, no permit, no request-field drift. A plumbing slice is only safe
if it is provably plumbing, so the absences are the subject, not filler.
"""

import ast
import pathlib
import re
import socket
import time
import uuid
from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from core.order_intent import encode_client_order_id
from core.submission_permit import PermitState, SubmissionPermitError
from core.mutation_journal import MutationJournalError

from core.market_data import Quote
from core.order_executor import OrderExecutor, OrderRecord, OrderStatus
from core.order_intent import (
    MAX_ORDINAL,
    IntentKind,
    OrderIntent,
    OrderIntentError,
    encode_client_order_id,
    new_intent,
)
from core.risk_manager import (
    CircuitBreakerStatus,
    RejectionReason,
    RiskDecision,
    RiskManager,
    TradeSignal,
)
from tests.conftest import (canonical_trade_id, entry_intent,
                            protected_capabilities, retry_intent)


# ---------------------------------------------------------------------------
# Offline guard
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    def _refuse(*_a, **_k):
        raise AssertionError("network access attempted in an offline test")
    monkeypatch.setattr(socket.socket, "connect", _refuse, raising=True)
    monkeypatch.setattr(socket.socket, "connect_ex", _refuse, raising=True)
    monkeypatch.setattr(time, "sleep", lambda *_a, **_k: None)
    yield


# ---------------------------------------------------------------------------
# Executor scaffolding -- mirrors tests/test_time_in_force.py
# ---------------------------------------------------------------------------

UTC = timezone.utc
NOW = datetime(2026, 9, 14, 17, 30, 0, tzinfo=UTC)
FRIDAY = pd.Timestamp("2026-09-11 20:00:00+00:00")
CRYPTO_BAR = pd.Timestamp(NOW) - pd.Timedelta(hours=1)

POLICY = {
    "broker": {"crypto_symbols": ["BTC/USD"]},
    "risk": {"equity_max_spread_bps": 100,
             "crypto_max_spread_bps": {"BTC/USD": 15},
             "equity_quote_max_age_seconds": 15,
             "crypto_quote_max_age_seconds": 300},
}
EXEC_CFG = {"broker": {"order_timeout_seconds": 0, "retry_as_market": False,
                       "limit_order_offset_pct": 0.001}}
RETRY_CFG = {"broker": {"order_timeout_seconds": 0, "retry_as_market": True,
                        "limit_order_offset_pct": 0.001}}


def _repo_root():
    return pathlib.Path(__file__).resolve().parent.parent


def _source(relpath):
    return (_repo_root() / relpath).read_text()


def _quote(symbol="SPY", bid=99.95, ask=100.05, age=1.0):
    mid = (ask + bid) / 2.0
    return Quote(symbol=symbol, bid=bid, ask=ask, mid=mid, spread=ask - bid,
                 spread_pct=float("nan"),
                 quote_asof=pd.Timestamp(NOW) - pd.Timedelta(seconds=age))


class _Order:
    def __init__(self, oid, status="filled", qty=10.0):
        self.id = oid
        self.status = status
        self.qty = qty
        self.filled_qty = qty if status == "filled" else 0
        self.filled_avg_price = 100.0


class _Trading:
    """Captures every OrderRequest; reports filled unless told otherwise."""

    def __init__(self, status="filled"):
        self.submitted = []
        self.status = status

    def submit_order(self, order_data=None):
        self.submitted.append(order_data)
        order = _Order("o%d" % len(self.submitted), self.status,
                       getattr(order_data, "qty", 0) or 10.0)
        # F17-6: a real broker echoes the submitted client_order_id, and
        # SubmissionBoundary requires that echo to record ACKNOWLEDGED.
        order.client_order_id = getattr(order_data, "client_order_id", None)
        return order

    def get_order_by_id(self, oid):
        return _Order(oid, self.status)

    def cancel_order_by_id(self, oid):
        pass


class _Position:
    def __init__(self, qty):
        self.qty = qty


class _Client:
    #: F17-6. The protected initial submit refuses unless the client
    #: resolved to PAPER. These suites are offline and paper by
    #: construction, so the fake answers the public accessor directly.
    is_paper = True

    def __init__(self, trading):
        self._trading = trading
        self._api_key = "PKTESTONLY"
        self._secret_key = "x"

    def _with_retry(self, fn, *a, **k):
        return fn(*a, **k)

    def _mutate_once(self, fn, *a, **k):
        return fn(*a, **k)

    def _rate_limit(self):
        pass

    #: F17-7. A protected market SELL retry revalidates the position AFTER
    #: it is admitted to the mutation lease and refuses if none is readable,
    #: so a double that always answered None would turn every SELL-retry
    #: positive control in this suite into a silent no-send. Production
    #: always has one here: `submit_order` only dispatches a SELL retry after
    #: its own pre-lease clamp established a long position.
    position = _Position("10")

    def get_position(self, symbol):
        return self.position


def _exec(status="filled", cfg=EXEC_CFG, dry_run=False):
    trading = _Trading(status)
    boundary, lease_manager = protected_capabilities()
    ex = OrderExecutor(
        _Client(trading), RiskManager(POLICY), config=cfg,
        dry_run=dry_run, now_fn=lambda: NOW,
        quote_fetcher=lambda s: _quote(s),
        submission_boundary=boundary,
        mutation_lease_manager=lease_manager)
    return ex, trading


def _signal(symbol="SPY", side="buy", entry=100.0):
    return TradeSignal(
        symbol=symbol, side=side, entry_price=entry,
        stop_loss=entry * 0.9 if side == "buy" else entry * 1.1,
        proposed_weight=0.1,
        bid=entry * 0.9995, ask=entry * 1.0005,
        market_data_asof=(CRYPTO_BAR if "/" in symbol else FRIDAY),
        regime_asof=FRIDAY, regime_name="lv")


def _decision(qty=10.0):
    return RiskDecision(approved=True, reason=RejectionReason.APPROVED,
                        adjusted_size=qty,
                        cb_status=CircuitBreakerStatus.CLEAR)


def _record(order_type="limit", trade_id="t1"):
    return OrderRecord(
        trade_id=trade_id, symbol="SPY", side="buy", order_type=order_type,
        qty=10.0, limit_price=100.0, stop_loss=90.0, take_profit=None,
        submitted_at=datetime.utcnow(), filled_at=None, filled_qty=0.0,
        filled_avg_price=0.0, status=OrderStatus.SUBMITTED,
        alpaca_order_id="o1", regime_at_entry="lv", confidence_at_entry=0.9,
        risk_decision_id="rd")


def _decision_sites():
    """The AST of every `order_executor.submit_order(...)` in orchestrator."""
    tree = ast.parse(_source("core/orchestrator.py"))
    out = []
    for node in ast.walk(tree):
        if (isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "submit_order"):
            out.append(node)
    return out


# ===========================================================================
# 1-4  THE PRIMARY ENTRY IDENTITY
# ===========================================================================

_LIMIT_SHAPE = ("limit_price", "qty", "side", "symbol", "time_in_force")
_MARKET_SHAPE = ("qty", "side", "symbol", "time_in_force")

#: F12 S4 (CORRECTED-CLAUSES C1): every request constructor in
#: `core/order_executor.py`, by enclosing `OrderExecutor` method.
EXPECTED_REQUEST_SITES = sorted([
    ("_reduction_clamp_quantity", ("LimitOrderRequest", _LIMIT_SHAPE)),
    ("_submit_bounded_retry", ("LimitOrderRequest", _LIMIT_SHAPE)),
    ("_submit_market_retry", ("MarketOrderRequest", _MARKET_SHAPE)),
    ("submit_order", ("LimitOrderRequest", _LIMIT_SHAPE)),
])


def _request_site_map(src):
    """Sorted `(enclosing method, (constructor, sorted keywords))` for every
    `LimitOrderRequest(` / `MarketOrderRequest(` call. The enclosing method is
    the outermost `FunctionDef` directly in `class OrderExecutor`'s body; a
    site anywhere else is `<outside OrderExecutor>`. A `**kwargs` keyword or
    any positional argument makes the shape `<invalid>`."""
    tree = ast.parse(src)
    owner = {}
    for klass in tree.body:
        if isinstance(klass, ast.ClassDef) and klass.name == "OrderExecutor":
            for fn in klass.body:
                if isinstance(fn, ast.FunctionDef):
                    for n in ast.walk(fn):
                        owner.setdefault(id(n), fn.name)
    out = []
    for node in ast.walk(tree):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id in ("LimitOrderRequest",
                                     "MarketOrderRequest")):
            if node.args or any(k.arg is None for k in node.keywords):
                shape = "<invalid>"
            else:
                shape = tuple(sorted(k.arg for k in node.keywords))
            out.append((owner.get(id(node), "<outside OrderExecutor>"),
                        (node.func.id, shape)))
    return sorted(out)


class TestPrimaryEntryIdentity:
    """
    Both production decision paths mint one ENTRY identity and hand it down.

    Asserted on the AST rather than by substring: the shape that matters is
    "a `new_intent(...)` call whose arguments are the executor's generator,
    ENTRY and 1, passed to `submit_order` as `intent=`", and a substring
    scan cannot tell that from the same words in a comment.
    """

    def test_01_both_decision_sites_pass_a_caller_supplied_intent(self):
        sites = _decision_sites()
        assert len(sites) == 2, (
            "expected exactly the equity and crypto decision sites, got %d"
            % len(sites))
        for call in sites:
            kwargs = {k.arg for k in call.keywords}
            assert "intent" in kwargs, (
                "submit_order at orchestrator.py:%d supplies no intent"
                % call.lineno)

    def test_02_each_site_mints_exactly_one_entry_intent(self):
        """
        ENTRY/1, from the executor's single generator, once per site.

        The ordinal and the kind are both pinned because getting either
        wrong produces a well-formed identity for the WRONG broker order --
        which is worse than a malformed one, because nothing would refuse
        it.
        """
        tree = ast.parse(_source("core/orchestrator.py"))
        mints = [n for n in ast.walk(tree)
                 if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                 and n.func.id == "new_intent"]
        assert len(mints) == 2, (
            "expected one mint per decision site, found %d" % len(mints))
        for call in mints:
            assert len(call.args) == 3, ast.dump(call)
            gen, kind, ordinal = call.args
            assert isinstance(gen, ast.Call), "trade_id must be generated"
            assert gen.func.attr == "generate_trade_id", ast.dump(gen)
            assert ast.unparse(kind) == "IntentKind.ENTRY", ast.unparse(kind)
            assert ordinal.value == 1, ast.unparse(ordinal)

    def test_03_equity_and_crypto_use_one_identical_ownership_model(self):
        """
        Symmetry is the property -- not two models that happen to agree.
        """
        tree = ast.parse(_source("core/orchestrator.py"))
        shapes = set()
        for fn in ast.walk(tree):
            if (isinstance(fn, ast.FunctionDef)
                    and fn.name in ("_on_bar", "_on_crypto_bar")):
                for n in ast.walk(fn):
                    if (isinstance(n, ast.Call)
                            and isinstance(n.func, ast.Name)
                            and n.func.id == "new_intent"):
                        shapes.add(re.sub(r"\s+", " ", ast.unparse(n)))
        assert len(shapes) == 1, "equity and crypto diverged: %s" % shapes

    def test_03b_each_site_passes_the_exact_variable_it_just_minted(self):
        """
        THE VALUE, NOT JUST THE KEYWORD -- closing a demonstrated gap.

        `test_01` proves an `intent=` keyword is present and `test_02` counts
        the mints, but neither reads the value. An independent review showed
        that `intent=None` and `intent=<unrelated variable>` at the equity
        site both passed the entire suite: the executor refuses them, so the
        regression fails CLOSED (no order submitted), but nothing caught it.
        Crypto was covered behaviourally; equity was not. This pins both, so
        the two paths are guarded identically rather than one structurally
        and one by luck of having a cheaper harness.

        WHAT IT REQUIRES, precisely: in each decision function there is an
        assignment `<name> = new_intent(...)`, and the `submit_order` call
        passes `intent=<name>` as a bare `ast.Name` whose `id` is that same
        target. An `ast.Constant` (None), a different name, or an inline
        `new_intent(...)` call all fail -- the last one deliberately, because
        a caller that re-mints at the call site no longer owns a variable it
        can also journal, permit or reconcile against later.

        Structure, not line numbers: the assertion walks the AST of each
        function by name and would survive any amount of code motion.
        """
        tree = ast.parse(_source("core/orchestrator.py"))
        checked = []
        for fn in ast.walk(tree):
            if not (isinstance(fn, ast.FunctionDef)
                    and fn.name in ("_on_bar", "_on_crypto_bar")):
                continue

            minted = set()
            for node in ast.walk(fn):
                if (isinstance(node, ast.Assign)
                        and isinstance(node.value, ast.Call)
                        and isinstance(node.value.func, ast.Name)
                        and node.value.func.id == "new_intent"):
                    for target in node.targets:
                        assert isinstance(target, ast.Name), (
                            "%s: new_intent must bind a plain local name, got %s"
                            % (fn.name, ast.unparse(target)))
                        minted.add(target.id)
            assert minted, "%s mints no intent into a local variable" % fn.name

            calls = [n for n in ast.walk(fn)
                     if isinstance(n, ast.Call)
                     and isinstance(n.func, ast.Attribute)
                     and n.func.attr == "submit_order"]
            assert calls, "%s makes no submit_order call" % fn.name
            for call in calls:
                kw = [k for k in call.keywords if k.arg == "intent"]
                assert len(kw) == 1, (
                    "%s: submit_order must pass exactly one intent= keyword"
                    % fn.name)
                value = kw[0].value
                assert isinstance(value, ast.Name), (
                    "%s: intent= must be the minted local variable, got %s"
                    % (fn.name, ast.unparse(value)))
                assert value.id in minted, (
                    "%s: intent=%s is not a name bound by new_intent (bound: %s)"
                    % (fn.name, value.id, sorted(minted)))
                checked.append((fn.name, value.id))

        assert len(checked) == 2, (
            "expected exactly the equity and crypto sites, got %s" % checked)

    def test_04_the_mint_sits_inside_the_non_dry_run_branch(self):
        """
        A dry-run decision must mint NOTHING -- see TestDryRun for why.
        """
        tree = ast.parse(_source("core/orchestrator.py"))
        guarded = 0
        for node in ast.walk(tree):
            if not (isinstance(node, ast.If)
                    and isinstance(node.test, ast.UnaryOp)
                    and isinstance(node.test.op, ast.Not)):
                continue
            if "_dry_run" not in ast.unparse(node.test):
                continue
            body = "\n".join(ast.unparse(s) for s in node.body)
            if "new_intent(" in body:
                guarded += 1
        assert guarded == 2, (
            "expected both mints under `if not self._dry_run`, found %d"
            % guarded)


# ===========================================================================
# 5-9  THE EXECUTOR CONSUMES, NEVER MINTS
# ===========================================================================

class TestExecutorConsumesTheIdentity:

    def test_05_the_executor_receives_the_exact_intent(self):
        ex, trading = _exec()
        intent = entry_intent()
        result = ex.submit_order(_signal(), _decision(), intent=intent)
        assert result.trade_id == intent.trade_id
        assert result.order_record.trade_id == intent.trade_id
        assert trading.submitted, "positive control: an order was submitted"

    def test_06_the_order_log_is_keyed_by_the_callers_trade_id(self):
        ex, _ = _exec()
        intent = entry_intent()
        ex.submit_order(_signal(), _decision(), intent=intent)
        assert intent.trade_id in ex._order_log
        assert ex.get_order_by_trade_id(intent.trade_id) is not None

    def test_07_submit_order_never_mints_internally(self):
        """
        THE DECISIVE CONTROL for this slice.

        Both spellings are patched to explode, because they are two names
        for one staticmethod and patching only the public one would leave
        the private alias as an unguarded way back to the old behaviour.
        """
        ex, _ = _exec()
        # Minted BEFORE the patch: the caller is allowed to mint, and the
        # factory uses the same generator. What must never happen is a mint
        # from inside `submit_order`.
        intent = entry_intent()

        def _boom():
            raise AssertionError("the executor minted a trade_id")

        with patch.object(OrderExecutor, "generate_trade_id",
                          staticmethod(_boom)), \
                patch.object(OrderExecutor, "_generate_trade_id",
                             staticmethod(_boom)):
            result = ex.submit_order(_signal(), _decision(), intent=intent)
        assert result.trade_id == intent.trade_id

    def test_08_the_trade_id_is_adopted_verbatim(self):
        """
        Not re-spelled, not re-cased, not re-generated: the same string.
        """
        tid = str(uuid.uuid4())
        ex, _ = _exec()
        result = ex.submit_order(_signal(), _decision(),
                                 intent=entry_intent(tid))
        assert result.trade_id == tid
        assert result.trade_id is not None and isinstance(result.trade_id, str)

    def test_09_no_generate_call_remains_inside_submit_order(self):
        """
        Structural companion to test_07: the call is gone from the source,
        not merely unreached at runtime for this fixture.
        """
        tree = ast.parse(_source("core/order_executor.py"))
        fn = next(n for n in ast.walk(tree)
                  if isinstance(n, ast.FunctionDef) and n.name == "submit_order")
        for node in ast.walk(fn):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                assert node.func.attr not in ("generate_trade_id",
                                              "_generate_trade_id"), (
                    "submit_order still mints at line %d" % node.lineno)


# ===========================================================================
# 10-15  THE API FAILS LOUD
# ===========================================================================

class TestRequiredIntent:
    """
    Every rejection must happen BEFORE the broker is touched.

    Each test asserts on the broker fake's submission list, not only on the
    exception: an implementation that raised after submitting would satisfy
    `pytest.raises` while doing exactly the damage this slice prevents.
    """

    def test_10_missing_intent_is_a_type_error(self):
        ex, trading = _exec()
        with pytest.raises(TypeError):
            ex.submit_order(_signal(), _decision())
        assert trading.submitted == []

    def test_11_intent_is_keyword_only(self):
        """
        Positional passing must not work: `submit_order(sig, dec, intent)`
        would be one argument-order slip away from a wrong identity.
        """
        ex, trading = _exec()
        with pytest.raises(TypeError):
            ex.submit_order(_signal(), _decision(), entry_intent())
        assert trading.submitted == []

    def test_12_none_is_refused(self):
        ex, trading = _exec()
        with pytest.raises(OrderIntentError):
            ex.submit_order(_signal(), _decision(), intent=None)
        assert trading.submitted == []

    @pytest.mark.parametrize("bogus", [
        "rt1-deadbeef-en-1",
        ("11111111-1111-4111-8111-111111111111", "en", 1),
        42,
        object(),
    ])
    def test_13_a_non_intent_is_refused(self, bogus):
        ex, trading = _exec()
        with pytest.raises(OrderIntentError):
            ex.submit_order(_signal(), _decision(), intent=bogus)
        assert trading.submitted == []

    @pytest.mark.parametrize("kind", [
        IntentKind.CLOSE, IntentKind.BRACKET, IntentKind.MARKET,
        IntentKind.LIMIT, IntentKind.REBALANCE_LEG,
        IntentKind.BOUNDED_BUY_RETRY, IntentKind.MARKET_RETRY,
    ])
    def test_14_a_non_entry_kind_is_refused(self, kind):
        """
        Every other kind names a DIFFERENT broker order. Arriving here
        means the caller confused two of them.
        """
        ex, trading = _exec()
        bad = new_intent(OrderExecutor.generate_trade_id(), kind, 1)
        with pytest.raises(OrderIntentError):
            ex.submit_order(_signal(), _decision(), intent=bad)
        assert trading.submitted == []

    def test_15_there_is_no_fallback_anywhere_in_the_signature(self):
        """
        `intent` must have NO default. A default that minted one inside the
        executor would be the removed defect wearing a safer name.
        """
        import inspect
        sig = inspect.signature(OrderExecutor.submit_order)
        param = sig.parameters["intent"]
        assert param.kind is inspect.Parameter.KEYWORD_ONLY
        assert param.default is inspect.Parameter.empty

    def test_15b_entry_ordinal_1_is_accepted(self):
        """Positive control for the ordinal guard: the real shape works."""
        ex, trading = _exec()
        intent = new_intent(OrderExecutor.generate_trade_id(),
                            IntentKind.ENTRY, 1)
        result = ex.submit_order(_signal(), _decision(), intent=intent)
        assert result.trade_id == intent.trade_id
        assert len(trading.submitted) == 1

    @pytest.mark.parametrize("ordinal", [2, 3, MAX_ORDINAL])
    def test_15c_a_second_entry_ordinal_is_refused(self, ordinal):
        """
        ONE ENTRY PER TRADE, enforced where it is consumed.

        These ordinals are SCHEMA-VALID -- `new_intent` accepts every one of
        them -- so they exercise the executor's own rule rather than the
        identity module's bounds. Ordinal 0 is deliberately not used here:
        `new_intent` already refuses it, so it would pass this test with the
        executor guard deleted.

        The broker-submission count is asserted because an implementation
        that raised AFTER submitting would satisfy `pytest.raises` while
        doing exactly the damage the guard prevents.
        """
        ex, trading = _exec()
        bad = new_intent(OrderExecutor.generate_trade_id(),
                         IntentKind.ENTRY, ordinal)
        with pytest.raises(OrderIntentError):
            ex.submit_order(_signal(), _decision(), intent=bad)
        assert trading.submitted == []

    def test_15d_the_ordinal_guard_is_not_a_schema_rule(self):
        """
        `new_intent` must still ACCEPT a higher ordinal: other kinds need
        them -- REBALANCE_LEG distinguishes legs by ordinal -- so a global
        rule would forbid a shape the identity module exists to express.
        """
        tid = OrderExecutor.generate_trade_id()
        assert new_intent(tid, IntentKind.ENTRY, 2).ordinal == 2
        assert new_intent(tid, IntentKind.REBALANCE_LEG, 7).ordinal == 7


# ===========================================================================
# 16-18  DECISION COUNTING
# ===========================================================================

class TestDecisionCounting:

    def test_16_two_decisions_get_two_distinct_trade_ids(self):
        ex, trading = _exec()
        a, b = entry_intent(), entry_intent()
        assert a.trade_id != b.trade_id
        ra = ex.submit_order(_signal(), _decision(), intent=a)
        rb = ex.submit_order(_signal(), _decision(), intent=b)
        assert ra.trade_id != rb.trade_id
        assert len(trading.submitted) == 2
        assert {a.trade_id, b.trade_id} <= set(ex._order_log)

    def test_17_the_same_intent_twice_is_now_refused_by_the_permit(self):
        """
        THE PREMISE OF THIS TEST WAS SUPERSEDED BY F17-6, IN THE SAFE
        DIRECTION.

        It used to read "ownership only -- this is NOT a licence to submit
        twice", and asserted two broker sends precisely because the permit
        that would prevent the second one was deliberately not wired. The
        initial entry send now goes through `SubmissionBoundary`, which
        grants a first-submit permit per identity and spends it before the
        call, so the second attempt is refused BEFORE a second order can
        reach the venue -- which is what the old docstring was waiting for.

        Both halves are still worth pinning: the executor never REPLACES a
        supplied identity, and re-sending one is now structurally impossible
        rather than merely undesirable.
        """
        ex, trading = _exec()
        intent = entry_intent()
        first = ex.submit_order(_signal(), _decision(), intent=intent)
        assert first.trade_id == intent.trade_id

        # F17 SLICE A: refused one step earlier. The parent build wrote a
        # second durable PREPARED for this identity and only then refused at
        # the permit, leaving a journal replay refuses to read. The writer
        # now refuses the duplicate before any byte; the permit stays spent.
        with pytest.raises(MutationJournalError) as excinfo:
            ex.submit_order(_signal(), _decision(), intent=intent)
        assert encode_client_order_id(intent) in str(excinfo.value)
        with pytest.raises(SubmissionPermitError) as permit_exc:
            ex._submission_boundary.registry.grant(
                encode_client_order_id(intent))
        assert permit_exc.value.state is PermitState.CONSUMED

        # THE REFUSAL IS THE POINT: exactly one order reached the broker, and
        # the durable record of it still carries the caller's identity.
        assert len(trading.submitted) == 1, "no second order may be sent"
        assert (trading.submitted[0].client_order_id
                == encode_client_order_id(intent))

    def test_18_identity_is_per_order_not_per_callback(self):
        """
        The mint sits inside the per-symbol loop, so a bar approving three
        symbols mints three identities -- not one for the callback.
        """
        tree = ast.parse(_source("core/orchestrator.py"))
        fn = next(n for n in ast.walk(tree)
                  if isinstance(n, ast.FunctionDef) and n.name == "_on_bar")
        loops = [n for n in ast.walk(fn) if isinstance(n, ast.For)
                 if any(isinstance(c, ast.Call) and isinstance(c.func, ast.Name)
                        and c.func.id == "new_intent" for c in ast.walk(n))]
        assert loops, "the equity mint escaped its per-symbol loop"


# ===========================================================================
# 19-24  RETRY IDENTITY IS DERIVED, NEVER MINTED
# ===========================================================================

class TestRetryIdentity:

    def _timed_out(self, side="buy"):
        """An executor whose first order never fills, so a retry dispatches."""
        ex, trading = _exec(status="new", cfg=RETRY_CFG)
        return ex, trading

    def test_19_bounded_retry_derives_under_the_parent_trade_id(self):
        tree = ast.parse(_source("core/order_executor.py"))
        fn = next(n for n in ast.walk(tree)
                  if isinstance(n, ast.FunctionDef) and n.name == "submit_order")
        derived = [n for n in ast.walk(fn)
                   if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                   and n.func.id == "new_intent"]
        assert len(derived) == 2, "expected exactly two derived retry intents"
        kinds = set()
        for call in derived:
            tid, kind, ordinal = call.args
            assert ast.unparse(tid) == "intent.trade_id", ast.unparse(tid)
            assert ordinal.value == 1, ast.unparse(ordinal)
            kinds.add(ast.unparse(kind))
        assert kinds == {"IntentKind.BOUNDED_BUY_RETRY",
                         "IntentKind.MARKET_RETRY"}, kinds

    def test_20_bounded_retry_refuses_a_foreign_trade_id(self):
        ex, trading = self._timed_out()
        parent = "t1"
        foreign = retry_intent(str(uuid.uuid4()),
                               IntentKind.BOUNDED_BUY_RETRY)
        with pytest.raises(OrderIntentError):
            ex._submit_bounded_retry(_signal(), _record(), 10.0, parent,
                                     intent=foreign)
        assert trading.submitted == []

    def test_21_market_retry_refuses_a_foreign_trade_id(self):
        ex, trading = self._timed_out()
        foreign = retry_intent(str(uuid.uuid4()), IntentKind.MARKET_RETRY)
        from alpaca.trading.enums import OrderSide as AlpacaSide
        with pytest.raises(OrderIntentError):
            ex._submit_market_retry(_signal(side="sell"), _record(), 10.0,
                                    AlpacaSide.SELL, "t1", intent=foreign)
        assert trading.submitted == []

    @pytest.mark.parametrize("wrong", [
        IntentKind.ENTRY, IntentKind.MARKET_RETRY, IntentKind.CLOSE,
    ])
    def test_22_bounded_retry_refuses_the_wrong_kind(self, wrong):
        ex, trading = self._timed_out()
        with pytest.raises(OrderIntentError):
            ex._submit_bounded_retry(_signal(), _record(), 10.0, "t1",
                                     intent=retry_intent("t1", wrong))
        assert trading.submitted == []

    @pytest.mark.parametrize("wrong", [
        IntentKind.ENTRY, IntentKind.BOUNDED_BUY_RETRY, IntentKind.CLOSE,
    ])
    def test_23_market_retry_refuses_the_wrong_kind(self, wrong):
        ex, trading = self._timed_out()
        from alpaca.trading.enums import OrderSide as AlpacaSide
        with pytest.raises(OrderIntentError):
            ex._submit_market_retry(_signal(side="sell"), _record(), 10.0,
                                    AlpacaSide.SELL, "t1",
                                    intent=retry_intent("t1", wrong))
        assert trading.submitted == []

    def test_24_entry_and_retry_encode_to_distinct_identifiers(self):
        """
        TESTS ONLY. `encode_client_order_id` is called here to prove the
        derived identities are DISTINGUISHABLE; production encodes nothing
        and sends nothing -- asserted by TestNoPrematureWiring.
        """
        tid = str(uuid.uuid4())
        entry = new_intent(tid, IntentKind.ENTRY, 1)
        bounded = new_intent(tid, IntentKind.BOUNDED_BUY_RETRY, 1)
        market = new_intent(tid, IntentKind.MARKET_RETRY, 1)
        ids = {encode_client_order_id(i) for i in (entry, bounded, market)}
        assert len(ids) == 3, ids
        # Same trade, different orders: the trade half is shared.
        assert all(uuid.UUID(tid).hex in i for i in ids)

    def test_24b_retry_ordinal_1_is_accepted_on_both_paths(self):
        """Positive control: the derived shape production uses still works."""
        from alpaca.trading.enums import OrderSide as AlpacaSide
        # CANONICAL PARENT IDS SINCE F17-7. Both retries are protected now,
        # so each derives a client_order_id through `encode_client_order_id`,
        # which refuses non-canonical trade ids. Production ids always are
        # canonical; only this fixture's "t1" shorthand was not.
        parent = canonical_trade_id("t1")
        ex, trading = self._timed_out()
        ex._submit_bounded_retry(
            _signal(), _record(), 10.0, parent,
            intent=retry_intent(parent, IntentKind.BOUNDED_BUY_RETRY))
        ex2, trading2 = self._timed_out()
        ex2._submit_market_retry(
            _signal(side="sell"), _record(), 10.0, AlpacaSide.SELL, parent,
            intent=retry_intent(parent, IntentKind.MARKET_RETRY))
        assert len(trading.submitted) == 1
        assert len(trading2.submitted) == 1

    @pytest.mark.parametrize("ordinal", [2, 3, MAX_ORDINAL])
    def test_24c_bounded_retry_refuses_a_higher_ordinal(self, ordinal):
        """
        NOT COVERED BY THE ONE-RETRY CAP. That cap decides from
        `original_record.order_type` and never reads the ordinal, so a
        hand-built `(parent, bq, 2)` passes every other precondition.
        """
        ex, trading = self._timed_out()
        bad = OrderIntent("t1", IntentKind.BOUNDED_BUY_RETRY, ordinal)
        with pytest.raises(OrderIntentError):
            ex._submit_bounded_retry(_signal(), _record(), 10.0, "t1",
                                     intent=bad)
        assert trading.submitted == []

    @pytest.mark.parametrize("ordinal", [2, 3, MAX_ORDINAL])
    def test_24d_market_retry_refuses_a_higher_ordinal(self, ordinal):
        from alpaca.trading.enums import OrderSide as AlpacaSide
        ex, trading = self._timed_out()
        bad = OrderIntent("t1", IntentKind.MARKET_RETRY, ordinal)
        with pytest.raises(OrderIntentError):
            ex._submit_market_retry(_signal(side="sell"), _record(), 10.0,
                                    AlpacaSide.SELL, "t1", intent=bad)
        assert trading.submitted == []


# ===========================================================================
# 25-27  DRY RUN
# ===========================================================================

class TestDryRun:

    def test_25_the_dry_run_refusal_still_comes_first(self):
        """
        `_refuse_if_dry_run` must precede every use of the identity, so a
        caller that reaches the executor in dry-run is refused whatever it
        supplied.
        """
        ex, trading = _exec(dry_run=True)
        from core.order_executor import DryRunMutationError
        with pytest.raises(DryRunMutationError):
            ex.submit_order(_signal(), _decision(), intent=entry_intent())
        assert trading.submitted == []

    def test_26_dry_run_refuses_even_an_invalid_intent(self):
        """
        Ordering proof: if identity validation ran first, this would raise
        OrderIntentError instead -- and the dry-run guarantee would have
        been demoted below a programming-error check.
        """
        ex, trading = _exec(dry_run=True)
        from core.order_executor import DryRunMutationError
        with pytest.raises(DryRunMutationError):
            ex.submit_order(_signal(), _decision(), intent="nonsense")
        assert trading.submitted == []

    def test_27_no_identity_is_minted_on_a_dry_run_decision(self):
        """
        Behavioural, via the real crypto decision path.

        A dry-run orchestrator must not call the generator at all: an
        identity for an order that provably never reached the broker would,
        once write-before-submit lands, become a record replay reports as
        needing reconciliation forever.
        """
        orc = _crypto_orchestrator(dry_run=True)
        orc._on_crypto_bar("BTC/USD", {"close": 60000.0})
        assert not orc.order_executor.generate_trade_id.called
        assert not orc.order_executor.submit_order.called


# ===========================================================================
# 28-30  BEHAVIOURAL OWNERSHIP THROUGH THE REAL CRYPTO DECISION PATH
# ===========================================================================

#: Calendar anchors lifted verbatim from tests/test_regime_freshness.py,
#: whose own positive control proves this combination reaches the executor.
#: Times matter here: the R2-A2 regime gate is NYSE-session aware, so an
#: arbitrary "now" is refused for reasons that have nothing to do with
#: identity ownership.
NYSE_TZ = "America/New_York"
CRYPTO_NOW = datetime(2026, 9, 7, 3, 0, tzinfo=UTC)   # Sun 23:00 ET
REGIME_ASOF_DAY = "2026-09-04"                        # Fri, last full session


def _asof(day):
    """Midnight Eastern expressed in UTC -- a venue-style daily stamp."""
    return pd.Timestamp("%s 00:00" % day, tz=NYSE_TZ).tz_convert("UTC")


def _crypto_bars(last="2026-09-07", n=60):
    idx = pd.date_range(end=pd.Timestamp("%s 00:00" % last, tz="UTC"),
                        periods=n, freq="D")
    return pd.DataFrame({"open": 1.0, "high": 1.0, "low": 1.0,
                         "close": 60000.0, "volume": 1.0}, index=idx)


def _crypto_orchestrator(dry_run=False):
    """
    A bare Orchestrator driven straight into `_on_crypto_bar`.

    Built with `object.__new__` -- the pattern
    `tests/test_regime_freshness.py` established -- so the REAL decision
    code runs while every subsystem around it is a stub.
    """
    from core.orchestrator import Orchestrator
    orc = object.__new__(Orchestrator)
    orc._dry_run = dry_run
    orc._primary = "SPY"
    orc._bar_timeframe = "1Day"
    orc._symbols = ["SPY"]
    orc._crypto_symbols = ["BTC/USD"]
    orc._crypto_allocation_scale = 0.5
    orc._crypto_bar_max_age = timedelta(hours=26)
    # Production __init__ always sets these; object.__new__ does not, and
    # without them the regime-freshness gate raises, _on_crypto_bar swallows
    # it, and the cycle aborts before the behaviour under test.
    orc._equity_bar_max_age_days = 4
    orc._regime_max_age_days = 4
    orc._max_missed_bars = 3
    orc._stale_since = None
    orc._feed_degraded = False
    orc._missed_bars = 0
    orc._last_bar_time = None
    orc._regime_distribution = {}
    orc._session_start_equity = 100_000.0
    orc._current_regime_label = "low_vol"
    orc._current_regime_confidence = 0.8
    orc._current_regime_asof = _asof(REGIME_ASOF_DAY)
    orc._trades_this_session = 0
    orc.config = {"strategy": {"rebalance_threshold": 0.03}}
    orc._hmm_lock = MagicMock()
    orc._trade_logger = MagicMock()
    orc.tracker = MagicMock()
    orc.tracker.get_portfolio_value.return_value = 100_000.0
    orc.tracker.get_weights.return_value = {}
    orc.circuit_breaker = MagicMock()
    orc.circuit_breaker.is_halted.return_value = False
    orc.market_data = MagicMock()
    orc.market_data.get_latest_bars.return_value = _crypto_bars()
    orc.strategy = MagicMock()
    orc.strategy.compute_allocation.return_value = MagicMock(
        symbol_weights={"SPY": 0.8})
    orc.risk_manager = MagicMock()
    orc.risk_manager.validate_signal.return_value = MagicMock(
        approved=True, reason=MagicMock(value="approved"))
    orc.order_executor = MagicMock()
    orc.order_executor.generate_trade_id.side_effect = lambda: str(uuid.uuid4())
    orc.alert_manager = MagicMock()
    orc.dashboard = None
    return orc


class _FrozenNow:
    def __init__(self, now):
        self.now = now

    def __enter__(self):
        self._p = patch("core.orchestrator.datetime")
        m = self._p.__enter__()
        m.now.return_value = self.now
        m.side_effect = lambda *a, **kw: datetime(*a, **kw)
        return m

    def __exit__(self, *a):
        self._p.__exit__(*a)


class TestCryptoDecisionOwnsIdentity:
    """
    The crypto path end-to-end, with the real `_on_crypto_bar` running.

    The equity path is proven structurally in TestPrimaryEntryIdentity --
    `_on_bar` needs features, an HMM and a tracker before it reaches a
    decision, and faking all three would test the fake. The AST assertions
    there pin that both sites carry the SAME shape, so proving one
    behaviourally proves the model.
    """

    def test_28_one_approved_crypto_decision_supplies_one_entry_intent(self):
        orc = _crypto_orchestrator()
        with _FrozenNow(CRYPTO_NOW):
            orc._on_crypto_bar("BTC/USD", {"close": 60000.0})
        assert orc.order_executor.submit_order.call_count == 1, (
            "positive control: the decision must reach the executor")
        intent = orc.order_executor.submit_order.call_args.kwargs["intent"]
        assert isinstance(intent, OrderIntent)
        assert intent.kind is IntentKind.ENTRY
        assert intent.ordinal == 1

    def test_29_the_intent_carries_the_generated_trade_id(self):
        orc = _crypto_orchestrator()
        with _FrozenNow(CRYPTO_NOW):
            orc._on_crypto_bar("BTC/USD", {"close": 60000.0})
        intent = orc.order_executor.submit_order.call_args.kwargs["intent"]
        minted = orc.order_executor.generate_trade_id.call_count
        assert minted == 1, "expected exactly one mint, got %d" % minted
        assert str(uuid.UUID(intent.trade_id)) == intent.trade_id

    def test_30_two_crypto_decisions_mint_two_distinct_identities(self):
        """
        Successive bars are genuinely NEW decisions -- fresh data, a fresh
        risk verdict -- so they must be distinguishable, not collapsed.
        """
        orc = _crypto_orchestrator()
        with _FrozenNow(CRYPTO_NOW):
            orc._on_crypto_bar("BTC/USD", {"close": 60000.0})
            orc._on_crypto_bar("BTC/USD", {"close": 60100.0})
        calls = orc.order_executor.submit_order.call_args_list
        assert len(calls) == 2
        ids = {c.kwargs["intent"].trade_id for c in calls}
        assert len(ids) == 2, "a cached trade_id was reused: %s" % ids


# ===========================================================================
# 31-36  NOTHING ELSE MOVED
# ===========================================================================

class TestNoPrematureWiring:
    """
    The absences that make this slice plumbing-only.

    AST-based wherever a substring scan could match this file's own prose --
    the failure mode a previous unit hit, where a whole-file scan matched
    the test's own docstring and passed for the wrong reason.
    """

    PRODUCTION = ("core/order_executor.py", "core/orchestrator.py")

    @pytest.mark.parametrize("path", PRODUCTION)
    def test_31_no_client_order_id_reaches_a_broker_request(self, path):
        tree = ast.parse(_source(path))
        requests = {"LimitOrderRequest", "MarketOrderRequest",
                    "StopOrderRequest", "StopLimitOrderRequest",
                    "TakeProfitRequest", "StopLossRequest",
                    "ReplaceOrderRequest"}
        for node in ast.walk(tree):
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                    and node.func.id in requests):
                for kw in node.keywords:
                    assert kw.arg not in ("client_order_id", "trade_id"), (
                        "%s:%d %s carries %s"
                        % (path, node.lineno, node.func.id, kw.arg))

    def test_32_the_request_field_census_is_unchanged(self):
        """
        Pins every submission request BY NAMED SITE: the exact enclosing
        `OrderExecutor` method and the exact keyword shape of each
        constructor, so a field added or dropped anywhere fails here -- not
        only `client_order_id` -- and so does a constructor added, removed,
        moved to another method or substituted for another.
        """
        sites = _request_site_map(_source("core/order_executor.py"))
        # FOUR SITES, TWO SHAPES SINCE F17 LEGACY-SUBMISSION CONTAINMENT. The
        # bracket shape (order_class/take_profit/stop_loss) and the notional
        # rebalance shape left with their retired routes, as did the
        # backward-compat market and limit requests. A restored route
        # reappears here.
        # THREE SINCE F17 CLOSE-POSITION CONTAINMENT: the per-position
        # close's MarketOrderRequest left with its retired route. Both
        # shapes remain (the protected relay builds both); a restored close
        # request shows up here.
        # FOUR, BY NAME, SINCE F12 S4: the inactive reduction route's
        # initial SELL LIMIT is built inside `_reduction_clamp_quantity`
        # (initial attempt only). Its retry reuses `_submit_market_retry`'s
        # existing MARKET constructor; no other site may exist.
        assert sites == EXPECTED_REQUEST_SITES, sites
        shapes = sorted({shape for _, (_, shape) in sites})
        assert shapes == [
            ("limit_price", "qty", "side", "symbol", "time_in_force"),
            ("qty", "side", "symbol", "time_in_force"),
        ], shapes

    def test_32b_the_market_site_is_the_retry_s_request_factory(self):
        tree = ast.parse(_source("core/order_executor.py"))
        klass = next(n for n in tree.body if isinstance(n, ast.ClassDef)
                     and n.name == "OrderExecutor")
        method = next(f for f in klass.body if isinstance(f, ast.FunctionDef)
                      and f.name == "_submit_market_retry")
        nested = [f for f in ast.walk(method) if isinstance(f, ast.FunctionDef)
                  and f is not method and any(
                      isinstance(c, ast.Call) and isinstance(c.func, ast.Name)
                      and c.func.id == "MarketOrderRequest"
                      for c in ast.walk(f))]
        assert [f.name for f in nested] == ["_revalidated_market_request"]
        assert any(
            isinstance(c, ast.Call) and isinstance(c.func, ast.Attribute)
            and c.func.attr == "_protected_submit"
            and any(k.arg == "request_factory"
                    and isinstance(k.value, ast.Name)
                    and k.value.id == "_revalidated_market_request"
                    for k in c.keywords)
            for c in ast.walk(method))

    @pytest.mark.parametrize("mutation", [
        "moved", "fifth_site", "substituted", "outside_class", "extra_kw",
        "kwargs", "positional"])
    def test_32c_the_named_site_map_detects_every_drift(self, mutation):
        """Positive controls: each drift of the real source fails the map."""
        src = original = _source("core/order_executor.py")
        limit_in_clamp = (
            "        return _ClampedReduction(send, evidence, "
            "LimitOrderRequest(\n")
        assert src.count(limit_in_clamp) == 1
        if mutation == "moved":
            # The reduction's LIMIT constructor relocated to submit_reduction.
            src = src.replace(limit_in_clamp,
                              "        return _ClampedReduction(send, "
                              "evidence, dict(\n", 1)
            src = src.replace(
                "            initial = {}\n",
                "            initial = {}\n"
                "            _moved = LimitOrderRequest(symbol=1, qty=1, side=1, "
                "time_in_force=1, limit_price=1)\n", 1)
        elif mutation == "fifth_site":
            src = src.replace(
                "            initial = {}\n",
                "            initial = {}\n"
                "            _extra = MarketOrderRequest(symbol=1, qty=1, side=1, "
                "time_in_force=1)\n", 1)
        elif mutation == "substituted":
            src = src.replace(limit_in_clamp,
                              "        return _ClampedReduction(send, "
                              "evidence, MarketOrderRequest(\n", 1)
            src = src.replace(
                "            limit_price=self._compute_limit_price("
                "signal.entry_price, \"sell\"),\n", "", 1)
        elif mutation == "outside_class":
            src += ("\n_STRAY = LimitOrderRequest(symbol=1, qty=1, side=1, "
                    "time_in_force=1, limit_price=1)\n")
        elif mutation == "extra_kw":
            src = src.replace(limit_in_clamp, limit_in_clamp +
                              "            extended_hours=True,\n", 1)
        elif mutation == "kwargs":
            src = src.replace(limit_in_clamp, limit_in_clamp +
                              "            **{},\n", 1)
        else:
            src = src.replace(limit_in_clamp,
                              "        return _ClampedReduction(send, "
                              "evidence, LimitOrderRequest(None,\n", 1)
        assert src != original, "the control did not mutate anything"
        assert _request_site_map(src) != EXPECTED_REQUEST_SITES

    def test_32d_negative_control_the_real_source_matches(self):
        assert _request_site_map(_source("core/order_executor.py")) == \
            EXPECTED_REQUEST_SITES

    @pytest.mark.parametrize("path", PRODUCTION)
    def test_33_no_encoding_and_no_journal_and_no_permit(self, path):
        """
        Called-name census from the AST, so prose naming these functions
        cannot satisfy -- or break -- the assertion.
        """
        tree = ast.parse(_source(path))
        called = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                fn = node.func
                called.add(fn.id if isinstance(fn, ast.Name) else
                           getattr(fn, "attr", ""))
        forbidden = {"encode_client_order_id", "append_prepared",
                     "append_transition", "open_journal_session",
                     "resume_journal", "grant", "consume_before_send",
                     "SubmissionPermitRegistry", "MutationJournalWriter"}
        assert not (called & forbidden), sorted(called & forbidden)

    @pytest.mark.parametrize("path", PRODUCTION)
    def test_34_no_journal_or_permit_import(self, path):
        tree = ast.parse(_source(path))
        mods = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                mods.add(node.module)
            elif isinstance(node, ast.Import):
                mods.update(a.name for a in node.names)
        # F17-5 injection: `order_executor` may import the session TYPE and
        # nothing else from the journal layer. Every other module, and every
        # other journal module, stays forbidden.
        # F17-5 injected the session TYPE; F17-6 adds the four shared record
        # ENUMS, which are vocabulary for describing a mutation rather than
        # capability for recording one (`test_108` pins the exact names).
        # `core.submission_permit` stays forbidden everywhere: the boundary
        # holds the registry privately and the executor never sees it.
        permitted = ({"core.mutation_journal_session",
                      "core.mutation_journal_record"}
                     if path == "core/order_executor.py" else set())
        for bad in ("core.mutation_journal", "core.mutation_journal_record",
                    "core.mutation_journal_replay",
                    "core.mutation_journal_session",
                    "core.submission_permit"):
            if bad in permitted:
                continue
            assert bad not in mods, "%s imports %s" % (path, bad)

    def test_35_the_deferred_surfaces_were_not_touched(self):
        """
        Six callerless submission paths stay exactly as they were: this
        slice owns the two live production callers and nothing else.
        """
        import inspect
        tree = ast.parse(_source("core/order_executor.py"))
        for name in ("submit_bracket_order", "close_position",
                     "close_all_positions", "submit_market_order",
                     "submit_limit_order", "execute_rebalance"):
            fn = next(n for n in ast.walk(tree)
                      if isinstance(n, ast.FunctionDef) and n.name == name)
            params = [a.arg for a in fn.args.args] + \
                     [a.arg for a in fn.args.kwonlyargs]
            assert "intent" not in params, "%s gained an intent" % name
            body = ast.unparse(fn)
            assert "new_intent" not in body, name
            assert "OrderIntent" not in body, name

    def test_36_no_duplicate_decision_suppression_was_added(self):
        """
        Stable identity makes equivalent decisions DISTINGUISHABLE; it must
        not silently collapse them. No dedup, cooldown or in-flight
        suppression belongs in this slice.
        """
        src = _source("core/orchestrator.py")
        for banned in ("_in_flight", "_cooldown", "_recent_decisions",
                       "_signal_hash", "_dedup", "symbol_lock"):
            assert banned not in src, banned


# ===========================================================================
# 37-40  THE RETRY-SAFETY CHECKPOINT IS UNDISTURBED
# ===========================================================================

MUTATION_METHODS = frozenset({
    "submit_order", "cancel_order_by_id", "cancel_orders",
    "replace_order_by_id", "close_position", "close_all_positions",
})


def _topology():
    """(_with_retry, mutations_under_it, _mutate_once, reads_under_it)."""
    import subprocess
    wr = mo = wrm = mor = 0
    for path in sorted((_repo_root() / "core").glob("*.py")):
        for node in ast.walk(ast.parse(path.read_text())):
            if not (isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and node.args
                    and isinstance(node.args[0], ast.Attribute)):
                continue
            target = node.args[0].attr
            if node.func.attr == "_with_retry":
                wr += 1
                wrm += target in MUTATION_METHODS
            elif node.func.attr == "_mutate_once":
                mo += 1
                mor += target not in MUTATION_METHODS
    return wr, wrm, mo, mor


class TestRetrySafetyCheckpointPreserved:

    def test_37_read_retry_topology_is_unchanged(self):
        # 21 since the exact order-read primitive: exactly one new bounded
        # READ site, `lookup_order_by_broker_order_id`. The `0 mutations`
        # half is the invariant and has not moved. 22 since F17 S1 Stage 1
        # (named below).
        wr, wrm, _, _ = _topology()
        assert (wr, wrm) == (23, 0), (
            "_with_retry topology moved: %d sites, %d mutations" % (wr, wrm))
        # F17 S1 STAGE 1 (owner-authorised option (a), 2026-11-01): the 22nd
        # site is exactly ONE bounded READ -- the additive
        # `lookup_order_evidence_by_client_order_id`, wrapping
        # `get_order_by_client_id` -- beside the byte-unchanged
        # `lookup_order_by_client_order_id`. Named here so the count increase
        # cannot hide any other new retry use; the zero-mutation half is unmoved.
        _tree = ast.parse((_repo_root() / "core" / "alpaca_client.py").read_text())
        _sites = {}
        for _fn in ast.walk(_tree):
            if isinstance(_fn, ast.FunctionDef):
                for _node in ast.walk(_fn):
                    if (isinstance(_node, ast.Call)
                            and isinstance(_node.func, ast.Attribute)
                            and _node.func.attr == "_with_retry" and _node.args
                            and isinstance(_node.args[0], ast.Attribute)):
                        _sites.setdefault(_fn.name, []).append(
                            _node.args[0].attr)
        assert _sites["lookup_order_evidence_by_client_order_id"] == [
            "get_order_by_client_id"], _sites
        assert _sites["lookup_order_by_client_order_id"] == [
            "get_order_by_client_id"], _sites
        assert "get_order_by_client_id" not in MUTATION_METHODS
        # F12 S3 (owner-authorised boundary-preserving correction,
        # 2026-12-02): 23 -- the 23rd site is exactly ONE bounded READ, the
        # additive raw inventory read `get_open_orders_complete`, wrapping the
        # SDK's raw `get` (GET /orders). Named here so the count increase
        # cannot hide any other new retry use; the zero-mutation half is unmoved.
        assert _sites["get_open_orders_complete"] == ["get"], _sites
        assert "get" not in MUTATION_METHODS

    def test_38_mutation_topology_is_unchanged(self):
        # NINE SINCE F17-7, DOWN FROM ELEVEN. The bounded BUY retry and the
        # market SELL retry each gave up their own `_mutate_once` call when
        # they moved behind the shared `_protected_submit`, which holds one
        # relay for all three protected sends. The `0 reads` half is the
        # invariant that must never move: no `_mutate_once` site may be a
        # read.
        # FIVE SINCE F17 LEGACY-SUBMISSION CONTAINMENT: the bracket,
        # backward-compat market and limit, and rebalance routes each gave
        # up their `_mutate_once` call when they were retired. `mor == 0`
        # is unchanged.
        # FOUR SINCE F17 CLOSE-POSITION CONTAINMENT: the retired
        # per-position close gave up its raw `_mutate_once` send.
        _, _, mo, mor = _topology()
        assert (mo, mor) == (4, 0), (
            "_mutate_once topology moved: %d sites, %d reads" % (mo, mor))

    def test_39_sdk_retry_codes_remain_empty(self):
        from core.alpaca_client import SDK_RETRY_CODES
        assert SDK_RETRY_CODES == []

    def test_40_the_broker_call_count_is_one_per_submission(self):
        """
        Behavioural: identity plumbing must not add or remove a broker call.
        """
        ex, trading = _exec()
        ex.submit_order(_signal(), _decision(), intent=entry_intent())
        assert len(trading.submitted) == 1



# ---------------------------------------------------------------------------
# F12 S4 (A2)  The real `submit_order` boundary accepts EXACTLY ENTRY
# ---------------------------------------------------------------------------

class _ForeignAction(__import__("enum").Enum):
    ENTRY = "entry"


_NO_ACTION_FIELD = object()


def _action_decision(action):
    from types import SimpleNamespace
    d = SimpleNamespace(approved=True, reason=RejectionReason.APPROVED,
                        adjusted_size=10.0,
                        cb_status=CircuitBreakerStatus.CLEAR)
    if action is not _NO_ACTION_FIELD:
        d.action = action
    return d


class TestStrictEntryAction:
    @pytest.mark.parametrize("label", [
        "reduce", "missing", "none", "str_entry", "str_reduce",
        "foreign_enum_entry", "magicmock"])
    def test_a2_submit_order_refuses_anything_but_exact_entry(self, label):
        from core.risk_manager import DecisionAction
        action = {
            "reduce": DecisionAction.REDUCE, "missing": _NO_ACTION_FIELD,
            "none": None, "str_entry": "entry", "str_reduce": "reduce",
            "foreign_enum_entry": _ForeignAction.ENTRY,
            "magicmock": MagicMock(name="action"),
        }[label]
        ex, trading = _exec()
        with pytest.raises(ValueError, match="DecisionAction.ENTRY"):
            ex.submit_order(_signal(), _action_decision(action),
                            intent=entry_intent())
        assert trading.submitted == []

    def test_a2_a_real_default_risk_decision_is_entry_and_sends(self):
        ex, trading = _exec()
        result = ex.submit_order(_signal(), _decision(), intent=entry_intent())
        assert len(trading.submitted) == 1
        assert result.order_record.alpaca_order_id is not None

    def test_a2_a_reduce_decision_from_validate_reduction_is_refused(self):
        from core.risk_manager import DecisionAction
        decision = RiskDecision(approved=True, reason=RejectionReason.APPROVED,
                                adjusted_size=10.0,
                                action=DecisionAction.REDUCE)
        ex, trading = _exec()
        with pytest.raises(ValueError, match="DecisionAction.ENTRY"):
            ex.submit_order(_signal(side="sell"), decision,
                            intent=entry_intent())
        assert trading.submitted == []
