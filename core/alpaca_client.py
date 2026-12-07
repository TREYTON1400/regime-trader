"""
alpaca_client.py
Thin wrapper around the alpaca-py SDK for all broker communication.
Handles authentication, paper/live switching, rate limiting, retries,
and exposes a clean interface for the rest of the system.
"""

import os
import sys
import time
import uuid
import logging
import collections
from enum import Enum
from dataclasses import dataclass
from typing import Any, NamedTuple, Optional

import requests
from dotenv import load_dotenv

from alpaca.trading.client import TradingClient
from alpaca.trading.models import (
    ClosePositionResponse,
    FailedClosePositionDetails,
    Order,
)
from pydantic import ValidationError as _SDKValidationError
from alpaca.trading.requests import GetOrdersRequest
from alpaca.trading.enums import QueryOrderStatus
from alpaca.common.enums import Sort
from alpaca.data.historical import StockHistoricalDataClient, CryptoHistoricalDataClient
from alpaca.data.requests import StockLatestQuoteRequest

# Load .env from the project root (two levels up from this file) if present
load_dotenv()


# ---------------------------------------------------------------------------
# Public data types
# ---------------------------------------------------------------------------

class ConnectionStatus(Enum):
    CONNECTED = "connected"
    CONNECTING = "connecting"
    DISCONNECTED = "disconnected"
    DEGRADED = "degraded"


@dataclass
class AccountInfo:
    equity: float
    cash: float
    buying_power: float
    portfolio_value: float
    # None means the broker did not report a value. Deliberately NOT defaulted
    # to 0, which would be a false "no day trades made" claim.
    daytrade_count: Optional[int]
    pattern_day_trader: bool
    trading_blocked: bool
    account_blocked: bool
    status: str


class InventoryProvenanceError(RuntimeError):
    """The client's resolved mode or verified account does not match the
    expected account fingerprint. Raised BEFORE any inventory read."""


class InventoryReadError(RuntimeError):
    """The raw open-orders response was not a list of JSON objects."""


class PositionsReadError(InventoryReadError):
    """F12 S3: the SDK positions result was not a list of position objects.

    `TradingClient.get_all_positions` (alpaca-py 0.43.4) returns
    `TypeAdapter(List[Position]).validate_python(...)`, i.e. always a `list`.
    Anything else -- `None`, a mapping, a string, a scalar, a tuple -- is
    malformed and must not be read as "no positions". A subclass of
    `InventoryReadError` so either read-shape failure can be caught as one
    family.

    Caller contract (F12 S3, corrected): the production callers
    `PositionTracker.sync` and `.reconcile` convert this -- like any failed
    position read -- into `core.position_tracker.PositionReadError`, publish
    nothing, and PROPAGATE it; orchestrator startup refuses on it. (An
    earlier version of this docstring said the callers "abort without
    touching state"; that was inaccurate -- `sync()` had already published
    account figures and `reconcile()` returned an empty report.)
    """


@dataclass(frozen=True)
class RawOpenOrdersRead:
    """One raw `GET /v2/orders` result (F12 S3).

    `orders` are the venue's JSON objects exactly as returned by the SDK's
    raw GET (field presence and string numerics preserved). `query` is the
    exact request sent. `count` is len(orders). NOTHING here asserts that
    the listing is complete: a count below the limit, including zero, is not
    evidence of complete server enumeration (F12 D2 is unresolved)."""
    orders: tuple
    query: tuple
    count: int


@dataclass
class BrokerPosition:
    symbol: str
    qty: float
    side: str
    market_value: float
    avg_entry_price: float
    unrealized_pnl: float
    unrealized_pnl_pct: float
    current_price: float


# ---------------------------------------------------------------------------
# Exact order lookup by client_order_id (audit F17-5 support)
# ---------------------------------------------------------------------------

#: Alpaca's numeric code for "order not found". Together with HTTP 404 -- and
#: ONLY together with it -- this is the single piece of evidence that
#: establishes DEFINITIVE ABSENCE of an order at the venue.
#:
#: A BARE 404 IS NOT ABSENCE. `APIError.code` reads the raw response body
#: through `json.loads`, so a 404 carrying HTML, an empty body or a proxy
#: error page yields no code at all -- and a 404 from a malformed path is a
#: different fact from "this order does not exist". F17-3a's transition
#: evidence requires the code explicitly for exactly this reason, and treats
#: a malformed 404 as inconclusive rather than absent.
ORDER_NOT_FOUND_BROKER_CODE: int = 40410000


class OrderLookupOutcome(Enum):
    """
    What one exact `client_order_id` lookup established. Nothing more.

    FOUR OUTCOMES, AND THE SPLIT IS THE WHOLE POINT. Collapsing any two of
    them would hand a later reconciler a false certainty:

      * FOUND -- the venue returned an order under this exact identity.
      * ABSENT -- the venue said, structurally, that it has no such order.
        ONLY HTTP 404 plus `ORDER_NOT_FOUND_BROKER_CODE` produces this.
      * INCONCLUSIVE -- the lookup did not establish anything. A malformed
        404, a 404 with a different code, a 5xx after retries, a timeout, a
        reset, a rate-limit failure. "Could not determine" is NEVER absence.
      * PERMANENT_FAILURE -- the lookup cannot succeed as issued (401, 403,
        400, 422). Also not absence: a credential problem says nothing about
        whether an order exists.

    THIS IS EVIDENCE, NOT PERMISSION, AND NOT A JOURNAL TRANSITION. Deciding
    what an outcome means for an intent -- and writing
    `LOOKUP_REPORTED_ABSENT` or anything else -- is F17-5/F17-7's, and no
    transition is written here.
    """

    FOUND = "found"
    ABSENT = "absent"
    INCONCLUSIVE = "inconclusive"
    PERMANENT_FAILURE = "permanent_failure"


class OrderLookupIdentityError(RuntimeError):
    """
    The venue answered an exact-identity lookup with a DIFFERENT identity.

    Deliberately an exception rather than an `OrderLookupOutcome` member.
    A mismatch is a broken contract, not evidence about the order asked
    about, so there must be no outcome value a caller could mistake for
    data. Nothing about the intent is established, and silently returning
    the wrong order would be the worst possible failure of a reconciliation
    primitive.
    """


class InvalidPositionIdentifierError(ValueError):
    """
    `AlpacaClient.get_position` was handed an identifier that cannot name a
    held asset (audit F13): not a string, empty, or containing "/".

    Raised BEFORE rate limiting, retry entry or any SDK call, so nothing was
    sent. Deliberately an exception and never `None`: `None` from
    `get_position` means "no open position", and answering a malformed
    question with "flat" would be a false position claim.

    A slash-bearing value is the canonical TRADABLE pair (e.g. "BTC/USD"),
    which the SDK would interpolate raw into `/v2/positions/{id}`. Callers
    must translate to the held-asset form first (e.g. "BTCUSD"), as the
    SELL-retry clamp does with `broker_symbol`.
    """


@dataclass
class OrderLookupResult:
    """
    One exact-lookup observation.

    `http_status` and `broker_code` are named to match F17-3a's
    `Observation`, so a later reconciler can record what was seen without
    translating field names -- and `order` is deliberately the only field
    that can be absent-or-present, so no caller can infer existence from a
    missing dict.
    """

    outcome: OrderLookupOutcome
    client_order_id: str
    #: The shaped order, present for FOUND and None for every other outcome.
    order: Optional[dict] = None
    http_status: Optional[int] = None
    broker_code: Optional[int] = None
    #: Exception CLASS NAME only, never its message -- matching
    #: `Observation.exception_type`, which exists so a raw broker body can
    #: never be parked in evidence.
    exception_type: Optional[str] = None


@dataclass(frozen=True)
class BrokerOrderLookupResult:
    """
    One exact BROKER-ORDER-ID lookup observation. Evidence, never permission.

    THE SIBLING OF `OrderLookupResult`, AND DELIBERATELY A SEPARATE TYPE.
    Both report what one exact read established, and both reuse
    `OrderLookupOutcome` so the two can never drift into two vocabularies
    for the same four facts. What differs is the KEY, and the key is the
    whole reason a second type exists: that one is keyed on a
    `client_order_id` this process generated and sent, this one on a
    `broker_order_id` the VENUE generated. Sharing one field name for two
    identities with different provenance is how a reconciler ends up
    looking up the wrong handle.

    WHY THE KEY CHANGES THE QUESTION. After an AMBIGUOUS submission the
    broker order id is unknown by definition, so only the client-id lookup
    can help. The reverse holds for a cancellation: `DELETE /orders/{id}`
    carries no client-supplied identifier at all, so nothing this process
    generated is available to ask about afterwards, and the broker order id
    is the only handle that exists. Neither lookup can answer the other's
    question.

    FROZEN, BECAUSE THIS IS EVIDENCE. A consumer that could reassign
    `outcome` after classification would be able to launder "could not
    determine" into "absent" without the read ever changing. The invariant
    tying `order` to `outcome` is checked in `__post_init__` for the same
    reason: there must be no constructible instance claiming PRESENT with
    no order, or ABSENT with one.

    NOTHING HERE MEANS SAFE. No outcome value authorises a retry, a cancel
    or any other mutation; see `lookup_order_by_broker_order_id`.
    """

    outcome: OrderLookupOutcome
    #: The CANONICAL uuid text the lookup was issued for -- never the
    #: caller's original spelling. See `_require_broker_order_id`.
    broker_order_id: str
    #: The shaped order, present for FOUND and None for every other outcome.
    order: Optional[dict] = None
    http_status: Optional[int] = None
    broker_code: Optional[int] = None
    #: Exception CLASS NAME only, never its message -- matching
    #: `Observation.exception_type`, so a raw broker body can never be
    #: parked in evidence.
    exception_type: Optional[str] = None
    #: Why a structurally successful read was still not usable -- today only
    #: an identity mismatch or an unreadable returned id. A short fixed
    #: token, never broker text.
    detail: Optional[str] = None

    def __post_init__(self) -> None:
        if self.outcome is OrderLookupOutcome.FOUND:
            if self.order is None:
                raise ValueError(
                    "FOUND requires an order; a FOUND result with no order "
                    "would let a caller infer existence from nothing."
                )
        elif self.order is not None:
            raise ValueError(
                f"outcome {self.outcome.value!r} must carry no order, got "
                f"one. Only FOUND establishes that an order was returned."
            )


@dataclass(frozen=True)
class OrderEvidenceResult:
    """
    One exact `client_order_id` lookup, with the lineage and raw-fill facts
    the shaped order drops (F17 S1 Stage 1, additive). Evidence, never
    permission.

    ADDITIVE, NOT A REPLACEMENT. `lookup_order_by_client_order_id` and
    `_order_to_dict` are unchanged. This carries the SAME classified outcome
    and the SAME shaped `order`, plus what `_order_to_dict` loses:

      * `filled_qty_present` -- whether the SDK's `filled_qty` was non-null.
        `_order_to_dict` turns a missing value into `0.0`, so "zero" and
        "not reported" are indistinguishable there; they are not here.
      * `order_class`, `replaces`, `replaced_by`, `legs_present` -- lineage
        facts the shaped dict omits.

    Every lineage/raw field is None on a non-FOUND outcome. FROZEN because
    this is evidence; `__post_init__` ties `order` to `outcome`.
    """

    outcome: OrderLookupOutcome
    client_order_id: str
    order: Optional[dict] = None
    http_status: Optional[int] = None
    broker_code: Optional[int] = None
    #: Exception CLASS NAME only, never its message.
    exception_type: Optional[str] = None
    filled_qty_present: Optional[bool] = None
    order_class: Optional[str] = None
    replaces: Optional[str] = None
    replaced_by: Optional[str] = None
    legs_present: Optional[bool] = None

    def __post_init__(self) -> None:
        if self.outcome is OrderLookupOutcome.FOUND:
            if self.order is None:
                raise ValueError(
                    "FOUND requires an order; a FOUND result with no order "
                    "would let a caller infer existence from nothing."
                )
        elif self.order is not None or any(
                value is not None for value in (
                    self.filled_qty_present, self.order_class, self.replaces,
                    self.replaced_by, self.legs_present)):
            raise ValueError(
                f"outcome {self.outcome.value!r} must carry no order and no "
                f"lineage facts. Only FOUND establishes that an order was "
                f"returned."
            )


# ---------------------------------------------------------------------------
# Retry classification (R2 / audit F15)
# ---------------------------------------------------------------------------

# HTTP statuses whose failure CANNOT be changed by retrying. The venue
# rejected the request, so the operation was never applied -- there is no
# side effect to reconcile and no later attempt can succeed. Retrying them
# cost up to ~17 minutes of blocked thread for no possible benefit.
#
# THIS IS AN ALLOWLIST, DELIBERATELY, AND MUST STAY ONE. Only statuses proven
# permanent belong here. Everything absent -- 409, every 5xx, every network
# exception, anything unrecognised -- keeps its pre-F15 retry behaviour
# untouched. A denylist would silently reclassify the AMBIGUOUS cases that
# audit F17 owns, and F15 must not touch those: for a MUTATION, a 5xx or a
# read timeout may mean the operation already succeeded remotely.
#
# 400 malformed request         401 bad credentials
# 403 forbidden/entitlement     404 resource does not exist
# 422 semantic validation
PERMANENT_HTTP_STATUSES: frozenset = frozenset({400, 401, 403, 404, 422})

# Rate limiting. Identified from the STRUCTURED status, never a substring of
# the response body: `"429" in str(exc)` matches any body that merely
# contains those digits -- a limit_price of 1429.00, a quantity, an order id
# -- and mis-sleeps 60 s per attempt on a permanent validation error.
RATE_LIMIT_HTTP_STATUS: int = 429

# Wait when Retry-After is absent or unusable. Preserves the pre-F15 value.
RATE_LIMIT_FALLBACK_WAIT_SECONDS: float = 60.0

# Ceiling on an honoured Retry-After, so a hostile or malformed header can
# never produce an unbounded wait.
#
# THE BOUND IS REQUIRED; THIS VALUE IS PROVISIONAL. A finite ceiling is part
# of the reviewed F15 contract -- without one, a single malformed header
# could park a broker call indefinitely. The specific figure is NOT:
#
#   * broker-derived -- Alpaca publishes no maximum Retry-After, and none
#     was observed; nothing in the SDK validates or bounds the header;
#   * an approved trading or risk threshold -- it gates only how long this
#     client waits before its next attempt. It sizes nothing, prices
#     nothing, and gates no order;
#   * ratified project policy -- it is a defensive implementation ceiling
#     chosen during F15 implementation, with no prior authority in
#     `config/settings.yaml` or `docs/`.
#
# It is deliberately not exposed as config: promoting an unevidenced number
# to a tunable would imply an operator has grounds to tune it. Evidence --
# an observed Retry-After above this, or documented broker behaviour -- may
# justify changing it, and that change should carry the evidence with it.
RATE_LIMIT_MAX_WAIT_SECONDS: float = 300.0


# ---------------------------------------------------------------------------
# SDK-internal retry codes (audit F17-1)
# ---------------------------------------------------------------------------

# alpaca-py runs its OWN retry loop BENEATH this module. `RESTClient._request`
# retries any response whose status is in `RESTClient._retry_codes` -- default
# [429, 504] -- up to DEFAULT_RETRY_ATTEMPTS times, DEFAULT_RETRY_WAIT_SECONDS
# apart, before `_with_retry` ever sees the failure.
#
# For a MUTATION that is the F17 failure-open path. A 504 is emitted by an
# intermediary that has ALREADY forwarded the request upstream, so the SDK can
# resubmit an order the venue may have applied -- duplicating a broker-side
# effect without this application being involved at all.
#
# F17-1 removed 504 from that inner loop and KEPT 429, recording the 429 case
# as a KNOWN RESIDUAL resting on a provisional assumption: HTTP 429
# conventionally represents rate limiting, but neither Alpaca nor RFC 6585
# states that a MUTATION returning 429 cannot already have been applied.
#
# F17-5 CLOSES THAT RESIDUAL BY EMPTYING THE SET. `_mutate_once` promises one
# broker attempt per mutation, and a promise the SDK can silently break three
# times beneath it is not a promise. With `[]` the SDK retries NOTHING: a 429
# now falls through `_one_request` to `raise APIError(error, http_error)` with
# its status intact (verified against alpaca-py 0.43.4), so the application
# layer still sees and classifies it.
#
# READ RESILIENCE, STATED ACCURATELY. Reads routed through `_with_retry` keep
# the full application-level contract -- 5xx, 504 and 429 alike -- for up to
# `reconnect_max_attempts`; for those the SDK's inner loop was redundant. But
# SOME TRADING-CLIENT READS CALL THE SDK DIRECTLY and do lose the inner retry.
# The material examples are the startup health check (`_health_check` ->
# `get_account`) and B3a's authoritative order re-read
# (`OrderExecutor._read_order` -> `get_order_by_id`): a transient 504 -- and
# now a 429 -- that the SDK previously absorbed surfaces on the first attempt.
#
# BOTH OF THOSE FAIL CLOSED -- startup is refused, and B3a reports the order
# unreadable and declines to retry. So this is a RESILIENCE TRADE, not an
# exposure regression: preventing hidden mutation resubmission beneath the
# application boundary is the safety objective, and it outranks absorbing a
# transient gateway timeout or throttle on a read. Those read paths are
# deliberately NOT modified here.
SDK_RETRY_CODES: list = []

# The private alpaca-py attribute F17-1 constrains.
#
# PRIVATE ON PURPOSE, AND DELIBERATELY SO. `TradingClient.__init__` accepts NO
# retry parameter and forwards none to `RESTClient.__init__` (verified against
# alpaca-py 0.43.4), so there is no public path to this setting on a trading
# client. The alternative -- constructing a `RESTClient` directly with the
# public `retry_exception_codes` argument -- would require re-deriving the
# paper/live base URL here, duplicating the single most safety-critical
# decision in this module. A pinned private attribute with a loud guard is
# the lesser risk.
#
# PINNED AGAINST alpaca-py 0.43.4. `_constrain_sdk_retry_codes` REFUSES
# STARTUP if the attribute is absent, so an SDK upgrade that renames or
# removes it cannot silently restore the 504 mutation-retry hazard.
SDK_RETRY_CODES_ATTR: str = "_retry_codes"


# ---------------------------------------------------------------------------
# REST transport timeout (audit F17-5)
# ---------------------------------------------------------------------------
#
# WHY THIS EXISTS. alpaca-py issues every TradingClient REST call through one
# line -- `self._session.request(method, url, **opts)` in
# `alpaca/common/rest.py` -- and the `opts` it builds contains only headers,
# `allow_redirects` and the payload. No timeout is ever passed, and
# `requests` defaults to `timeout=None`, which blocks forever. Neither
# `TradingClient.__init__` nor `RESTClient.__init__` accepts a timeout
# parameter (verified against alpaca-py 0.43.4), so there is no public route
# to this setting.
#
# THE CONSEQUENCE IS NOT A SLOW CALL, IT IS A WEDGED PROCESS. A venue that
# accepts the connection and then stops responding leaves the socket open:
# the OS will not intervene for two hours (macOS `net.inet.tcp.keepidle` is
# 7200s). Once `MutationLeaseManager` is wired, a mutation is made while
# holding the global execution lock, so one stalled request would block every
# later submit, cancel, replace and liquidation -- including the shutdown and
# circuit-breaker paths. The process could no longer REDUCE exposure, only
# refuse to add more.
#
# A TIMEOUT DOES NOT RESOLVE THE OUTCOME, AND MUST NEVER BE READ AS DOING SO.
# A read timeout means the response was lost, not that the order was. The
# existing classification already treats it that way -- `_http_status`
# returns None for a `requests` timeout, and the F17-5 mutation-outcome
# layer maps a statusless failure to AMBIGUOUS -- and nothing here changes
# that.

#: Seconds allowed to establish the TCP/TLS connection.
ALPACA_CONNECT_TIMEOUT_SECONDS: float = 5.0

#: Seconds allowed between bytes once connected.
ALPACA_READ_TIMEOUT_SECONDS: float = 30.0

#: The `(connect, read)` pair handed to `requests`.
#:
#: THE BOUND IS REQUIRED; THESE FIGURES ARE PROVISIONAL. A finite timeout is
#: the safety property -- without one a single stalled socket parks every
#: future broker mutation. The specific numbers are NOT:
#:
#:   * broker-derived -- Alpaca publishes no latency guarantee, and none was
#:     measured (this slice contacts no broker);
#:   * an approved trading or risk threshold -- they gate how long one HTTP
#:     call may stall. They size nothing and price nothing;
#:   * ratified project policy.
#:
#: 5s is generous for a handshake and far below the ~60s `ETIMEDOUT` the
#: audit logs record; 30s matches the 30-second bounds already in
#: `config/settings.yaml` (`order_timeout_seconds`, `websocket_timeout_seconds`)
#: and exceeds any plausible acknowledgement. The read bound errs LONG on
#: purpose: a false timeout is not free, because it yields AMBIGUOUS and
#: costs this process its mutation authority.
#:
#: DELIBERATELY NOT CONFIGURABLE. A settings key invites `null`, and an
#: operator who writes that silently restores the hazard this exists to
#: remove. Evidence may justify changing these values; that change should
#: carry the evidence with it.
ALPACA_REQUEST_TIMEOUT: tuple = (
    ALPACA_CONNECT_TIMEOUT_SECONDS,
    ALPACA_READ_TIMEOUT_SECONDS,
)

#: Ceilings enforced at install time.
#:
#: A BOUND THAT IS TOO LARGE IS NOT A BOUND. `read = 3600` is finite and
#: operationally identical to no timeout at all, so the validator refuses it.
#: This protects the safety property against a later well-meaning edit, not
#: against an operator -- the values are constants, not settings.
ALPACA_MAX_CONNECT_TIMEOUT_SECONDS: float = 30.0
ALPACA_MAX_READ_TIMEOUT_SECONDS: float = 120.0

#: The private alpaca-py attribute holding the `requests.Session`.
#:
#: PINNED AGAINST alpaca-py 0.43.4, for the same reason as
#: `SDK_RETRY_CODES_ATTR`: no public timeout surface exists on either
#: constructor. What is installed here is a PUBLIC `requests.Session`
#: subclass using a documented `requests` extension point; only the
#: attribute NAME is private. `_install_request_timeout` REFUSES STARTUP if
#: the attribute is absent or no longer a `requests.Session`, so an SDK
#: upgrade that moves the transport cannot silently restore unbounded calls.
SDK_SESSION_ATTR: str = "_session"

#: `requests.Session` state carried across the replacement.
#:
#: The 0.43.4 session is pristine at install time -- every attribute equals a
#: fresh `Session()`, and auth is supplied PER REQUEST from
#: `_get_default_headers()`, never stored on the session. Copying anyway is
#: cheap insurance: if a later SDK does configure the session, this preserves
#: it instead of silently discarding it.
_SESSION_STATE_ATTRS: tuple = (
    "headers", "auth", "proxies", "params", "verify", "cert",
    "trust_env", "max_redirects", "stream",
)


def _validated_request_timeout(timeout: object) -> tuple:
    """
    Return a usable `(connect, read)` pair, or refuse.

    REFUSES RATHER THAN COERCES, AND NEVER YIELDS None. Every rejected shape
    here is one that would silently restore an unbounded request: `None` is
    exactly what `requests` already defaults to, `0` disables the bound in
    some stacks, and a value above the ceiling is a bound in name only.

    `bool` is rejected explicitly because it is an `int` subclass, so
    `timeout=True` would otherwise mean one second.

    Args:
        timeout: The candidate pair.

    Returns:
        tuple: `(connect, read)` as floats.

    Raises:
        TypeError: the shape or member types are unusable.
        ValueError: a member is non-positive, non-finite, or over the ceiling.
    """
    if type(timeout) is not tuple:
        raise TypeError(
            f"Alpaca request timeout must be a (connect, read) tuple, got "
            f"{timeout!r} of type {type(timeout).__name__}. A scalar or None "
            f"would leave the connect phase or the whole request unbounded."
        )
    if len(timeout) != 2:
        raise ValueError(
            f"Alpaca request timeout must have exactly two members "
            f"(connect, read), got {len(timeout)}: {timeout!r}."
        )

    ceilings = (ALPACA_MAX_CONNECT_TIMEOUT_SECONDS,
                ALPACA_MAX_READ_TIMEOUT_SECONDS)
    names = ("connect", "read")
    validated = []

    for value, name, ceiling in zip(timeout, names, ceilings):
        if type(value) is bool:
            raise TypeError(
                f"Alpaca {name} timeout must be a number of seconds, got "
                f"{value!r}. A bool would be read as 0 or 1 seconds."
            )
        if type(value) is not int and type(value) is not float:
            raise TypeError(
                f"Alpaca {name} timeout must be a float or an int, got "
                f"{value!r} of type {type(value).__name__}."
            )
        number = float(value)
        # NaN fails every comparison, so this rejects it without a separate
        # test; `inf` is caught by the ceiling.
        if not (number > 0.0):
            raise ValueError(
                f"Alpaca {name} timeout must be greater than zero, got "
                f"{value!r}. Zero or a negative value would leave a stalled "
                f"broker request unbounded."
            )
        if not (number <= ceiling):
            raise ValueError(
                f"Alpaca {name} timeout must not exceed {ceiling}s, got "
                f"{value!r}. A bound that large is finite in name only and "
                f"defeats the reason the timeout exists."
            )
        validated.append(number)

    return (validated[0], validated[1])


class _TimeoutSession(requests.Session):
    """
    A `requests.Session` that supplies a default timeout. Nothing else.

    DELIBERATELY THE SMALLEST POSSIBLE SUBCLASS. It installs no adapter,
    mounts no retry, rewrites no response, translates no exception and sleeps
    nowhere. Anything more would be policy hidden below the application's own
    retry and classification boundaries -- which is the exact shape of the
    defect F17-1 had to remove from the SDK.

    `setdefault`, NOT ASSIGNMENT. A caller that passes its own timeout keeps
    it. The default exists because alpaca-py passes none; it is not a ceiling
    on callers who know better.
    """

    def __init__(self, *, timeout: object) -> None:
        super().__init__()
        self._request_timeout: tuple = _validated_request_timeout(timeout)

    @property
    def request_timeout(self) -> tuple:
        """The `(connect, read)` pair this session supplies. Read-only."""
        return self._request_timeout

    def request(self, method, url, **kwargs):      # noqa: D102 - see class
        kwargs.setdefault("timeout", self._request_timeout)
        return super().request(method, url, **kwargs)


# ---------------------------------------------------------------------------
# AlpacaClient
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Bulk close-all (207 multi-status) response
# ---------------------------------------------------------------------------

class LiquidationResponseError(RuntimeError):
    """
    The bulk close-all answer as a whole could not be understood.

    Always raised AFTER the DELETE was sent, so it never means "nothing
    happened": the broker may have cancelled orders and closed positions.
    """


class CloseOutcome(Enum):
    """What one per-position entry of a 207 answer established."""

    #: 2xx, an `Order` body, and every identity invariant held.
    SUCCEEDED = "succeeded"
    #: Non-2xx with a `FailedClosePositionDetails` body: that position's
    #: close was definitively refused.
    FAILED = "failed"
    #: Anything else. NEVER a success, and never silently dropped.
    MALFORMED = "malformed"


class ClosePositionResult(NamedTuple):
    """
    One normalised per-position result. Bounded fields only.

    No broker message text is kept -- `FailedClosePositionDetails.message`
    is free text and has no place in state a later durable record may be
    built from. `reason` is a fixed token, set only for MALFORMED.
    """

    outcome: CloseOutcome
    symbol: Optional[str]
    http_status: Optional[int]
    #: Canonical uuid text of the close order. SUCCEEDED only.
    order_id: Optional[str] = None
    #: `FailedClosePositionDetails.code`. FAILED only.
    failure_code: Optional[int] = None
    #: Fixed malformation token. MALFORMED only.
    reason: Optional[str] = None


def _canonical_uuid_text(value: object) -> Optional[str]:
    if value is None or isinstance(value, bool):
        return None
    try:
        return str(uuid.UUID(str(value)))
    except (ValueError, TypeError, AttributeError):
        return None


def _parse_close_entry(entry: object) -> ClosePositionResult:
    """
    Classify one 207 entry. SUCCESS requires EVERY invariant; any doubt is
    MALFORMED, which a caller must treat as "outcome unknown", not success.
    """
    def malformed(reason, symbol=None, status=None):
        return ClosePositionResult(CloseOutcome.MALFORMED, symbol, status,
                                   reason=reason)

    if isinstance(entry, dict):
        # Raw-data mode hands back plain dicts; validate them the same way.
        try:
            entry = ClosePositionResponse.model_validate(entry)
        except _SDKValidationError:
            return malformed("entry_validation_failed")
    if not isinstance(entry, ClosePositionResponse):
        return malformed("unexpected_entry_type")

    symbol = entry.symbol if isinstance(entry.symbol, str) \
        and entry.symbol.strip() else None
    status = entry.status
    if isinstance(status, bool) or not isinstance(status, int):
        return malformed("missing_status", symbol)
    body = entry.body

    if 200 <= status < 300:
        if not isinstance(body, Order):
            return malformed("success_status_without_order", symbol, status)
        order_id = _canonical_uuid_text(entry.order_id)
        if order_id is None:
            return malformed("missing_order_id", symbol, status)
        body_id = _canonical_uuid_text(getattr(body, "id", None))
        if body_id is None:
            return malformed("missing_body_order_id", symbol, status)
        if order_id != body_id:
            return malformed("order_id_mismatch", symbol, status)
        if symbol is None or body.symbol != symbol:
            # Exact equality, no canonicalisation: the client holds no symbol
            # map, and a mismatch it cannot explain must not become success.
            return malformed("symbol_mismatch", symbol, status)
        return ClosePositionResult(CloseOutcome.SUCCEEDED, symbol, status,
                                   order_id=order_id)

    if not isinstance(body, FailedClosePositionDetails):
        return malformed("failure_status_without_details", symbol, status)
    code = body.code if isinstance(body.code, int) \
        and not isinstance(body.code, bool) else None
    return ClosePositionResult(CloseOutcome.FAILED, symbol, status,
                               failure_code=code)


def parse_close_all_response(response: object
                             ) -> "tuple[ClosePositionResult, ...]":
    """
    Normalise a `close_all_positions` answer. PURE.

    Every entry yields exactly one result, in order; none is dropped. An
    empty list is valid and yields an empty tuple -- it does NOT establish
    that the account is flat. Anything that is not a list raises
    `LiquidationResponseError`.
    """
    if not isinstance(response, (list, tuple)):
        raise LiquidationResponseError(
            f"the bulk close-all answer is a {type(response).__name__}, not a "
            f"list; the broker may already have acted")
    return tuple(_parse_close_entry(entry) for entry in response)


class AlpacaClient:
    """
    Wraps alpaca-py REST clients for all broker communication.

    Defaults to paper trading unless the config *and* environment both
    indicate live mode.  Live mode requires interactive confirmation at
    startup to prevent accidental real-money trading.

    Paper base URL : https://paper-api.alpaca.markets/v2
    Live base URL  : https://api.alpaca.markets
    """

    PAPER_URL = "https://paper-api.alpaca.markets/v2"
    LIVE_URL = "https://api.alpaca.markets"
    LIVE_CONFIRMATION = "YES I UNDERSTAND THE RISKS"

    # Accepted ALPACA_PAPER spellings. Anything else non-empty fails closed.
    ENV_PAPER_TRUE = frozenset({"true", "1", "yes", "on"})
    ENV_PAPER_FALSE = frozenset({"false", "0", "no", "off"})

    # Alpaca key-ID environment prefixes. See _check_key_mode_consistency:
    # this is a VENDOR CONVENTION, not a contract.
    PAPER_KEY_PREFIX = "PK"
    LIVE_KEY_PREFIX = "AK"

    def __init__(self, config: dict, logger: Any = None) -> None:
        """
        Initialise the Alpaca REST clients.

        Args:
            config: Full application config dict (loaded from settings.yaml).
                    Reads from config['broker'] sub-section.
            logger: Optional TradeLogger (or standard logging.Logger) instance.
                    Falls back to a stdlib logger if not provided.
        """
        self._logger = logger if logger is not None else logging.getLogger(__name__)
        self._status: ConnectionStatus = ConnectionStatus.CONNECTING

        broker_cfg: dict = config.get("broker", {})

        # --- Rate-limit / retry parameters -----------------------------------
        self._max_rpm: int = int(broker_cfg.get("max_requests_per_minute", 200))
        self._reconnect_attempts: int = int(broker_cfg.get("reconnect_max_attempts", 10))
        self._reconnect_base_delay: float = float(
            broker_cfg.get("reconnect_base_delay_seconds", 1.0)
        )

        # Sliding window of request timestamps (used by _rate_limit)
        self._request_times: collections.deque = collections.deque()

        # --- Credentials -----------------------------------------------------
        self._api_key, self._secret_key = self._load_credentials()

        # --- Paper vs live ---------------------------------------------------
        # broker.paper_trading and ALPACA_PAPER are INDEPENDENT safety inputs.
        # Neither overrides the other: an explicit disagreement refuses startup
        # (see _resolve_trading_mode). An unset/empty ALPACA_PAPER expresses no
        # environment opinion and defers to settings.yaml.
        config_paper: bool = bool(broker_cfg.get("paper_trading", True))
        env_paper: Optional[bool] = self._parse_env_paper()
        paper: bool = self._resolve_trading_mode(config_paper, env_paper)

        self._logger.warning(
            "Trading mode resolved: paper=%s (broker.paper_trading=%s, "
            "ALPACA_PAPER=%s)",
            paper,
            config_paper,
            "unset" if env_paper is None else str(env_paper).lower(),
        )

        # Diagnostic mismatch guard. Runs before any client is constructed and
        # before the live prompt, so an operator is never asked to confirm a
        # session that cannot work anyway.
        self._check_key_mode_consistency(paper)

        if not paper:
            self._require_live_confirmation()

        # --- Build clients ---------------------------------------------------
        self._trading = TradingClient(
            api_key=self._api_key,
            secret_key=self._secret_key,
            paper=paper,
        )

        # Audit F17-1. Strip 504 from the SDK's own retry loop BEFORE this
        # client is ever used: placed immediately after construction and
        # before `_health_check`, so no request can precede it. Refuses
        # startup rather than trading with the hazard in place.
        self._constrain_sdk_retry_codes(self._trading)

        # Audit F17-5. Bound the REST transport before the client is used.
        # Independent of the retry constraint above -- that one stops the SDK
        # resending a mutation, this one stops a mutation stalling forever --
        # and neither depends on the other's seam.
        self._install_request_timeout(self._trading)

        self._data = StockHistoricalDataClient(
            api_key=self._api_key,
            secret_key=self._secret_key,
        )
        self._data_client = self._data  # alias used by market_data.py

        self._crypto_data = CryptoHistoricalDataClient(
            api_key=self._api_key,
            secret_key=self._secret_key,
        )
        self._crypto_data_client = self._crypto_data  # alias used by market_data.py

        self._paper = paper

        # --- Verify connectivity ----------------------------------------------
        self._health_check()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _constrain_sdk_retry_codes(self, client: Any) -> None:
        """
        Remove HTTP 504 from alpaca-py's INTERNAL retry loop (audit F17-1).

        Constrains *client* to `SDK_RETRY_CODES` and verifies the value read
        back. Refuses startup rather than proceeding with the 504
        mutation-retry hazard in place. See `SDK_RETRY_CODES_ATTR` for why a
        private SDK attribute is the least-bad mechanism available.

        WHAT THIS DOES NOT DO. It does not make application mutations
        single-submit: `_with_retry` still retries ambiguous mutation
        failures, nothing reconciles an ambiguous outcome, and no
        `client_order_id` is sent. **Audit F17 remains OPEN.** This removes
        exactly one hazard -- the one that was invisible to this
        application because it lived below its retry boundary.

        Args:
            client: A constructed alpaca-py REST client.

        Raises:
            RuntimeError: the attribute is absent (the SDK retry contract
                changed), or the constrained value did not read back.
        """
        if not hasattr(client, SDK_RETRY_CODES_ATTR):
            raise RuntimeError(
                "Refusing to start: alpaca-py no longer exposes "
                f"{type(client).__name__}.{SDK_RETRY_CODES_ATTR}, so this "
                "client's internal HTTP retry cannot be constrained (audit "
                "F17-1/F17-5). An SDK-level retry of an order submission can "
                "duplicate a broker-side mutation -- a 504 or a 429 means the "
                "request may already have reached the venue -- and it would "
                "happen beneath `_mutate_once`'s one-attempt guarantee. "
                "Re-establish the SDK retry contract before trading."
            )

        setattr(client, SDK_RETRY_CODES_ATTR, list(SDK_RETRY_CODES))
        readback = getattr(client, SDK_RETRY_CODES_ATTR, None)

        if list(readback or []) != list(SDK_RETRY_CODES):
            raise RuntimeError(
                "Refusing to start: SDK internal retry codes did not read "
                f"back as {SDK_RETRY_CODES!r} (got {readback!r}), so a status "
                "may still be retried inside alpaca-py, beneath this "
                "application's boundary -- which would silently break "
                "`_mutate_once`'s one-attempt guarantee for every mutation "
                "(audit F17-1/F17-5)."
            )

        self._logger.warning(
            "SDK internal retry codes constrained to %s (audit F17-1/"
            "F17-5): nothing is retried beneath the application boundary, so "
            "`_mutate_once` really does mean one broker attempt. F17 remains "
            "OPEN -- no client_order_id is sent and ambiguous outcomes are "
            "still not reconciled.",
            list(SDK_RETRY_CODES),
        )

    @classmethod
    def _parse_env_paper(cls) -> Optional[bool]:
        """
        Parse ALPACA_PAPER into an explicit three-state opinion.

        Returns:
            True  — environment explicitly requests PAPER
            False — environment explicitly requests LIVE
            None  — unset or empty: no independent environment opinion

        Raises:
            RuntimeError: value is non-empty but unrecognized. Failing closed
                is deliberate — inferring a trading destination from a
                misspelling is how an operator ends up live by accident.
                The offending value is never echoed: an operator may have
                pasted a credential into the wrong variable.
        """
        raw = os.environ.get("ALPACA_PAPER")
        if raw is None:
            return None

        value = raw.strip().lower()
        if value == "":
            return None
        if value in cls.ENV_PAPER_TRUE:
            return True
        if value in cls.ENV_PAPER_FALSE:
            return False

        raise RuntimeError(
            "ALPACA_PAPER is set to an unrecognized value. Expected one of "
            "true/1/yes/on (paper) or false/0/no/off (live), or leave it unset "
            "to defer to broker.paper_trading in settings.yaml. Refusing to "
            "infer the trading mode. (The value is not echoed here on purpose.)"
        )

    @staticmethod
    def _resolve_trading_mode(config_paper: bool, env_paper: Optional[bool]) -> bool:
        """
        Resolve paper vs live from two independent safety inputs.

        Neither input may override the other. When both express an opinion and
        they disagree, startup is refused rather than silently reconciled:
        picking a winner is precisely how an operator ends up trading live
        while believing one of the two settings still protects them.

        Args:
            config_paper: broker.paper_trading from settings.yaml.
            env_paper:    Parsed ALPACA_PAPER, or None for "no opinion".

        Returns:
            True for paper, False for live.

        Raises:
            RuntimeError: the two inputs explicitly disagree.
        """
        if env_paper is None:
            return config_paper

        if env_paper != config_paper:
            raise RuntimeError(
                "Conflicting trading-mode configuration: "
                f"broker.paper_trading={str(config_paper).lower()} in "
                f"settings.yaml but ALPACA_PAPER={str(env_paper).lower()} in "
                "the environment. These are independent safety inputs and are "
                "never silently reconciled. Make them agree, or unset "
                "ALPACA_PAPER to defer to settings.yaml."
            )

        return config_paper

    def _check_key_mode_consistency(self, paper: bool) -> None:
        """
        Diagnostic guard against an obviously mismatched key/mode pairing.

        Alpaca key IDs carry an environment prefix — PK for paper, AK for live.
        This is a VENDOR CONVENTION, not a contract: Alpaca has introduced new
        prefixes before and may do so again. An unrecognized prefix therefore
        only warns; hard-failing on one would break a working configuration for
        no safety gain. Only the two known-bad pairings are rejected.

        Alpaca would reject a mismatched key at its endpoint regardless, so
        this adds no new protection — it converts an opaque 401 during the
        health check into an actionable message before any client exists.

        Only the two-character prefix is read. The key value is never logged,
        echoed, or included in an exception message.
        """
        prefix = self._api_key[:2].upper()

        if paper and prefix == self.LIVE_KEY_PREFIX:
            raise RuntimeError(
                "Refusing to start: paper mode is configured but "
                "ALPACA_API_KEY is a live key (AK-prefixed). Check which "
                "credentials are loaded."
            )

        if not paper and prefix == self.PAPER_KEY_PREFIX:
            raise RuntimeError(
                "Refusing to start: live mode is configured but "
                "ALPACA_API_KEY is a paper key (PK-prefixed). Check which "
                "credentials are loaded."
            )

        if prefix not in (self.PAPER_KEY_PREFIX, self.LIVE_KEY_PREFIX):
            self._logger.warning(
                "ALPACA_API_KEY does not carry a recognized Alpaca environment "
                "prefix (expected PK for paper or AK for live); skipping the "
                "key/mode consistency check and proceeding with paper=%s.",
                paper,
            )

    def _require_live_confirmation(self) -> None:
        """
        Require interactive typed confirmation before live trading.

        Refuses outright when stdin is not a TTY. Relying on input() raising
        EOFError is not enough: that is incidental behaviour, and a piped or
        redirected stdin can satisfy it with attacker- or script-supplied text.
        A noninteractive environment (cron, nohup, systemd, CI) must not be
        able to reach live mode at all.

        Raises:
            RuntimeError: stdin is not interactive, or the phrase is not the
                exact LIVE_CONFIRMATION string.
        """
        if not sys.stdin.isatty():
            raise RuntimeError(
                "Live trading requires interactive typed confirmation, but "
                "stdin is not a TTY. Refusing to enter live mode in a "
                "noninteractive environment (cron, nohup, systemd, CI, or "
                "piped input)."
            )

        banner = (
            "\n"
            "=" * 60 + "\n"
            "  WARNING: LIVE TRADING MODE REQUESTED\n"
            "  Real money will be at risk.\n"
            "  All trades will be executed against your live account.\n"
            "=" * 60
        )
        print(banner, flush=True)

        try:
            answer = input(
                "  Type 'YES I UNDERSTAND THE RISKS' to confirm: "
            ).strip()
        except (EOFError, KeyboardInterrupt):
            answer = ""

        if answer != self.LIVE_CONFIRMATION:
            raise RuntimeError("Live trading not confirmed.")

        self._logger.warning(
            "Live trading confirmed by operator at %s",
            time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        )

    def _load_credentials(self) -> tuple[str, str]:
        """
        Read credentials from environment variables.

        Returns:
            (api_key, secret_key) tuple.

        Raises:
            RuntimeError: If either variable is absent or empty.
        """
        api_key = os.environ.get("ALPACA_API_KEY", "").strip()
        secret_key = os.environ.get("ALPACA_SECRET_KEY", "").strip()

        if not api_key:
            raise RuntimeError("ALPACA_API_KEY not set in environment")
        if not secret_key:
            raise RuntimeError("ALPACA_SECRET_KEY not set in environment")

        return api_key, secret_key

    def _health_check(self) -> None:
        """
        Verify connectivity and that the account is not blocked.

        Sets self._status and raises RuntimeError on any failure.
        """
        try:
            account = self._trading.get_account()
        except Exception as exc:
            self._status = ConnectionStatus.DISCONNECTED
            self._logger.error("Health check failed: %s", exc)
            raise RuntimeError(f"Alpaca health check failed: {exc}") from exc

        trading_blocked = bool(account.trading_blocked)
        account_blocked = bool(account.account_blocked)

        if trading_blocked or account_blocked:
            self._status = ConnectionStatus.DISCONNECTED
            self._logger.critical(
                "Account is blocked — trading_blocked=%s account_blocked=%s",
                trading_blocked,
                account_blocked,
            )
            raise RuntimeError(
                f"Alpaca account is blocked "
                f"(trading_blocked={trading_blocked}, account_blocked={account_blocked})"
            )

        # Audit F17-3b. Retain the account identity ALREADY IN HAND from the
        # response above. `TradeAccount.id` is a required UUID
        # (`alpaca.common.models.ModelWithID`), stable across restarts and
        # distinct per account, so it is the natural namespace input for the
        # mutation journal's environment binding. No second `get_account`
        # call is introduced -- adding one would put an extra broker request
        # on the startup path for a value this response already carries.
        #
        # THE RAW UUID IS NEVER LOGGED and never leaves this object except
        # through `account_identity()`. The journal stores only a SHA-256
        # fingerprint of it, never the value itself.
        account_id = getattr(account, "id", None)
        if account_id is None or not str(account_id):
            self._status = ConnectionStatus.DISCONNECTED
            raise RuntimeError(
                "Refusing to start: the Alpaca account response carries no "
                "usable account id, so no stable account identity can be "
                "established (audit F17-3b). A journal bound to an "
                "unidentified account could later be replayed against the "
                "wrong one."
            )
        self._account_id = str(account_id)

        self._status = ConnectionStatus.CONNECTED
        self._logger.info(
            "Alpaca health check passed — equity=%.2f status=%s",
            float(account.equity),
            str(account.status),
        )

    @property
    def is_paper(self) -> bool:
        """
        Whether this client RESOLVED to paper trading. Read-only.

        IT REPORTS, IT DOES NOT DECIDE. The answer was settled once in
        `__init__` by `_resolve_trading_mode`, from two independent inputs --
        `broker.paper_trading` and `ALPACA_PAPER` -- which that method
        refuses to reconcile silently when they disagree. Nothing here
        re-reads config, re-reads the environment, re-runs either helper,
        inspects a base URL or an SDK client type, or contacts the broker.
        A second derivation would be a second mode policy, free to drift
        from the first after a change to either input.

        WHY THIS EXISTS AT ALL. Audit F17 needs the resolved mode at two
        places outside this class -- journal provisioning, and the startup
        bootstrap that will follow -- and until now the only way to reach it
        was `client._paper`. One private read was a defensible exception;
        two would make private coupling the pattern rather than the
        exception, and a renamed attribute would then break callers this
        class cannot see.

        WHY `is_paper` AND NOT `paper_trading`. `broker.paper_trading` is
        the config KEY, an INPUT to the resolution. A property sharing that
        name would read like the setting rather than the outcome, and the
        two differ exactly when it matters most -- when `ALPACA_PAPER`
        disagrees with the file. This name says what the client IS, not
        what was asked for.

        IT IS NOT AN AUTHORIZATION. `is_paper is False` means this client
        talks to the live endpoint; it does not mean live trading is
        approved, that a live journal exists, or that any mutation
        authority has been granted. Those are separate questions owned
        elsewhere, and GO-LIVE remains unapproved regardless of this value.

        Returns:
            bool: True for paper, False for live. Always exactly a `bool`,
                so a caller may use it as a structural gate rather than as a
                truthiness test.

        Raises:
            RuntimeError: the trading mode was never resolved -- reachable
                only on a client whose `__init__` did not complete. Refused
                rather than guessed, because either default would itself be
                a claim about where orders would go.
        """
        resolved = getattr(self, "_paper", None)
        if not isinstance(resolved, bool):
            raise RuntimeError(
                "trading mode is unavailable: this client did not finish "
                "resolving one. Refusing to report a mode rather than "
                "returning a default, because either default would be a "
                "claim about where orders would go."
            )
        return resolved

    def account_identity(self) -> str:
        """
        The stable account identifier captured during the health check.

        READ-ONLY, and NOT a credential: `TradeAccount.id` is an account
        UUID, not an API key, secret, token or account number. It is
        returned so the mutation journal can bind itself to one account
        (audit F17-3b); the journal stores only a hash of it.

        Returns:
            str: canonical text of the account UUID.

        Raises:
            RuntimeError: the health check has not run, or established no id.
        """
        account_id = getattr(self, "_account_id", None)
        if not account_id:
            raise RuntimeError(
                "account identity is unavailable: the health check has not "
                "established one (audit F17-3b)."
            )
        return account_id

    def _install_request_timeout(self, client: Any) -> None:
        """
        Bound *client*'s REST requests, or refuse to start (audit F17-5).

        alpaca-py passes no timeout, so every TradingClient call can stall
        forever on a venue that accepts the connection and stops answering.
        Once the mutation lease is wired that stall would hold the global
        execution lock, blocking every later mutation INCLUDING shutdown and
        circuit-breaker liquidation. This installs a `requests.Session`
        subclass that supplies a default timeout, and verifies it took.

        REPLACEMENT IS LOSSLESS BY CONSTRUCTION. Against alpaca-py 0.43.4 the
        session is pristine when this runs -- every attribute equals a fresh
        `Session()`, and credentials are supplied per request by
        `_get_default_headers()` rather than stored on the session. This does
        not rely on that: it carries the meaningful session state across, so
        a later SDK that does configure the session keeps its configuration
        instead of silently losing it.

        WHAT THIS DOES NOT DO. It does not make a timed-out mutation safe to
        resend -- the outcome is UNKNOWN, which is why the F17-5 outcome
        layer records it as AMBIGUOUS. It adds no retry, changes no
        classification, and touches no stream client: the trading stream is
        not a REST client and shares no session with this one.

        Args:
            client: A constructed alpaca-py REST client.

        Raises:
            RuntimeError: the session seam is absent, the transport is no
                longer a `requests.Session`, or the install did not read back.
            TypeError / ValueError: the configured timeout is unusable.
        """
        timeout = _validated_request_timeout(ALPACA_REQUEST_TIMEOUT)

        if not hasattr(client, SDK_SESSION_ATTR):
            raise RuntimeError(
                "Refusing to start: alpaca-py no longer exposes "
                f"{type(client).__name__}.{SDK_SESSION_ATTR}, so REST "
                "requests cannot be bounded (audit F17-5). Neither client "
                "constructor accepts a timeout, so without this seam every "
                "broker mutation could stall indefinitely and -- once the "
                "mutation lease is wired -- hold the global execution lock "
                "against every later mutation, shutdown and liquidation "
                "included. Re-establish the transport contract before "
                "trading."
            )

        existing = getattr(client, SDK_SESSION_ATTR)
        if not isinstance(existing, requests.Session):
            raise RuntimeError(
                "Refusing to start: alpaca-py's REST transport is "
                f"{type(existing).__name__}, not a requests.Session, so the "
                "timeout cannot be installed the reviewed way (audit "
                "F17-5). An unbounded broker mutation can wedge every later "
                "mutation once the lease is wired."
            )

        session = _TimeoutSession(timeout=timeout)

        # Carry the existing configuration across. Pristine in 0.43.4;
        # copied anyway so a future SDK cannot lose its own settings here.
        for attr in _SESSION_STATE_ATTRS:
            if hasattr(existing, attr):
                setattr(session, attr, getattr(existing, attr))
        session.cookies.update(existing.cookies)
        for prefix, adapter in existing.adapters.items():
            session.mount(prefix, adapter)
        for event, callbacks in existing.hooks.items():
            if callbacks:
                session.hooks[event] = list(callbacks)

        setattr(client, SDK_SESSION_ATTR, session)
        readback = getattr(client, SDK_SESSION_ATTR, None)

        if not isinstance(readback, _TimeoutSession):
            raise RuntimeError(
                "Refusing to start: the bounded REST session did not read "
                f"back (got {type(readback).__name__}), so broker requests "
                "may still be unbounded (audit F17-5)."
            )
        if readback.request_timeout != timeout:
            raise RuntimeError(
                "Refusing to start: the REST timeout did not read back as "
                f"{timeout!r} (got {readback.request_timeout!r}), so the "
                "transport bound is not the reviewed one (audit F17-5)."
            )

        self._logger.warning(
            "Alpaca REST transport bounded to connect=%.1fs read=%.1fs "
            "(audit F17-5): a stalled broker request now raises instead of "
            "hanging, so it cannot hold a future mutation lease. A timeout "
            "does NOT establish the outcome -- it stays AMBIGUOUS and "
            "reconciliation-required. F17 remains OPEN.",
            timeout[0], timeout[1],
        )

    @staticmethod
    def _http_status(exc: BaseException) -> Optional[int]:
        """
        HTTP status carried by *exc*, or None when it carries none.

        Reads ONLY `APIError.status_code`, which alpaca-py populates from the
        `requests` HTTPError it wraps (`alpaca/common/rest.py` passes
        `http_error` at its single raise site, so the field is reliably
        present for HTTP failures).

        `APIError.code` and `.message` are deliberately NOT consulted: both
        call `json.loads` on the raw response body and raise
        `JSONDecodeError` when the venue returns HTML, an empty body, or a
        proxy error page. Classification must never depend on the body
        parsing.

        Returns None for connection resets, timeouts, DNS and TLS failures
        (raised by `requests`, which alpaca-py does not wrap) and for any
        unrecognised exception -- all of which keep their pre-F15 behaviour.
        """
        try:
            status = getattr(exc, "status_code", None)
        except Exception:
            # status_code is a property; a malformed exception must not
            # break classification.
            return None
        # bool is an int subclass; reject it explicitly.
        if isinstance(status, bool) or not isinstance(status, int):
            return None
        return status

    @staticmethod
    def _retry_after_seconds(exc: BaseException) -> Optional[float]:
        """
        Seconds requested by a `Retry-After` header, when present and usable.

        Returns None -- meaning "fall back to the fixed wait" -- when the
        header is absent, unparseable, negative, or expressed in the
        HTTP-date form, which is not honoured here. Any value is clamped to
        RATE_LIMIT_MAX_WAIT_SECONDS so a malformed header cannot produce an
        unbounded wait.
        """
        try:
            response = getattr(exc, "response", None)
            headers = getattr(response, "headers", None)
            if headers is None:
                return None
            raw = headers.get("Retry-After")
        except Exception:
            return None
        if raw is None:
            return None
        try:
            seconds = float(str(raw).strip())
        except (TypeError, ValueError):
            return None
        if seconds != seconds or seconds in (float("inf"), float("-inf")):
            return None
        if seconds < 0:
            return None
        return min(seconds, RATE_LIMIT_MAX_WAIT_SECONDS)

    def _with_retry(self, fn, *args, **kwargs):
        """
        Call *fn* with exponential back-off on failure.

        THREE CLASSES, AND ONLY THE FIRST IS NEW (audit F15).

        PERMANENT -- a status in PERMANENT_HTTP_STATUSES. The venue rejected
        the request, so it was never applied. The exception is re-raised
        immediately, unchanged and untranslated, after exactly one call.

        RATE LIMITED -- status 429, identified structurally. Honours
        `Retry-After` when usable, otherwise waits
        RATE_LIMIT_FALLBACK_WAIT_SECONDS. Consumes one attempt, as before.

        EVERYTHING ELSE -- 409, every 5xx, connection resets, connect and
        read timeouts, DNS and TLS failures, unrecognised exceptions --
        retries with the pre-existing exponential back-off, UNCHANGED.

        WHAT THIS DOES NOT DO. It does not make retrying a MUTATION safe.
        `_with_retry` wraps order submission, cancellation and liquidation,
        and for those a 5xx or a read timeout may mean the operation already
        succeeded remotely while the response was lost -- repeating it can
        duplicate a broker-side effect. That is audit **F17**, it is
        unresolved, and the classes above are left deliberately untouched so
        it stays visible rather than appearing fixed. Note also that
        alpaca-py retries 429 and 504 in its own REST layer
        (DEFAULT_RETRY_EXCEPTION_CODES), i.e. BELOW this boundary, so a 504
        mutation retry can occur without this method being involved at all.

        NO SLEEP FOLLOWS THE FINAL ATTEMPT. The pre-F15 loop slept after the
        last failed attempt and then exited immediately to re-raise, so the
        delay was unobservable dead latency: ten sleeps of 1..512 s totalled
        1023 s (~17.05 min) where nine totalling 511 s is the whole benefit.

        Args:
            fn: Callable to invoke.
            *args / **kwargs: Forwarded to fn.

        Returns:
            Whatever fn returns.

        Raises:
            The permanent exception immediately, or the last exception once
            all retry attempts are exhausted.
        """
        last_exc: Exception = RuntimeError("No attempts made")
        final_attempt = self._reconnect_attempts - 1

        for attempt in range(self._reconnect_attempts):
            try:
                return fn(*args, **kwargs)
            except Exception as exc:
                last_exc = exc
                status = self._http_status(exc)

                # ---- PERMANENT: fail fast, exactly one call, zero sleep ----
                if status is not None and status in PERMANENT_HTTP_STATUSES:
                    self._logger.warning(
                        "Alpaca call failed permanently (HTTP %d), not "
                        "retrying: %s",
                        status,
                        exc,
                    )
                    # Bare re-raise: same object, same traceback, no
                    # translation, so every caller's existing handling --
                    # including get_position's not-found contract -- is
                    # unchanged.
                    raise

                # ---- RATE LIMITED ----
                if status is not None and status == RATE_LIMIT_HTTP_STATUS:
                    honoured = self._retry_after_seconds(exc)
                    wait = (honoured if honoured is not None
                            else RATE_LIMIT_FALLBACK_WAIT_SECONDS)
                    if attempt >= final_attempt:
                        self._logger.warning(
                            "Rate-limited by Alpaca (attempt %d/%d); no "
                            "attempts remain",
                            attempt + 1,
                            self._reconnect_attempts,
                        )
                        break
                    self._logger.warning(
                        "Rate-limited by Alpaca (attempt %d/%d) — waiting "
                        "%.1fs (%s)",
                        attempt + 1,
                        self._reconnect_attempts,
                        wait,
                        "Retry-After" if honoured is not None else "fallback",
                    )
                    time.sleep(wait)
                    continue

                # ---- TRANSIENT / AMBIGUOUS: unchanged from pre-F15 ----
                delay = self._reconnect_base_delay * (2 ** attempt)
                if attempt >= final_attempt:
                    self._logger.warning(
                        "Alpaca call failed (attempt %d/%d): %s — no "
                        "attempts remain",
                        attempt + 1,
                        self._reconnect_attempts,
                        exc,
                    )
                    break
                self._logger.warning(
                    "Alpaca call failed (attempt %d/%d): %s — retrying in %.1fs",
                    attempt + 1,
                    self._reconnect_attempts,
                    exc,
                    delay,
                )
                time.sleep(delay)

        self._status = ConnectionStatus.DEGRADED
        self._logger.error(
            "All %d retry attempts exhausted. Last error: %s",
            self._reconnect_attempts,
            last_exc,
        )
        raise last_exc

    def _mutate_once(self, fn, *args, **kwargs):
        """
        Call one BROKER MUTATION exactly once. Never retried (audit F17-5).

        WHY MUTATIONS DO NOT GET `_with_retry`. For a read, repeating a failed
        call is free. For a mutation it is the F17 hazard itself: a 409, any
        5xx, a read timeout or a connection reset means the venue MAY ALREADY
        HAVE APPLIED the request, so resending it can duplicate a broker-side
        effect. `_with_retry` did exactly that, up to `reconnect_max_attempts`
        times, for every order submission, cancellation and liquidation in
        this repository.

        NO STATUS IS SAFE TO RETRY HERE, INCLUDING 429. `client_order_id` is a
        CORRELATION identity, not an idempotency key -- F17-2 says so
        explicitly, and Alpaca's duplicate-`client_order_id` semantics are
        undocumented and were deliberately not tested. Nothing in this
        repository makes a resubmission safe, so this helper makes no
        exceptions by status: one attempt, then the original exception.

        THE EXCEPTION IS RE-RAISED UNTRANSLATED, and that is load-bearing
        rather than tidy. F17-3a's future submission boundary must map the
        failure onto PREPARED -> REJECTED (a permanent status: never applied)
        or PREPARED -> AMBIGUOUS (409/5xx/timeout/reset/429: may have been
        applied), and it can only do that from the original status and type.
        A bare `raise` keeps the object and its traceback intact.

        ONE ATTEMPT HERE MEANS ONE REQUEST ONLY BECAUSE THE SDK AGREES.
        alpaca-py runs its own retry loop beneath this module; `SDK_RETRY_CODES`
        is `[]` and `_constrain_sdk_retry_codes` refuses startup if that cannot
        be enforced, so no status is resent below this boundary. Without that,
        this method's guarantee would be false.

        WHAT THIS IS NOT. It is not permission to submit -- that is
        `SubmissionPermitRegistry`'s, and it is not consulted here. It is not
        reconciliation: a failure leaves the outcome genuinely unknown, and
        establishing what happened needs an exact `client_order_id` lookup
        that nothing calls yet. It writes no journal record. It performs no
        rate limiting, exactly as `_with_retry` does not -- callers that
        rate-limit today keep doing so, and those that do not are unchanged.

        Args:
            fn: The bound broker mutation to call.
            *args, **kwargs: Passed through unchanged.

        Returns:
            Whatever *fn* returns.

        Raises:
            Exception: whatever *fn* raised, re-raised unchanged after
                exactly one attempt.
        """
        try:
            return fn(*args, **kwargs)
        except Exception as exc:
            status = self._http_status(exc)
            self._logger.warning(
                "Alpaca MUTATION failed after exactly one attempt (not "
                "retried, audit F17-5): status=%s %s. The outcome is NOT "
                "established -- the venue may or may not have applied it.",
                status if status is not None else "none", exc,
            )
            raise

    def _rate_limit(self) -> None:
        """
        Enforce the per-minute request rate limit with a sliding-window counter.

        If the window is full, blocks until the oldest request ages out.
        """
        now = time.monotonic()

        # Record this request
        self._request_times.append(now)

        # Purge timestamps older than 60 seconds
        cutoff = now - 60.0
        while self._request_times and self._request_times[0] <= cutoff:
            self._request_times.popleft()

        # Block if we've hit the ceiling
        if len(self._request_times) >= self._max_rpm:
            oldest = self._request_times[0]
            wait = 60.0 - (now - oldest)
            if wait > 0:
                self._logger.debug(
                    "Rate limit reached (%d/%d rpm) — sleeping %.2fs",
                    len(self._request_times),
                    self._max_rpm,
                    wait,
                )
                time.sleep(wait)

    # ------------------------------------------------------------------
    # Account
    # ------------------------------------------------------------------

    def get_account(self) -> AccountInfo:
        """
        Fetch current account state from Alpaca.

        Returns:
            AccountInfo dataclass.
        """
        self._rate_limit()
        raw = self._with_retry(self._trading.get_account)

        def _money(field: str) -> float:
            """Missing money data -> 0.0 (zero usable capital), never a crash."""
            value = getattr(raw, field, None)
            if value is None:
                self._logger.warning(
                    "Alpaca account field %s was None; treating as 0.00", field
                )
                return 0.0
            return float(value)

        def _blocked(field: str) -> bool:
            """
            Unknown block state must FAIL CLOSED.

            bool(None) is False, which would silently report an account as
            tradable when the broker never said so. None -> True instead.
            """
            value = getattr(raw, field, None)
            if value is None:
                self._logger.warning(
                    "Alpaca account field %s was None; failing closed (treating "
                    "account as BLOCKED)", field
                )
                return True
            return bool(value)

        # Informational only. This flag is NOT used as trading-safety clearance
        # anywhere in the system; None is represented as False purely because
        # AccountInfo.pattern_day_trader is a bool. It must not be read as a
        # verified "not a pattern day trader" determination.
        pdt_raw = getattr(raw, "pattern_day_trader", None)
        if pdt_raw is None:
            self._logger.warning(
                "Alpaca account field pattern_day_trader was None; recorded as "
                "False (unknown, informational only)"
            )

        dtc_raw = getattr(raw, "daytrade_count", None)

        return AccountInfo(
            equity=_money("equity"),
            cash=_money("cash"),
            buying_power=_money("buying_power"),
            portfolio_value=_money("portfolio_value"),
            daytrade_count=None if dtc_raw is None else int(dtc_raw),
            pattern_day_trader=False if pdt_raw is None else bool(pdt_raw),
            trading_blocked=_blocked("trading_blocked"),
            account_blocked=_blocked("account_blocked"),
            status=str(raw.status),
        )

    def get_available_margin(self, config_max_leverage: float = 1.25) -> float:
        """
        Return the effective buying power, capped by a leverage ceiling.

        Args:
            config_max_leverage: Maximum leverage multiplier (e.g. 1.25 = 125% of equity).

        Returns:
            Usable buying power in USD.
        """
        account = self.get_account()
        return min(account.buying_power, account.equity * config_max_leverage)

    def get_portfolio_value(self) -> float:
        """
        Return total portfolio equity in USD.

        Returns:
            Portfolio value as a float.
        """
        return self.get_account().portfolio_value

    # ------------------------------------------------------------------
    # Positions
    # ------------------------------------------------------------------

    def get_positions(self) -> list[BrokerPosition]:
        """
        Return all open positions.

        Returns:
            List of BrokerPosition dataclasses (empty list if no positions).

        Raises:
            PositionsReadError: (F12 S3) the SDK result is not a list, or a
                row is None / a mapping / a string. Validated BEFORE any
                falsey coercion, so a missing or malformed collection can
                never become a valid empty account. A genuine empty list
                still returns [] and valid rows serialise exactly as before.
        """
        self._rate_limit()
        raw_positions = self._with_retry(self._trading.get_all_positions)

        if not isinstance(raw_positions, list):
            raise PositionsReadError(
                "positions response is %s, not a list"
                % type(raw_positions).__name__)
        for pos in raw_positions:
            if pos is None or isinstance(pos, (str, bytes, dict)):
                raise PositionsReadError(
                    "positions response row is %s, not a position object"
                    % type(pos).__name__)
        if not raw_positions:
            return []

        result: list[BrokerPosition] = []
        for pos in raw_positions:
            # .side is a PositionSide enum in alpaca-py
            side_val = pos.side.value if hasattr(pos.side, "value") else str(pos.side)

            result.append(
                BrokerPosition(
                    symbol=str(pos.symbol),
                    qty=float(pos.qty),
                    side=side_val,
                    market_value=float(pos.market_value),
                    avg_entry_price=float(pos.avg_entry_price),
                    unrealized_pnl=float(pos.unrealized_pl),
                    unrealized_pnl_pct=float(pos.unrealized_plpc),
                    current_price=float(pos.current_price),
                )
            )

        return result

    def get_position(self, symbol: str) -> Optional[BrokerPosition]:
        """
        Return the open position for *symbol*, or None if flat.

        Args:
            symbol: Broker HELD-ASSET identifier (e.g. "SPY", "BTCUSD"),
                never the canonical tradable pair ("BTC/USD").

        Returns:
            BrokerPosition or None.

        Raises:
            InvalidPositionIdentifierError: *symbol* is not a string, is
                empty, or contains "/" (audit F13). Checked before rate
                limiting, retry entry or any SDK call; nothing is sent, and
                None is never returned for it, because None means flat.
        """
        if not isinstance(symbol, str):
            raise InvalidPositionIdentifierError(
                "get_position requires a str held-asset identifier, got %s; "
                "nothing was sent" % type(symbol).__name__)
        if not symbol or "/" in symbol:
            raise InvalidPositionIdentifierError(
                "get_position refuses identifier %r: empty or slash-bearing "
                "identifiers are not held-asset forms (translate to the "
                "held-asset form first); nothing was sent"
                % (symbol,))
        self._rate_limit()
        try:
            pos = self._with_retry(self._trading.get_open_position, symbol)
        except Exception as exc:
            # alpaca-py raises an APIError / 404 when no position exists
            exc_str = str(exc)
            if "404" in exc_str or "position does not exist" in exc_str.lower():
                return None
            raise

        side_val = pos.side.value if hasattr(pos.side, "value") else str(pos.side)

        return BrokerPosition(
            symbol=str(pos.symbol),
            qty=float(pos.qty),
            side=side_val,
            market_value=float(pos.market_value),
            avg_entry_price=float(pos.avg_entry_price),
            unrealized_pnl=float(pos.unrealized_pl),
            unrealized_pnl_pct=float(pos.unrealized_plpc),
            current_price=float(pos.current_price),
        )

    def get_asset_quantity_rules(self, symbol: str) -> dict:
        """
        Return the venue QUANTITY rules for *symbol* (R2-B3c). READ-ONLY.

        One authenticated GET of `/v2/assets/{symbol}`. It places no order,
        cancels nothing and modifies no state.

        Deliberately narrow. It returns the two quantity fields rather than
        the whole `Asset`, so nothing downstream can start depending on
        `tradable`, `marginable`, `price_increment` or the rest through this
        door. Widening it later is a decision someone has to make on
        purpose.

        Values are returned RAW, exactly as the provider sent them --
        including None. Validation belongs to
        `core.quantity_policy.quantity_rules_from_asset`, which is pure and
        testable with a plain dict; a wrapper that both fetched and judged
        would only be exercisable with a network.

        Note the SDK documents neither field: `alpaca.trading.models.Asset`
        declares `min_order_size` and `min_trade_increment` but its
        `Attributes:` docstring omits both. Their meaning here is the plain
        reading of the names, corroborated by observed values, and Alpaca's
        server-side enforcement was not verified.

        Args:
            symbol: Ticker. Crypto uses the slash-bearing form ("BTC/USD").

        Returns:
            {"symbol", "min_order_size", "min_trade_increment"} -- the two
            quantity values unvalidated, possibly None.

        Raises:
            Whatever the provider raises. The caller decides whether an
            unresolvable symbol is fatal; this method does not guess.
        """
        self._rate_limit()
        asset = self._with_retry(self._trading.get_asset, symbol)
        return {
            "symbol": str(getattr(asset, "symbol", symbol) or symbol),
            "min_order_size": getattr(asset, "min_order_size", None),
            "min_trade_increment": getattr(asset, "min_trade_increment", None),
        }

    # ------------------------------------------------------------------
    # Orders
    # ------------------------------------------------------------------

    def get_order_history(
        self,
        start=None,
        end=None,
        limit: int = 100,
    ) -> list[dict]:
        """
        Fetch historical (filled/cancelled/expired) orders.

        STATUS IS REQUESTED EXPLICITLY (audit F16). `GetOrdersRequest` leaves
        `status` as `None` when it is omitted, and the venue then defaults to
        OPEN orders -- the exact opposite of this method's contract, returning
        nothing at all for an account whose orders have all completed.

        `start` and `end` ARE TRANSLATED AT THE SDK BOUNDARY. The request
        model's fields are named `after` and `until`; `start=` and `end=` are
        not fields on it and were silently discarded, which left this method's
        date range inert. The public parameter names are kept and mapped here.

        Args:
            start: Optional datetime or ISO-8601 string for the start of the
                range. Sent as the SDK's `after` field.
            end:   Optional datetime or ISO-8601 string for the end of the
                range. Sent as the SDK's `until` field.
            limit: Maximum number of orders to return (default 100). Results
                are newest-first, so this caps the most recent closed orders;
                it is not a full-history sweep and no pagination is performed
                here.

        Returns:
            List of order dicts.
        """
        self._rate_limit()
        request = GetOrdersRequest(
            status=QueryOrderStatus.CLOSED,
            after=start,
            until=end,
            limit=limit,
        )
        orders = self._with_retry(self._trading.get_orders, filter=request)

        return [self._order_to_dict(o) for o in (orders or [])]

    def get_open_orders(self) -> list[dict]:
        """
        Fetch all currently open (pending) orders.

        Returns:
            List of order dicts.
        """
        self._rate_limit()
        request = GetOrdersRequest(status=QueryOrderStatus.OPEN)
        orders = self._with_retry(self._trading.get_orders, filter=request)

        return [self._order_to_dict(o) for o in (orders or [])]

    #: F12 S3 inventory request (contract v3/v4 section 4.3), fixed.
    COMPLETE_INVENTORY_LIMIT: int = 500

    def get_open_orders_complete(self, *, expected_account_fingerprint: str
                                 ) -> RawOpenOrdersRead:
        """
        F12 S3: provenance-bound RAW open-orders read. READ-ONLY.

        `get_open_orders` is unchanged; this is a separate method.

        PROVENANCE FIRST. Before any request: this client must have resolved
        to PAPER (`is_paper is True`), and the journal fingerprint of its
        VERIFIED account identity (captured by the health check, not supplied
        by the caller) must equal `expected_account_fingerprint` (the journal
        writer's fingerprint, supplied by the caller from journal facts).
        Any mismatch raises InventoryProvenanceError and nothing is read.

        REQUEST: status=open, limit=500, nested=true, direction=desc, sent via
        the SDK's own raw GET with the same params dict `get_orders` builds,
        so venue field presence and string numerics are preserved (the typed
        model would default `order_class`).

        NOT A COMPLETENESS CLAIM. The result carries its count; it never
        states that the listing is complete. Fewer than 500 rows -- including
        zero -- is not evidence that every open order was enumerated.

        TRANSPORT RETRY. The single idempotent GET runs under `_with_retry`
        like every other read here: transient failures are retried within
        the configured attempt bound, a permanent status fails fast, and an
        exhausted read propagates. This is transport recovery for ONE logical
        read. It is distinct from the snapshot bracket's single re-read,
        which compares two SUCCESSFUL observations and never recovers a
        failed request.

        JOURNAL BOUNDARY. The fingerprint comes from the standard-library
        leaf `core.journal_identity` (the one derivation the journal itself
        delegates to), so this broker-facing module never reaches the
        journal writer, record or order-intent layers. The verified identity
        is the one cached by the health check; no broker lookup is made.

        Raises:
            InventoryProvenanceError: mode or account mismatch (no read).
            InventoryReadError: the response is not a list of JSON objects.
            Exceptions from the SDK/transport propagate unchanged.
        """
        from core.journal_identity import JournalMode, fingerprint_digest

        if type(expected_account_fingerprint) is not str \
                or not expected_account_fingerprint.strip():
            raise InventoryProvenanceError(
                "expected account fingerprint is missing; refusing to read")
        if self.is_paper is not True:
            raise InventoryProvenanceError(
                "client is not resolved to PAPER; refusing to read")
        account_id = self.account_identity()
        if type(account_id) is not str or not account_id.strip() \
                or fingerprint_digest(JournalMode.PAPER, account_id) \
                != expected_account_fingerprint:
            raise InventoryProvenanceError(
                "verified account does not match the expected fingerprint; "
                "refusing to read")

        request = GetOrdersRequest(
            status=QueryOrderStatus.OPEN,
            limit=self.COMPLETE_INVENTORY_LIMIT,
            nested=True,
            direction=Sort.DESC,
        )
        params = request.to_request_fields()
        self._rate_limit()
        raw = self._with_retry(self._trading.get, "/orders", params)
        if not isinstance(raw, list) or not all(isinstance(o, dict) for o in raw):
            raise InventoryReadError(
                "open-orders response is not a list of JSON objects")
        query = tuple(sorted(
            (k, getattr(v, "value", v)) for k, v in params.items()))
        return RawOpenOrdersRead(orders=tuple(dict(o) for o in raw),
                                 query=query, count=len(raw))

    @staticmethod
    def _broker_error_code(exc: BaseException) -> Optional[int]:
        """
        Alpaca's numeric error code carried by *exc*, or None.

        DEFENSIVE BY CONSTRUCTION, because `APIError.code` is a property
        that runs `json.loads` on the raw response body and raises
        `JSONDecodeError` when the venue returns HTML, an empty body or a
        proxy error page. `_http_status` refuses to consult it for that
        reason; this helper exists because F17-3a's absence evidence
        requires the code, and the only safe way to want it is to treat
        every failure to obtain it as "no code".

        Returns None for a missing, unparseable or non-integer code. A
        caller must therefore never read None as "the code did not match" --
        it means the code was not established.
        """
        try:
            code = exc.code          # noqa: B009 -- property, may raise
        except Exception:
            return None
        return code if isinstance(code, int) else None

    def lookup_order_by_client_order_id(
        self, client_order_id: str,
    ) -> OrderLookupResult:
        """
        Look one order up by its EXACT `client_order_id` (audit F17-5).

        READ-ONLY. One HTTP GET against
        `/orders:by_client_order_id`; nothing here submits, replaces,
        cancels or liquidates anything, and no journal record is written.

        WHY THIS EXISTS. F17-3a's `TRANSITION_EVIDENCE` founds every
        reconciliation transition on a lookup for one exact
        `client_order_id` -- not on an order-history sweep. After an
        AMBIGUOUS submission outcome the broker order id is unknown by
        definition, so `get_order_by_id` cannot help and this is the only
        handle that can.

        THE IDENTIFIER PASSES THROUGH VERBATIM. No normalising, trimming,
        case-folding or truncation: F17-2's `encode_client_order_id` output
        is the identity the order was submitted under, and any
        transformation here would look up a different order.

        ABSENCE IS NARROW ON PURPOSE -- see `OrderLookupOutcome` and
        `ORDER_NOT_FOUND_BROKER_CODE`. Only HTTP 404 carrying Alpaca code
        40410000 returns ABSENT. Everything else that failed is
        INCONCLUSIVE or PERMANENT_FAILURE, because a reconciler that reads
        "could not determine" as "no order exists" would authorise exactly
        the duplicate submission F17 exists to prevent.

        RETRY BEHAVIOUR IS INHERITED, NOT CHANGED. The call goes through
        `_with_retry`, so F15's classification applies unmodified: 404 is in
        `PERMANENT_HTTP_STATUSES` and fails fast after exactly one call,
        while 5xx, timeouts and resets retry to exhaustion and 429 keeps its
        bounded rate-limit handling. An exhausted retry is INCONCLUSIVE, and
        nothing in this method alters a retry constant.

        Args:
            client_order_id: The exact identity the order was submitted
                under, e.g. an `encode_client_order_id` output.

        Returns:
            OrderLookupResult: the observation. Evidence only -- it carries
            no permission and writes no journal transition.

        Raises:
            ValueError: *client_order_id* is not a non-empty string. A
                programming error, refused before any request is made.
            OrderLookupIdentityError: the venue returned an order whose
                `client_order_id` is not the one asked for.
        """
        if not isinstance(client_order_id, str) or not client_order_id:
            raise ValueError(
                f"client_order_id must be a non-empty string, got "
                f"{client_order_id!r}."
            )

        self._rate_limit()
        try:
            order = self._with_retry(
                self._trading.get_order_by_client_id, client_order_id)
        except Exception as exc:
            status = self._http_status(exc)
            code = self._broker_error_code(exc)
            if status == 404:
                # THE ONE ABSENCE SITE. Both facts are required, and the
                # code is read through the defensive helper, so a malformed
                # body degrades to INCONCLUSIVE rather than to absence.
                outcome = (
                    OrderLookupOutcome.ABSENT
                    if code == ORDER_NOT_FOUND_BROKER_CODE
                    else OrderLookupOutcome.INCONCLUSIVE
                )
            elif status in PERMANENT_HTTP_STATUSES:
                # 400/401/403/422 -- the lookup cannot succeed as issued and
                # says nothing about whether the order exists.
                outcome = OrderLookupOutcome.PERMANENT_FAILURE
            else:
                # 5xx, 429 after its bounded handling, and every status-less
                # transport failure: reset, timeout, DNS, TLS.
                outcome = OrderLookupOutcome.INCONCLUSIVE
            return OrderLookupResult(
                outcome=outcome,
                client_order_id=client_order_id,
                order=None,
                http_status=status,
                broker_code=code,
                exception_type=type(exc).__name__,
            )

        returned = getattr(order, "client_order_id", None)
        if returned != client_order_id:
            raise OrderLookupIdentityError(
                f"lookup for client_order_id {client_order_id!r} returned an "
                f"order carrying {returned!r}. Refusing: an exact-identity "
                f"lookup that answers about a different order establishes "
                f"nothing about the one asked for."
            )

        return OrderLookupResult(
            outcome=OrderLookupOutcome.FOUND,
            client_order_id=client_order_id,
            order=self._order_to_dict(order),
            http_status=None,
            broker_code=None,
            exception_type=None,
        )

    def lookup_order_evidence_by_client_order_id(
        self, client_order_id: str,
    ) -> OrderEvidenceResult:
        """
        Look one order up by its EXACT `client_order_id`, keeping the lineage
        and raw-fill facts (F17 S1 Stage 1, ADDITIVE, READ-ONLY).

        THE SAME READ AS `lookup_order_by_client_order_id`, and deliberately
        a separate method so that one stays byte-unchanged: the same argument
        check, `_rate_limit()`, the same `_with_retry` call, the same failure
        classification (ABSENT only for HTTP 404 with
        `ORDER_NOT_FOUND_BROKER_CODE`; PERMANENT_FAILURE for the permanent
        statuses; otherwise INCONCLUSIVE) and the same identity check. A test
        pins the two classifications equal. Nothing is submitted, replaced,
        cancelled or liquidated, and no journal record is written.

        Returns:
            OrderEvidenceResult: the observation, with the shaped order plus
            `filled_qty_present`, `order_class`, `replaces`, `replaced_by`
            and `legs_present` on FOUND.

        Raises:
            ValueError: *client_order_id* is not a non-empty string.
            OrderLookupIdentityError: the venue returned an order whose
                `client_order_id` is not the one asked for.
        """
        if not isinstance(client_order_id, str) or not client_order_id:
            raise ValueError(
                f"client_order_id must be a non-empty string, got "
                f"{client_order_id!r}."
            )

        self._rate_limit()
        try:
            order = self._with_retry(
                self._trading.get_order_by_client_id, client_order_id)
        except Exception as exc:
            status = self._http_status(exc)
            code = self._broker_error_code(exc)
            if status == 404:
                outcome = (
                    OrderLookupOutcome.ABSENT
                    if code == ORDER_NOT_FOUND_BROKER_CODE
                    else OrderLookupOutcome.INCONCLUSIVE
                )
            elif status in PERMANENT_HTTP_STATUSES:
                outcome = OrderLookupOutcome.PERMANENT_FAILURE
            else:
                outcome = OrderLookupOutcome.INCONCLUSIVE
            return OrderEvidenceResult(
                outcome=outcome,
                client_order_id=client_order_id,
                http_status=status,
                broker_code=code,
                exception_type=type(exc).__name__,
            )

        returned = getattr(order, "client_order_id", None)
        if returned != client_order_id:
            raise OrderLookupIdentityError(
                f"lookup for client_order_id {client_order_id!r} returned an "
                f"order carrying {returned!r}. Refusing: an exact-identity "
                f"lookup that answers about a different order establishes "
                f"nothing about the one asked for."
            )

        def _text_or_none(value):
            if value is None:
                return None
            raw = getattr(value, "value", value)
            return str(raw)

        legs = getattr(order, "legs", None)
        return OrderEvidenceResult(
            outcome=OrderLookupOutcome.FOUND,
            client_order_id=client_order_id,
            order=self._order_to_dict(order),
            filled_qty_present=getattr(order, "filled_qty", None) is not None,
            order_class=_text_or_none(getattr(order, "order_class", None)),
            replaces=_text_or_none(getattr(order, "replaces", None)),
            replaced_by=_text_or_none(getattr(order, "replaced_by", None)),
            legs_present=bool(legs),
        )

    @staticmethod
    def _require_broker_order_id(order_id: object) -> str:
        """
        Canonical uuid text for *order_id*, or `ValueError` before any call.

        WHY UUID AT ALL, RATHER THAN "any non-empty string". alpaca-py's
        `validate_uuid_id_param` upcasts a `str` to `UUID` and raises
        otherwise, so an Alpaca order id IS a uuid and a non-uuid could
        never have addressed an order. Refusing here rather than at the SDK
        keeps the refusal local, deterministic and network-free.

        EXACTLY TWO ACCEPTED TYPES. A `uuid.UUID`, or a `str` whose type is
        EXACTLY `str`. A subclass is refused deliberately: this value is the
        intended durable identity of a future cancellation record, and a
        subclass may override `__eq__`, `__hash__` or `__str__`, so the
        thing compared during reconciliation need not be the thing recorded.
        The same reasoning rejects `bytes` and any object with a `__str__` --
        calling `str()` on an arbitrary object is how a `MagicMock` becomes
        an order id.

        `bool` IS REJECTED BEFORE `int`, because `bool` is an `int` subclass
        and `True` would otherwise reach the uuid parser as an integer.

        CANONICAL, NOT VERBATIM -- and this is the one place this primitive
        deliberately diverges from `lookup_order_by_client_order_id`. That
        identifier is an opaque encoded token whose every character is
        meaningful, so it passes through untouched. A uuid has ONE canonical
        spelling and several legal renderings: upper case, mixed case,
        braces, a `urn:uuid:` prefix. Returning the caller's spelling would
        let two textual forms of one order become two logical identities the
        moment this value is journaled, so the canonical form is what is
        sent AND what is reported.

        Args:
            order_id: the broker order id, as `uuid.UUID` or canonical-ish
                uuid `str`.

        Returns:
            str: the canonical lower-case uuid text.

        Raises:
            ValueError: the identifier is not one of the two accepted
                forms, or is not a uuid. Raised before any broker contact.
        """
        if isinstance(order_id, uuid.UUID):
            return str(order_id)
        if isinstance(order_id, bool) or not type(order_id) is str:
            raise ValueError(
                f"broker_order_id must be a uuid.UUID or an exact str, got "
                f"{type(order_id).__name__}. Coercing an arbitrary object "
                f"would let anything with a __str__ address an order."
            )
        try:
            parsed = uuid.UUID(order_id)
        except Exception:
            raise ValueError(
                f"broker_order_id {order_id!r} is not a valid uuid. A "
                f"truncated or malformed id would address a different "
                f"order, or none."
            ) from None
        return str(parsed)

    def lookup_order_by_broker_order_id(
        self, order_id: object,
    ) -> BrokerOrderLookupResult:
        """
        Look one order up by its EXACT BROKER ORDER ID (audit F17).

        READ-ONLY, AND STRUCTURALLY SO. One HTTP GET against
        `/orders/{order_id}` through `_with_retry`. Nothing here submits,
        replaces, cancels or liquidates anything; `_mutate_once` is not
        reachable from this method, no journal record is written, no lease
        is taken and mutation authority is neither read nor changed.

        WHY THIS EXISTS, AND WHAT IT IS FOR. The reconciliation-cancel
        design found that the only question a cancellation can be resolved
        by is "what is the current status of broker order Y?" -- a cancel
        request carries no client-supplied identifier, so after an ambiguous
        `DELETE` there is nothing this process generated left to ask about.
        `lookup_order_by_client_order_id` answers the opposite question and
        cannot help. The existing in-executor reader, `_read_order`,
        collapses a 404, a 5xx and a timeout into a single `None`, which is
        safe for its own caller and useless as reconciliation evidence:
        "the order is gone" and "I could not tell" must not be one value.

        THIS PRIMITIVE IS UNWIRED. Nothing in production calls it in this
        slice, deliberately -- `_reconcile_for_retry` is untouched and the
        cancellation path remains unprotected. Landing the evidence source
        before anything depends on it is the same sequencing the submission
        boundary used.

        ABSENCE IS NARROW, AND THE NARROWNESS IS THE POINT. Only HTTP 404
        carrying `ORDER_NOT_FOUND_BROKER_CODE` returns ABSENT. A bare 404, a
        404 with another code, a 404 whose body will not parse: all
        INCONCLUSIVE. The evidentiary status of that rule is worth stating
        exactly, because it differs between the two lookups. The constant
        and the conjunction are the repository's REVIEWED absence contract
        for an order at the venue, established by the F17 paper probe
        against the by-client-order-id endpoint, and the same code is
        observed for a missing POSITION as well (the probe recorded in
        `docs/ARCHITECTURE.md`), so it is Alpaca's generic resource-absence
        code rather than one endpoint's. It has NOT been probed against `/orders/{id}` in this
        repository. Reusing it is nonetheless the conservative choice and
        not an invention: if that endpoint were ever to answer with a
        different code, this method degrades to INCONCLUSIVE, which is the
        safe direction. It cannot manufacture a false ABSENT. The opposite
        error -- reporting INCONCLUSIVE where the venue did say "absent" --
        costs a reconciliation that must be retried, never a wrong mutation.
        A probe should confirm the code before any consumer ACTS on ABSENT.

        AN ANSWER ABOUT A DIFFERENT ORDER IS NOT AN ANSWER. If the venue
        returns an order whose id is not the one asked for, or one whose id
        cannot be read at all, the result is INCONCLUSIVE with a fixed
        `detail` token. This is deliberately softer than the sibling
        lookup's `OrderLookupIdentityError`: that one is reconciling an
        identity this process minted and a mismatch there can only be a
        broken contract, whereas here the id is the venue's own and the
        conservative reading is simply that nothing was established. No
        caller can mistake INCONCLUSIVE for data.

        RETRY IS THE ORDINARY READ POLICY, INHERITED UNCHANGED. `_with_retry`
        applies: 404 -- and every other status in `PERMANENT_HTTP_STATUSES`
        -- fails fast after exactly ONE call and zero sleep, so definitive
        absence is never re-read in the hope of a different answer; 429
        keeps its bounded rate-limit handling; 5xx, resets and timeouts
        retry with exponential back-off to `reconnect_max_attempts`. That is
        safe here in a way it is not for a mutation: repeating a GET cannot
        create exposure. The SDK's own retry loop is separately constrained
        to `SDK_RETRY_CODES` (empty), so there is exactly ONE retry layer.

        NOT PERMISSION. No outcome authorises a retry, a cancel or any
        mutation. FOUND does not mean the order is live, ABSENT does not
        mean it was cancelled or that resubmission is safe, and
        PERMANENT_FAILURE says nothing about whether the order exists.
        Deciding what an observation MEANS belongs to the cancellation
        reconciliation that does not exist yet.

        Args:
            order_id: the broker order id, as `uuid.UUID` or exact uuid
                `str`. Canonicalised before use.

        Returns:
            BrokerOrderLookupResult: the observation, carrying the canonical
            id it was issued for.

        Raises:
            ValueError: *order_id* is not an acceptable uuid. A programming
                error, refused before any request is made.
        """
        canonical = self._require_broker_order_id(order_id)

        self._rate_limit()
        try:
            order = self._with_retry(
                self._trading.get_order_by_id, canonical)
        except Exception as exc:
            status = self._http_status(exc)
            code = self._broker_error_code(exc)
            if status == 404:
                # THE ONE ABSENCE SITE. Both facts are required, and the
                # code is read through the defensive helper, so a malformed
                # body degrades to INCONCLUSIVE rather than to absence.
                outcome = (
                    OrderLookupOutcome.ABSENT
                    if code == ORDER_NOT_FOUND_BROKER_CODE
                    else OrderLookupOutcome.INCONCLUSIVE
                )
            elif status in PERMANENT_HTTP_STATUSES:
                # 400/401/403/422 -- the lookup cannot succeed as issued and
                # says nothing about whether the order exists.
                outcome = OrderLookupOutcome.PERMANENT_FAILURE
            else:
                # 5xx, 429 after its bounded handling, and every status-less
                # transport failure: reset, timeout, DNS, TLS.
                outcome = OrderLookupOutcome.INCONCLUSIVE
            return BrokerOrderLookupResult(
                outcome=outcome,
                broker_order_id=canonical,
                order=None,
                http_status=status,
                broker_code=code,
                exception_type=type(exc).__name__,
            )

        # THE RETURNED ID IS READ DEFENSIVELY AND BEFORE SHAPING. An order
        # whose `id` is missing or unparseable cannot be matched, and
        # `_order_to_dict` would raise on it -- so the check happens on the
        # raw object, not on the dict.
        returned = getattr(order, "id", None)
        # DELIBERATELY `isinstance`, NOT the exact-type rule used for the
        # CALLER's id. That rule exists because a caller-supplied identity is
        # ADOPTED -- it is what gets sent and, later, journaled. This one is
        # only ever COMPARED and then discarded, and alpaca-py types
        # `Order.id` as a `UUID`, so refusing a subclass here would reject
        # the venue's own rendering for no safety gain.
        if isinstance(returned, uuid.UUID):
            returned_canonical = str(returned)
        elif isinstance(returned, str):
            try:
                returned_canonical = str(uuid.UUID(returned))
            except Exception:
                returned_canonical = None
        else:
            returned_canonical = None

        if returned_canonical is None:
            return BrokerOrderLookupResult(
                outcome=OrderLookupOutcome.INCONCLUSIVE,
                broker_order_id=canonical,
                order=None,
                detail="returned order carried no readable id",
            )

        if returned_canonical != canonical:
            return BrokerOrderLookupResult(
                outcome=OrderLookupOutcome.INCONCLUSIVE,
                broker_order_id=canonical,
                order=None,
                detail="returned order id did not match the id requested",
            )

        return BrokerOrderLookupResult(
            outcome=OrderLookupOutcome.FOUND,
            broker_order_id=canonical,
            order=self._order_to_dict(order),
        )

    def cancel_all_orders(self) -> int:
        """
        Cancel all open orders.

        Returns:
            Number of orders cancelled (best-effort count from response).
        """
        self._rate_limit()
        response = self._mutate_once(self._trading.cancel_orders)
        # cancel_orders returns a list of CancelOrderResponse objects
        if response is None:
            return 0
        return len(response)

    def cancel_order(self, order_id: str) -> None:
        """
        Cancel a single order by its ID.

        Args:
            order_id: Alpaca order UUID string.
        """
        self._rate_limit()
        self._mutate_once(self._trading.cancel_order_by_id, order_id)

    # ------------------------------------------------------------------
    # Liquidation
    # ------------------------------------------------------------------

    def liquidate_all(self) -> "tuple[ClosePositionResult, ...]":
        """
        Close all open positions at market price: ONE bulk DELETE attempt.

        `DELETE /v2/positions?cancel_orders=true` through `_mutate_once`, so
        at most one broker attempt with no retry at any layer. The venue
        cancels open orders first and then closes each position; its 207
        multi-status answer is one `ClosePositionResponse` per position.

        THE RESPONSE IS PARSED, NEVER CONVERTED AS AN ORDER. The previous
        body passed each `ClosePositionResponse` to `_order_to_dict`, which
        reads `order.id` -- an attribute that model does not have -- so every
        non-empty liquidation raised AFTER the DELETE had been sent. See
        `parse_close_all_response` for the per-entry rules.

        Returns:
            One `ClosePositionResult` per response entry. An EMPTY tuple is a
            valid answer and says nothing about whether the account is flat.

        Raises:
            LiquidationResponseError: the SDK could not validate the answer,
                or it was not a list. RAISED AFTER THE REQUEST WAS SENT: the
                broker may already have acted.
            Whatever `_mutate_once` raises, untranslated.
        """
        self._rate_limit()
        try:
            response = self._mutate_once(
                self._trading.close_all_positions, cancel_orders=True
            )
        except _SDKValidationError as exc:
            raise LiquidationResponseError(
                "the bulk close-all answer failed SDK validation after the "
                "request was sent; the broker may already have acted"
            ) from exc
        return parse_close_all_response(response)

    # ------------------------------------------------------------------
    # Market data
    # ------------------------------------------------------------------

    def get_latest_quote(self, symbol: str) -> dict:
        """
        Return the latest STOCK quote for *symbol* from the configured feed.

        Not an NBBO quote: no feed is selected here, so the response is
        whichever equity feed the account's market-data entitlement defaults
        to (single-venue IEX on a basic plan, consolidated SIP on a paid one).
        Wording corrected in R2-B0 -- the previous "NBBO" claim was not
        guaranteed by the code.

        Stock only, and unused. `MarketData.get_latest_quote` is the quote
        entry point the R2-B program builds on: it handles crypto as well,
        normalises the provider timestamp, and returns the `Quote` model
        instead of a bare dict. This method is left in place rather than
        removed, since deleting it is not a safety change, but nothing should
        be built on it.

        Args:
            symbol: Ticker symbol (e.g. "SPY").

        Returns:
            Dict with keys: ask_price, bid_price, ask_size, bid_size, timestamp.
        """
        self._rate_limit()
        request = StockLatestQuoteRequest(symbol_or_symbols=symbol)
        response = self._with_retry(self._data.get_stock_latest_quote, request)

        # response is a dict keyed by symbol
        quote = response[symbol]

        return {
            "ask_price": float(quote.ask_price),
            "bid_price": float(quote.bid_price),
            "ask_size": float(quote.ask_size),
            "bid_size": float(quote.bid_size),
            "timestamp": quote.timestamp,
        }

    # ------------------------------------------------------------------
    # Clock / market hours
    # ------------------------------------------------------------------

    def is_market_open(self) -> bool:
        """
        Return True if the US equity market is currently in session.

        Returns:
            bool
        """
        self._rate_limit()
        clock = self._with_retry(self._trading.get_clock)
        return bool(clock.is_open)

    def get_clock(self) -> dict:
        """
        Return market clock details.

        Returns:
            Dict with keys: is_open, next_open, next_close, timestamp.
        """
        self._rate_limit()
        clock = self._with_retry(self._trading.get_clock)

        return {
            "is_open": bool(clock.is_open),
            "next_open": clock.next_open,
            "next_close": clock.next_close,
            "timestamp": clock.timestamp,
        }

    # ------------------------------------------------------------------
    # Connection status
    # ------------------------------------------------------------------

    def get_connection_status(self) -> ConnectionStatus:
        """
        Return the current connection status enum value.

        Returns:
            ConnectionStatus
        """
        return self._status

    def ping(self) -> bool:
        """
        Lightweight connectivity check.  Updates internal status.

        Returns:
            True if Alpaca is reachable, False otherwise.
        """
        try:
            self._rate_limit()
            self._with_retry(self._trading.get_clock)
            self._status = ConnectionStatus.CONNECTED
            return True
        except Exception as exc:
            self._logger.warning("Ping failed: %s", exc)
            self._status = ConnectionStatus.DISCONNECTED
            return False

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _order_to_dict(order) -> dict:
        """
        Convert an alpaca-py Order object to a plain dict.

        Handles both Order objects and plain dicts returned by some endpoints.
        """
        if isinstance(order, dict):
            return order

        def _safe(val):
            """Return .value for enums, otherwise the raw value."""
            if hasattr(val, "value"):
                return val.value
            return val

        return {
            "id": str(order.id),
            "client_order_id": str(order.client_order_id),
            "symbol": str(order.symbol),
            "side": _safe(order.side),
            "type": _safe(order.order_type) if hasattr(order, "order_type") else _safe(getattr(order, "type", None)),
            "qty": float(order.qty) if order.qty is not None else None,
            "filled_qty": float(order.filled_qty) if order.filled_qty is not None else 0.0,
            "filled_avg_price": float(order.filled_avg_price) if order.filled_avg_price is not None else None,
            "limit_price": float(order.limit_price) if order.limit_price is not None else None,
            "stop_price": float(order.stop_price) if order.stop_price is not None else None,
            "status": _safe(order.status),
            "time_in_force": _safe(order.time_in_force),
            "submitted_at": order.submitted_at,
            "filled_at": getattr(order, "filled_at", None),
            "created_at": getattr(order, "created_at", None),
            "updated_at": getattr(order, "updated_at", None),
        }
