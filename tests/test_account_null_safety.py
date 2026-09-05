"""
tests/test_account_null_safety.py

AlpacaClient.get_account() must survive a broker response whose fields are
None. alpaca-py declares 8 of the 9 fields AccountInfo consumes as
Optional[...] = None, so None is a valid response, not an anomaly.

Safety contract under test:
  * money fields   -> 0.0   (fail toward zero usable capital)
  * block flags    -> True  (fail CLOSED; bool(None) would be False)
  * daytrade_count -> None  (unknown, never fabricated as 0)

No network. No Alpaca connection. No credentials required.
"""
from unittest.mock import MagicMock

import pytest

from core.alpaca_client import AlpacaClient, AccountInfo


def _client(raw):
    """A real AlpacaClient with only the plumbing get_account() needs."""
    client = object.__new__(AlpacaClient)
    trading = MagicMock()
    trading.get_account.return_value = raw
    client._trading = trading
    client._logger = MagicMock()
    client._rate_limit = lambda: None
    client._with_retry = lambda fn, *a, **kw: fn(*a, **kw)
    return client


def _raw(**overrides):
    """A well-formed account object; override individual fields per test."""
    raw = MagicMock()
    raw.equity = "100000"
    raw.cash = "90000"
    raw.buying_power = "100000"
    raw.portfolio_value = "100000"
    raw.daytrade_count = 3
    raw.pattern_day_trader = False
    raw.trading_blocked = False
    raw.account_blocked = False
    raw.status = "ACTIVE"
    for key, value in overrides.items():
        setattr(raw, key, value)
    return raw


class TestDaytradeCountNullable:

    def test_none_daytrade_count_does_not_raise(self):
        """The reported production failure: int(None) raised TypeError."""
        account = _client(_raw(daytrade_count=None)).get_account()
        assert isinstance(account, AccountInfo)

    def test_none_daytrade_count_stays_none(self):
        """None must NOT be fabricated as 0 — that is a false 'no day trades'."""
        assert _client(_raw(daytrade_count=None)).get_account().daytrade_count is None

    def test_real_daytrade_count_preserved(self):
        assert _client(_raw(daytrade_count=3)).get_account().daytrade_count == 3

    def test_zero_is_distinguishable_from_none(self):
        assert _client(_raw(daytrade_count=0)).get_account().daytrade_count == 0


class TestBlockFlagsFailClosed:

    @pytest.mark.parametrize("field", ["trading_blocked", "account_blocked"])
    def test_none_block_flag_fails_closed(self, field):
        """Unknown block state must read as BLOCKED, never as clear-to-trade."""
        account = _client(_raw(**{field: None})).get_account()
        assert getattr(account, field) is True, (
            f"{field}=None must fail CLOSED (True). bool(None) would give False "
            f"and silently permit trading on an account the broker never cleared."
        )

    @pytest.mark.parametrize("field", ["trading_blocked", "account_blocked"])
    def test_none_block_flag_warns(self, field):
        client = _client(_raw(**{field: None}))
        client.get_account()
        assert client._logger.warning.called, f"{field}=None must be visible in logs"

    @pytest.mark.parametrize("field", ["trading_blocked", "account_blocked"])
    def test_real_block_values_preserved(self, field):
        assert getattr(_client(_raw(**{field: True})).get_account(), field) is True
        assert getattr(_client(_raw(**{field: False})).get_account(), field) is False


class TestMoneyFieldsFailToZero:

    MONEY = ["equity", "cash", "buying_power", "portfolio_value"]

    @pytest.mark.parametrize("field", MONEY)
    def test_none_money_field_becomes_zero(self, field):
        account = _client(_raw(**{field: None})).get_account()
        assert getattr(account, field) == 0.0

    @pytest.mark.parametrize("field", MONEY)
    def test_none_money_field_does_not_inflate_capital(self, field):
        """Zero usable capital is the safe direction; never a fabricated balance."""
        assert getattr(_client(_raw(**{field: None})).get_account(), field) <= 0.0

    def test_normal_money_values_unchanged(self):
        account = _client(_raw()).get_account()
        assert account.equity == 100000.0
        assert account.cash == 90000.0
        assert account.buying_power == 100000.0
        assert account.portfolio_value == 100000.0


class TestPatternDayTraderRepresentation:

    def test_none_pdt_recorded_as_false(self):
        """
        Informational only. AccountInfo.pattern_day_trader is a bool, so an
        unknown value is recorded as False. This is NOT a verified 'not a PDT'
        determination and is not used as trading-safety clearance anywhere.
        """
        assert _client(_raw(pattern_day_trader=None)).get_account().pattern_day_trader is False

    def test_real_pdt_preserved(self):
        assert _client(_raw(pattern_day_trader=True)).get_account().pattern_day_trader is True


class TestFullyNullResponse:

    def test_all_nullable_fields_none_at_once(self):
        """Worst case: every Optional field None. Must not raise; must fail closed."""
        raw = _raw(
            equity=None, cash=None, buying_power=None, portfolio_value=None,
            daytrade_count=None, pattern_day_trader=None,
            trading_blocked=None, account_blocked=None,
        )
        account = _client(raw).get_account()

        assert account.equity == 0.0
        assert account.cash == 0.0
        assert account.buying_power == 0.0
        assert account.portfolio_value == 0.0
        assert account.daytrade_count is None
        assert account.pattern_day_trader is False
        assert account.trading_blocked is True
        assert account.account_blocked is True
        assert account.status == "ACTIVE"

    def test_healthy_response_is_untouched(self):
        """Regression guard: the fix must not alter normal responses."""
        account = _client(_raw()).get_account()
        assert (account.equity, account.daytrade_count) == (100000.0, 3)
        assert account.trading_blocked is False
        assert account.account_blocked is False
        assert account.status == "ACTIVE"
