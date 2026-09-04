"""
tests/test_paper_trading.py

Alpaca paper trading integration tests.
ALL tests skipped unless ALPACA_API_KEY + ALPACA_SECRET_KEY in .env.
Run with: pytest tests/test_paper_trading.py -m paper -v
"""
import pytest
import os
from dotenv import load_dotenv

load_dotenv()

pytestmark = pytest.mark.paper

HAS_CREDS = bool(os.getenv("ALPACA_API_KEY")) and bool(os.getenv("ALPACA_SECRET_KEY"))

if not HAS_CREDS:
    pytest.skip(
        "Alpaca credentials not found in .env — skipping paper trading tests",
        allow_module_level=True,
    )


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def paper_config():
    """Minimal config for paper trading integration tests."""
    return {
        "broker": {
            "paper_trading": True,
            "symbols": ["SPY"],
            "timeframe": "1Day",
            "limit_order_offset_pct": 0.001,
            "order_timeout_seconds": 60,
            "default_rr_ratio": 2.0,
            "max_requests_per_minute": 100,
            "reconnect_max_attempts": 3,
            "reconnect_base_delay_seconds": 1,
            "retry_as_market": False,
            "websocket_timeout_seconds": 30,
        },
        "monitoring": {
            "log_dir": "/tmp/paper_test_logs/",
            "log_max_bytes": 1_048_576,
            "log_backup_count": 3,
            "alert_console": False,
            "alert_email_enabled": False,
            "alert_webhook_enabled": False,
            "dashboard_refresh_seconds": 60,
            "alert_rate_limit_minutes": 1,
        },
    }


@pytest.fixture(scope="module")
def paper_client(paper_config):
    """Real AlpacaClient connected to the paper trading environment."""
    from core.alpaca_client import AlpacaClient
    return AlpacaClient(paper_config)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

@pytest.mark.paper
def test_paper_account_accessible(paper_client):
    """Account must be reachable with positive equity and not blocked."""
    account = paper_client.get_account()

    assert account.equity > 0, "Paper account equity should be positive"
    assert not account.trading_blocked, "Paper account trading should not be blocked"
    assert not account.account_blocked, "Paper account should not be account-blocked"


@pytest.mark.paper
def test_paper_market_status(paper_client):
    """get_clock() returns a dict with is_open; is_market_open() returns a bool."""
    clock = paper_client.get_clock()

    assert "is_open" in clock, "Clock dict must contain 'is_open' key"
    assert isinstance(paper_client.is_market_open(), bool), (
        "is_market_open() must return a bool"
    )


@pytest.mark.paper
def test_paper_rate_limit_not_exceeded(paper_client):
    """Five back-to-back get_clock() calls must not raise — rate limiter handles it."""
    for i in range(5):
        clock = paper_client.get_clock()
        assert "is_open" in clock, f"Call {i + 1}: clock dict missing 'is_open'"


@pytest.mark.paper
def test_paper_get_positions(paper_client):
    """get_positions() must return a list (possibly empty)."""
    positions = paper_client.get_positions()
    assert isinstance(positions, list), "get_positions() must return a list"


@pytest.mark.paper
def test_paper_get_open_orders(paper_client):
    """get_open_orders() must return a list (possibly empty)."""
    orders = paper_client.get_open_orders()
    assert isinstance(orders, list), "get_open_orders() must return a list"


@pytest.mark.paper
def test_paper_cancel_all_orders_clean(paper_client):
    """
    After cancel_all_orders() the open order list should be empty.

    Skips if there are pre-existing orders from another live session that
    we should not disturb.
    """
    existing = paper_client.get_open_orders()
    if existing:
        pytest.skip(
            f"Found {len(existing)} pre-existing open order(s) from another session "
            "— skipping cancel test to avoid disturbing that session."
        )

    paper_client.cancel_all_orders()
    orders = paper_client.get_open_orders()
    assert len(orders) == 0, (
        f"Expected 0 open orders after cancel_all_orders(), got {len(orders)}"
    )
