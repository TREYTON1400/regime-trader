"""
monitoring.py
Unified monitoring module.
Re-exports TradeLogger, TerminalDashboard, and AlertManager for
convenient single-import access throughout the system.
"""
from core.logger import TradeLogger
from core.dashboard import TerminalDashboard
from core.alerts import AlertManager, AlertSeverity

__all__ = [
    "TradeLogger",
    "TerminalDashboard",
    "AlertManager",
    "AlertSeverity",
]
