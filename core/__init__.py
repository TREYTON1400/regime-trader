"""
regime-trader core package.
"""
from core.hmm_engine import HMMEngine, RegimeState
from core.regime_strategies import RegimeStrategy, AllocationTarget
from core.risk_manager import RiskManager, RiskResult, RiskDecision
from core.alpaca_client import AlpacaClient
from core.order_executor import OrderExecutor, OrderResult, OrderSide, OrderType
from core.position_tracker import PositionTracker, Position
from core.market_data import MarketData
from core.feature_engineering import FeatureEngineer
from core.logger import TradeLogger
from core.dashboard import TerminalDashboard
from core.alerts import AlertManager, AlertSeverity
from core.backtester import WalkForwardBacktester, BacktestResult, BacktestFold
from core.performance import PerformanceAnalyzer, PerformanceReport
from core.orchestrator import Orchestrator

__all__ = [
    "HMMEngine",
    "RegimeState",
    "RegimeStrategy",
    "AllocationTarget",
    "RiskManager",
    "RiskResult",
    "RiskDecision",
    "AlpacaClient",
    "OrderExecutor",
    "OrderResult",
    "OrderSide",
    "OrderType",
    "PositionTracker",
    "Position",
    "MarketData",
    "FeatureEngineer",
    "TradeLogger",
    "TerminalDashboard",
    "AlertManager",
    "AlertSeverity",
    "WalkForwardBacktester",
    "BacktestResult",
    "BacktestFold",
    "PerformanceAnalyzer",
    "PerformanceReport",
    "Orchestrator",
]
