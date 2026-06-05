"""Regime-Adaptive Strategy Skill for the CoinMarketCap AI Agent Hub."""
from .cmc_client import load_market_data, MarketData
from .regime import classify, Regime, regime_summary, compute_features
from .strategy import generate_positions, strategy_spec
from .backtest import run_backtest, buy_and_hold, BacktestResult
from .validation import walk_forward, deflated_sharpe, cost_sensitivity

__version__ = "1.0.0"
__all__ = [
    "load_market_data", "MarketData",
    "classify", "Regime", "regime_summary", "compute_features",
    "generate_positions", "strategy_spec",
    "run_backtest", "buy_and_hold", "BacktestResult",
    "walk_forward", "deflated_sharpe", "cost_sensitivity",
]
