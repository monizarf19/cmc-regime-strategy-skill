"""
Backtest engine.

Vectorized daily backtester with realistic frictions. Positions are entered on
the NEXT bar (shift +1) so there is no look-ahead. Trading costs are charged on
every change in position.

Metrics returned are the ones a quant desk actually reads, not just total return:
total return, CAGR, annualized Sharpe, max drawdown, hit rate, turnover, and the
number of trades.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd

TRADING_DAYS = 365  # crypto trades 24/7


@dataclass
class BacktestResult:
    equity: pd.Series
    returns: pd.Series
    metrics: dict

    def to_report(self) -> str:
        m = self.metrics
        return (
            f"  total_return   : {m['total_return']:+.1%}\n"
            f"  cagr           : {m['cagr']:+.1%}\n"
            f"  sharpe         : {m['sharpe']:.2f}\n"
            f"  max_drawdown   : {m['max_drawdown']:.1%}\n"
            f"  hit_rate       : {m['hit_rate']:.1%}\n"
            f"  trades         : {m['trades']}\n"
            f"  turnover/yr    : {m['turnover_yr']:.1f}x\n"
            f"  exposure       : {m['exposure']:.0%}\n"
        )


def run_backtest(df: pd.DataFrame,
                 fees_bps_per_side: float = 6,
                 slippage_bps_per_side: float = 4) -> BacktestResult:
    """df must contain columns 'close' and 'position' (target weight in [-1, 1])."""
    close = df["close"].astype(float)
    target = df["position"].astype(float).fillna(0.0)

    # Enter on next bar -> shift the target by one day.
    pos = target.shift(1).fillna(0.0)

    asset_ret = close.pct_change().fillna(0.0)
    gross = pos * asset_ret

    # Cost = (fees + slippage) charged on the traded notional (|Δposition|).
    cost_rate = (fees_bps_per_side + slippage_bps_per_side) / 1e4
    turnover = pos.diff().abs().fillna(pos.abs())
    cost = turnover * cost_rate

    net = gross - cost
    equity = (1 + net).cumprod()

    metrics = _metrics(net, equity, pos, turnover)
    return BacktestResult(equity=equity, returns=net, metrics=metrics)


def _metrics(net: pd.Series, equity: pd.Series, pos: pd.Series, turnover: pd.Series) -> dict:
    n = len(net)
    years = n / TRADING_DAYS if n else 0
    total_return = equity.iloc[-1] - 1 if n else 0.0
    cagr = (equity.iloc[-1] ** (1 / years) - 1) if years > 0 and equity.iloc[-1] > 0 else 0.0

    vol = net.std()
    sharpe = (net.mean() / vol * np.sqrt(TRADING_DAYS)) if vol > 0 else 0.0

    roll_max = equity.cummax()
    dd = equity / roll_max - 1
    max_dd = dd.min() if n else 0.0

    active = net[pos.shift(0).abs() > 0] if n else net
    hit = (active > 0).mean() if len(active) else 0.0

    trades = int((turnover > 0).sum())
    turnover_yr = turnover.sum() / years if years > 0 else 0.0
    exposure = (pos.abs() > 0).mean() if n else 0.0

    return {
        "total_return": float(total_return),
        "cagr": float(cagr),
        "sharpe": float(sharpe),
        "max_drawdown": float(max_dd),
        "hit_rate": float(hit),
        "trades": trades,
        "turnover_yr": float(turnover_yr),
        "exposure": float(exposure),
    }


def buy_and_hold(df: pd.DataFrame) -> BacktestResult:
    """Benchmark: always long, no trading costs after entry."""
    bh = df.copy()
    bh["position"] = 1.0
    return run_backtest(bh, fees_bps_per_side=0, slippage_bps_per_side=0)
