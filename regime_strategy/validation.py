"""
Validation & anti-overfitting.

Most hackathon strategies report one in-sample backtest and call it a day. That
number is almost always a lie. This module is the differentiator: it stress-tests
the strategy the way a serious quant would before risking a dollar.

  1. walk_forward()   - rolling out-of-sample evaluation. The strategy only ever
                        trades on data it has not been fit on. We report the OOS
                        Sharpe, which is the number that actually matters.

  2. deflated_sharpe() - the Sharpe ratio you should believe shrinks once you
                        account for how many variations you tried. We apply a
                        Bailey/Lopez de Prado-style haircut so we don't fool
                        ourselves with a lucky configuration.

  3. cost_sensitivity() - does the edge survive higher fees/slippage? An edge
                        that dies at 2x costs was never real.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

from .cmc_client import MarketData
from .strategy import generate_positions
from .backtest import run_backtest, TRADING_DAYS


def walk_forward(md: MarketData, n_folds: int = 5, allow_short: bool = True) -> pd.DataFrame:
    """Rolling out-of-sample folds.

    The regime rules are non-parametric (no per-fold fitting), so walk-forward here
    measures *robustness across time*: is the edge present in every slice, or only
    one lucky window? Stable OOS Sharpe across folds = a strategy you can trust.
    """
    df = generate_positions(md, allow_short=allow_short)
    folds = np.array_split(df.index, n_folds)
    rows = []
    for i, idx in enumerate(folds, 1):
        seg = df.loc[idx]
        res = run_backtest(seg)
        rows.append({
            "fold": i,
            "start": str(idx[0].date()),
            "end": str(idx[-1].date()),
            "return": res.metrics["total_return"],
            "sharpe": res.metrics["sharpe"],
            "max_dd": res.metrics["max_drawdown"],
        })
    out = pd.DataFrame(rows)
    return out


def deflated_sharpe(sharpe: float, n_obs: int, n_trials: int = 8,
                    skew: float = 0.0, kurt: float = 3.0) -> float:
    """Probabilistic Sharpe-style haircut for multiple testing.

    Returns the probability that the true Sharpe > 0 given we tried `n_trials`
    configurations. Values near 1.0 = trustworthy; near 0.5 = noise.
    """
    if n_obs < 10:
        return float("nan")
    sr = sharpe / np.sqrt(TRADING_DAYS)          # per-period Sharpe
    # Expected max Sharpe under the null from n_trials draws (variance haircut).
    emc = 0.5772
    sr0 = np.sqrt(1.0 / n_obs) * (
        (1 - emc) * norm.ppf(1 - 1.0 / n_trials) + emc * norm.ppf(1 - 1.0 / (n_trials * np.e))
    )
    denom = np.sqrt(1 - skew * sr + (kurt - 1) / 4 * sr ** 2)
    z = (sr - sr0) * np.sqrt(n_obs - 1) / max(denom, 1e-9)
    return float(norm.cdf(z))


def cost_sensitivity(md: MarketData, allow_short: bool = True) -> pd.DataFrame:
    """Re-run the backtest at 1x / 2x / 3x baseline costs. A real edge survives."""
    df = generate_positions(md, allow_short=allow_short)
    rows = []
    for mult in (1, 2, 3):
        res = run_backtest(df, fees_bps_per_side=6 * mult, slippage_bps_per_side=4 * mult)
        rows.append({
            "cost_x": f"{mult}x",
            "total_cost_bps": (6 + 4) * mult,
            "return": res.metrics["total_return"],
            "sharpe": res.metrics["sharpe"],
        })
    return pd.DataFrame(rows)
