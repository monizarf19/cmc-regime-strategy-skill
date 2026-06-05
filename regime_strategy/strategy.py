"""
Regime-conditional strategy.

This is the heart of the Skill: instead of one static rule set, the strategy
switches its entire playbook based on the detected regime.

    BULL_TREND -> trend-following long  (ride momentum, wide stop)
    BEAR_TREND -> risk-off / short bias (momentum down)
    RANGE      -> mean-reversion        (fade RSI extremes)
    HIGH_VOL   -> flat / capital preservation (no new risk)

The strategy emits TWO things:
  1. a machine-readable SPEC (dict -> YAML) describing the rules per regime,
     which is the "backtestable strategy spec" deliverable, and
  2. a target-position series in {-1, 0, +1} the backtester consumes.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .cmc_client import MarketData
from .regime import Regime, classify, compute_features


# ----------------------------------------------------------------- the spec
def strategy_spec() -> dict:
    """Declarative, human- and machine-readable rule book (exported to YAML)."""
    return {
        "name": "Regime-Adaptive Crypto Strategy",
        "version": "1.0",
        "universe": "Any CMC-listed asset with daily OHLCV",
        "data_inputs": ["ohlcv.close", "fear_greed", "funding", "ema(20)", "ema(50)", "rsi(14)"],
        "regimes": {
            Regime.BULL_TREND.value: {
                "playbook": "trend_following_long",
                "entry": "EMA20 > EMA50 and close > EMA20",
                "exit": "close < EMA20",
                "position": "+1 (long)",
                "rationale": "Momentum persists in established uptrends.",
            },
            Regime.BEAR_TREND.value: {
                "playbook": "momentum_short_or_flat",
                "entry": "EMA20 < EMA50 and close < EMA20",
                "exit": "close > EMA20",
                "position": "-1 (short) / 0 if shorting disabled",
                "rationale": "Downtrends trend; avoid catching knives.",
            },
            Regime.RANGE.value: {
                "playbook": "mean_reversion",
                "entry": "RSI14 < 30 -> long ; RSI14 > 70 -> short",
                "exit": "RSI14 crosses back through 50",
                "position": "+1 / -1 toward the mean",
                "rationale": "In low-drift markets, extremes revert.",
            },
            Regime.HIGH_VOL.value: {
                "playbook": "capital_preservation",
                "entry": "none",
                "exit": "close any open risk",
                "position": "0 (flat)",
                "rationale": "Survival first: do not add risk into stress/vol spikes.",
            },
        },
        "risk": {
            "max_position": 1.0,
            "allow_short": True,
            "fees_bps_per_side": 6,
            "slippage_bps_per_side": 4,
        },
    }


# ----------------------------------------------------------------- indicators
def _rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    up = delta.clip(lower=0).rolling(period).mean()
    down = (-delta.clip(upper=0)).rolling(period).mean()
    rs = up / down.replace(0, np.nan)
    return (100 - 100 / (1 + rs)).fillna(50)


# ----------------------------------------------------------------- signals
def generate_positions(md: MarketData, allow_short: bool = True, **kw) -> pd.DataFrame:
    """Map each day's regime to a target position in {-1, 0, +1}.

    Returns a dataframe with regime, indicators, and the target 'position'.
    Positions are shifted by 1 bar in the backtester to avoid look-ahead.
    """
    feat = compute_features(md)
    regime = classify(md)
    close = feat["close"]
    ema20 = close.ewm(span=20, adjust=False).mean()
    ema50 = close.ewm(span=50, adjust=False).mean()
    rsi = _rsi(close)

    pos = pd.Series(0.0, index=close.index)

    bull = regime == Regime.BULL_TREND
    bear = regime == Regime.BEAR_TREND
    rng = regime == Regime.RANGE

    # trend regimes: follow the trend
    pos[bull & (close > ema20)] = 1.0
    if allow_short:
        pos[bear & (close < ema20)] = -1.0

    # range regime: fade extremes
    pos[rng & (rsi < 30)] = 1.0
    if allow_short:
        pos[rng & (rsi > 70)] = -1.0
    # HIGH_VOL stays 0 (capital preservation)

    out = feat.copy()
    out["ema20"] = ema20
    out["ema50"] = ema50
    out["rsi"] = rsi
    out["regime"] = regime
    out["position"] = pos
    return out
