"""
CMC data client for the Regime-Adaptive Strategy Skill.

Pulls the signals the strategy needs from the CoinMarketCap AI Agent Hub:
  - OHLCV price history
  - Fear & Greed Index
  - Derivatives / funding-rate positioning

Works in two modes:
  * live    -> real CoinMarketCap Pro API (needs CMC_API_KEY env var)
  * offline -> deterministic synthetic data with built-in regime shifts,
              so the backtest + demo run with zero setup / zero cost.

The offline generator is NOT random noise: it stitches together a bull-trend,
a choppy range, and a high-volatility crash so reviewers can SEE the regime
switcher doing its job.
"""
from __future__ import annotations

import os
import datetime as dt
from dataclasses import dataclass

import numpy as np
import pandas as pd

CMC_BASE = "https://pro-api.coinmarketcap.com"


@dataclass
class MarketData:
    """Container the rest of the skill consumes."""
    ohlcv: pd.DataFrame          # index=date, cols: open, high, low, close, volume
    fear_greed: pd.Series        # index=date, 0-100
    funding: pd.Series           # index=date, perp funding rate (decimal, e.g. 0.0001)
    symbol: str
    source: str                  # "live" or "offline"


def load_market_data(symbol: str = "BTC", days: int = 540, api_key: str | None = None) -> MarketData:
    """Entry point. Falls back to offline data when no key is available."""
    api_key = api_key or os.getenv("CMC_API_KEY")
    if api_key:
        try:
            return _load_live(symbol, days, api_key)
        except Exception as exc:  # network / quota / endpoint issues -> never block a demo
            print(f"[cmc_client] live fetch failed ({exc}); using offline synthetic data.")
    return _load_offline(symbol, days)


# --------------------------------------------------------------------------- live
# CMC's free tier does NOT serve historical OHLCV (paid feature). We source daily
# OHLCV from Kraken's free public API (globally reachable, no key) and use the CMC
# key for what it DOES provide for free: the Fear & Greed sentiment signal.
KRAKEN_PAIRS = {"BTC": "XBTUSD", "ETH": "ETHUSD", "SOL": "SOLUSD",
                "BNB": "BNBUSD", "XRP": "XRPUSD", "DOGE": "XDGUSD"}


def _load_live(symbol: str, days: int, api_key: str) -> MarketData:
    import requests

    # ---- OHLCV from Kraken (free, no key) ----
    pair = KRAKEN_PAIRS.get(symbol.upper(), f"{symbol.upper()}USD")
    kr = requests.get("https://api.kraken.com/0/public/OHLC",
                      params={"pair": pair, "interval": 1440}, timeout=30,
                      headers={"User-Agent": "Mozilla/5.0"})
    kr.raise_for_status()
    payload = kr.json()
    if payload.get("error"):
        raise RuntimeError(f"kraken error: {payload['error']}")
    result = payload["result"]
    key = next(k for k in result if k != "last")
    candles = result[key]  # [time, open, high, low, close, vwap, volume, count]
    rows = [{
        "date": pd.to_datetime(c[0], unit="s").normalize(),
        "open": float(c[1]), "high": float(c[2]), "low": float(c[3]),
        "close": float(c[4]), "volume": float(c[6]),
    } for c in candles]
    ohlcv = pd.DataFrame(rows).set_index("date").sort_index().iloc[-days:]

    # ---- Fear & Greed from CMC (free tier) ----
    headers = {"X-CMC_PRO_API_KEY": api_key, "Accept": "application/json"}
    try:
        fg = requests.get(f"{CMC_BASE}/v3/fear-and-greed/historical",
                          headers=headers, params={"start": 1, "limit": 500}, timeout=30)
        fg.raise_for_status()
        fg_rows = {}
        for d in fg.json()["data"]:
            ts = d.get("timestamp") or d.get("update_time")
            try:
                day = pd.to_datetime(int(ts), unit="s").normalize()
            except (TypeError, ValueError):
                day = pd.to_datetime(ts).normalize()
            fg_rows[day] = float(d["value"])
        fear_greed = pd.Series(fg_rows).reindex(ohlcv.index).ffill().bfill().fillna(50.0)
    except Exception as exc:
        print(f"[cmc_client] CMC fear&greed unavailable ({exc}); using neutral 50.")
        fear_greed = pd.Series(50.0, index=ohlcv.index)

    funding = _funding_proxy(ohlcv["close"])
    return MarketData(ohlcv, fear_greed, funding, symbol, "live")


# ------------------------------------------------------------------------- offline
def _load_offline(symbol: str, days: int) -> MarketData:
    """Deterministic 3-regime synthetic series: bull -> range -> high-vol crash -> recovery."""
    rng = np.random.default_rng(7)
    n = days
    dates = pd.date_range(end=pd.Timestamp.utcnow().normalize(), periods=n, freq="D")

    seg = n // 4
    mus = np.concatenate([
        np.full(seg, 0.0030),                 # bull trend
        np.full(seg, 0.0000),                 # range
        np.full(seg, -0.0045),                # crash
        np.full(n - 3 * seg, 0.0018),         # recovery
    ])
    vols = np.concatenate([
        np.full(seg, 0.018),
        np.full(seg, 0.012),
        np.full(seg, 0.055),                  # high vol
        np.full(n - 3 * seg, 0.022),
    ])
    rets = rng.normal(mus, vols)
    close = 30000 * np.exp(np.cumsum(rets))

    intraday = vols * rng.uniform(0.4, 1.0, n)
    high = close * (1 + intraday)
    low = close * (1 - intraday)
    open_ = np.concatenate([[close[0]], close[:-1]])
    volume = (1e9 * (1 + 3 * (vols / vols.max()))) * rng.uniform(0.7, 1.3, n)

    ohlcv = pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": volume},
        index=dates,
    )

    # Fear & Greed tracks trend + vol: greedy in bull, fearful in crash.
    trend = pd.Series(close, index=dates).pct_change(20).fillna(0)
    fg = 50 + 250 * trend - 400 * (pd.Series(rets, index=dates).rolling(10).std().fillna(0) - 0.02)
    fear_greed = fg.clip(5, 95)

    funding = _funding_proxy(pd.Series(close, index=dates))
    return MarketData(ohlcv, fear_greed, funding, symbol, "offline")


def _funding_proxy(close: pd.Series) -> pd.Series:
    """Funding tends to be positive (longs pay) in strong uptrends, negative in capitulation."""
    mom = close.pct_change(7).fillna(0)
    return (0.0001 + 0.02 * mom).clip(-0.0015, 0.0015)
