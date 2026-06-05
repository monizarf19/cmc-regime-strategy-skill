---
name: regime-adaptive-strategy
description: >
  Turns CoinMarketCap market data into a regime-adaptive, backtestable trading
  strategy. Detects the current market regime (bull trend / bear trend / range /
  high-volatility) from price action, Fear & Greed, and funding, then applies the
  right playbook for that regime and reports an honestly validated backtest.
inputs: [symbol]
data_sources: [cmc-mcp, cmc-api-crypto, fear-and-greed]
version: "1.0"
---

# Regime-Adaptive Strategy Skill

## What this skill does

Most "strategy" skills hard-code one rule set (e.g. "buy when RSI < 30") and
break the moment the market changes character. This skill does what a real trader
does: it **first classifies the market regime, then chooses the playbook that fits
that regime**, and it **validates the result honestly** instead of reporting a
single cherry-picked backtest.

## When to use it

Invoke this skill when a user asks any of:

- "What's a sound strategy for BTC / ETH / SOL right now?"
- "Backtest a regime-aware strategy on <symbol>."
- "Is momentum or mean-reversion the right approach for <symbol> today?"
- "Give me a strategy spec I can trust, with out-of-sample evidence."

## How the agent uses it

1. Resolve the `symbol` (default `BTC`).
2. Pull data via the CoinMarketCap AI Agent Hub:
   - daily OHLCV (`cmc-api-crypto` / `cmc-mcp`)
   - Fear & Greed Index
   - perp funding / derivatives positioning
3. Run the pipeline:
   ```bash
   python examples/run_backtest.py --symbol BTC
   ```
4. Return to the user:
   - the **current regime** and what playbook is active,
   - the **strategy spec** (`reports/strategy_spec.yaml`),
   - the **backtest vs buy-and-hold** metrics, and
   - the **validation block** (walk-forward + deflated Sharpe + cost sensitivity).

If `CMC_API_KEY` is present the skill uses live CoinMarketCap data; otherwise it
falls back to deterministic synthetic data so it always produces output.

## Regimes and playbooks

| Regime      | Trigger (plain English)                          | Playbook              |
|-------------|--------------------------------------------------|-----------------------|
| BULL_TREND  | EMA20 > EMA50, trend strong, not stressed        | trend-following long  |
| BEAR_TREND  | EMA20 < EMA50, trend strong, not stressed        | momentum short / flat |
| RANGE       | low directional drift                            | mean-reversion (RSI)  |
| HIGH_VOL    | vol >> its median, or Fear & Greed <= 20         | flat (preserve capital)|

## Output: the strategy spec

`reports/strategy_spec.yaml` is a machine-readable rule book (entry/exit/position
per regime + risk parameters). It is the backtestable deliverable: feed it the
same OHLCV + signals and you reproduce the positions exactly.

## Why this wins on rigor

The skill ships an **honesty layer** most submissions skip:

- **Walk-forward**: performance is reported across rolling out-of-sample folds,
  not one in-sample run.
- **Deflated Sharpe**: the headline Sharpe is haircut for multiple testing, so a
  lucky configuration can't masquerade as an edge.
- **Cost sensitivity**: the backtest is re-run at 1x / 2x / 3x fees+slippage. An
  edge that dies at higher costs is flagged, not hidden.

## Files

- `regime_strategy/regime.py`   - regime classifier
- `regime_strategy/strategy.py` - per-regime playbooks + the exported spec
- `regime_strategy/backtest.py` - frictioned, no-look-ahead backtester
- `regime_strategy/validation.py` - walk-forward, deflated Sharpe, cost sensitivity
- `examples/run_backtest.py`    - one-command end-to-end demo
