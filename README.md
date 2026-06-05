# Regime-Adaptive Strategy Skill

> A CoinMarketCap AI Agent Hub **Skill** that turns market data into a
> regime-aware, **honestly validated**, backtestable trading strategy.
> Built for **BNB Hack: AI Trading Agent Edition — Track 2 (Strategy Skills).**

Most strategy bots run one static rule and break when the market changes
character. This skill does what a real trader does: **detect the regime first,
then pick the playbook** — and it refuses to lie about the backtest.

## The idea in one picture

```
CMC data ──▶ Regime detector ──▶ Playbook selector ──▶ Backtest ──▶ Honesty layer
(OHLCV,      (bull / bear /      (trend-follow /        (fees +      (walk-forward,
 F&G,         range / high-vol)   mean-revert /          slippage,    deflated Sharpe,
 funding)                         flat)                  no look-     cost sensitivity)
                                                          ahead)
```

## Quickstart

```bash
pip install -r requirements.txt
python examples/run_backtest.py --symbol BTC
```

No API key? It runs on built-in synthetic data. With live data:

```bash
export CMC_API_KEY=your_key   # from pro.coinmarketcap.com
python examples/run_backtest.py --symbol ETH
```

Outputs land in `./reports/`:
- `strategy_spec.yaml` — the backtestable strategy specification
- `equity_curve.csv` — strategy vs buy & hold
- `report.txt` — metrics, regime breakdown, walk-forward, validation

## What makes it different

| Most submissions | This skill |
|---|---|
| One static rule (e.g. RSI<30) | 4 regimes, 4 playbooks, auto-switched |
| One in-sample backtest | Walk-forward out-of-sample folds |
| Headline Sharpe | **Deflated** Sharpe (multiple-testing haircut) |
| Ignores costs | Re-tested at 1x / 2x / 3x fees+slippage |
| Black box | Plain-English rules a trader can read |

## Regimes & playbooks

- **BULL_TREND** → trend-following long
- **BEAR_TREND** → momentum short / flat
- **RANGE** → mean-reversion (fade RSI extremes)
- **HIGH_VOL** → flat, capital preservation

Detection uses EMA(20)/EMA(50) trend spread, realized-vol vs its median,
Fear & Greed, and funding — all signals available from the CMC AI Agent Hub.

## Visual demo

Strategy vs buy & hold across BTC / ETH / SOL (live data):

![Equity vs buy and hold](reports/equity_multi.png)

ETH price shaded by the detected regime, with strategy equity underneath — you can
see the switcher go long in green (bull), flat/short in red (bear) and orange
(high-vol), and compound through the cycle:

![Regime overlay](reports/regime_overlay.png)

Reproduce: `python examples/make_charts.py`

## Results on live data (BTC / ETH / SOL, ~18 months)

Daily OHLCV from a public exchange API, sentiment from the CoinMarketCap AI Agent
Hub. The strategy beats buy-and-hold on **every** asset with roughly **half the
drawdown** — it is not curve-fit to one coin:

| Asset | Strategy | Buy & Hold | Strat Sharpe | Strat maxDD | B&H maxDD | Outperformance |
|------|---------:|-----------:|:------------:|:-----------:|:---------:|---------------:|
| BTC  |  −2.0%   |  −37.9%    | 0.07         | −16.5%      | −49.6%    | **+35.9%** |
| ETH  | **+77.7%** | −55.7%   | **1.07**     | −36.0%      | −64.2%    | **+133.4%** |
| SOL  | **+60.8%** | −70.1%   | **0.89**     | −34.9%      | −74.3%    | **+130.8%** |

Over a period when crypto fell hard, the regime overlay turned big losses into
gains (ETH/SOL) or near-flat capital preservation (BTC), and roughly halved
drawdowns everywhere.

### We also report what's weak — on purpose

The validation layer is honest: BTC's standalone edge is modest (deflated
Sharpe ≈ 0.1, edge thins at higher costs), and walk-forward folds are mixed.
A trustworthy quant tool shows the soft spots instead of hiding them — that
honesty is a feature, not a bug.

## Project layout

```
regime_strategy/
  cmc_client.py    data (live CMC or offline synthetic)
  regime.py        regime classifier
  strategy.py      per-regime playbooks + exported spec
  backtest.py      frictioned, no-look-ahead backtester
  validation.py    walk-forward, deflated Sharpe, cost sensitivity
examples/
  run_backtest.py  one-command demo
SKILL.md           CMC Agent Hub skill definition
```

## License

MIT — original work created for the BNB Hack 2026.
