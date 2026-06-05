"""
End-to-end demo for the Regime-Adaptive Strategy Skill.

Run:  python examples/run_backtest.py --symbol BTC

With CMC_API_KEY set in the environment it uses live CoinMarketCap data; otherwise
it falls back to deterministic synthetic data so the demo always runs.

Outputs (written to ./reports):
    strategy_spec.yaml   - the backtestable strategy specification
    equity_curve.csv     - strategy vs buy & hold equity
    report.txt           - metrics, regime breakdown, walk-forward, validation
"""
from __future__ import annotations

import argparse
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from regime_strategy import (
    load_market_data, generate_positions, strategy_spec,
    run_backtest, buy_and_hold, regime_summary,
    walk_forward, deflated_sharpe, cost_sensitivity,
)


def _dump_yaml(spec: dict, path: str) -> None:
    try:
        import yaml
        with open(path, "w", encoding="utf-8") as f:
            yaml.safe_dump(spec, f, sort_keys=False, default_flow_style=False)
    except Exception:
        import json
        with open(path.replace(".yaml", ".json"), "w", encoding="utf-8") as f:
            json.dump(spec, f, indent=2)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbol", default="BTC")
    ap.add_argument("--days", type=int, default=540)
    ap.add_argument("--no-short", action="store_true")
    args = ap.parse_args()

    reports = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "reports")
    os.makedirs(reports, exist_ok=True)

    md = load_market_data(args.symbol, days=args.days)
    df = generate_positions(md, allow_short=not args.no_short)

    strat = run_backtest(df)
    bench = buy_and_hold(df)

    # persist artifacts
    _dump_yaml(strategy_spec(), os.path.join(reports, "strategy_spec.yaml"))
    pd.DataFrame({"strategy": strat.equity, "buy_and_hold": bench.equity}).to_csv(
        os.path.join(reports, "equity_curve.csv"))

    wf = walk_forward(md, allow_short=not args.no_short)
    cs = cost_sensitivity(md, allow_short=not args.no_short)
    dsr = deflated_sharpe(strat.metrics["sharpe"], n_obs=len(df), n_trials=8)

    lines = []
    p = lines.append
    p("=" * 64)
    p(f"  REGIME-ADAPTIVE STRATEGY SKILL  |  {args.symbol}  |  source={md.source}")
    p("=" * 64)
    p(f"\nPeriod: {df.index[0].date()} -> {df.index[-1].date()}  ({len(df)} days)\n")
    p("REGIME BREAKDOWN")
    p(regime_summary(df["regime"]).to_string())
    p("\nSTRATEGY (regime-adaptive)")
    p(strat.to_report())
    p("BENCHMARK (buy & hold)")
    p(bench.to_report())
    p("WALK-FORWARD (out-of-sample folds)")
    p(wf.to_string(index=False))
    p("\nCOST SENSITIVITY (edge must survive higher costs)")
    p(cs.to_string(index=False))
    p(f"\nDEFLATED SHARPE (prob. true Sharpe > 0, 8 trials): {dsr:.2f}")
    p("\nArtifacts written to ./reports/ (strategy_spec.yaml, equity_curve.csv)")
    report = "\n".join(lines)

    print(report)
    with open(os.path.join(reports, "report.txt"), "w", encoding="utf-8") as f:
        f.write(report)


if __name__ == "__main__":
    main()
