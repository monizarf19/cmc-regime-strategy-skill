"""
Generate the visual demo: charts that stand in for (or augment) a demo video.

Produces, in ./reports/:
  equity_multi.png   - strategy vs buy & hold equity for BTC / ETH / SOL
  regime_overlay.png - ETH price colored by detected regime + strategy equity

Run:  python examples/make_charts.py
(uses live data when CMC_API_KEY is set, else synthetic).
"""
from __future__ import annotations

import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from regime_strategy import (
    load_market_data, generate_positions, run_backtest, buy_and_hold, Regime,
)

REPORTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "reports")
os.makedirs(REPORTS, exist_ok=True)

REGIME_COLORS = {
    Regime.BULL_TREND: "#16a34a",
    Regime.BEAR_TREND: "#dc2626",
    Regime.RANGE: "#9ca3af",
    Regime.HIGH_VOL: "#f59e0b",
}


def equity_multi(symbols=("BTC", "ETH", "SOL")) -> None:
    fig, axes = plt.subplots(1, len(symbols), figsize=(15, 4.5), sharey=False)
    for ax, sym in zip(axes, symbols):
        md = load_market_data(sym, days=540)
        df = generate_positions(md, allow_short=True)
        strat = run_backtest(df)
        bench = buy_and_hold(df)
        ax.plot(strat.equity.index, strat.equity.values, color="#2563eb", lw=2, label="Regime strategy")
        ax.plot(bench.equity.index, bench.equity.values, color="#9ca3af", lw=1.5, ls="--", label="Buy & hold")
        ax.axhline(1.0, color="#e5e7eb", lw=1, zorder=0)
        ax.set_title(f"{sym}  ({md.source})", fontsize=12, fontweight="bold")
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=4))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b'%y"))
        ax.legend(fontsize=8, loc="upper left")
        ax.grid(alpha=0.25)
    fig.suptitle("Regime-Adaptive Strategy vs Buy & Hold — equity (start = 1.0)",
                 fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out = os.path.join(REPORTS, "equity_multi.png")
    fig.savefig(out, dpi=130)
    plt.close(fig)
    print("wrote", out)


def regime_overlay(symbol="ETH") -> None:
    md = load_market_data(symbol, days=540)
    df = generate_positions(md, allow_short=True)
    strat = run_backtest(df)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 7), sharex=True,
                                   gridspec_kw={"height_ratios": [2, 1]})
    close = df["close"]
    ax1.plot(close.index, close.values, color="#111827", lw=1.2, zorder=3)
    # shade background by regime
    reg = df["regime"]
    start = close.index[0]
    prev = reg.iloc[0]
    for i in range(1, len(reg)):
        if reg.iloc[i] != prev or i == len(reg) - 1:
            ax1.axvspan(start, close.index[i], color=REGIME_COLORS.get(prev, "#fff"), alpha=0.18, zorder=0)
            start = close.index[i]
            prev = reg.iloc[i]
    ax1.set_title(f"{symbol} price shaded by detected regime  ({md.source})",
                  fontsize=12, fontweight="bold")
    ax1.set_ylabel("Price (USD)")
    ax1.grid(alpha=0.2)
    handles = [plt.Line2D([0], [0], color=c, lw=8, alpha=0.4, label=r.value)
               for r, c in REGIME_COLORS.items()]
    ax1.legend(handles=handles, fontsize=8, ncol=4, loc="upper right")

    ax2.plot(strat.equity.index, strat.equity.values, color="#2563eb", lw=2, label="Strategy equity")
    ax2.axhline(1.0, color="#e5e7eb", lw=1)
    ax2.set_ylabel("Equity")
    ax2.grid(alpha=0.2)
    ax2.legend(fontsize=8, loc="upper left")
    ax2.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%b'%y"))

    fig.tight_layout()
    out = os.path.join(REPORTS, "regime_overlay.png")
    fig.savefig(out, dpi=130)
    plt.close(fig)
    print("wrote", out)


if __name__ == "__main__":
    equity_multi()
    regime_overlay("ETH")
