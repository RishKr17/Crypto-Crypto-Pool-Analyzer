"""Figure 13: static (buy-and-hold-in-range) vs. active rebalancing at a
fixed 1000 bps width, mean net return by category x holding period, plus
mean rebalance count -- the direct answer to "does active management pay
for itself at a realistic gas cost."
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from config import PROCESSED_DIR, FIGURES_DIR
from viz_style import apply_style, style_axes, CATEGORY_COLOR, CATEGORY_ORDER, CATEGORY_LABEL
from rebalance_backtest import ALPHA_1000BPS, GAS_COST_PER_REBALANCE_USD

apply_style()


def main():
    rebal = pd.read_csv(PROCESSED_DIR / "rebalance_results.csv")
    static = pd.read_csv(PROCESSED_DIR / "static_1000bps_results.csv")

    holds = [7, 30, 90, 180, 365]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), sharey=True)
    for ax, cat in zip(axes, CATEGORY_ORDER):
        r = rebal[rebal["category"] == cat].groupby("holding_days")["net_return_pct"].mean().reindex(holds)
        s = static[static["category"] == cat].groupby("holding_days")["net_return_pct"].mean().reindex(holds)
        x = np.arange(len(holds))
        w = 0.36
        ax.bar(x - w/2, s.values, width=w, color="#c3c2b7", label="static (no rebalance)")
        ax.bar(x + w/2, r.values, width=w, color=CATEGORY_COLOR[cat], label="rebalanced (α=1000bps)")
        ax.axhline(0, color="#898781", linewidth=1)
        ax.set_xticks(x, holds)
        ax.set_xlabel("holding period (days)")
        ax.set_title(CATEGORY_LABEL[cat])
        ax.legend(fontsize=8)
        style_axes(ax)
    axes[0].set_ylabel("mean net return (%)")
    fig.suptitle(f"Figure 13 -- Static vs. active rebalancing at {ALPHA_1000BPS:.4f}x (1000 bps width), "
                 f"${GAS_COST_PER_REBALANCE_USD:.0f}/rebalance gas assumption",
                 x=0.02, ha="left", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(FIGURES_DIR / "fig13_rebalance_vs_static.png", bbox_inches="tight")
    plt.close(fig)
    print("wrote fig13_rebalance_vs_static.png")

    # rebalance frequency table
    freq = rebal.groupby(["category", "holding_days"])["rebalances"].mean().unstack().reindex(columns=holds)
    freq.to_csv(PROCESSED_DIR / "rebalance_frequency.csv")
    print("\nMean rebalances per position:")
    print(freq.round(1))

    # net-of-gas summary for the report
    summary = rebal.groupby(["category", "holding_days"]).agg(
        rebalanced_mean_pct=("net_return_pct", "mean"),
        mean_rebalances=("rebalances", "mean"),
        mean_gas_usd=("gas_cost_usd_total", "mean"),
    ).reset_index()
    static_means = static.groupby(["category", "holding_days"])["net_return_pct"].mean().reset_index()
    static_means = static_means.rename(columns={"net_return_pct": "static_mean_pct"})
    summary = summary.merge(static_means, on=["category", "holding_days"])
    summary["edge_pct"] = summary["rebalanced_mean_pct"] - summary["static_mean_pct"]
    summary.to_csv(PROCESSED_DIR / "rebalance_vs_static_summary.csv", index=False)
    print("\nRebalanced edge over static (percentage points):")
    print(summary.pivot(index="category", columns="holding_days", values="edge_pct").round(2))


if __name__ == "__main__":
    main()
