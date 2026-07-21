"""Benchmark: what if, instead of LPing on Uniswap V3, you had just supplied
the same capital to Aave v3? Aave supply-side lending carries no impermanent
loss -- only smart-contract, utilization and (for volatile collateral)
liquidation-adjacent risk -- so it is the natural "risk-free-ish" yield floor
against which to judge whether Uniswap V3's extra complexity is compensated.
"""
import pandas as pd
import matplotlib.pyplot as plt

from config import RAW_DIR, PROCESSED_DIR, FIGURES_DIR, ANALYSIS_START, ANALYSIS_END
from viz_style import apply_style, style_axes, CATEGORY_COLOR, CATEGORY_ORDER, CATEGORY_LABEL

apply_style()

AAVE_ASSETS = ["USDC", "DAI", "WETH", "WBTC"]


def load_aave_mean_apy():
    rows = []
    for asset in AAVE_ASSETS:
        df = pd.read_csv(RAW_DIR / f"aave_{asset}.csv", parse_dates=["date"])
        df = df[(df["date"] >= ANALYSIS_START) & (df["date"] <= ANALYSIS_END)]
        rows.append({
            "asset": asset,
            "mean_apy_pct": df["apy"].mean(),
            "median_apy_pct": df["apy"].median(),
            "min_apy_pct": df["apy"].min(),
            "max_apy_pct": df["apy"].max(),
            "n_days": len(df),
        })
    return pd.DataFrame(rows)


def annualized_uniswap_return(alpha=2.0, holding_days=365):
    bt = pd.read_csv(PROCESSED_DIR / "backtest_results.csv")
    sub = bt[(bt["alpha"] == alpha) & (bt["holding_days"] == holding_days)]
    g = sub.groupby("category")["net_return_pct"].agg(["mean", "median", "std",
                                                          lambda s: s.quantile(0.05),
                                                          lambda s: s.quantile(0.95)])
    g.columns = ["mean_pct", "median_pct", "std_pct", "p05_pct", "p95_pct"]
    return g.reset_index()


def main():
    aave = load_aave_mean_apy()
    aave.to_csv(PROCESSED_DIR / "aave_summary.csv", index=False)
    print("Aave v3 Ethereum mean supply APY, {} to {}:".format(ANALYSIS_START, ANALYSIS_END))
    print(aave.to_string(index=False))

    uni = annualized_uniswap_return(alpha=2.0, holding_days=365)
    uni.to_csv(PROCESSED_DIR / "uniswap_annualized_summary.csv", index=False)
    print("\nUniswap V3 LP annualized net return (alpha=2.0, 365-day holds):")
    print(uni.to_string(index=False))

    # --- comparison figure ---
    fig, ax = plt.subplots(figsize=(9, 5.5))
    x_labels = []
    means = []
    errs_lo = []
    errs_hi = []
    colors = []

    for _, row in aave.iterrows():
        x_labels.append(f"Aave supply\n{row['asset']}")
        means.append(row["mean_apy_pct"])
        errs_lo.append(row["mean_apy_pct"] - row["min_apy_pct"])
        errs_hi.append(row["max_apy_pct"] - row["mean_apy_pct"])
        colors.append("#898781")

    for cat in CATEGORY_ORDER:
        r = uni[uni["category"] == cat].iloc[0]
        x_labels.append(f"Uniswap V3 LP\n{CATEGORY_LABEL[cat]}\n(α=2, 1y)")
        means.append(r["mean_pct"])
        errs_lo.append(r["mean_pct"] - r["p05_pct"])
        errs_hi.append(r["p95_pct"] - r["mean_pct"])
        colors.append(CATEGORY_COLOR[cat])

    x = range(len(x_labels))
    ax.bar(x, means, color=colors, width=0.6,
           yerr=[errs_lo, errs_hi], capsize=4,
           error_kw={"ecolor": "#52514e", "linewidth": 1.2})
    ax.axhline(0, color="#c3c2b7", linewidth=1)
    ax.set_xticks(list(x), x_labels, fontsize=8.5)
    ax.set_ylabel("annualized return / APY (%)")
    ax.set_title("Figure 11 -- Aave v3 supply APY vs. Uniswap V3 LP net return\n"
                  "(bars = mean; whiskers = Aave min/max APY, Uniswap 5th-95th pct of simulated returns)")
    style_axes(ax)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig11_aave_vs_uniswap.png", bbox_inches="tight")
    plt.close(fig)
    print("\n  wrote fig11_aave_vs_uniswap.png")


if __name__ == "__main__":
    main()
