"""Synthesize the final "most profitable pools" ranking: for a realistic
LP choice (alpha=2.0, ~1 year hold -- the width/duration combination
Figure 10 shows is broadly favorable across categories), rank all nine
pools by risk-adjusted return (median net return, 5% CVaR, and a
Sharpe-like ratio of the underlying daily mark-to-market returns).
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from config import PROCESSED_DIR, FIGURES_DIR, flat_pools
from viz_style import apply_style, style_axes, CATEGORY_COLOR, CATEGORY_LABEL

apply_style()

ALPHA = 2.0
HOLDING_DAYS = 365


def main():
    bt = pd.read_csv(PROCESSED_DIR / "backtest_results.csv")
    rs = pd.read_csv(PROCESSED_DIR / "risk_stats.csv")

    sub_bt = bt[(bt["alpha"] == ALPHA) & (bt["holding_days"] == HOLDING_DAYS)]
    sub_rs = rs[(rs["alpha"] == ALPHA) & (rs["holding_days"] == HOLDING_DAYS)]

    rows = []
    for cat, label, addr, t0, t1, fee in flat_pools():
        b = sub_bt[sub_bt["label"] == label]
        r = sub_rs[sub_rs["label"] == label]
        if b.empty:
            continue
        mean_ret = b["net_return_pct"].mean()
        median_ret = b["net_return_pct"].median()
        pct_positive = (b["net_return_pct"] > 0).mean() * 100
        cvar5 = r["net_return_pct"].quantile(0.05) if not r.empty else np.nan
        vol = r["net_return_pct"].std() if not r.empty else np.nan
        sharpe = mean_ret / vol if vol and vol > 0 else np.nan
        rows.append({
            "label": label, "category": cat, "fee_tier_bps": fee,
            "mean_return_pct": mean_ret, "median_return_pct": median_ret,
            "pct_positions_positive": pct_positive,
            "cvar_5pct_pct": cvar5, "return_volatility_pct": vol,
            "sharpe_like": sharpe,
        })

    ranking = pd.DataFrame(rows).sort_values("sharpe_like", ascending=False).reset_index(drop=True)
    ranking.insert(0, "rank", range(1, len(ranking) + 1))
    ranking.to_csv(PROCESSED_DIR / "pool_ranking.csv", index=False)
    print(f"Pool profitability ranking (alpha={ALPHA}, {HOLDING_DAYS}-day holds, "
          f"ranked by risk-adjusted return):\n")
    print(ranking.to_string(index=False))

    fig, ax = plt.subplots(figsize=(9, 5.5))
    colors = [CATEGORY_COLOR[c] for c in ranking["category"]]
    y = range(len(ranking))
    ax.barh(y, ranking["sharpe_like"], color=colors)
    ax.set_yticks(list(y), ranking["label"])
    ax.invert_yaxis()
    ax.axvline(0, color="#c3c2b7", linewidth=1)
    ax.set_xlabel("risk-adjusted return (mean / std of net return, α=2, 1y holds)")
    ax.set_title("Figure 12 -- Pool profitability ranking, risk-adjusted")
    style_axes(ax)

    handles = [plt.Rectangle((0, 0), 1, 1, color=CATEGORY_COLOR[c]) for c in CATEGORY_LABEL]
    ax.legend(handles, list(CATEGORY_LABEL.values()), loc="lower right")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig12_pool_ranking.png", bbox_inches="tight")
    plt.close(fig)
    print("\n  wrote fig12_pool_ranking.png")


if __name__ == "__main__":
    main()
