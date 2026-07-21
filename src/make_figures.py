"""Generate the full figure set for the report and notebooks. Every figure is
built from either real historical data (data/processed) or the closed-form
il_model equations -- no illustrative/fabricated numbers.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from config import PROCESSED_DIR, FIGURES_DIR, flat_pools
import il_model
from viz_style import (apply_style, style_axes, CATEGORY_COLOR, CATEGORY_ORDER,
                        CATEGORY_LABEL, SEQ_BLUE, DIVERGING_POS, DIVERGING_NEG)

apply_style()


def save(fig, name):
    path = FIGURES_DIR / name
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {path.name}")


def load_all_panels():
    return pd.read_csv(PROCESSED_DIR / "panel_all.csv", parse_dates=["date"])


# ---------------------------------------------------------------------------
def fig_price_history():
    panels = load_all_panels()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))

    ax = axes[0]
    for label, color in [("WBTC-WETH-0.3%", CATEGORY_COLOR["crypto-crypto"]),
                          ("USDC-WETH-0.3%", CATEGORY_COLOR["crypto-stable"])]:
        df = panels[panels["label"] == label].sort_values("date")
        s_idx = df["S"] / df["S"].iloc[0]
        ax.plot(df["date"], s_idx, color=color, label=label)
    ax.set_yscale("log")
    ax.set_title("Relative pool price S(t)/S(0), log scale")
    ax.legend(loc="upper left")
    style_axes(ax)

    ax = axes[1]
    for label, color in [("USDC-USDT-0.01%", "#2a78d6"), ("DAI-USDC-0.01%", "#eb6834")]:
        df = panels[panels["label"] == label].sort_values("date")
        ax.plot(df["date"], df["S"], color=color, label=label, linewidth=1.5)
    ax.axhline(1.0, color="#c3c2b7", linewidth=1, linestyle="--")
    ax.set_title("Stable-stable pool price (depeg visibility)")
    ax.legend(loc="upper left")
    style_axes(ax)

    fig.suptitle("Figure 1 -- Real historical pool prices, 2023-2026", x=0.02, ha="left", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    save(fig, "fig01_price_history.png")


# ---------------------------------------------------------------------------
def fig_realized_vol_volume():
    panels = load_all_panels()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))

    for cat in CATEGORY_ORDER:
        sub = panels[panels["category"] == cat].copy()
        # realized vol of the category's mean daily log-return, 30d rolling window, annualized
        rv = sub.groupby("date")["log_ret"].mean().rolling(30, min_periods=15).std() * np.sqrt(365) * 100
        axes[0].plot(rv.index, rv.values, color=CATEGORY_COLOR[cat], label=CATEGORY_LABEL[cat])
        vol30 = sub.groupby("date")["volumeUSD"].sum().rolling(30, min_periods=15).mean()
        axes[1].plot(vol30.index, vol30.values, color=CATEGORY_COLOR[cat], label=CATEGORY_LABEL[cat])

    axes[0].set_title("30-day realized volatility (annualized, %)")
    axes[0].legend()
    style_axes(axes[0])
    axes[1].set_title("30-day mean daily pool volume (USD)")
    axes[1].set_yscale("log")
    axes[1].legend()
    style_axes(axes[1])

    fig.suptitle("Figure 2 -- Realized volatility & trading volume by pool category", x=0.02, ha="left", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    save(fig, "fig02_realized_vol_volume.png")


# ---------------------------------------------------------------------------
def fig_il_theory():
    S0 = 100.0
    rel = np.logspace(-3, 3, 400)
    S1 = S0 * rel
    fig, ax = plt.subplots(figsize=(7, 5))
    for alpha, color in zip([1.1, 4, 20, 1e6], [DIVERGING_NEG, "#eda100", "#1baf7a", "#2a78d6"]):
        Sl, Su = il_model.bounds_from_alpha(S0, alpha)
        il = il_model.impermanent_loss(S0, S1, Sl, Su) * 100
        label = "Uniswap V2 (α=∞)" if alpha == 1e6 else f"α = {alpha:g}"
        ax.plot(rel, il, color=color, label=label)
    ax.set_xscale("log")
    ax.set_xlabel("relative price change (S1/S0)")
    ax.set_ylabel("impermanent loss (%)")
    ax.set_title("Figure 3 -- Impermanent loss vs. position width (closed-form, validated)")
    ax.legend()
    style_axes(ax)
    fig.tight_layout()
    save(fig, "fig03_il_theory_curves.png")


def fig_il_edge_entry():
    S0 = 100.0
    rel = np.logspace(-3, 3, 400)
    S1 = S0 * rel
    fig, ax = plt.subplots(figsize=(7, 5))
    # enter at lower edge: [S0, 2*S0]; enter at upper edge: [0.5*S0, S0]
    il_lower = il_model.impermanent_loss(S0, S1, S0, 2 * S0) * 100
    il_upper = il_model.impermanent_loss(S0, S1, 0.5 * S0, S0) * 100
    ax.plot(rel, il_lower, color="#1baf7a", label="S0 = Sl  (range = [S0, 2S0])")
    ax.plot(rel, il_upper, color="#4a3aa7", label="S0 = Su  (range = [0.5S0, S0])")
    ax.set_xscale("log")
    ax.set_xlabel("relative price change (S1/S0)")
    ax.set_ylabel("impermanent loss (%)")
    ax.set_title("Figure 4 -- IL for a position minted at the edge of its range")
    ax.legend()
    style_axes(ax)
    fig.tight_layout()
    save(fig, "fig04_il_edge_entry.png")


# ---------------------------------------------------------------------------
def fig_tvl_liquidity():
    panels = load_all_panels()
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), sharex=True)
    for ax, cat in zip(axes, CATEGORY_ORDER):
        sub = panels[panels["category"] == cat]
        for label, grp in sub.groupby("label"):
            grp = grp.sort_values("date")
            ax.plot(grp["date"], grp["tvlUSD"], linewidth=1.2, alpha=0.85, label=label)
        ax.set_yscale("log")
        ax.set_title(CATEGORY_LABEL[cat])
        ax.legend(fontsize=7, loc="upper left")
        style_axes(ax)
    fig.suptitle("Figure 5 -- Pool TVL over time by category (USD, log scale)", x=0.02, ha="left", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    save(fig, "fig05_pool_tvl.png")


# ---------------------------------------------------------------------------
def fig_width_vs_return():
    bt = pd.read_csv(PROCESSED_DIR / "backtest_results.csv")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True)
    for ax, cat in zip(axes, CATEGORY_ORDER):
        sub = bt[bt["category"] == cat]
        ax.scatter(sub["alpha"], sub["net_return_pct"], s=4, alpha=0.15, color=CATEGORY_COLOR[cat])
        med = sub.groupby("alpha")["net_return_pct"].median()
        ax.plot(med.index, med.values, color="#0b0b0b", linewidth=2, marker="o", label="median")
        ax.set_xscale("log")
        ax.axhline(0, color="#c3c2b7", linewidth=1)
        ax.set_title(CATEGORY_LABEL[cat])
        ax.set_xlabel("range width α (log scale)")
        style_axes(ax)
    axes[0].set_ylabel("net return (%)")
    axes[0].legend()
    fig.suptitle("Figure 6 -- Net LP return vs. position width, all simulated positions (2023-2026)", x=0.02, ha="left", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    save(fig, "fig06_width_vs_return.png")


def fig_lifetime_vs_return():
    bt = pd.read_csv(PROCESSED_DIR / "backtest_results.csv")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True)
    for ax, cat in zip(axes, CATEGORY_ORDER):
        sub = bt[bt["category"] == cat]
        ax.scatter(sub["holding_days"], sub["net_return_pct"], s=4, alpha=0.15, color=CATEGORY_COLOR[cat])
        med = sub.groupby("holding_days")["net_return_pct"].median()
        ax.plot(med.index, med.values, color="#0b0b0b", linewidth=2, marker="o", label="median")
        ax.axhline(0, color="#c3c2b7", linewidth=1)
        ax.set_title(CATEGORY_LABEL[cat])
        ax.set_xlabel("holding period (days)")
        style_axes(ax)
    axes[0].set_ylabel("net return (%)")
    axes[0].legend()
    fig.suptitle("Figure 7 -- Net LP return vs. holding period, all simulated positions", x=0.02, ha="left", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    save(fig, "fig07_lifetime_vs_return.png")


# ---------------------------------------------------------------------------
def fig_risk_return():
    rs = pd.read_csv(PROCESSED_DIR / "risk_stats.csv")
    rs = rs[rs["holding_days"] >= 30]
    fig, ax = plt.subplots(figsize=(7.5, 6))
    for cat in CATEGORY_ORDER:
        sub = rs[rs["category"] == cat]
        ax.scatter(sub["daily_vol_pct"], sub["net_return_pct"], s=8, alpha=0.35,
                   color=CATEGORY_COLOR[cat], label=CATEGORY_LABEL[cat])
    ax.axhline(0, color="#c3c2b7", linewidth=1)
    ax.set_xlabel("daily return volatility (%)")
    ax.set_ylabel("net return (%)")
    ax.set_title("Figure 8 -- Risk/return of simulated LP positions (lifetime ≥ 30 days)")
    ax.legend()
    style_axes(ax)
    fig.tight_layout()
    save(fig, "fig08_risk_return.png")


def fig_cvar():
    rs = pd.read_csv(PROCESSED_DIR / "risk_stats.csv")
    rs = rs[rs["holding_days"] >= 30]
    fig, ax = plt.subplots(figsize=(7.5, 6))
    for cat in CATEGORY_ORDER:
        sub = rs[rs["category"] == cat]
        ax.scatter(sub["cvar_5pct_pct"], sub["net_return_pct"], s=8, alpha=0.35,
                   color=CATEGORY_COLOR[cat], label=CATEGORY_LABEL[cat])
    ax.axvline(0, color="#c3c2b7", linewidth=1)
    ax.axhline(0, color="#c3c2b7", linewidth=1)
    ax.set_xlabel("5% CVaR of daily returns (%) -- average worst-case day")
    ax.set_ylabel("net return (%)")
    ax.set_title("Figure 9 -- Mean return vs. tail risk (5% CVaR)")
    ax.legend()
    style_axes(ax)
    fig.tight_layout()
    save(fig, "fig09_cvar.png")


# ---------------------------------------------------------------------------
def fig_return_heatmap():
    bt = pd.read_csv(PROCESSED_DIR / "backtest_results.csv")
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    alphas = sorted(bt["alpha"].unique())
    holdings = sorted(bt["holding_days"].unique())
    vmax = bt.groupby(["category", "alpha", "holding_days"])["net_return_pct"].mean().abs().max()
    im = None
    for ax, cat in zip(axes, CATEGORY_ORDER):
        sub = bt[bt["category"] == cat]
        piv = sub.pivot_table(index="alpha", columns="holding_days", values="net_return_pct", aggfunc="mean")
        piv = piv.reindex(index=alphas, columns=holdings)
        im = ax.imshow(piv.values, cmap="RdBu", vmin=-vmax, vmax=vmax, aspect="auto")
        ax.set_xticks(range(len(holdings)), holdings)
        ax.set_yticks(range(len(alphas)), alphas)
        ax.set_xlabel("holding days")
        ax.set_title(CATEGORY_LABEL[cat])
        for i in range(len(alphas)):
            for j in range(len(holdings)):
                v = piv.values[i, j]
                if np.isfinite(v):
                    ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=7,
                            color="white" if abs(v) > vmax * 0.5 else "#0b0b0b")
    axes[0].set_ylabel("range width α")
    fig.colorbar(im, ax=axes, shrink=0.85, label="mean net return (%)")
    fig.suptitle("Figure 10 -- Mean net return by range width × holding period", x=0.02, ha="left", fontsize=13, fontweight="bold")
    save(fig, "fig10_return_heatmap.png")
    plt.close(fig)
    print("  wrote fig10_return_heatmap.png")


# ---------------------------------------------------------------------------
def main():
    print("Generating figures ...")
    fig_price_history()
    fig_realized_vol_volume()
    fig_il_theory()
    fig_il_edge_entry()
    fig_tvl_liquidity()
    fig_width_vs_return()
    fig_lifetime_vs_return()
    fig_risk_return()
    fig_cvar()
    fig_return_heatmap()
    print("Done.")


if __name__ == "__main__":
    main()
