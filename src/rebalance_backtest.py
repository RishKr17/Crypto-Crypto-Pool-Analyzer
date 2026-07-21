"""Active-rebalancing backtest: a realistic baseline strategy at a fixed
1000 bps (10%) total range width, where the position is closed and reopened
centered on the current price every time it exits its range -- as opposed to
`backtest.py`'s static buy-and-hold-in-one-range simulation.

This directly extends the paper's own observation (Section 3.1/4.2) that
narrow ranges require active management: here we simulate that management
explicitly, including its cost (gas), rather than leaving it implicit.
"""
import math
import numpy as np
import pandas as pd

from config import PROCESSED_DIR, FIGURES_DIR, flat_pools
from il_model import position_value, hold_value, bounds_from_alpha
from backtest import HOLDING_DAYS, ENTRY_STRIDE_DAYS

# 1000 bps = 10% *total* log-width (Sl to Su), matching Uniswap's 1 tick = 1 bps
# convention used throughout the paper: ln(Su/Sl) = 1000 * 0.0001 -> alpha = e^0.05.
ALPHA_1000BPS = math.exp(0.05)  # ~1.05127

# Rough assumption for an L1 Ethereum mint+burn+collect round trip at typical
# gas prices -- NOT fitted to data, a documented, adjustable placeholder.
GAS_COST_PER_REBALANCE_USD = 20.0


def simulate_rebalanced_position(panel: pd.DataFrame, entry_idx: int, alpha: float,
                                  holding_days: int, notional_usd: float = 10_000.0,
                                  gas_cost_usd: float = GAS_COST_PER_REBALANCE_USD):
    """Simulate a position that rebalances (closes & reopens, re-centered)
    every time price exits [Sl, Su], for `holding_days` calendar rows."""
    end_idx = entry_idx + holding_days
    if end_idx >= len(panel):
        return None
    window = panel.iloc[entry_idx:end_idx + 1].reset_index(drop=True)

    S_initial = window["S"].iloc[0]
    price_y_initial = window["price_y_usd"].iloc[0]
    if not np.isfinite(S_initial) or S_initial <= 0 or not np.isfinite(price_y_initial):
        return None

    from il_model import real_reserves
    Sl0, Su0 = bounds_from_alpha(S_initial, alpha)
    per_unit0 = position_value(S_initial, 1.0, Sl0, Su0)
    if per_unit0 <= 0:
        return None
    L0 = (notional_usd / price_y_initial) / per_unit0
    x0, y0 = real_reserves(S_initial, L0, Sl0, Su0)

    S = window["S"].values
    fees = window["feesUSD"].values
    liq = window["liquidity"].values
    price_y = window["price_y_usd"].values
    n = len(window)

    equity = notional_usd
    rebalances = 0
    i = 0
    while i < n - 1:
        S0 = S[i]
        py0 = price_y[i]
        if not np.isfinite(S0) or S0 <= 0 or not np.isfinite(py0) or py0 <= 0:
            return None
        Sl, Su = S0 / alpha, S0 * alpha
        per_unit = position_value(S0, 1.0, Sl, Su)
        if per_unit <= 0:
            return None
        L = (equity / py0) / per_unit

        j = i
        segment_fees_usd = 0.0
        while j + 1 < n:
            j += 1
            Sj = S[j]
            if Sl <= Sj < Su:
                segment_fees_usd += fees[j] * L / max(liq[j] + L, 1e-30)
            else:
                break

        Send, pyend = S[j], price_y[j]
        v_pos_usd = position_value(Send, L, Sl, Su) * pyend
        equity = v_pos_usd + segment_fees_usd
        exited_before_end = j < n - 1
        if exited_before_end:
            equity -= gas_cost_usd
            rebalances += 1
        i = j

    S_final, py_final = S[-1], price_y[-1]
    v_hold_usd = (S_final * x0 + y0) * py_final
    if v_hold_usd <= 0:
        return None
    net_return_pct = (equity - v_hold_usd) / v_hold_usd * 100

    return {
        "label": window["label"].iloc[0],
        "category": window["category"].iloc[0],
        "entry_date": window["date"].iloc[0],
        "holding_days": n - 1,
        "alpha": alpha,
        "rebalances": rebalances,
        "gas_cost_usd_total": rebalances * gas_cost_usd,
        "net_return_pct": net_return_pct,
        "final_equity_usd": equity,
    }


def run_pool_rebalance_backtest(label: str) -> pd.DataFrame:
    panel = pd.read_csv(PROCESSED_DIR / f"panel_{label}.csv", parse_dates=["date"])
    rows = []
    for entry_idx in range(0, len(panel), ENTRY_STRIDE_DAYS):
        for hd in HOLDING_DAYS:
            r = simulate_rebalanced_position(panel, entry_idx, ALPHA_1000BPS, hd)
            if r is not None:
                rows.append(r)
    return pd.DataFrame(rows)


def run_pool_static_baseline(label: str) -> pd.DataFrame:
    """Static (no-rebalance) comparison at the exact same 1000bps width."""
    from fee_model import simulate_position
    panel = pd.read_csv(PROCESSED_DIR / f"panel_{label}.csv", parse_dates=["date"])
    rows = []
    for entry_idx in range(0, len(panel), ENTRY_STRIDE_DAYS):
        for hd in HOLDING_DAYS:
            r = simulate_position(panel, entry_idx, ALPHA_1000BPS, hd)
            if r is not None:
                r.pop("daily_returns", None)
                rows.append(r)
    return pd.DataFrame(rows)


def main():
    rebal_all, static_all = [], []
    for cat, label, addr, t0, t1, fee in flat_pools():
        print(f"Rebalance backtest {label} ({cat}) ...", end=" ", flush=True)
        rebal = run_pool_rebalance_backtest(label)
        static = run_pool_static_baseline(label)
        rebal_all.append(rebal)
        static_all.append(static)
        print(f"{len(rebal)} rebalanced, {len(static)} static positions")

    rebal_df = pd.concat(rebal_all, ignore_index=True)
    static_df = pd.concat(static_all, ignore_index=True)
    rebal_df.to_csv(PROCESSED_DIR / "rebalance_results.csv", index=False)
    static_df.to_csv(PROCESSED_DIR / "static_1000bps_results.csv", index=False)
    print(f"\nWrote {len(rebal_df)} rebalanced + {len(static_df)} static-1000bps rows")

    print(f"\nAlpha for 1000 bps total width: {ALPHA_1000BPS:.6f}")
    print(f"Assumed gas cost per rebalance: ${GAS_COST_PER_REBALANCE_USD:.2f}\n")

    print("Rebalanced strategy, mean net return (%) by category x holding_days:")
    print(rebal_df.groupby(["category", "holding_days"])["net_return_pct"].mean().unstack().round(2))
    print("\nStatic (no rebalance) strategy, same width, mean net return (%) by category x holding_days:")
    print(static_df.groupby(["category", "holding_days"])["net_return_pct"].mean().unstack().round(2))
    print("\nMean rebalances per position, by category x holding_days:")
    print(rebal_df.groupby(["category", "holding_days"])["rebalances"].mean().unstack().round(1))


if __name__ == "__main__":
    main()
