"""Rolling-window backtest: for every pool, simulate opening an LP position
on a weekly grid of entry dates, at a grid of range widths (alpha), held for
several fixed horizons -- directly extending the paper's Figures 14-17
methodology from a snapshot analysis to a full historical backtest on real
2023-2026 data.
"""
import numpy as np
import pandas as pd

from config import PROCESSED_DIR, flat_pools
from fee_model import simulate_position

ALPHAS = [1.05, 1.1, 1.25, 1.5, 2.0, 4.0, 10.0]
HOLDING_DAYS = [7, 30, 90, 180, 365]
ENTRY_STRIDE_DAYS = 7  # weekly entry grid keeps the backtest tractable


def run_pool_backtest(label: str) -> pd.DataFrame:
    panel = pd.read_csv(PROCESSED_DIR / f"panel_{label}.csv", parse_dates=["date"])
    results = []
    entry_indices = range(0, len(panel), ENTRY_STRIDE_DAYS)
    for entry_idx in entry_indices:
        for alpha in ALPHAS:
            for hd in HOLDING_DAYS:
                r = simulate_position(panel, entry_idx, alpha, hd)
                if r is not None:
                    r.pop("daily_returns", None)  # keep the flat table lightweight
                    results.append(r)
    return pd.DataFrame(results)


def main():
    all_results = []
    for cat, label, addr, t0, t1, fee in flat_pools():
        print(f"Backtesting {label} ({cat}) ...", end=" ", flush=True)
        df = run_pool_backtest(label)
        all_results.append(df)
        print(f"{len(df)} simulated positions")

    combined = pd.concat(all_results, ignore_index=True)
    out = PROCESSED_DIR / "backtest_results.csv"
    combined.to_csv(out, index=False)
    print(f"\nWrote {len(combined)} total simulated positions -> {out.name}")


if __name__ == "__main__":
    main()
