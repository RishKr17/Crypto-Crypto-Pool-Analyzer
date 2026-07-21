"""Per-position risk statistics (daily-return volatility and 5% CVaR),
mirroring the paper's Figures 16-17. Computed only for holding periods
>= 30 days, matching the paper's own filter ("we only include positions
whose lifetime exceeds 30 days to allow for more representative
calculations of return volatility").
"""
import numpy as np
import pandas as pd

from config import PROCESSED_DIR, flat_pools
from fee_model import simulate_position
from il_model import cvar
from backtest import ALPHAS, ENTRY_STRIDE_DAYS

HOLDING_DAYS_FOR_RISK = [30, 90, 180, 365]


def run_pool_risk_stats(label: str) -> pd.DataFrame:
    panel = pd.read_csv(PROCESSED_DIR / f"panel_{label}.csv", parse_dates=["date"])
    rows = []
    for entry_idx in range(0, len(panel), ENTRY_STRIDE_DAYS):
        for alpha in ALPHAS:
            for hd in HOLDING_DAYS_FOR_RISK:
                r = simulate_position(panel, entry_idx, alpha, hd)
                if r is None or r["daily_returns"] is None:
                    continue
                dr = r["daily_returns"]
                rows.append({
                    "label": r["label"],
                    "category": r["category"],
                    "entry_date": r["entry_date"],
                    "holding_days": r["holding_days"],
                    "alpha": alpha,
                    "net_return_pct": r["net_return_pct"],
                    "daily_vol_pct": np.nanstd(dr, ddof=1) * 100 if len(dr) > 1 else np.nan,
                    "cvar_5pct_pct": cvar(dr, 0.05) * 100,
                })
    return pd.DataFrame(rows)


def main():
    all_rows = []
    for cat, label, addr, t0, t1, fee in flat_pools():
        print(f"Risk stats {label} ...", end=" ", flush=True)
        df = run_pool_risk_stats(label)
        all_rows.append(df)
        print(f"{len(df)} rows")
    combined = pd.concat(all_rows, ignore_index=True)
    out = PROCESSED_DIR / "risk_stats.csv"
    combined.to_csv(out, index=False)
    print(f"\nWrote {len(combined)} rows -> {out.name}")


if __name__ == "__main__":
    main()
