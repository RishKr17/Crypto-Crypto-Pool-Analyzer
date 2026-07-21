"""Merge raw Uniswap pool-day data with independently-sourced USD prices and
produce one clean per-pool daily panel used by every downstream analysis.
"""
import pandas as pd
import numpy as np

from config import RAW_DIR, PROCESSED_DIR, ANALYSIS_START, ANALYSIS_END, flat_pools, TOKEN_DECIMALS


def load_price(symbol: str) -> pd.DataFrame:
    df = pd.read_csv(RAW_DIR / f"price_{symbol}.csv", parse_dates=["date"])
    return df.rename(columns={"price": f"price_{symbol}_usd"})


def build_pool_panel(label: str, token0: str, token1: str) -> pd.DataFrame:
    pool = pd.read_csv(RAW_DIR / f"uniswap_{label}.csv", parse_dates=["date"])
    pool = pool.rename(columns={"token1Price": "S"})  # S = Y/X, see il_model.py docstring

    # The subgraph's `liquidity` is raw on-chain integer liquidity (L = sqrt(x_raw*y_raw)),
    # not decimal-adjusted. Rescale to the human-unit L implied by our (decimal-adjusted)
    # S convention so it's directly comparable to il_model's L: L_human = L_raw / 10**((d0+d1)/2).
    dec0, dec1 = TOKEN_DECIMALS[token0], TOKEN_DECIMALS[token1]
    pool["liquidity"] = pool["liquidity"] / (10 ** ((dec0 + dec1) / 2))

    p1 = load_price(token1)
    df = pool.merge(p1, on="date", how="left")

    # token1 (Y) USD price is what converts Y-denominated position values to USD.
    df["price_y_usd"] = df[f"price_{token1}_usd"]
    df["price_y_usd"] = df["price_y_usd"].ffill().bfill()

    df = df[(df["date"] >= ANALYSIS_START) & (df["date"] <= ANALYSIS_END)].reset_index(drop=True)
    df["label"] = label
    df["token0"] = token0
    df["token1"] = token1

    # daily log return of the pool price, for realized-volatility style stats
    df["log_ret"] = np.log(df["S"]).diff()
    return df[["date", "label", "token0", "token1", "S", "log_ret", "liquidity",
               "volumeUSD", "feesUSD", "tvlUSD", "price_y_usd", "open", "high", "low", "close"]]


def main():
    panels = {}
    for cat, label, addr, t0, t1, fee in flat_pools():
        df = build_pool_panel(label, t0, t1)
        df["category"] = cat
        df["fee_tier_bps"] = fee
        panels[label] = df
        out = PROCESSED_DIR / f"panel_{label}.csv"
        df.to_csv(out, index=False)
        print(f"{label:20s} {cat:14s} {len(df):5d} rows  "
              f"S range [{df['S'].min():.6g}, {df['S'].max():.6g}]  "
              f"missing_price_y={df['price_y_usd'].isna().sum()}")

    all_panels = pd.concat(panels.values(), ignore_index=True)
    all_panels.to_csv(PROCESSED_DIR / "panel_all.csv", index=False)
    print(f"\nWrote combined panel: {len(all_panels)} rows -> panel_all.csv")


if __name__ == "__main__":
    main()
