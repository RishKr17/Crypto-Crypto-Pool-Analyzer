"""Fetch daily historical supply APY + TVL for Aave v3 Ethereum markets from
DefiLlama's free yields API (no key required). Used as the "just supply,
no impermanent loss" benchmark against Uniswap V3 LP returns.
"""
import requests
import pandas as pd

from config import RAW_DIR, AAVE_V3_ETHEREUM_POOLS

CHART_URL = "https://yields.llama.fi/chart/{pool_id}"


def fetch_aave_series(pool_id: str) -> pd.DataFrame:
    r = requests.get(CHART_URL.format(pool_id=pool_id), timeout=30)
    r.raise_for_status()
    payload = r.json()
    df = pd.DataFrame(payload["data"])
    if df.empty:
        return df
    df["date"] = pd.to_datetime(df["timestamp"]).dt.normalize()
    keep = ["date", "tvlUsd", "apy", "apyBase", "apyReward"]
    for c in keep:
        if c not in df.columns:
            df[c] = None
    return df[keep].sort_values("date").reset_index(drop=True)


def main():
    for asset, pool_id in AAVE_V3_ETHEREUM_POOLS.items():
        out_path = RAW_DIR / f"aave_{asset}.csv"
        print(f"Fetching Aave v3 {asset} supply APY history ...", end=" ", flush=True)
        df = fetch_aave_series(pool_id)
        df.to_csv(out_path, index=False)
        print(f"{len(df)} days -> {out_path.name}")


if __name__ == "__main__":
    main()
