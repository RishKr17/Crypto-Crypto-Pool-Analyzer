"""Fetch daily pool-level data (volume, fees, TVL, active liquidity, price) for
every pool in config.POOLS from the Uniswap V3 subgraph, via The Graph's
decentralized gateway. Results are cached to data/raw/uniswap_<label>.csv.
"""
import time
import requests
import pandas as pd

from config import SUBGRAPH_URL, RAW_DIR, flat_pools

PAGE_SIZE = 1000


def fetch_pool_day_data(address: str) -> pd.DataFrame:
    """Paginate poolDayDatas for a single pool address, oldest to newest."""
    rows = []
    last_date = 0
    while True:
        query = """
        {
          poolDayDatas(
            first: %d,
            orderBy: date,
            orderDirection: asc,
            where: {pool: "%s", date_gt: %d}
          ) {
            date
            volumeUSD
            feesUSD
            tvlUSD
            liquidity
            token0Price
            token1Price
            open
            high
            low
            close
          }
        }
        """ % (PAGE_SIZE, address, last_date)
        r = requests.post(SUBGRAPH_URL, json={"query": query}, timeout=60)
        r.raise_for_status()
        payload = r.json()
        if "errors" in payload:
            raise RuntimeError(payload["errors"])
        batch = payload["data"]["poolDayDatas"]
        if not batch:
            break
        rows.extend(batch)
        last_date = batch[-1]["date"]
        if len(batch) < PAGE_SIZE:
            break
        time.sleep(0.2)
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    numeric_cols = ["volumeUSD", "feesUSD", "tvlUSD", "liquidity",
                     "token0Price", "token1Price", "open", "high", "low", "close"]
    for c in numeric_cols:
        df[c] = df[c].astype(float)
    df["date"] = pd.to_datetime(df["date"], unit="s")
    return df.sort_values("date").reset_index(drop=True)


def main():
    for cat, label, addr, t0, t1, fee in flat_pools():
        out_path = RAW_DIR / f"uniswap_{label}.csv"
        print(f"Fetching {label} ({cat}) ...", end=" ", flush=True)
        df = fetch_pool_day_data(addr)
        df.to_csv(out_path, index=False)
        print(f"{len(df)} days -> {out_path.name}")


if __name__ == "__main__":
    main()
