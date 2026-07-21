"""Fetch daily historical USD prices for every token in the universe from
DefiLlama's free coins.llama.fi historical API (no key required). Paginates
in <=500-point chunks since the API caps span at 500 per request.
"""
import time
import datetime as dt
import requests
import pandas as pd

from config import RAW_DIR, COINGECKO_IDS, ANALYSIS_START

BASE = "https://coins.llama.fi/chart/coingecko:{cg_id}"
MAX_SPAN = 500  # API hard limit per request


def fetch_price_series(cg_id: str, start_ts: int) -> pd.DataFrame:
    rows = []
    cursor = start_ts
    now_ts = int(dt.datetime.now(dt.timezone.utc).timestamp())
    while cursor < now_ts:
        url = BASE.format(cg_id=cg_id)
        params = {"start": cursor, "span": MAX_SPAN, "period": "1d"}
        r = requests.get(url, params=params, timeout=30)
        r.raise_for_status()
        payload = r.json()
        prices = payload.get("coins", {}).get(f"coingecko:{cg_id}", {}).get("prices", [])
        if not prices:
            break
        rows.extend(prices)
        last_ts = prices[-1]["timestamp"]
        if last_ts <= cursor:
            break
        cursor = last_ts + 1
        time.sleep(0.15)
    df = pd.DataFrame(rows).drop_duplicates(subset="timestamp")
    if df.empty:
        return df
    df["date"] = pd.to_datetime(df["timestamp"], unit="s").dt.normalize()
    return df[["date", "price"]].sort_values("date").reset_index(drop=True)


def main():
    start_ts = int(pd.Timestamp(ANALYSIS_START, tz="UTC").timestamp())
    for symbol, cg_id in COINGECKO_IDS.items():
        out_path = RAW_DIR / f"price_{symbol}.csv"
        print(f"Fetching price history for {symbol} ({cg_id}) ...", end=" ", flush=True)
        df = fetch_price_series(cg_id, start_ts)
        df.to_csv(out_path, index=False)
        print(f"{len(df)} days -> {out_path.name}")


if __name__ == "__main__":
    main()
