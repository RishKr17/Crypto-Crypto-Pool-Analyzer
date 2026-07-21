"""Central configuration: pool universe, token universe, date range."""
import os
from pathlib import Path
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

GRAPH_API_KEY = os.environ.get("GRAPH_API_KEY", "")
UNISWAP_V3_SUBGRAPH_ID = "5zvR82QoaXYFyDEKLZ9t6v9adgnptxYpKpSbxtgVENFV"
SUBGRAPH_URL = f"https://gateway.thegraph.com/api/{GRAPH_API_KEY}/subgraphs/id/{UNISWAP_V3_SUBGRAPH_ID}"

RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
FIGURES_DIR = ROOT / "reports" / "figures"
for d in (RAW_DIR, PROCESSED_DIR, FIGURES_DIR):
    d.mkdir(parents=True, exist_ok=True)

# Analysis window: paper covers May 2021 - Mar 2022. We extend with the
# "preceding 2-3 years" of real data relative to today.
ANALYSIS_START = "2023-07-01"
ANALYSIS_END = "2026-07-21"

# Pool universe: three categories x three pools each, all Ethereum mainnet,
# addresses verified live against the Uniswap V3 subgraph.
POOLS = {
    # category, label -> (address, token0, token1, fee_tier_bps)
    "crypto-crypto": {
        "WBTC-WETH-0.3%":  ("0xcbcdf9626bc03e24f779434178a73a0b4bad62ed", "WBTC", "WETH", 30),
        "WBTC-WETH-0.05%": ("0x4585fe77225b41b697c938b018e2ac67ac5a20c0", "WBTC", "WETH", 5),
        "LINK-WETH-0.3%":  ("0xa6cc3c2531fdaa6ae1a3ca84c2855806728693e8", "LINK", "WETH", 30),
    },
    "crypto-stable": {
        "USDC-WETH-0.3%":  ("0x8ad599c3a0ff1de082011efddc58f1908eb6e6d8", "USDC", "WETH", 30),
        "USDC-WETH-0.05%": ("0x88e6a0c2ddd26feeb64f039a2c41296fcb3f5640", "USDC", "WETH", 5),
        "DAI-WETH-0.3%":   ("0xc2e9f25be6257c210d7adf0d4cd6e3e881ba25f8", "DAI", "WETH", 30),
    },
    "stable-stable": {
        "USDC-USDT-0.01%": ("0x3416cf6c708da44db2624d63ea0aaef7113527c6", "USDC", "USDT", 1),
        "DAI-USDC-0.01%":  ("0x5777d92f208679db4b9778590fa3cab3ac9e2168", "DAI", "USDC", 1),
        "DAI-USDC-0.05%":  ("0x6c6bc977e13df9b0de53b251522280bb72383700", "DAI", "USDC", 5),
    },
}

def flat_pools():
    """Yield (category, label, address, token0, token1, fee_bps)."""
    for cat, pools in POOLS.items():
        for label, (addr, t0, t1, fee) in pools.items():
            yield cat, label, addr, t0, t1, fee

TOKEN_DECIMALS = {
    "WETH": 18, "WBTC": 8, "USDC": 6, "USDT": 6, "DAI": 18, "LINK": 18,
}

# DefiLlama coingecko ids for price history (coins.llama.fi uses coingecko: prefix)
COINGECKO_IDS = {
    "WETH": "ethereum",
    "WBTC": "wrapped-bitcoin",
    "USDC": "usd-coin",
    "USDT": "tether",
    "DAI": "dai",
    "LINK": "chainlink",
}

# DefiLlama yields pool ids for Aave v3 Ethereum supply-side benchmark
# (looked up live from https://yields.llama.fi/pools, project == "aave-v3", chain == "Ethereum",
# selecting the highest-TVL pool entry per asset)
AAVE_V3_ETHEREUM_POOLS = {
    "USDC": "aa70268e-4b52-42bf-a116-608b370f9501",
    "DAI": "3665ee7e-6c5d-49d9-abb7-c47ab5d9d4ac",
    "WETH": "e880e828-ca59-4ec6-8d4f-27182a4dc23d",
    "WBTC": "7e382157-b1bc-406d-b17b-facba43b716e",
}
