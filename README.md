# Uniswap V3 LP Profitability: Crypto-Crypto vs. Crypto-Stable (2023-2026)

A real-data deep dive into whether liquidity providers do better in
crypto-crypto pools (e.g. WBTC-WETH), crypto-stable pools (e.g. USDC-WETH), or
just lending on Aave v3 instead — extending the closed-form model from
Heimbach, Schertenleib & Wattenhofer, *"Risks and Returns of Uniswap V3
Liquidity Providers"* (arXiv:2205.08904) from an 11-month 2021-2022 snapshot
to a ~3-year real historical backtest with exact on-chain fee accounting.

**Start here:**
- [`reports/research_report.md`](reports/research_report.md) /
  [`reports/research_report.pdf`](reports/research_report.pdf) — full
  write-up, methodology, findings, limitations.
- [`notebooks/`](notebooks/) — five notebooks that walk through the analysis
  step by step with executed outputs (`01_data_collection.ipynb` through
  `05_aave_benchmark_and_ranking.ipynb`).
- [`dashboard/index.html`](dashboard/index.html) — interactive summary
  dashboard (also published as a Claude artifact during this session).

## Headline findings

1. **Width × duration interact.** A moderate range (α≈1.5-2×) dominates both
   tighter and much wider ranges — but only for year-long holds; for
   week-long holds, width barely matters.
2. **"Crypto-crypto" is the wrong risk axis.** LINK-WETH (crypto-crypto) ranks
   #2 of 9 pools risk-adjusted; WBTC-WETH (also crypto-crypto) ranks dead
   last. Pair correlation drives risk, not the category label.
3. **Aave is a real floor.** The best Uniswap V3 strategies beat Aave's
   stablecoin supply APY by 2-3× on average, but with a real 5th-percentile
   outcome near -13% — a drawdown no Aave lender saw over this window.
4. **WBTC-WETH was the worst pool** in the universe, on both fee tiers —
   persistent BTC/ETH divergence over 2023-2026 generated impermanent loss
   that fees never fully offset.

## Data (all real, no synthetic/simulated inputs)

| Source | What | Script |
|---|---|---|
| Uniswap V3 subgraph (The Graph gateway) | daily volume, fees, TVL, active liquidity for 9 pools | `src/fetch_uniswap.py` |
| DefiLlama `coins.llama.fi` | daily USD prices, 6 tokens | `src/fetch_prices.py` |
| DefiLlama `yields.llama.fi` | daily Aave v3 supply APY, 4 assets | `src/fetch_aave.py` |

Pool universe: **crypto-crypto** (WBTC-WETH ×2 fee tiers, LINK-WETH),
**crypto-stable** (USDC-WETH ×2 fee tiers, DAI-WETH), **stable-stable**
(USDC-USDT, DAI-USDC ×2 fee tiers) — see `src/config.py` for exact addresses.

## Reproducing this analysis

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Create a `.env` file with a [The Graph](https://thegraph.com/studio/) API key:

```
GRAPH_API_KEY=your_key_here
```

Then, from `src/`:

```bash
python3 fetch_uniswap.py      # ~9 pools, full history from launch
python3 fetch_prices.py       # 6 tokens, DefiLlama (no key needed)
python3 fetch_aave.py         # 4 assets, DefiLlama (no key needed)
python3 prepare_data.py       # merge + unit-normalize -> data/processed/panel_*.csv
python3 backtest.py           # 52,864 simulated positions -> backtest_results.csv
python3 risk_stats.py         # daily-return volatility & CVaR for lifetime >= 30d positions
python3 make_figures.py       # 10 figures -> reports/figures/
python3 aave_benchmark.py     # Figure 11 + Aave comparison tables
python3 pool_ranking.py       # Figure 12 + final pool_ranking.csv
python3 build_dashboard.py    # rebuild dashboard/index.html after any data change
```

Notebooks can be re-executed with:

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb
```

## Repository layout

```
src/            data fetchers, IL/fee models, backtest engine, figure generation
data/raw/       cached API responses (gitignored, regenerate via fetch_*.py)
data/processed/ merged panels, backtest results, risk stats, final rankings
notebooks/      narrated walkthrough (5 notebooks, executed)
reports/        research_report.md / .pdf + all figures
dashboard/      interactive HTML summary (template.html is the editable source)
```

## Limitations

Fee accrual uses each day's *closing* active liquidity as a proxy for the
(unobserved) intraday average; no gas/rebalancing costs or entry slippage are
modeled; the pool universe is today's largest/most liquid pools (survivorship);
the Aave benchmark is supply-side only. See `reports/research_report.md` §5
for the full list. **This is a historical-data methodology study, not
investment advice.**
