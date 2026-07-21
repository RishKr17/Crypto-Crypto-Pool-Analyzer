# Crypto-Crypto vs. Crypto-Stable: A Real-Data Deep Dive into Uniswap V3 Liquidity Provider Profitability, with an Aave v3 Yield Benchmark (2023-2026)

*Internal research report. Methodology follows and extends Heimbach, Schertenleib
& Wattenhofer, "Risks and Returns of Uniswap V3 Liquidity Providers"
(arXiv:2205.08904). All figures reference `reports/figures/`; all numbers are
reproducible from `data/raw` and `data/processed` via the scripts in `src/`.*

## Abstract

We extend the closed-form impermanent-loss and return framework of Heimbach et
al. (2022) from a single ~11-month snapshot (May 2021-March 2022) to a full
~3-year historical backtest (July 2023-July 2026) across nine real Uniswap V3
pools, split into three categories: **crypto-crypto** (WBTC-WETH, LINK-WETH —
both assets volatile), **crypto-stable** (USDC-WETH, DAI-WETH — one volatile
asset, one pegged), and **stable-stable** (USDC-USDT, DAI-USDC — both pegged,
reference baseline). Unlike the original paper, which approximates fee income
analytically, we use the Uniswap V3 subgraph's real daily active-liquidity
depth to compute each simulated position's *exact* on-chain fee pro-rata
share. We further benchmark realized LP returns against Aave v3's real
historical supply APY for the same underlying assets — a yield source with no
impermanent loss. Across 52,864 simulated positions we find: (1) range width
and holding period interact — a moderate width (alpha≈1.5-2×) dominates both
tighter and much wider ranges specifically for year-long holds; (2)
"crypto-crypto" is not intrinsically riskier than "crypto-stable" — it depends
entirely on how correlated the pair is, and the correlated WBTC-WETH pair was
in fact the single worst pool in our universe over this period; (3) the best
median-return LP strategies (crypto-stable, alpha=2, 1-year holds, ~15-16% median
annualized net return) outperformed Aave's stablecoin supply APY (~5% mean)
by a wide margin on average, but carried a real 5th-percentile outcome near
**-13%** — a downside Aave lenders never saw.

## 1. Introduction

The paper this work extends asks whether Uniswap V3 liquidity provision is a
retail-accessible activity or a game for sophisticated players, using May
2021-March 2022 data — a period dominated by the 2021 bull-market peak and the
subsequent 2022 drawdown. We ask a narrower, more current question: **over the
last ~3 years, would a liquidity provider have been better off in a
crypto-crypto pool, a crypto-stable pool, or simply lending on Aave — and does
the answer depend on which specific pair, width, and horizon they chose?**

We keep the original paper's mathematical machinery (Section 4) essentially
unchanged — it is a correct closed-form description of Uniswap V3's
concentrated-liquidity mechanics — and change three things: (a) the data is
real, not simulated from a stylized Black-Scholes/GBM model; (b) fee income is
computed from the pool's actual observed fees and actual observed active
liquidity rather than a simplified `F is proportional to T_ITM/alpha` approximation; and (c) we add
Aave v3 as an explicit "no-IL" yield benchmark.

## 2. Data & Methods

### 2.1 Pool universe

| Category | Pool | Fee tier | Pool address (truncated) |
|---|---|---|---|
| Crypto-Crypto | WBTC-WETH | 0.30% | `0xcbcdf962...ad62ed` |
| Crypto-Crypto | WBTC-WETH | 0.05% | `0x4585fe77...5a20c0` |
| Crypto-Crypto | LINK-WETH | 0.30% | `0xa6cc3c25...8693e8` |
| Crypto-Stable | USDC-WETH | 0.30% | `0x8ad599c3...eb6e6d8` |
| Crypto-Stable | USDC-WETH | 0.05% | `0x88e6a0c2...96fcb3f5640` |
| Crypto-Stable | DAI-WETH | 0.30% | `0xc2e9f25b...1ba25f8` |
| Stable-Stable | USDC-USDT | 0.01% | `0x3416cf6c...7113527c6` |
| Stable-Stable | DAI-USDC | 0.01% | `0x5777d92f...c9e2168` |
| Stable-Stable | DAI-USDC | 0.05% | `0x6c6bc977...bb72383700` |

Full, untruncated addresses are defined in `src/config.py`.

Selection criteria: highest-TVL pools among the four largest Ethereum-mainnet
crypto assets (WETH, WBTC, USDC, DAI) plus USDT and LINK for a second,
less-correlated crypto-crypto example — chosen, as in the original paper, so
each category is represented by genuinely liquid, actively-traded pools
rather than long-tail pairs.

![real historical pool prices, 2023-2026.](figures/fig01_price_history.png)

### 2.2 Data sources (all real, all free/public)

1. **Uniswap V3 subgraph**, queried via The Graph's decentralized gateway
   (`src/fetch_uniswap.py`) — daily `volumeUSD`, `feesUSD`, `tvlUSD`, and
   `liquidity` (active in-range liquidity) per pool, full pool history
   (~1,900-2,000 days back to each pool's 2021 launch; analysis window
   sliced to 2023-07-01 -> 2026-07-21).
2. **DefiLlama `coins.llama.fi`** (`src/fetch_prices.py`) — daily USD prices
   for WETH, WBTC, USDC, USDT, DAI, LINK, paginated in 500-day chunks
   (1,117 days retrieved per asset).
3. **DefiLlama `yields.llama.fi`** (`src/fetch_aave.py`) — daily Aave v3
   Ethereum supply APY + TVL for USDC, DAI, WETH, WBTC (1,114-1,262 days).

### 2.3 Price & liquidity convention

We adopt the subgraph's own `token1Price` field as the marginal price
`S = Y/X` (`token1` per `token0`), which is exactly the convention the paper
uses, and which is unit-consistent with the subgraph's raw `liquidity` field
once rescaled for token decimals: `L_human = L_raw / 10^((decimals0 +
decimals1)/2)` (see `src/prepare_data.py`). Position values are computed in
`token1` units via the closed-form real-reserves equations (paper, Eq. 1-2)
and converted to USD using the independently-sourced DefiLlama price series
for `token1` — so the pool's own (potentially briefly stale/arbitrage-lagged)
internal price never leaks into our USD accounting.

### 2.4 Impermanent loss & return (paper Eq. 1-3, `src/il_model.py`)

For a position with liquidity `L` in range `[Sl, Su]`, real reserves are:

```
x(S) = L*(1/sqrt(Sl) - 1/sqrt(Su))              if S < Sl
     = L*(1/sqrt(S)  - 1/sqrt(Su))              if Sl <= S < Su
     = 0                                          if S >= Su

y(S) = 0                                          if S < Sl
     = L*(sqrt(S) - sqrt(Sl))                    if Sl <= S < Su
     = L*(sqrt(Su) - sqrt(Sl))                   if S >= Su
```

`V(S) = S*x(S) + y(S)`; `IL(S0,S1) = (V_pos(S1) - V_hold(S1)) / V_hold(S1)`;
`R = (V_pos + F - V_hold) / V_hold` where `F` is cumulative fees earned. As a
correctness check, our IL formula converges to the textbook Uniswap V2
formula `2*sqrt(S1/S0)/(1+S1/S0) - 1` as alpha->infinity to within numerical precision
(notebook `02_il_and_fee_model.ipynb`).

### 2.5 Fee accrual: a first-principles improvement on the paper's approximation

The paper's Section 4.2 fee model assumes uniform liquidity near the current
price and derives `F is proportional to T_ITM/alpha` because it lacks direct access to real
in-range liquidity depth. We do not need this approximation: Uniswap's own
fee-sharing rule is exact pro-rata among liquidity active at the current
tick, and the subgraph's daily `liquidity` field *is* that quantity. For a
simulated position with liquidity `L_pos`, on any day the price is inside
`[Sl, Su]`:

```
fee_earned(t) = feesUSD(t) * L_pos / (liquidity(t) + L_pos)
```

This is a first-principles calculation calibrated on real fees and real
active-liquidity depth, not a curve fit (`src/fee_model.py`).

### 2.6 Backtest design (`src/backtest.py`, `src/risk_stats.py`)

For every pool, we simulate opening a $10,000-notional position on a
**weekly** grid of entry dates, at **7 range widths** (alpha in {1.05, 1.10, 1.25,
1.50, 2.0, 4.0, 10.0}, with `Sl = S0/alpha`, `Su = S0*alpha`), held for **5 fixed
horizons** (7, 30, 90, 180, 365 days) — **52,864 simulated positions** in
total. For positions held ≥ 30 days we additionally compute the daily
mark-to-market return series, its volatility, and its 5% CVaR (`src/risk_stats.py`),
mirroring the paper's own 30-day minimum-lifetime filter for return-volatility
statistics (its Figures 16-17).

### 2.7 Aave v3 benchmark (`src/aave_benchmark.py`)

We pull Aave v3 Ethereum's real historical supply APY for USDC, DAI, WETH and
WBTC over the same window and compare it directly against the annualized
Uniswap LP return distribution (alpha=2.0, 365-day holds) per category.

## 3. Results

### 3.1 Pool statistics (paper §5.2 analogue — notebook 03)

See **Figure 2** (30-day realized volatility & volume by category) and
**Figure 5** (pool TVL over time). As in the original paper, realized
volatility of the pool's own relative price is markedly *lower* for the
correlated WBTC-WETH pair than for crypto-stable pairs (a volatile asset
priced against a stablecoin) — because BTC and ETH move together far more
than either moves against the US dollar. LINK-WETH, a less-correlated
crypto-crypto pair, shows materially higher relative-price volatility than
WBTC-WETH, illustrating that "crypto-crypto" is not one risk profile — it
spans a wide range depending on the specific pair's correlation.

![30-day realized volatility and volume by category.](figures/fig02_realized_vol_volume.png)

![pool TVL over time by category.](figures/fig05_pool_tvl.png)

### 3.2 Impermanent loss model validation (notebook 02)

**Figures 3-4** reproduce the paper's theoretical IL curves from our own
closed-form implementation (not fit to data), confirming: narrower ranges
(small alpha) increase IL far more steeply for the same relative price move; a
position minted at the edge of its range accrues zero IL while the price
stays outside the range (and also zero fees) until the price re-enters.

![impermanent loss vs. relative price change for several range widths (closed-form).](figures/fig03_il_theory_curves.png)

![IL for a position minted at the edge of its range.](figures/fig04_il_edge_entry.png)

### 3.3 Backtested returns by width and holding period (notebook 04)

**Figure 6** (return vs. width) and **Figure 7** (return vs. holding period)
reproduce the paper's Figures 14-15 pattern on our full multi-year backtest:
narrow ranges dramatically widen the spread of outcomes in both directions.
**Figure 10** (mean return heatmap, width × holding period, by category) shows
a genuine interaction: for 7-30 day holds, width barely matters (returns
cluster near zero); for 180-365 day holds, alpha≈1.5-2× clearly dominates both
tighter and much wider ranges, most visibly in crypto-stable pools where
1-year alpha=2 positions average **+11.9%** vs. **+0.7%** for alpha=1.05 over the same
horizon.

![net return vs. position width, all simulated positions.](figures/fig06_width_vs_return.png)

![net return vs. holding period, all simulated positions.](figures/fig07_lifetime_vs_return.png)

**Figure 8** (risk/return) and **Figure 9** (return vs. 5% CVaR) show — as in
the paper's Figures 16-17 — that stable-stable positions cluster tightly near
zero volatility with a strictly non-negative worst case, while crypto-stable
and crypto-crypto positions show a much wider volatility range, with the
worst-volatility positions generally also the worst performers.

![risk/return of simulated LP positions (lifetime >= 30 days).](figures/fig08_risk_return.png)

![mean return vs. 5% CVaR (tail risk).](figures/fig09_cvar.png)

![mean net return by range width x holding period, by category.](figures/fig10_return_heatmap.png)

### 3.4 Aave v3 benchmark (notebook 05, Figure 11)

| Asset | Aave v3 mean supply APY | Min | Max |
|---|---:|---:|---:|
| USDC | 5.15% | 1.57% | 56.68% |
| DAI | 4.86% | 1.28% | 59.33% |
| WETH | 1.85% | 1.05% | 7.10% |
| WBTC | 0.05% | 0.00% | 0.32% |

| Category (alpha=2.0, 365-day Uniswap LP holds) | Mean | Median | Std | 5th pct | 95th pct |
|---|---:|---:|---:|---:|---:|
| Crypto-Crypto | 3.52% | 5.31% | 10.07% | -15.46% | 16.19% |
| Crypto-Stable | 11.55% | 15.05% | 11.82% | -13.39% | 24.95% |
| Stable-Stable | 0.01% | 0.00% | 0.01% | 0.00% | 0.04% |

Crypto-stable LPing at a moderate width and a one-year horizon beat Aave's
stablecoin supply APY by roughly 2-3x **on average** — but with a 5th
percentile outcome of -13.4%, a drawdown no Aave lender experienced over this
window (Aave's *minimum* observed APY across the whole period was never
negative). This is the central risk/return trade-off of Uniswap V3 LPing made
concrete: the extra return is real, but so is the extra downside, and Aave's
floor is a genuine floor.

![Aave v3 supply APY vs. Uniswap V3 LP net return.](figures/fig11_aave_vs_uniswap.png)

### 3.5 Final pool ranking (notebook 05, Figure 12)

| Rank | Pool | Category | Mean return | Median return | 5% CVaR | Sharpe-like |
|---:|---|---|---:|---:|---:|---:|
| 1 | DAI-USDC 0.05% | Stable-Stable | 0.00% | 0.00% | 0.00% | 2.26 |
| 2 | LINK-WETH 0.3% | Crypto-Crypto | 10.81% | 11.09% | 1.48% | 1.88 |
| 3 | USDC-USDT 0.01% | Stable-Stable | 0.02% | 0.01% | 0.01% | 1.30 |
| 4 | USDC-WETH 0.3% | Crypto-Stable | 11.94% | 15.74% | -12.54% | 1.02 |
| 5 | DAI-WETH 0.3% | Crypto-Stable | 12.68% | 16.50% | -12.41% | 1.01 |
| 6 | DAI-USDC 0.01% | Stable-Stable | 0.00% | 0.00% | 0.00% | 0.92 |
| 7 | USDC-WETH 0.05% | Crypto-Stable | 10.04% | 13.44% | -12.78% | 0.91 |
| 8 | WBTC-WETH 0.3% | Crypto-Crypto | 0.15% | 1.66% | -22.70% | 0.02 |
| 9 | WBTC-WETH 0.05% | Crypto-Crypto | -0.39% | 1.66% | -22.53% | -0.04 |

Two rankings, two different answers:

- **By risk-adjusted return (Sharpe-like):** stable-stable pools and,
  notably, the *crypto-crypto* LINK-WETH pool rise to the top — their return
  volatility is so much lower that even modest returns dominate on a
  risk-adjusted basis.
- **By absolute median annual return:** crypto-stable pools (DAI-WETH,
  USDC-WETH at the 0.3% tier) win clearly at 15-16% median annualized net
  return — but 5th-percentile outcomes near -13% mean this is a real bet, not
  a free lunch.

Both rankings agree that **WBTC-WETH was the worst pool in this universe**,
on both fee tiers — a genuinely counter-intuitive result. Despite both assets
being "real crypto" rather than one being pegged, persistent BTC/ETH
divergence over 2023-2026 (BTC substantially outperforming ETH for extended
stretches) generated impermanent loss that fees never fully offset. This is
the sharpest illustration in our data of the paper's core thesis: naive
category labels ("crypto-crypto should diversify away stablecoin-pair risk")
do not substitute for actually modeling the pair's realized correlation and
relative drift.

![pool profitability ranking, risk-adjusted.](figures/fig12_pool_ranking.png)

### 3.6 Active rebalancing baseline: is narrow-range management worth its gas cost?

Every result above is a **static** position: opened once and held for the
full horizon even if price exits the range (earning zero fees while
out-of-range, and carrying whatever IL has accrued). Real narrow-range LPs
instead **rebalance**: close and reopen a new position centered on the
current price every time the old one exits its band. We add this as an
explicit baseline strategy at a fixed **1000 bps total width**
(`alpha = e^0.05 = 1.05127`, i.e. `Sl = S0/1.05127`, `Su = S0*1.05127` --
almost identical to the tightest width already in the main grid, `alpha=1.05`
at ~976 bps) and simulate a full rebalance loop: each time the price crosses
`Sl` or `Su`, the position is closed (fees + residual value realized), a
**$20 assumed gas cost** is deducted, and a new position of the same 1000 bps
width is opened centered on the new price -- repeated for the whole holding
period (`src/rebalance_backtest.py`).

| Category | 7d | 30d | 90d | 180d | 365d |
|---|---:|---:|---:|---:|---:|
| Crypto-Crypto | -0.31pp | -0.17pp | +0.70pp | **+3.31pp** | **+6.59pp** |
| Crypto-Stable | -0.69pp | +0.08pp | **+3.83pp** | **+6.36pp** | -1.70pp |
| Stable-Stable | ~0pp | ~0pp | ~0pp | ~0pp | ~0pp |

*(pp = percentage points of mean net return, rebalanced strategy minus static
strategy, same width, same entry dates.)*

Mean rebalances per position over the holding period ranged from <1 (7-day
holds) up to **35 (crypto-crypto)** and **57 (crypto-stable)** for 365-day
holds -- i.e., a 1000 bps-wide position on a volatile pair needs to be closed
and reopened roughly once a week, on average, to stay in range for a year.

**Two findings emerge:**
1. **Active rebalancing at this width clearly pays off for 90-180 day
   horizons** -- a static position left to drift out of range and sit idle
   is a real, measurable cost (crypto-stable static positions averaged
   **-5.51%** at 180 days vs. **+0.86%** rebalanced).
2. **At a full year, gas costs catch up with crypto-stable** -- 57 rebalances
   x $20 is over 11% of the $10,000 notional in gas alone, enough to flip the
   365-day comparison (static +9.18% beats rebalanced +7.47%). Crypto-crypto,
   which rebalances less often (35x/year, because BTC/ETH's correlated
   relative price wanders out of a narrow band less frequently -- consistent
   with §3.1), still favors rebalancing at 365 days.

This is the sharpest illustration in this repository of the paper's own
warning that narrow ranges "require active management" -- and that the
management itself has a real, quantifiable cost that can flip the sign of
the comparison depending on the assumed gas price and the pair's volatility.
The $20/rebalance figure is a placeholder for typical L1 Ethereum mint+burn
gas at moderate gas prices; it should be re-parameterized for L2s (far
cheaper, likely tipping every horizon toward rebalancing) or gas spikes
(likely tipping every horizon toward static).

![static vs. active rebalancing at 1000bps width, by category and holding period.](figures/fig13_rebalance_vs_static.png)

## 4. Conclusion

Extending Heimbach et al. (2022) from an 11-month snapshot to a 3-year,
real-data backtest with exact on-chain fee accounting and an explicit Aave v3
benchmark confirms the original paper's central claim — Uniswap V3 LP returns
are highly strategy- and pair-dependent, with meaningful upside only
available at real, sometimes-realized risk — while adding three sharper,
current findings: (1) the width/duration interaction is real and
quantifiable, not just qualitative; (2) "crypto-crypto" vs. "crypto-stable" is
the wrong axis on which to reason about risk — pair correlation is; and (3)
against a genuine no-IL benchmark (Aave v3 supply), the best Uniswap V3
strategies offered meaningfully higher *average* returns, but never removed
the tail risk that makes LPing a fundamentally different bet than lending.

## 5. Limitations

- **Fee model approximation.** We use each day's closing active liquidity as
  a stand-in for the (unobserved) intraday-average active liquidity when
  computing fee pro-rata shares. This is more precise than the paper's
  analytical approximation but still a daily-granularity simplification.
- **No gas costs or rebalancing costs.** Positions are simulated as
  buy-and-hold within a fixed range for the full horizon; real active LPs who
  rebalance would incur gas and re-entry costs not modeled here.
- **No slippage / price-impact modeling** for the simulated position's own
  entry — positions are sized as a negligible fraction of pool liquidity,
  which is realistic for the $10,000 notional used but not for very large
  positions.
- **Survivorship of the pool universe.** All nine pools were chosen because
  they are still among the largest/most liquid pools today; this may
  under-represent pools that failed or were abandoned.
- **Aave benchmark is supply-side only** — it does not capture liquidation
  risk borrowers face, nor does it model an LP who also borrows to lever up.
- **Not investment advice.** This is a methodology and historical-data
  analysis, not a forward-looking recommendation; DeFi protocols carry smart
  contract, oracle, and regulatory risks not quantified here.

## Data & Code

- `src/config.py` — pool universe, token decimals, Aave pool IDs.
- `src/fetch_uniswap.py`, `src/fetch_prices.py`, `src/fetch_aave.py` — data
  collection.
- `src/prepare_data.py` — merges & unit-normalizes the raw data.
- `src/il_model.py` — closed-form IL/return/CVaR math.
- `src/fee_model.py` — single-position simulation with real fee pro-rata.
- `src/backtest.py`, `src/risk_stats.py` — the full rolling-window backtest.
- `src/rebalance_backtest.py`, `src/make_rebalance_figure.py` — the 1000 bps
  active-rebalancing baseline vs. static comparison (§3.6).
- `src/make_figures.py`, `src/aave_benchmark.py`, `src/pool_ranking.py` —
  figures and final synthesis.
- `notebooks/01`-`05` — narrated walkthrough with embedded, executed outputs.

## References

1. L. Heimbach, E. Schertenleib, R. Wattenhofer. "Risks and Returns of
   Uniswap V3 Liquidity Providers." arXiv:2205.08904, 2022.
2. Uniswap V3 Subgraph, The Graph. https://thegraph.com/
3. DefiLlama Yields & Prices API. https://defillama.com/
4. Aave v3 Protocol. https://aave.com/
