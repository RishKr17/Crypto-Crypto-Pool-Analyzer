"""Fee-accrual model for a simulated LP position, calibrated on REAL daily
pool data (feesUSD earned by the whole pool, and the pool's real in-range
active liquidity depth) rather than the paper's simplified analytical
approximation (Section 4.2, F ~ T_ITM/alpha).

Because the subgraph's `liquidity` field is the pool's total active liquidity
at the current tick (same units as il_model's L, since both are derived from
the same S = token1/token0 convention), a small simulated position with
liquidity L_pos earns, on each day the price is within her range:

    fee_share(t) = feesUSD(t) * L_pos / (liquidity(t) + L_pos)

This is the exact pro-rata rule Uniswap V3 uses on-chain (fees are split
proportional to in-range liquidity), so this is a first-principles model,
not a curve-fit -- the only approximation is using the day's *closing*
active liquidity as a stand-in for the (unobserved intraday) average.
"""
import numpy as np
import pandas as pd

from il_model import position_value, is_in_range


def simulate_position(panel: pd.DataFrame, entry_idx: int, alpha: float,
                       holding_days: int, notional_usd: float = 10_000.0):
    """Simulate one LP position opened on panel.iloc[entry_idx] with range
    width alpha (Sl=S0/alpha, Su=S0*alpha), held for `holding_days` calendar
    rows (or until the data runs out). Returns a result dict or None if the
    window doesn't fit.
    """
    end_idx = entry_idx + holding_days
    if end_idx >= len(panel):
        return None

    window = panel.iloc[entry_idx:end_idx + 1].reset_index(drop=True)
    S0 = window["S"].iloc[0]
    if not np.isfinite(S0) or S0 <= 0:
        return None
    Sl, Su = S0 / alpha, S0 * alpha

    # Size the position so its value at entry equals notional_usd.
    per_unit_L_y = position_value(S0, 1.0, Sl, Su)
    price_y0 = window["price_y_usd"].iloc[0]
    if per_unit_L_y <= 0 or not np.isfinite(price_y0) or price_y0 <= 0:
        return None
    L_pos = (notional_usd / price_y0) / per_unit_L_y

    S = window["S"].values
    fees = window["feesUSD"].values
    liq = window["liquidity"].values
    price_y = window["price_y_usd"].values

    in_range = is_in_range(S, Sl, Su)
    fee_share_usd = np.where(in_range & (liq + L_pos > 0),
                              fees * L_pos / np.maximum(liq + L_pos, 1e-30), 0.0)
    cum_fees_usd = fee_share_usd.sum()

    S1 = S[-1]
    v_pos_y = position_value(S1, L_pos, Sl, Su)
    v_pos_usd = v_pos_y * price_y[-1]

    # hold value: original token amounts at S0, marked at S1, in USD (price_y at t1)
    from il_model import hold_value
    v_hold_y = hold_value(S0, S1, Sl, Su, L_pos)
    v_hold_usd = v_hold_y * price_y[-1]

    il = (v_pos_y * price_y[-1] - v_hold_usd) / v_hold_usd if v_hold_usd else np.nan
    total_return = (v_pos_usd + cum_fees_usd - v_hold_usd) / v_hold_usd if v_hold_usd else np.nan

    n_days = len(window) - 1
    itm_fraction = in_range[:-1].mean() if n_days > 0 else np.nan
    daily_returns = None
    if n_days > 0:
        # simple daily mark-to-market return series for volatility/CVaR stats
        v_series_y = position_value(S, L_pos, Sl, Su)
        v_series_usd = v_series_y * price_y
        fee_cum_series = np.cumsum(fee_share_usd)
        equity = v_series_usd + fee_cum_series
        daily_returns = np.diff(equity) / equity[:-1]

    return {
        "label": window["label"].iloc[0],
        "category": window["category"].iloc[0],
        "fee_tier_bps": window["fee_tier_bps"].iloc[0],
        "entry_date": window["date"].iloc[0],
        "exit_date": window["date"].iloc[-1],
        "holding_days": n_days,
        "alpha": alpha,
        "S0": S0,
        "S1": S1,
        "price_change_pct": (S1 / S0 - 1) * 100,
        "impermanent_loss_pct": il * 100,
        "fees_earned_usd": cum_fees_usd,
        "fees_pct_of_notional": cum_fees_usd / notional_usd * 100,
        "net_return_pct": total_return * 100,
        "itm_fraction": itm_fraction,
        "final_value_usd": v_pos_usd + cum_fees_usd,
        "daily_returns": daily_returns,
    }
