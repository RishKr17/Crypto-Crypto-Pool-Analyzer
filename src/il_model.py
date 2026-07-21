"""Closed-form Uniswap V3 concentrated-liquidity math, following the
derivation in Heimbach, Schertenleib & Wattenhofer, "Risks and Returns of
Uniswap V3 Liquidity Providers" (arXiv:2205.08904), Section 4.1.

Convention (matches the paper and the Uniswap V3 subgraph):
  - Pool holds X-tokens (token0) and Y-tokens (token1).
  - Marginal price S = y/x (units of Y per unit of X). This is exactly the
    subgraph's `token1Price` field, and matches the units used internally
    for the subgraph's `liquidity` field -- so mixing S from this module
    with a pool's real `liquidity` series is unit-consistent.
  - All position values V() are returned in Y-token units. Multiply by the
    USD price of the Y-token (token1) at the same timestamp to get USD.
"""
import numpy as np


def real_reserves(S, L, Sl, Su):
    """Real (x, y) reserves of a liquidity-L position in range [Sl, Su]
    when the pool's marginal price is S. Vectorized over S.
    Eq. (1) and (2) in the paper.
    """
    S = np.asarray(S, dtype=float)
    below = S < Sl
    above = S >= Su
    inside = ~below & ~above

    x = np.where(
        below, L * (1 / np.sqrt(Sl) - 1 / np.sqrt(Su)),
        np.where(inside, L * (1 / np.sqrt(np.clip(S, 1e-300, None)) - 1 / np.sqrt(Su)), 0.0),
    )
    y = np.where(
        below, 0.0,
        np.where(inside, L * (np.sqrt(np.clip(S, 0, None)) - np.sqrt(Sl)), L * (np.sqrt(Su) - np.sqrt(Sl))),
    )
    return x, y


def position_value(S, L, Sl, Su):
    """V(S) = S*x + y, the mark-to-market value of the position (in Y units)
    at marginal price S, for a position with liquidity L in [Sl, Su]."""
    x, y = real_reserves(S, L, Sl, Su)
    return S * x + y


def liquidity_for_value(V0, S0, Sl, Su):
    """Solve for the liquidity L such that position_value(S0, L, Sl, Su) == V0."""
    per_unit_L = position_value(S0, 1.0, Sl, Su)
    return V0 / per_unit_L


def hold_value(S0, S1, Sl, Su, L):
    """Value (in Y units) at price S1 of the *original* token amounts a
    liquidity-L position held at entry price S0 (i.e. just holding x0, y0)."""
    x0, y0 = real_reserves(S0, L, Sl, Su)
    return S1 * x0 + y0


def impermanent_loss(S0, S1, Sl, Su):
    """IL(S0, S1, Sl, Su) as in the paper: (V_pos - V_hold) / V_hold, with L
    normalized away since IL is scale-invariant in L."""
    L = 1.0
    v_pos = position_value(S1, L, Sl, Su)
    v_hold = hold_value(S0, S1, Sl, Su, L)
    return (v_pos - v_hold) / v_hold


def lp_return(S0, S1, Sl, Su, fees_in_y_units):
    """Eq. (3): R = (V_pos + F - V_hold) / V_hold, all in Y-token units."""
    L = 1.0
    v_pos = position_value(S1, L, Sl, Su)
    v_hold = hold_value(S0, S1, Sl, Su, L)
    return (v_pos + fees_in_y_units - v_hold) / v_hold


def bounds_from_alpha(S0, alpha):
    """Symmetric-in-log-price range used throughout the paper's simulations:
    Sl = S0/alpha, Su = S0*alpha."""
    return S0 / alpha, S0 * alpha


def is_in_range(S, Sl, Su):
    return (S >= Sl) & (S < Su)


# --- risk statistics -------------------------------------------------------

def cvar(returns, level=0.05):
    """Conditional Value at Risk: mean of the worst `level` fraction of
    returns (Rockafellar & Uryasev 2000), as used in the paper's Figure 17."""
    returns = np.asarray(returns, dtype=float)
    returns = returns[~np.isnan(returns)]
    if returns.size == 0:
        return np.nan
    k = max(1, int(np.ceil(level * returns.size)))
    worst = np.sort(returns)[:k]
    return worst.mean()


def sharpe_like(returns, freq=365):
    """Annualized mean/vol ratio of daily returns (no risk-free adjustment,
    matching the paper's risk/return framing in Figure 16)."""
    returns = np.asarray(returns, dtype=float)
    returns = returns[~np.isnan(returns)]
    if returns.size < 2 or returns.std(ddof=1) == 0:
        return np.nan
    return (returns.mean() * freq) / (returns.std(ddof=1) * np.sqrt(freq))
