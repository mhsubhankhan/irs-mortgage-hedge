"""Step 7: stress tests. Revalue the book, the hedge and the net position under curve shocks.

Two lenses, the same two APRA asks banks to use for IRRBB (APS 117):

1. Economic value (EVE): the change in present value today.
       P&L = V(shocked curve) - V(base curve), by full revaluation.

2. Earnings (NII): net interest income over the next 3 years.
       Each month:  mortgage interest received (fixed)
                  - funding cost  = balance x floating rate      (rises with rates)
                  + swap net      = notional x (floating - fixed) (rises with rates)
   We assume the shock happens today and floating rates then follow the
   shocked curve's forward rates. Funding is at BBSW flat (no spread).

Scenarios are shifts to the PAR RATES (market quotes), in basis points by pillar,
then re-bootstrapped. Historical scenarios take the actual change in each
quote between two dates and apply it to today's curve.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.curve import DiscountCurve, bootstrap
from src.hedge import HedgeSwap
from src.risk import ValueFunction

# ---------- scenario definitions (shift in bp per pillar) ----------


def parallel(par_rates: pd.Series, bp: float) -> pd.Series:
    return pd.Series(bp, index=par_rates.index)


def twist(par_rates: pd.Series, short_bp: float, long_bp: float, short_end: float = 0.25, long_end: float = 5.0) -> pd.Series:
    """Linear between short_end (short_bp) and long_end (long_bp), flat outside.
    Steepener: short -50 / long +50. Flattener: short +50 / long -50.
    The pivot sits in between (about 2.6y with the defaults)."""
    t = par_rates.index.to_numpy(dtype=float)
    return pd.Series(np.interp(t, [short_end, long_end], [short_bp, long_bp]), index=par_rates.index)


def historical(par_rates_by_date: dict[str, pd.Series], start: str, end: str) -> pd.Series:
    """Actual change in each par quote between two dates, in bp."""
    return (par_rates_by_date[end] - par_rates_by_date[start]) * 10_000


# ---------- economic value ----------


def revalue(value: ValueFunction, par_rates: pd.Series, shift_bp: pd.Series) -> float:
    """P&L from shifting the par quotes by shift_bp, by full revaluation."""
    return value(bootstrap(par_rates + shift_bp / 10_000)) - value(bootstrap(par_rates))


def dv01_estimate(key_rate_dv01: pd.Series, shift_bp: pd.Series) -> float:
    """First-order estimate: sum over pillars of KRD x shift. Good for small moves only."""
    return float((key_rate_dv01 * shift_bp).sum())


# ---------- earnings (NII) ----------


def monthly_forward_rates(curve: DiscountCurve, months: int = 36) -> np.ndarray:
    """Simple annualised 1-month forward rate for each month: (D(t-1)/D(t) - 1) x 12."""
    t = np.arange(months + 1) / 12
    d = curve.df(t)
    return (d[:-1] / d[1:] - 1) * 12


def monthly_nii(cashflows: pd.DataFrame, hedges: list[HedgeSwap], curve: DiscountCurve, months: int = 36) -> pd.DataFrame:
    """Month-by-month NII: mortgage interest - funding cost + swap net, in dollars."""
    fwd = monthly_forward_rates(curve, months)
    by_month = cashflows.groupby("month")[["interest", "balance_start"]].sum().reindex(range(1, months + 1), fill_value=0.0)
    m = np.arange(1, months + 1)
    swap_net = np.zeros(months)
    for h in hedges:
        active = (m / 12) <= h.maturity + 1e-9  # swap still alive this month
        swap_net += np.where(active, h.notional * (fwd - h.fixed_rate) / 12, 0.0)
    out = pd.DataFrame(
        {
            "interest": by_month["interest"].to_numpy(),
            "funding": -by_month["balance_start"].to_numpy() * fwd / 12,
            "swap_net": swap_net,
        },
        index=pd.Index(m, name="month"),
    )
    out["nii_unhedged"] = out["interest"] + out["funding"]
    out["nii_hedged"] = out["nii_unhedged"] + out["swap_net"]
    return out
