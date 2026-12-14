"""Step 2: bootstrap a discount curve from par swap rates.

The idea in one line: solve for one discount factor at a time, shortest
maturity first, so that each input swap is worth exactly zero.

A par swap is worth zero, so for maturity T with par rate S(T):

    fixed leg PV  = S(T) * sum_i tau_i * D(t_i)
    float leg PV  = 1 - D(T)                      (single-curve, per $1 notional)
    swap PV       = fixed - float = 0

When we reach maturity T, every D(t) up to the previous pillar is already
known. The only unknown is D(T). But payment dates *between* the previous
pillar and T (e.g. 4.5y inside the 5y swap) need a D too, and that comes from
interpolating towards the unknown D(T). So we can't just rearrange a formula;
we solve "swap PV = 0" for D(T) with a 1-D root finder.

Interpolation: log-linear on discount factors. Between two pillars, ln D(t)
is a straight line, which means a constant forward rate on each segment.
It's the standard simple choice: D stays positive and decreasing whenever
forwards are positive, and it's local (moving one pillar only changes the
curve next to it), which keeps key-rate DV01s in Step 5 clean.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from src.schedule import payment_times


@dataclass(frozen=True)
class DiscountCurve:
    """A curve defined by discount factors at pillar times, log-linear in between."""

    times: np.ndarray  # pillar times in years, starting at 0
    dfs: np.ndarray  # discount factors at those times, dfs[0] = 1

    def df(self, t: float | np.ndarray) -> float | np.ndarray:
        """Discount factor D(t). Flat forward beyond the last pillar."""
        t = np.asarray(t, dtype=float)
        log_df = np.interp(t, self.times, np.log(self.dfs))
        # np.interp clamps beyond the last pillar; extend with the last segment's forward instead
        beyond = t > self.times[-1]
        if np.any(beyond):
            last_fwd = -(np.log(self.dfs[-1]) - np.log(self.dfs[-2])) / (self.times[-1] - self.times[-2])
            log_df = np.where(beyond, np.log(self.dfs[-1]) - last_fwd * (t - self.times[-1]), log_df)
        out = np.exp(log_df)
        return float(out) if out.ndim == 0 else out

    def zero_rate(self, t: float | np.ndarray) -> float | np.ndarray:
        """Continuously-compounded zero rate z(t) = -ln D(t) / t."""
        t = np.asarray(t, dtype=float)
        return -np.log(self.df(t)) / t

    def forward_rate(self, t1: float, t2: float) -> float:
        """Continuously-compounded forward rate between t1 and t2."""
        return float(np.log(self.df(t1) / self.df(t2)) / (t2 - t1))

    def shifted(self, bp: float) -> "DiscountCurve":
        """Parallel shift of all zero rates by `bp` basis points (used for DV01 later)."""
        dz = bp / 10_000
        return DiscountCurve(self.times, self.dfs * np.exp(-dz * self.times))


def par_swap_rate(curve: DiscountCurve, maturity: float) -> float:
    """S(T) = (1 - D(T)) / sum_i tau_i D(t_i), with AUD payment frequency."""
    times = payment_times(maturity)
    tau = np.diff(np.concatenate([[0.0], times]))
    annuity = np.sum(tau * curve.df(times))
    return float((1 - curve.df(maturity)) / annuity)


def bootstrap(par_rates: pd.Series) -> DiscountCurve:
    """Build a DiscountCurve from par swap rates (index = maturity in years, values = decimals).

    Pillars are the input maturities. Each pillar's D is solved so its swap reprices to par.
    """
    par_rates = par_rates.sort_index()
    times = [0.0]
    dfs = [1.0]

    for maturity, rate in par_rates.items():
        maturity = float(maturity)

        def swap_pv(d_T: float) -> float:
            trial = DiscountCurve(np.array([*times, maturity]), np.array([*dfs, d_T]))
            return par_swap_rate(trial, maturity) - rate  # zero when the swap prices at par

        # D(T) must lie in (0, 1] for non-negative rates; bracket generously for safety.
        d_T = brentq(swap_pv, 1e-6, 1.5, xtol=1e-15, rtol=1e-15)
        times.append(maturity)
        dfs.append(d_T)

    return DiscountCurve(np.array(times), np.array(dfs))
