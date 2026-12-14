"""Step 6: design a pay-fixed swap hedge that offsets the book's key-rate DV01.

The rule, pillar by pillar:

    hedge notional = - (book key-rate DV01 at pillar k) / (DV01 of $1 of a k-year par payer swap)

Why can we solve each pillar on its own? A par swap struck at today's k-year
rate only has risk at pillar k (proved by a test in Step 5). So the 2y hedge
doesn't disturb the 3y pillar, and so on: five separate one-line problems
instead of one big simultaneous system.

The 3M and 6M "swaps" stand in for what a desk would really use at the very
short end (FRAs, bank bill futures); the maths is the same.
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from src.curve import DiscountCurve, bootstrap
from src.risk import ValueFunction, bump_par_rates
from src.swap import par_rate, price_swap


@dataclass(frozen=True)
class HedgeSwap:
    maturity: float  # years
    notional: float  # dollars
    fixed_rate: float  # decimals; struck at today's par rate, so worth 0 on day one

    def value(self, curve: DiscountCurve) -> float:
        """PV to the bank, which PAYS fixed."""
        return price_swap(self.notional, self.fixed_rate, self.maturity, pay_fixed=True, curve=curve).pv


def pillar_dv01(value: ValueFunction, par_rates: pd.Series, pillar: float, bp: float = 1.0) -> float:
    """Key-rate DV01 at one pillar only (cheaper than computing all of them)."""
    base = value(bootstrap(par_rates))
    return (value(bootstrap(bump_par_rates(par_rates, bp, pillar))) - base) / bp


def design_hedge(
    book_krd: pd.Series,
    par_rates: pd.Series,
    min_dv01: float = 1_000.0,
) -> list[HedgeSwap]:
    """One par payer swap per pillar where |book key-rate DV01| > min_dv01 ($/bp).

    Smaller exposures are left unhedged on purpose: a desk wouldn't trade a swap
    to remove $86/bp. Whatever is skipped shows up as residual risk.
    """
    curve = bootstrap(par_rates)
    hedges = []
    for pillar, book_risk in book_krd.items():
        if abs(book_risk) <= min_dv01:
            continue
        K = par_rate(pillar, curve)
        unit_swap = HedgeSwap(pillar, 1.0, K)  # $1 notional
        dv01_per_dollar = pillar_dv01(unit_swap.value, par_rates, pillar)
        hedges.append(HedgeSwap(pillar, -book_risk / dv01_per_dollar, K))
    return hedges


def portfolio_value(book_value: ValueFunction, hedges: list[HedgeSwap]) -> ValueFunction:
    """Value function for book + hedges, so the Step 5 risk tools work on it unchanged."""
    return lambda curve: book_value(curve) + sum(h.value(curve) for h in hedges)


def hedge_table(hedges: list[HedgeSwap]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "tenor": [f"{h.maturity:g}y" for h in hedges],
            "notional_$m": [h.notional / 1e6 for h in hedges],
            "pay_fixed_rate_%": [h.fixed_rate * 100 for h in hedges],
        }
    ).set_index("tenor")
