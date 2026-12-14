"""Step 8: borrower prepayment, and why it leaves the bank over-hedged when rates fall.

Borrowers repay early for two reasons:
  - always: selling the house, refinancing for other reasons      -> a base CPR
  - extra when market rates fall below their loan rate: refinancing -> CPR rises

So the book's size depends on rates, but the swaps' notionals don't. When rates
fall, the book shrinks and the bank keeps paying fixed on swaps that no longer
have loans behind them: it is OVER-HEDGED, exactly when that hurts.

CPR model (all parameters are ASSUMPTIONS, labelled as such in the report):

    CPR(shift) = min(base + slope x max(0, -shift_2y / 100), cap)

i.e. 10% a year normally, +10 points for each 100bp that 2y rates fall, capped at 40%.
Rates rising doesn't push CPR below the base: people still move house.

Australian detail worth knowing: breaking a fixed loan triggers break costs,
which damp refinancing. A fuller model would subtract the break cost from the
refinancing incentive.
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from src.book import MortgageBucket, book_cashflows, value_cashflows
from src.curve import bootstrap
from src.hedge import HedgeSwap, design_hedge, portfolio_value
from src.risk import key_rate_dv01


@dataclass(frozen=True)
class PrepaymentModel:
    base_cpr: float = 0.10  # ASSUMPTION: 10% a year
    slope_per_100bp: float = 0.10  # ASSUMPTION: +10 points per 100bp fall in rates
    cap: float = 0.40  # ASSUMPTION: refinancing can't exceed 40% a year

    def cpr(self, shift_2y_bp: float) -> float:
        incentive = max(0.0, -shift_2y_bp / 100)  # only falling rates create an incentive
        return min(self.base_cpr + self.slope_per_100bp * incentive, self.cap)


# Two named cases (both ASSUMPTIONS; compare them in the report):
#
# STRESS: US-style refinancing. Borrowers refinance freely when rates fall.
STRESS_MODEL = PrepaymentModel(base_cpr=0.10, slope_per_100bp=0.10, cap=0.40)
#
# AUSTRALIAN: fixed-rate borrowers mostly wait for the fixed term to end
# (observed at the brokerage). Breaking a fixed loan triggers a break cost of
# roughly the lender's mark-to-market loss, which wipes out most of the gain
# from refinancing. What's left: house sales (the base CPR) and the limited
# extra repayments lenders allow on fixed loans, so the response is much weaker.
AUSTRALIAN_MODEL = PrepaymentModel(base_cpr=0.10, slope_per_100bp=0.025, cap=0.20)


def outstanding_balance(cashflows: pd.DataFrame, months: int = 36) -> pd.Series:
    """Fixed-rate balance still on the book at the start of each month."""
    return cashflows.groupby("month")["balance_start"].sum().reindex(range(1, months + 1), fill_value=0.0)


def hedge_notional_profile(hedges: list[HedgeSwap], months: int = 36) -> pd.Series:
    """Total swap notional still alive in each month."""
    m = pd.RangeIndex(1, months + 1, name="month")
    return pd.Series([sum(h.notional for h in hedges if mm / 12 <= h.maturity + 1e-9) for mm in m], index=m)


def build_hedge(buckets: list[MortgageBucket], par_rates: pd.Series, cpr: float) -> list[HedgeSwap]:
    """Key-rate hedge for the book's cash flows at a given CPR.
    cpr=0 -> hedge the CONTRACTUAL balance (Step 6). cpr=base -> hedge the EXPECTED balance."""
    cf = book_cashflows(buckets, cpr)
    krd = key_rate_dv01(lambda c: value_cashflows(cf, c), par_rates)
    return design_hedge(krd, par_rates)


def scenario_pnl(
    buckets: list[MortgageBucket],
    par_rates: pd.Series,
    shift_bp: pd.Series,
    model: PrepaymentModel,
    hedges: list[HedgeSwap],
) -> dict[str, float]:
    """Value change of book and hedge when the curve shifts AND prepayments react to it.

    Today the book is valued at the base CPR. After the shock it's valued at the
    CPR the shock causes, on the shocked curve.
    """
    base_curve = bootstrap(par_rates)
    shocked_curve = bootstrap(par_rates + shift_bp / 10_000)
    cf_today = book_cashflows(buckets, model.base_cpr)
    cf_after = book_cashflows(buckets, model.cpr(shift_bp[2.0]))

    book_pnl = value_cashflows(cf_after, shocked_curve) - value_cashflows(cf_today, base_curve)
    hedge_value = portfolio_value(lambda c: 0.0, hedges)
    hedge_pnl = hedge_value(shocked_curve) - hedge_value(base_curve)
    return {"cpr": model.cpr(shift_bp[2.0]), "book": book_pnl, "hedge": hedge_pnl, "net": book_pnl + hedge_pnl}
