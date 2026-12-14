"""Step 4: a synthetic fixed-rate mortgage book, its cash flows, and its value.

Each loan pays monthly principal-and-interest (P&I) at its fixed rate. When the
fixed period ends, the loan reverts to a variable rate. From the bank's
rate-risk point of view the loan then behaves like a floating-rate asset worth
par, so we treat the outstanding balance at reversion as "repaid" in one
lump (the balloon). Rate risk lives only between today and that date.

So each loan looks exactly like an amortising fixed-rate bond:
    monthly payments for m months, then the remaining balance at month m.

Value of the book = sum over all cash flows of  CF x D(t).

Structure: a bucket (e.g. "2y fixes", $200m) is split into equal cohorts whose
remaining fixed terms are spread month by month across the bucket's range.
That way a bucket's cash flows aren't all lumped on one date.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.curve import DiscountCurve

# ASSUMPTION (placeholder): loans have 25 years of amortisation left.
# This sets the monthly P&I payment; only the first few years matter for rate risk.
DEFAULT_AMORTISATION_YEARS = 25


@dataclass(frozen=True)
class MortgageBucket:
    name: str
    balance: float  # dollars outstanding today
    rate: float  # fixed mortgage rate, decimals (6.0% -> 0.06)
    min_fixed_years: float  # shortest remaining fixed term in the bucket
    max_fixed_years: float  # longest remaining fixed term in the bucket
    amortisation_years: float = DEFAULT_AMORTISATION_YEARS


# RBA F6, FLRHOOFA, Oct 2026: outstanding owner-occupied fixed loans, <=3y residual term.
# F6 gives one rate for the whole <=3y group, so every bucket uses it.
# Scripts read the live value with src.data.mortgage_rate_on(); this is the fallback.
F6_RATE_OCT_2026 = 0.0567


def default_book(rate: float = F6_RATE_OCT_2026) -> list[MortgageBucket]:
    """$500m book: balances and terms are ASSUMPTIONS, the rate is from RBA F6."""
    return [
        MortgageBucket("1y fixes", 150e6, rate, 0.5, 1.0),
        MortgageBucket("2y fixes", 200e6, rate, 1.0, 2.0),
        MortgageBucket("3y fixes", 150e6, rate, 2.0, 3.0),
    ]


DEFAULT_BOOK = default_book()


def monthly_payment(balance: float, annual_rate: float, months: int) -> float:
    """Standard P&I repayment: the level payment that pays the loan off in `months`.

        P = B * r / (1 - (1 + r)^-n),   r = annual_rate / 12
    """
    r = annual_rate / 12
    return balance * r / (1 - (1 + r) ** -months)


def loan_cashflows(
    balance: float, rate: float, fixed_months: int, amortisation_years: float, cpr: float = 0.0
) -> pd.DataFrame:
    """Month-by-month cash flows of one loan until its fixed period ends.

    cpr = constant prepayment rate, per year (Step 8). Each month a fraction
    SMM = 1 - (1 - CPR)^(1/12) of the balance is repaid early, at par.
    After a prepayment the monthly payment is recalculated on the smaller balance.
    cpr = 0 gives the contractual cash flows used in Steps 4-7.
    """
    n_total = int(round(amortisation_years * 12))
    smm = 1 - (1 - cpr) ** (1 / 12)
    rows = []
    outstanding = balance
    for month in range(1, fixed_months + 1):
        balance_start = outstanding  # what the bank must fund this month
        payment = monthly_payment(outstanding, rate, n_total - month + 1)  # re-amortise on what's left
        interest = outstanding * rate / 12
        principal = payment - interest
        outstanding -= principal
        prepayment = outstanding * smm
        outstanding -= prepayment
        balloon = outstanding if month == fixed_months else 0.0  # repaid at par on reversion
        rows.append(
            {"month": month, "balance_start": balance_start, "interest": interest, "principal": principal,
             "prepayment": prepayment, "balloon": balloon, "balance_after": outstanding - balloon}
        )
    cf = pd.DataFrame(rows)
    cf["total"] = cf["interest"] + cf["principal"] + cf["prepayment"] + cf["balloon"]
    cf["time"] = cf["month"] / 12  # years (simplification: month = 1/12 year)
    return cf


def bucket_cashflows(bucket: MortgageBucket, cpr: float = 0.0) -> pd.DataFrame:
    """Split the bucket into equal cohorts, one per month of remaining fixed term, e.g.
    1.0-2.0y -> cohorts fixed for 13, 14, ..., 24 months. Then stack their cash flows."""
    first = int(round(bucket.min_fixed_years * 12)) + 1
    last = int(round(bucket.max_fixed_years * 12))
    months = range(first, last + 1)
    cohort_balance = bucket.balance / len(months)
    frames = []
    for m in months:
        cf = loan_cashflows(cohort_balance, bucket.rate, m, bucket.amortisation_years, cpr)
        cf["cohort_months"] = m
        frames.append(cf)
    out = pd.concat(frames, ignore_index=True)
    out["bucket"] = bucket.name
    return out


def book_cashflows(buckets: list[MortgageBucket] = DEFAULT_BOOK, cpr: float = 0.0) -> pd.DataFrame:
    """All cash flows of the whole book, one row per cohort per month."""
    return pd.concat([bucket_cashflows(b, cpr) for b in buckets], ignore_index=True)


def value_cashflows(cashflows: pd.DataFrame, curve: DiscountCurve) -> float:
    """PV = sum CF x D(t)."""
    return float(np.sum(cashflows["total"].to_numpy() * curve.df(cashflows["time"].to_numpy())))


def value_book_by_bucket(cashflows: pd.DataFrame, curve: DiscountCurve) -> pd.Series:
    """PV of each bucket separately."""
    return cashflows.groupby("bucket", sort=False).apply(lambda cf: value_cashflows(cf, curve))
