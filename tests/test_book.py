"""Step 4 tests: mortgage cash flows add up, and valuation is consistent."""
import numpy as np
import pytest

from src.book import (
    DEFAULT_BOOK,
    MortgageBucket,
    book_cashflows,
    bucket_cashflows,
    loan_cashflows,
    monthly_payment,
    value_cashflows,
)
from src.curve import DiscountCurve


def flat_curve(z: float) -> DiscountCurve:
    t = np.arange(0, 11.0)
    return DiscountCurve(t, np.exp(-z * t))


def test_monthly_payment_known_value():
    # $500k, 6%, 30 years -> $2,997.75 a month (standard mortgage calculator figure)
    assert monthly_payment(500_000, 0.06, 360) == pytest.approx(2997.75, abs=0.01)


def test_principal_plus_balloon_equals_balance():
    cf = loan_cashflows(1_000_000, 0.06, fixed_months=24, amortisation_years=25)
    assert (cf["principal"].sum() + cf["balloon"].sum()) == pytest.approx(1_000_000)
    assert cf["balance_after"].iloc[-1] == pytest.approx(0, abs=1e-6)


def test_book_totals_500m():
    cf = book_cashflows()
    assert (cf["principal"].sum() + cf["balloon"].sum()) == pytest.approx(500e6)


def test_loan_worth_par_at_its_own_rate():
    """Discount a loan at its own rate and it's worth exactly its balance.
    6% compounded monthly = continuous rate 12 * ln(1 + 0.06/12)."""
    cf = loan_cashflows(1_000_000, 0.06, fixed_months=36, amortisation_years=25)
    z = 12 * np.log(1 + 0.06 / 12)
    assert value_cashflows(cf, flat_curve(z)) == pytest.approx(1_000_000, rel=1e-10)


def test_book_above_par_when_loan_rate_above_market():
    """Loans at ~6% discounted at ~4.5% are worth more than face value."""
    cf = book_cashflows()
    assert value_cashflows(cf, flat_curve(0.045)) > 500e6


def test_cohorts_spread_across_range():
    b = MortgageBucket("test", 120e6, 0.06, 1.0, 2.0)
    cf = bucket_cashflows(b)
    assert sorted(cf["cohort_months"].unique()) == list(range(13, 25))
