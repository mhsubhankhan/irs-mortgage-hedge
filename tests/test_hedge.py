"""Step 6 tests: the hedge removes the book's key-rate risk."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.book import book_cashflows, value_cashflows
from src.curve import bootstrap
from src.data import load_f17_yields, par_rates_from_zeros, zero_curve_on
from src.hedge import design_hedge, portfolio_value
from src.risk import key_rate_dv01, parallel_dv01

F17_PATH = Path("data/raw/f17hist.xlsx")


@pytest.fixture(scope="module")
def setup():
    if F17_PATH.exists():
        zeros = zero_curve_on(load_f17_yields(F17_PATH), "2026-11-30")
    else:
        zeros = pd.Series(0.045, index=np.arange(0, 10.25, 0.25).round(2))
    par = par_rates_from_zeros(zeros)
    cf = book_cashflows()
    book = lambda c: value_cashflows(cf, c)
    book_krd = key_rate_dv01(book, par)
    hedges = design_hedge(book_krd, par)
    return par, book, book_krd, hedges


def test_hedges_are_pay_fixed_and_worth_zero_today(setup):
    par, _, _, hedges = setup
    curve = bootstrap(par)
    for h in hedges:
        assert h.notional > 0  # positive notional on a pay-fixed swap = we pay fixed
        assert h.value(curve) == pytest.approx(0, abs=1e-4)  # struck at par


def test_hedged_pillars_have_no_risk(setup):
    par, book, _, hedges = setup
    residual = key_rate_dv01(portfolio_value(book, hedges), par)
    for h in hedges:
        assert abs(residual[h.maturity]) < 1.0  # under $1/bp


def test_parallel_residual_is_small(setup):
    par, book, _, hedges = setup
    before = parallel_dv01(book, par)
    after = parallel_dv01(portfolio_value(book, hedges), par)
    assert abs(after) < 0.01 * abs(before)  # >99% of parallel risk removed
