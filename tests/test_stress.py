"""Step 7 tests: scenario shapes, DV01 x shock ~ P&L for small moves, and the hedge holds."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.book import book_cashflows, value_cashflows
from src.curve import bootstrap
from src.data import load_f17_yields, par_rates_from_zeros, zero_curve_on
from src.hedge import design_hedge, portfolio_value
from src.risk import key_rate_dv01
from src.stress import dv01_estimate, monthly_nii, parallel, revalue, twist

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
    krd = key_rate_dv01(book, par)
    hedges = design_hedge(krd, par)
    return par, cf, book, krd, hedges


def test_twist_shape(setup):
    par = setup[0]
    s = twist(par, -50, 50)
    assert s[0.25] == -50 and s[10.0] == 50 and s.is_monotonic_increasing


def test_dv01_times_shock_matches_small_moves(setup):
    par, _, book, krd, _ = setup
    shift = parallel(par, 5)
    assert revalue(book, par, shift) == pytest.approx(dv01_estimate(krd, shift), rel=0.01)


def test_hedge_holds_under_big_parallel_shock(setup):
    par, _, book, _, hedges = setup
    unhedged = revalue(book, par, parallel(par, 200))
    hedged = revalue(portfolio_value(book, hedges), par, parallel(par, 200))
    assert unhedged < 0 and abs(hedged) < 0.05 * abs(unhedged)


def test_hedged_nii_barely_moves(setup):
    par, cf, _, _, hedges = setup
    base = monthly_nii(cf, hedges, bootstrap(par)).sum()
    up = monthly_nii(cf, hedges, bootstrap(par + 0.02)).sum()
    assert up["nii_unhedged"] < base["nii_unhedged"]  # funding costs rise, income doesn't
    assert abs(up["nii_hedged"] - base["nii_hedged"]) < 0.1 * abs(up["nii_unhedged"] - base["nii_unhedged"])
