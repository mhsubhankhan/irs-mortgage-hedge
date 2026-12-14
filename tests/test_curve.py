"""Step 2 tests: the bootstrapped curve reprices its inputs and behaves sensibly."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.curve import DiscountCurve, bootstrap, par_swap_rate
from src.data import load_f17_yields, par_rates_from_zeros, zero_curve_on

F17_PATH = Path("data/raw/f17hist.xlsx")


def test_flat_curve_round_trip():
    """Flat 5% continuous curve -> par rates -> bootstrap -> should get flat 5% back exactly.
    (Log-linear interpolation is exact on a flat curve, so no interpolation error here.)"""
    tenors = np.arange(0, 10.25, 0.25).round(2)
    par = par_rates_from_zeros(pd.Series(0.05, index=tenors))
    curve = bootstrap(par)
    assert np.allclose(curve.zero_rate(np.array([0.5, 1, 2.75, 5, 10])), 0.05, atol=1e-12)


def test_interpolation_hits_pillars_and_is_log_linear():
    curve = DiscountCurve(np.array([0.0, 1.0, 2.0]), np.array([1.0, 0.95, 0.90]))
    assert curve.df(1.0) == pytest.approx(0.95)
    assert curve.df(1.5) == pytest.approx(np.sqrt(0.95 * 0.90))  # geometric midpoint


@pytest.fixture(scope="module")
def real_curve():
    if not F17_PATH.exists():
        pytest.skip("F17 file not downloaded")
    zeros = zero_curve_on(load_f17_yields(F17_PATH), "2026-11-30")
    par = par_rates_from_zeros(zeros)
    return zeros, par, bootstrap(par)


def test_every_input_swap_reprices(real_curve):
    """The key test: each input swap, priced off the curve, gives back its par rate."""
    _, par, curve = real_curve
    for maturity, rate in par.items():
        assert par_swap_rate(curve, maturity) == pytest.approx(rate, abs=1e-10)


def test_discount_factors_decrease(real_curve):
    _, _, curve = real_curve
    grid = np.linspace(0.01, 10, 400)
    assert np.all(np.diff(curve.df(grid)) < 0)  # positive rates -> D falls with maturity


def test_zero_rates_close_to_f17(real_curve):
    """We rebuilt the curve from only 10 par rates. At the pillars it should sit within
    a couple of bp of F17; the gap is interpolation error between pillars."""
    zeros, _, curve = real_curve
    pillars = np.array([0.25, 0.5, *np.arange(1.0, 11.0)])
    gap_bp = (curve.zero_rate(pillars) - zeros.loc[pillars].to_numpy()) * 10_000
    assert np.abs(gap_bp).max() < 2.0
