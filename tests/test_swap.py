"""Step 3 tests: swap pricer signs, par pricing and DV01 size."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.curve import bootstrap
from src.data import load_f17_yields, par_rates_from_zeros, zero_curve_on
from src.swap import annuity, dv01, par_rate, price_swap

F17_PATH = Path("data/raw/f17hist.xlsx")


@pytest.fixture(scope="module")
def curve():
    if F17_PATH.exists():
        zeros = zero_curve_on(load_f17_yields(F17_PATH), "2026-11-30")
    else:  # fall back to a flat 4.5% curve so the tests still run without data
        zeros = pd.Series(0.045, index=np.arange(0, 10.25, 0.25).round(2))
    return bootstrap(par_rates_from_zeros(zeros))


def test_at_market_swap_is_worth_zero(curve):
    for T in [1, 2, 3, 5, 10]:
        K = par_rate(T, curve)
        assert price_swap(10e6, K, T, pay_fixed=True, curve=curve).pv == pytest.approx(0, abs=1e-6)


def test_off_market_signs(curve):
    """Paying 1% above market is a bad deal: negative PV for the payer, positive for the receiver."""
    K = par_rate(5, curve) + 0.01
    payer = price_swap(10e6, K, 5, pay_fixed=True, curve=curve).pv
    receiver = price_swap(10e6, K, 5, pay_fixed=False, curve=curve).pv
    assert payer < 0 < receiver
    assert payer == pytest.approx(-receiver)
    # Size check: 1% x $10m x annuity
    assert receiver == pytest.approx(0.01 * 10e6 * annuity(curve, 5), rel=1e-12)


def test_dv01_sign_and_size(curve):
    """Rule of thumb: DV01 ~ notional x annuity x 0.0001 ~ $4.4-4.7k for a 5y on $10m."""
    K = par_rate(5, curve)
    payer = dv01(10e6, K, 5, pay_fixed=True, curve=curve)
    receiver = dv01(10e6, K, 5, pay_fixed=False, curve=curve)
    assert payer > 0 > receiver
    assert 4_300 < payer < 4_800
    assert payer == pytest.approx(10e6 * annuity(curve, 5) * 1e-4, rel=0.03)
