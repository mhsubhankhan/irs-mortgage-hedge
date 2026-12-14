"""Step 5 tests: DV01 signs, key rates add up, and a par swap's risk sits at its own pillar."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.book import book_cashflows, value_cashflows
from src.curve import bootstrap
from src.data import load_f17_yields, par_rates_from_zeros, zero_curve_on
from src.risk import key_rate_dv01, parallel_dv01
from src.swap import par_rate, price_swap

F17_PATH = Path("data/raw/f17hist.xlsx")


@pytest.fixture(scope="module")
def par_rates():
    if F17_PATH.exists():
        zeros = zero_curve_on(load_f17_yields(F17_PATH), "2026-11-30")
    else:
        zeros = pd.Series(0.045, index=np.arange(0, 10.25, 0.25).round(2))
    return par_rates_from_zeros(zeros)


@pytest.fixture(scope="module")
def book_value():
    cf = book_cashflows()
    return lambda curve: value_cashflows(cf, curve)


def test_book_dv01_negative(par_rates, book_value):
    assert parallel_dv01(book_value, par_rates) < 0  # loses when rates rise


def test_payer_swap_dv01_positive(par_rates):
    curve = bootstrap(par_rates)
    K = par_rate(5, curve)
    payer = lambda c: price_swap(10e6, K, 5, pay_fixed=True, curve=c).pv
    assert parallel_dv01(payer, par_rates) > 0  # gains when rates rise


def test_key_rates_sum_to_parallel(par_rates, book_value):
    krd = key_rate_dv01(book_value, par_rates)
    assert krd.sum() == pytest.approx(parallel_dv01(book_value, par_rates), rel=1e-3)


def test_book_has_no_risk_beyond_3y(par_rates, book_value):
    """All book cash flows are within 3 years, so 5y+ quotes shouldn't matter."""
    krd = key_rate_dv01(book_value, par_rates)
    assert krd.loc[5.0:].abs().max() < 1e-6


def test_par_swap_risk_sits_at_its_own_pillar(par_rates):
    """A 5y swap struck at the 5y quote only cares about the 5y quote: it's worth
    (S5 - K) x annuity, and bumping any other quote leaves S5 - K = 0."""
    curve = bootstrap(par_rates)
    K = par_rate(5, curve)
    payer = lambda c: price_swap(10e6, K, 5, pay_fixed=True, curve=c).pv
    krd = key_rate_dv01(payer, par_rates)
    assert krd.drop(5.0).abs().max() < 1e-4
    assert krd[5.0] > 0
