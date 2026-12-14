"""Step 1 tests: F17 parsing and the zeros -> par rate conversion."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data import (
    fixed_leg_frequency,
    load_f17_yields,
    par_rates_from_zeros,
    tenor_from_series_id,
    zero_curve_on,
)

F17_PATH = Path("data/raw/f17hist.xlsx")


def test_tenor_parsing():
    assert tenor_from_series_id("FZCY250D") == 2.5
    assert tenor_from_series_id("FZCY1000D") == 10.0
    assert tenor_from_series_id("FZCY0D") == 0.0


def test_conventions():
    assert fixed_leg_frequency(3) == 4
    assert fixed_leg_frequency(5) == 2


def test_flat_curve_par_rate():
    """On a flat 5% continuous curve, the quarterly par rate is 4*(e^(0.05/4) - 1),
    for every maturity. A known closed-form answer is the best kind of test."""
    tenors = np.arange(0, 10.25, 0.25).round(2)
    zeros = pd.Series(0.05, index=tenors)
    par = par_rates_from_zeros(zeros)
    assert par[2.0] == pytest.approx(4 * (np.exp(0.05 / 4) - 1), abs=1e-12)
    assert par[5.0] == pytest.approx(2 * (np.exp(0.05 / 2) - 1), abs=1e-12)  # semi-annual


def test_spread_is_added():
    zeros = pd.Series(0.04, index=np.arange(0, 10.25, 0.25).round(2))
    diff = par_rates_from_zeros(zeros, spread_bp=30) - par_rates_from_zeros(zeros)
    assert np.allclose(diff, 0.0030)


@pytest.mark.skipif(not F17_PATH.exists(), reason="F17 file not downloaded")
def test_real_f17_snapshot():
    yields = load_f17_yields(F17_PATH)
    curve = zero_curve_on(yields, "2026-11-30")
    assert len(curve) == 41 and curve.index.max() == 10.0
    assert curve.between(0, 0.15).all()  # decimals, not per cent
    par = par_rates_from_zeros(curve)
    # Par rates sit close to zero rates when the curve is fairly flat
    assert (par - curve.loc[par.index]).abs().max() < 0.005


F6_PATH = Path("data/raw/f06hist.xlsx")


@pytest.mark.skipif(not F6_PATH.exists(), reason="F6 file not downloaded")
def test_f6_mortgage_rate():
    from src.data import mortgage_rate_on
    rate = mortgage_rate_on(F6_PATH, "2026-11-30")  # F6 is monthly; uses Oct 2026
    assert 0.02 < rate < 0.10
