"""AUD swap conventions and payment schedules, shared by data.py, curve.py and swap.py.

Simplification (state it in the README): payment times are exact fractions of a
year (0.25, 0.5, ...) and each accrual period tau is exactly 1/frequency, rather
than ACT/365F day counts between real calendar dates with business-day rolls.
"""
from __future__ import annotations

import numpy as np


def fixed_leg_frequency(maturity: float) -> int:
    """AUD convention: <=3y swaps pay quarterly (vs 3M BBSW), >3y semi-annually (vs 6M BBSW)."""
    return 4 if maturity <= 3 else 2


def payment_times(maturity: float, frequency: int | None = None) -> np.ndarray:
    """Fixed-leg payment times in years, e.g. 1y quarterly -> [0.25, 0.5, 0.75, 1.0]."""
    if frequency is None:
        frequency = fixed_leg_frequency(maturity)
    n = int(round(maturity * frequency))
    return np.round(np.arange(1, n + 1) / frequency, 10)
