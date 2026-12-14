"""Step 5: interest rate risk. Parallel DV01 and key-rate DV01.

Everything here works on a "value function": any function that takes a curve
and returns a dollar value. The book, one swap, or book + hedge all fit, so one
set of risk tools covers every position.

How we bump: we move the MARKET QUOTES (par rates) by 1bp and re-bootstrap.
That's how desks define DV01, because quotes are what you can actually trade.
(src.swap.dv01 shifts zero rates instead: quicker, and about 2% different.)

    parallel DV01   = V(all par rates + 1bp) - V(base)
    key-rate DV01_k = V(par rate k + 1bp, others unchanged) - V(base)

Key-rate DV01s say WHERE on the curve the risk sits. They add up to
(approximately) the parallel DV01.
"""
from __future__ import annotations

from typing import Callable

import pandas as pd

from src.curve import DiscountCurve, bootstrap

ValueFunction = Callable[[DiscountCurve], float]


def bump_par_rates(par_rates: pd.Series, bp: float, pillar: float | None = None) -> pd.Series:
    """Add `bp` to one pillar (or to all pillars if pillar is None)."""
    bumped = par_rates.copy()
    if pillar is None:
        bumped += bp / 10_000
    else:
        bumped.loc[pillar] += bp / 10_000
    return bumped


def parallel_dv01(value: ValueFunction, par_rates: pd.Series, bp: float = 1.0) -> float:
    """$ change for +1bp on every market quote."""
    base = value(bootstrap(par_rates))
    return (value(bootstrap(bump_par_rates(par_rates, bp))) - base) / bp


def key_rate_dv01(value: ValueFunction, par_rates: pd.Series, bp: float = 1.0) -> pd.Series:
    """$ change for +1bp on each market quote separately. Index = pillar (years)."""
    base = value(bootstrap(par_rates))
    out = {
        pillar: (value(bootstrap(bump_par_rates(par_rates, bp, pillar))) - base) / bp
        for pillar in par_rates.index
    }
    return pd.Series(out, name="key_rate_dv01")
