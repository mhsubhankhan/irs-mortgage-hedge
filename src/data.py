"""Step 1: load RBA table F17 and turn it into par swap rates.

F17 gives zero-coupon yields on Australian Government bonds, daily, at
0.25-year steps from 0 to 10 years, continuously compounded, in per cent.

Pipeline:
    load_f17_yields()      raw xlsx  -> DataFrame (dates x tenors), decimals
    zero_curve_on()        one date  -> Series  tenor -> zero rate
    par_rates_from_zeros() zero rates -> par swap rates for 1y..10y

Why go zeros -> par rates, when Step 2 will bootstrap par rates -> zeros?
Because a real desk observes par swap rates, not zeros. Building the
bootstrapper on par rates means it works unchanged on real swap quotes,
and going round trip lets us check the bootstrapper against F17's own curve.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from src.schedule import fixed_leg_frequency, payment_times

# RBA spreadsheets carry ~10 rows of metadata above the data.
# The row whose first cell is "Series ID" holds codes like "FZCY250D".
SERIES_ID_LABEL = "Series ID"


def tenor_from_series_id(series_id: str) -> float:
    """'FZCY250D' -> 2.5 years. The number is the tenor in hundredths of a year."""
    match = re.fullmatch(r"FZC[YDF](\d+)D", series_id)
    if match is None:
        raise ValueError(f"Unexpected F17 series ID: {series_id!r}")
    return int(match.group(1)) / 100


def load_f17_yields(path: str | Path) -> pd.DataFrame:
    """Read the 'Yields' sheet of F17.

    Returns a DataFrame indexed by date, one column per tenor (in years),
    values as decimals (4.71% -> 0.0471), continuously compounded.
    """
    raw = pd.read_excel(path, sheet_name="Yields", header=None)

    # Locate the metadata rows by their label rather than a hard-coded row number,
    # so a small layout change by the RBA doesn't silently shift everything.
    id_row = raw.index[raw.iloc[:, 0] == SERIES_ID_LABEL][0]
    series_ids = raw.iloc[id_row, 1:].dropna()

    data = raw.iloc[id_row + 1 :, [0, *series_ids.index]]
    data.columns = ["date", *[tenor_from_series_id(s) for s in series_ids]]
    data["date"] = pd.to_datetime(data["date"])
    data = data.set_index("date").astype(float) / 100  # per cent -> decimal
    data.columns = data.columns.astype(float)  # tenors as numbers, so we can do maths on them
    return data.sort_index()


def zero_curve_on(yields: pd.DataFrame, date: str | pd.Timestamp) -> pd.Series:
    """Zero curve for one date. If it isn't a business day, use the last one before it."""
    date = pd.Timestamp(date)
    available = yields.loc[:date].dropna(how="all")
    if available.empty:
        raise ValueError(f"No F17 data on or before {date.date()}")
    curve = available.iloc[-1].dropna()
    curve.name = available.index[-1]  # the date actually used
    return curve


def par_rates_from_zeros(
    zeros: pd.Series,
    maturities: list[float] | None = None,
    spread_bp: float = 0.0,
) -> pd.Series:
    """Par rate for each maturity (3M, 6M, then 1y..10y swaps), from continuously-compounded zero rates.

        D(t) = exp(-z(t) * t)
        S(T) = (1 - D(T)) / sum_i tau_i * D(t_i)

    Payment dates t_i fall on the 0.25y grid F17 already provides, so no
    interpolation is needed here. Simplification: tau_i = 1/frequency exactly,
    rather than ACT/365F day counts between real calendar dates.

    spread_bp is a flat swap spread added to every par rate (ASSUMPTION, default 0).
    F17 is a government curve; real swap rates sit above it by the swap spread.
    """
    if maturities is None:
        # 3M and 6M stand in for BBSW money-market rates at the short end;
        # without them the curve would be flat (and wrong) below 1 year.
        maturities = [0.25, 0.5, *[float(m) for m in range(1, 11)]]

    tenors = zeros.index.to_numpy(dtype=float)
    discount = pd.Series(np.exp(-zeros.to_numpy(dtype=float) * tenors), index=tenors)  # D(t)

    par = {}
    for T in maturities:
        freq = fixed_leg_frequency(T)
        tau = 1 / freq
        pay_times = np.round(payment_times(T, freq), 2)
        annuity = tau * discount.loc[pay_times].sum()  # sum tau_i * D(t_i)
        par[T] = (1 - discount.loc[T]) / annuity

    out = pd.Series(par, name="par_rate") + spread_bp / 10_000
    out.index.name = "maturity_years"
    return out
