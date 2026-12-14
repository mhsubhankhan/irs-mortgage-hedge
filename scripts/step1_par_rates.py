"""Step 1 output: zero curve and par swap rates for the snapshot date.

Run from the project root:  python -m scripts.step1_par_rates
"""
from pathlib import Path

import pandas as pd

from src.data import load_f17_yields, par_rates_from_zeros, zero_curve_on

SNAPSHOT = "2026-11-30"
F17_PATH = Path("data/raw/f17hist.xlsx")
OUT_DIR = Path("data/processed")

yields = load_f17_yields(F17_PATH)
zeros = zero_curve_on(yields, SNAPSHOT)
par = par_rates_from_zeros(zeros)

table = pd.DataFrame({"zero_rate_%": zeros.loc[par.index] * 100, "par_rate_%": par * 100})
print(f"F17 snapshot: {zeros.name.date()}  (government curve, swap spread = 0bp)\n")
print(table.round(4))

OUT_DIR.mkdir(parents=True, exist_ok=True)
par.to_csv(OUT_DIR / f"par_rates_{SNAPSHOT}.csv")
print(f"\nSaved -> {OUT_DIR / f'par_rates_{SNAPSHOT}.csv'}")
