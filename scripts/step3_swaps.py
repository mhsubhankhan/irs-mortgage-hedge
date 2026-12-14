"""Step 3 output: price some example swaps off the 30 Nov 2026 curve.

Run from the project root:  python -m scripts.step3_swaps
"""
from pathlib import Path

import pandas as pd

from src.curve import bootstrap
from src.data import load_f17_yields, par_rates_from_zeros, zero_curve_on
from src.swap import annuity, dv01, par_rate, price_swap

SNAPSHOT = "2026-11-30"
NOTIONAL = 10e6
curve = bootstrap(par_rates_from_zeros(zero_curve_on(load_f17_yields(Path("data/raw/f17hist.xlsx")), SNAPSHOT)))

rows = []
for T in [1, 2, 3, 5, 10]:
    K = par_rate(T, curve)
    rows.append(
        {
            "maturity": T,
            "par_rate_%": K * 100,
            "annuity": annuity(curve, T),
            "payer_DV01_$": dv01(NOTIONAL, K, T, True, curve),
            "rule_of_thumb_$": NOTIONAL * annuity(curve, T) * 1e-4,
        }
    )
print(f"$10m pay-fixed swaps at par, curve {SNAPSHOT}\n")
print(pd.DataFrame(rows).set_index("maturity").round(2).to_string())

# An off-market example: a 5y swap someone agreed at 4.00% when rates were lower
K_old = 0.04
v = price_swap(NOTIONAL, K_old, 5, pay_fixed=True, curve=curve)
print(f"\n5y pay-fixed at {K_old:.2%} vs market {par_rate(5, curve):.3%}:")
print(f"  fixed leg PV  ${v.fixed_leg_pv:>12,.0f}")
print(f"  float leg PV  ${v.float_leg_pv:>12,.0f}")
print(f"  swap PV       ${v.pv:>12,.0f}   (positive: we pay a below-market fixed rate)")
