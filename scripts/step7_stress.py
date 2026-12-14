"""Step 7 output: unhedged vs hedged under each scenario, as value (EVE) and 3-year NII.

Run from the project root:  python -m scripts.step7_stress
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.book import book_cashflows, default_book, value_cashflows
from src.curve import bootstrap
from src.data import load_f17_yields, mortgage_rate_on, par_rates_from_zeros, zero_curve_on
from src.hedge import design_hedge, portfolio_value
from src.risk import key_rate_dv01
from src.stress import dv01_estimate, historical, monthly_nii, parallel, revalue, twist

SNAPSHOT = "2026-11-30"
FIG_DIR = Path("report/figures")
yields = load_f17_yields(Path("data/raw/f17hist.xlsx"))
par_on = lambda d: par_rates_from_zeros(zero_curve_on(yields, d))

par = par_on(SNAPSHOT)
cf = book_cashflows(default_book(mortgage_rate_on(Path("data/raw/f06hist.xlsx"), SNAPSHOT)))
book = lambda curve: value_cashflows(cf, curve)
krd = key_rate_dv01(book, par)
hedges = design_hedge(krd, par)
hedged = portfolio_value(book, hedges)

hist_dates = ["2020-02-28", "2020-04-30", "2021-12-31", "2022-04-29", "2022-12-30"]
hist = {d: par_on(d) for d in hist_dates}

scenarios = {
    "+100bp parallel": parallel(par, 100),
    "-100bp parallel": parallel(par, -100),
    "+200bp parallel": parallel(par, 200),
    "-200bp parallel": parallel(par, -200),
    "Steepener (-50 / +50)": twist(par, -50, 50),
    "Flattener (+50 / -50)": twist(par, 50, -50),
    "2022: Apr -> Dec": historical(hist, "2022-04-29", "2022-12-30"),
    "2022: Dec 21 -> Dec 22": historical(hist, "2021-12-31", "2022-12-30"),
    "2020: Feb -> Apr (COVID)": historical(hist, "2020-02-28", "2020-04-30"),
}

base_curve = bootstrap(par)
base_nii = monthly_nii(cf, hedges, base_curve).sum()

rows = {}
for name, shift in scenarios.items():
    shocked_curve = bootstrap(par + shift / 10_000)
    nii = monthly_nii(cf, hedges, shocked_curve).sum()
    rows[name] = {
        "2y_shift_bp": shift[2.0],
        "EVE_unhedged_$m": revalue(book, par, shift) / 1e6,
        "EVE_hedged_$m": revalue(hedged, par, shift) / 1e6,
        "DV01_est_$m": dv01_estimate(krd, shift) / 1e6,
        "NII_unhedged_chg_$m": (nii["nii_unhedged"] - base_nii["nii_unhedged"]) / 1e6,
        "NII_hedged_chg_$m": (nii["nii_hedged"] - base_nii["nii_hedged"]) / 1e6,
    }
results = pd.DataFrame(rows).T

pd.set_option("display.width", 160)
print(f"Stress tests on the $500m book, curve {SNAPSHOT}\n")
print(f"Base 3-year NII: ${base_nii['nii_unhedged'] / 1e6:,.2f}m unhedged, ${base_nii['nii_hedged'] / 1e6:,.2f}m hedged\n")
print(results.round(2).to_string())

print("\nHistorical shifts applied (bp):")
hist_table = pd.DataFrame({k: v for k, v in scenarios.items() if k[:4] in ("2022", "2020")}).loc[:3.0]
print(hist_table.round(0).to_string())

FIG_DIR.mkdir(parents=True, exist_ok=True)
results.to_csv("data/processed/stress_results.csv")

# --- Chart: value change (left) and 3-year NII level (right), per scenario ---
order = results.index[::-1]
y = np.arange(len(order))
nii_unhedged = (base_nii["nii_unhedged"] / 1e6 + results.loc[order, "NII_unhedged_chg_$m"])
nii_hedged = (base_nii["nii_hedged"] / 1e6 + results.loc[order, "NII_hedged_chg_$m"])

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2), sharey=True)
ax1.barh(y, results.loc[order, "EVE_unhedged_$m"], height=0.6, color="#257de0", label="Unhedged book")
ax1.plot(results.loc[order, "EVE_hedged_$m"], y, "o", color="#191919", ms=7, label="Hedged (book + swaps)")
ax1.set_title("Change in economic value ($m)", loc="left")
ax1.legend(frameon=False, loc="lower left")

ax2.barh(y + 0.2, nii_unhedged, height=0.38, color="#257de0", label="Unhedged")
ax2.barh(y - 0.2, nii_hedged, height=0.38, color="#f47230", label="Hedged")
ax2.set_title("Net interest income over 3 years ($m)", loc="left")
ax2.legend(frameon=False, loc="lower right")

ax1.set_yticks(y, order)
for ax in (ax1, ax2):
    ax.axvline(0, color="#191919", lw=0.8)
    ax.grid(axis="x", color="#e6e6e6", lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(FIG_DIR / "step7_stress.png", dpi=150)
print(f"\nSaved -> {FIG_DIR / 'step7_stress.png'} and data/processed/stress_results.csv")
