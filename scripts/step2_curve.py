"""Step 2 output: bootstrap the curve, check it, and chart it.

Run from the project root:  python -m scripts.step2_curve
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.curve import bootstrap, par_swap_rate
from src.data import load_f17_yields, par_rates_from_zeros, zero_curve_on

SNAPSHOT = "2026-11-30"
F17_PATH = Path("data/raw/f17hist.xlsx")
FIG_DIR = Path("report/figures")

zeros = zero_curve_on(load_f17_yields(F17_PATH), SNAPSHOT)
par = par_rates_from_zeros(zeros)
curve = bootstrap(par)

# --- Check 1: every input swap reprices to par ---
pillars = par.index.to_numpy()
table = pd.DataFrame(
    {
        "par_input_%": par * 100,
        "repriced_%": [par_swap_rate(curve, T) * 100 for T in pillars],
        "D(T)": curve.df(pillars),
        "zero_boot_%": curve.zero_rate(pillars) * 100,
        "zero_F17_%": zeros.loc[pillars] * 100,
    }
)
table["gap_bp"] = (table["zero_boot_%"] - table["zero_F17_%"]) * 100
print(f"Bootstrapped curve, {zeros.name.date()}\n")
print(table.round(6).to_string())
print(f"\nMax repricing error: {(table['repriced_%'] - table['par_input_%']).abs().max() / 100:.1e}")

# --- Chart: zero curve and discount factors (two panels: different units, never one dual axis) ---
BLUE, ORANGE, INK, MUTED = "#257de0", "#f47230", "#191919", "#666666"
grid = np.linspace(0.05, 10, 400)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
ax1.plot(grid, curve.zero_rate(grid) * 100, color=BLUE, lw=2, label="Bootstrapped (log-linear DFs)")
ax1.plot(zeros.index[1:], zeros.iloc[1:] * 100, "o", color=ORANGE, ms=4, label="RBA F17 zero rates")
ax1.set_title("Zero curve", loc="left", color=INK)
ax1.set_ylabel("Zero rate, % (continuous)")
ax1.legend(frameon=False)

ax2.plot(grid, curve.df(grid), color=BLUE, lw=2)
ax2.plot(pillars, curve.df(pillars), "o", color=BLUE, ms=6)
ax2.set_title("Discount factors", loc="left", color=INK)
ax2.set_ylabel("D(t)")

for ax in (ax1, ax2):
    ax.set_xlabel("Maturity (years)")
    ax.grid(axis="y", color="#e6e6e6", lw=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors=MUTED)

fig.suptitle(f"AUD curve bootstrapped from par rates, {zeros.name.date()} (source: RBA F17)", x=0.01, ha="left", color=INK)
fig.tight_layout()
FIG_DIR.mkdir(parents=True, exist_ok=True)
fig.savefig(FIG_DIR / "step2_curve.png", dpi=150)
print(f"Saved -> {FIG_DIR / 'step2_curve.png'}")
