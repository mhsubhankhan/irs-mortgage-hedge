"""Step 5 output: the mortgage book's parallel and key-rate DV01.

Run from the project root:  python -m scripts.step5_risk
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.book import bucket_cashflows, default_book, value_cashflows
from src.curve import bootstrap
from src.data import load_f17_yields, mortgage_rate_on, par_rates_from_zeros, zero_curve_on
from src.risk import key_rate_dv01, parallel_dv01

SNAPSHOT = "2026-11-30"
FIG_DIR = Path("report/figures")

par = par_rates_from_zeros(zero_curve_on(load_f17_yields(Path("data/raw/f17hist.xlsx")), SNAPSHOT))
book = default_book(mortgage_rate_on(Path("data/raw/f06hist.xlsx"), SNAPSHOT))
base_curve = bootstrap(par)

parallel, krd, shock = {}, {}, {}
for bucket in book:
    cf = bucket_cashflows(bucket)
    value = lambda curve, cf=cf: value_cashflows(cf, curve)  # cf=cf pins this bucket's cash flows
    parallel[bucket.name] = parallel_dv01(value, par)
    krd[bucket.name] = key_rate_dv01(value, par)
    shock[bucket.name] = value(bootstrap(par + 0.01)) - value(base_curve)  # full revaluation, +100bp

summary = pd.DataFrame({"DV01_$": parallel, "+100bp_exact_$m": pd.Series(shock) / 1e6})
summary["DV01_x_100_$m"] = summary["DV01_$"] * 100 / 1e6
summary.loc["Total"] = summary.sum()
print(f"Book rate risk, curve {SNAPSHOT}\n")
print(summary.round(3).to_string())

krd_table = pd.DataFrame(krd).loc[:3.0]  # nothing beyond 3y
krd_table.loc[:, "Total"] = krd_table.sum(axis=1)
print("\nKey-rate DV01 by pillar ($ per bp):\n")
print(krd_table.round(0).to_string())

# --- Charts: DV01 by bucket, and where on the curve it sits ---
colors = ["#257de0", "#f47230", "#00b894"]
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))

names = list(parallel)
vals = np.array([parallel[n] for n in names]) / 1e3
ax1.bar(names, vals, color=colors, width=0.6)
for i, v in enumerate(vals):
    ax1.annotate(f"{v:,.1f}k", (i, v), xytext=(0, 6), textcoords="offset points", ha="center", va="bottom", fontsize=9, color="white")
ax1.set_title("Parallel DV01 by bucket ($k per bp)", loc="left")

pillars = [f"{p:g}y" for p in krd_table.index]
bottom = np.zeros(len(krd_table))
for name, color in zip(names, colors):
    v = krd_table[name].to_numpy() / 1e3
    ax2.bar(pillars, v, bottom=bottom, color=color, width=0.6, label=name, edgecolor="white", linewidth=0.5)
    bottom += v
ax2.set_title("Key-rate DV01 by pillar ($k per bp)", loc="left")
ax2.legend(frameon=False, loc="lower left")

for ax in (ax1, ax2):
    ax.axhline(0, color="#191919", lw=0.8)
    ax.grid(axis="y", color="#e6e6e6", lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
FIG_DIR.mkdir(parents=True, exist_ok=True)
fig.savefig(FIG_DIR / "step5_dv01.png", dpi=150)
print(f"\nSaved -> {FIG_DIR / 'step5_dv01.png'}")
