"""Step 4 output: the synthetic mortgage book, its cash flows and its value.

Run from the project root:  python -m scripts.step4_book
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.book import book_cashflows, default_book, value_book_by_bucket
from src.curve import bootstrap
from src.data import load_f17_yields, mortgage_rate_on, par_rates_from_zeros, zero_curve_on

SNAPSHOT = "2026-11-30"
FIG_DIR = Path("report/figures")
curve = bootstrap(par_rates_from_zeros(zero_curve_on(load_f17_yields(Path("data/raw/f17hist.xlsx")), SNAPSHOT)))

rate = mortgage_rate_on(Path("data/raw/f06hist.xlsx"), SNAPSHOT)
DEFAULT_BOOK = default_book(rate)
cf = book_cashflows(DEFAULT_BOOK)
pv = value_book_by_bucket(cf, curve)

summary = pd.DataFrame(
    {
        "balance_$m": [b.balance / 1e6 for b in DEFAULT_BOOK],
        "rate_%": [b.rate * 100 for b in DEFAULT_BOOK],
        "PV_$m": pv.to_numpy() / 1e6,
    },
    index=[b.name for b in DEFAULT_BOOK],
)
summary["PV_minus_balance_$m"] = summary["PV_$m"] - summary["balance_$m"]
summary.loc["Total"] = summary.sum(numeric_only=True)
summary.loc["Total", "rate_%"] = np.nan
print(f"Mortgage book valued on curve {SNAPSHOT}  (mortgage rate {rate:.2%}, RBA F6 FLRHOOFA)\n")
print(summary.round(2).to_string())

# --- Chart: monthly cash flows by bucket (stacked) ---
monthly = cf.groupby(["month", "bucket"], sort=False)["total"].sum().unstack("bucket")[[b.name for b in DEFAULT_BOOK]] / 1e6
colors = ["#257de0", "#f47230", "#00b894"]
fig, ax = plt.subplots(figsize=(10, 4))
bottom = np.zeros(len(monthly))
for name, color in zip(monthly.columns, colors):
    ax.bar(monthly.index, monthly[name].fillna(0), bottom=bottom, color=color, width=0.85,
           label=name, edgecolor="white", linewidth=0.5)
    bottom += monthly[name].fillna(0).to_numpy()
ax.set_title("Mortgage book cash flows by month (P&I plus balance repaid at reversion)", loc="left")
ax.set_xlabel("Month")
ax.set_ylabel("$m")
ax.legend(frameon=False)
ax.grid(axis="y", color="#e6e6e6", lw=0.8)
ax.set_axisbelow(True)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
FIG_DIR.mkdir(parents=True, exist_ok=True)
fig.savefig(FIG_DIR / "step4_book_cashflows.png", dpi=150)
print(f"\nSaved -> {FIG_DIR / 'step4_book_cashflows.png'}")
