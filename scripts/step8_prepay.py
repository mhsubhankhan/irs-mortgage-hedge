"""Step 8 output: prepayment and over-hedging, under a stress case and an Australian case.

Run from the project root:  python -m scripts.step8_prepay
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.book import book_cashflows, default_book
from src.data import load_f17_yields, mortgage_rate_on, par_rates_from_zeros, zero_curve_on
from src.prepay import (
    AUSTRALIAN_MODEL,
    STRESS_MODEL,
    build_hedge,
    hedge_notional_profile,
    outstanding_balance,
    scenario_pnl,
)
from src.stress import historical, parallel

SNAPSHOT = "2026-11-30"
FIG_DIR = Path("report/figures")
yields = load_f17_yields(Path("data/raw/f17hist.xlsx"))
par = par_rates_from_zeros(zero_curve_on(yields, SNAPSHOT))
book = default_book(mortgage_rate_on(Path("data/raw/f06hist.xlsx"), SNAPSHOT))
models = {"Stress": STRESS_MODEL, "Australian": AUSTRALIAN_MODEL}

for name, m in models.items():
    print(f"{name:<10} case: base CPR {m.base_cpr:.0%}, +{m.slope_per_100bp:.1%} per 100bp fall, cap {m.cap:.0%}  (ASSUMPTIONS)")

# Both cases share the same base CPR, so they share the same hedges.
contractual_hedge = build_hedge(book, par, cpr=0.0)  # Step 6: hedge contractual balances
expected_hedge = build_hedge(book, par, cpr=STRESS_MODEL.base_cpr)  # fix 1: hedge expected balances
print(f"\nHedge notional: contractual ${sum(h.notional for h in contractual_hedge) / 1e6:,.1f}m, "
      f"expected-balance ${sum(h.notional for h in expected_hedge) / 1e6:,.1f}m\n")

# --- Scenario table: both prepayment cases, both hedges ---
covid = historical({d: par_rates_from_zeros(zero_curve_on(yields, d)) for d in ["2020-02-28", "2020-04-30"]},
                   "2020-02-28", "2020-04-30")
scenarios = {f"{s:+d}bp parallel": parallel(par, s) for s in [-200, -100, -50, 50, 100, 200]}
scenarios["2020: Feb -> Apr (COVID)"] = covid

rows = {}
for scen, shift in scenarios.items():
    row = {}
    for name, m in models.items():
        c = scenario_pnl(book, par, shift, m, contractual_hedge)
        e = scenario_pnl(book, par, shift, m, expected_hedge)
        row[(name, "CPR_%")] = c["cpr"] * 100
        row[(name, "net_contract_$m")] = c["net"] / 1e6
        row[(name, "net_expected_$m")] = e["net"] / 1e6
    rows[scen] = row
table = pd.DataFrame(rows).T
table.columns = pd.MultiIndex.from_tuples(table.columns)
pd.set_option("display.width", 160)
print(table.round(2).to_string())
table.to_csv("data/processed/prepay_results.csv")

# --- Charts ---
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

months = np.arange(1, 37)
for cpr, label, color in [
    (0.0, "Book, no prepayment (contractual)", "#6a4ce2"),
    (STRESS_MODEL.base_cpr, f"Book, base CPR {STRESS_MODEL.base_cpr:.0%}", "#257de0"),
    (STRESS_MODEL.cpr(-200), f"Book after -200bp, stress case (CPR {STRESS_MODEL.cpr(-200):.0%})", "#00b894"),
]:
    ax1.plot(months, outstanding_balance(book_cashflows(book, cpr)) / 1e6, color=color, lw=2, label=label)
ax1.step(months, hedge_notional_profile(contractual_hedge) / 1e6, where="mid", color="#f47230", lw=2,
         label="Swap notional (Step 6 hedge)")
ax1.set_title("Fixed-rate balance vs swap notional ($m)", loc="left")
ax1.set_xlabel("Month")
ax1.legend(frameon=False, fontsize=8.5)

shifts = np.arange(-200, 201, 25)
lines = [
    ("Stress case, hedge on contractual balance", STRESS_MODEL, contractual_hedge, "#f47230", "-"),
    ("Stress case, hedge on expected balance", STRESS_MODEL, expected_hedge, "#257de0", "-"),
    ("Australian case, hedge on expected balance", AUSTRALIAN_MODEL, expected_hedge, "#257de0", "--"),
]
for label, m, hedges, color, style in lines:
    net = [scenario_pnl(book, par, parallel(par, s), m, hedges)["net"] / 1e6 for s in shifts]
    ax2.plot(shifts, net, color=color, lw=2, ls=style, marker="o", ms=3.5, label=label)
ax2.axhline(0, color="#191919", lw=0.8)
ax2.axvline(0, color="#191919", lw=0.5)
ax2.set_title("Hedged P&L with prepayment ($m)", loc="left")
ax2.set_xlabel("Parallel shift (bp)")
ax2.legend(frameon=False, loc="lower right", fontsize=8.5)

for ax in (ax1, ax2):
    ax.grid(axis="y", color="#e6e6e6", lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
FIG_DIR.mkdir(parents=True, exist_ok=True)
fig.savefig(FIG_DIR / "step8_prepay.png", dpi=150)
print(f"\nSaved -> {FIG_DIR / 'step8_prepay.png'} and data/processed/prepay_results.csv")
