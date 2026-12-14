"""Step 8 output: prepayment and over-hedging.

Run from the project root:  python -m scripts.step8_prepay
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.book import book_cashflows, default_book
from src.data import load_f17_yields, mortgage_rate_on, par_rates_from_zeros, zero_curve_on
from src.prepay import PrepaymentModel, build_hedge, hedge_notional_profile, outstanding_balance, scenario_pnl
from src.stress import historical, parallel

SNAPSHOT = "2026-11-30"
FIG_DIR = Path("report/figures")
yields = load_f17_yields(Path("data/raw/f17hist.xlsx"))
par = par_rates_from_zeros(zero_curve_on(yields, SNAPSHOT))
book = default_book(mortgage_rate_on(Path("data/raw/f06hist.xlsx"), SNAPSHOT))
model = PrepaymentModel()

contractual_hedge = build_hedge(book, par, cpr=0.0)  # Step 6: hedge contractual balances
expected_hedge = build_hedge(book, par, cpr=model.base_cpr)  # fix 1: hedge expected balances
print(f"Prepayment model: base CPR {model.base_cpr:.0%}, +{model.slope_per_100bp:.0%} per 100bp fall, cap {model.cap:.0%} (ASSUMPTIONS)\n")
print(f"Hedge notional: contractual ${sum(h.notional for h in contractual_hedge) / 1e6:,.1f}m, "
      f"expected-balance ${sum(h.notional for h in expected_hedge) / 1e6:,.1f}m\n")

# --- Scenario table ---
covid = historical({d: par_rates_from_zeros(zero_curve_on(yields, d)) for d in ["2020-02-28", "2020-04-30"]},
                   "2020-02-28", "2020-04-30")
scenarios = {f"{s:+d}bp parallel": parallel(par, s) for s in [-200, -100, -50, 50, 100, 200]}
scenarios["2020: Feb -> Apr (COVID)"] = covid
rows = {}
for name, shift in scenarios.items():
    a = scenario_pnl(book, par, shift, model, contractual_hedge)
    b = scenario_pnl(book, par, shift, model, expected_hedge)
    rows[name] = {"CPR_%": a["cpr"] * 100, "book_$m": a["book"] / 1e6,
                  "net_contractual_hedge_$m": a["net"] / 1e6, "net_expected_hedge_$m": b["net"] / 1e6}
table = pd.DataFrame(rows).T
pd.set_option("display.width", 160)
print(table.round(2).to_string())

# --- Charts ---
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

months = np.arange(1, 37)
for cpr, label, color in [(0.0, "Book, no prepayment (contractual)", "#6a4ce2"),
                          (model.base_cpr, f"Book, base CPR {model.base_cpr:.0%}", "#257de0"),
                          (model.cpr(-200), f"Book after -200bp (CPR {model.cpr(-200):.0%})", "#00b894")]:
    ax1.plot(months, outstanding_balance(book_cashflows(book, cpr)) / 1e6, color=color, lw=2, label=label)
ax1.step(months, hedge_notional_profile(contractual_hedge) / 1e6, where="mid", color="#f47230", lw=2,
         label="Swap notional (Step 6 hedge)")
ax1.set_title("Fixed-rate balance vs swap notional ($m)", loc="left")
ax1.set_xlabel("Month")
ax1.legend(frameon=False, fontsize=8.5)

shifts = np.arange(-200, 201, 25)
net_c = [scenario_pnl(book, par, parallel(par, s), model, contractual_hedge)["net"] / 1e6 for s in shifts]
net_e = [scenario_pnl(book, par, parallel(par, s), model, expected_hedge)["net"] / 1e6 for s in shifts]
ax2.plot(shifts, net_c, color="#f47230", lw=2, marker="o", ms=4, label="Hedge on contractual balance")
ax2.plot(shifts, net_e, color="#257de0", lw=2, marker="o", ms=4, label="Hedge on expected balance")
ax2.axhline(0, color="#191919", lw=0.8)
ax2.axvline(0, color="#191919", lw=0.5)
ax2.set_title("Hedged P&L with prepayment ($m)", loc="left")
ax2.set_xlabel("Parallel shift (bp)")
ax2.legend(frameon=False, loc="lower right")

for ax in (ax1, ax2):
    ax.grid(axis="y", color="#e6e6e6", lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
FIG_DIR.mkdir(parents=True, exist_ok=True)
fig.savefig(FIG_DIR / "step8_prepay.png", dpi=150)
print(f"\nSaved -> {FIG_DIR / 'step8_prepay.png'}")
