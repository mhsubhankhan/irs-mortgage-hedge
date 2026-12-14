"""Step 6 output: the hedge table and before/after key-rate DV01.

Run from the project root:  python -m scripts.step6_hedge
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.book import book_cashflows, default_book, value_cashflows
from src.curve import bootstrap
from src.data import load_f17_yields, mortgage_rate_on, par_rates_from_zeros, zero_curve_on
from src.hedge import design_hedge, hedge_table, portfolio_value
from src.risk import key_rate_dv01, parallel_dv01

SNAPSHOT = "2026-11-30"
FIG_DIR = Path("report/figures")

par = par_rates_from_zeros(zero_curve_on(load_f17_yields(Path("data/raw/f17hist.xlsx")), SNAPSHOT))
cf = book_cashflows(default_book(mortgage_rate_on(Path("data/raw/f06hist.xlsx"), SNAPSHOT)))
book = lambda curve: value_cashflows(cf, curve)

book_krd = key_rate_dv01(book, par)
hedges = design_hedge(book_krd, par)
hedged = portfolio_value(book, hedges)
hedged_krd = key_rate_dv01(hedged, par)

print(f"Hedge: pay-fixed swaps, curve {SNAPSHOT}\n")
table = hedge_table(hedges)
table["book_KRD_$"] = [book_krd[h.maturity] for h in hedges]
print(table.round(2).to_string())
print(f"\nTotal hedge notional: ${table['notional_$m'].sum():,.1f}m against a $500m book")

krd = pd.DataFrame({"unhedged_$": book_krd, "hedged_$": hedged_krd}).loc[:3.0]
print("\nKey-rate DV01 ($ per bp):\n")
print(krd.round(1).to_string())
print(f"\nParallel DV01: unhedged ${parallel_dv01(book, par):,.0f}  ->  hedged ${parallel_dv01(hedged, par):,.0f}")

# Preview of Step 7: a +100bp shock, full revaluation
base, up = bootstrap(par), bootstrap(par + 0.01)
print(f"+100bp P&L:    unhedged ${(book(up) - book(base)) / 1e6:,.2f}m  ->  hedged ${(hedged(up) - hedged(base)) / 1e6:,.3f}m")

# --- Chart: book risk (down), hedge risk (up), and what's left (dots on zero) ---
hedge_krd = krd["hedged_$"] - krd["unhedged_$"]
x = np.arange(len(krd))
fig, ax = plt.subplots(figsize=(9, 4))
ax.bar(x, krd["unhedged_$"] / 1e3, width=0.55, color="#257de0", label="Mortgage book")
ax.bar(x, hedge_krd / 1e3, width=0.55, color="#f47230", label="Pay-fixed swaps")
ax.plot(x, krd["hedged_$"] / 1e3, "o", color="#191919", ms=8, label="Net (book + swaps)")
ax.set_xticks(x, [f"{p:g}y" for p in krd.index])
ax.set_title("Key-rate DV01: the swaps cancel the book's risk at each pillar ($k per bp)", loc="left")
ax.axhline(0, color="#191919", lw=0.8)
ax.legend(frameon=False, loc="lower left")
ax.grid(axis="y", color="#e6e6e6", lw=0.8)
ax.set_axisbelow(True)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
FIG_DIR.mkdir(parents=True, exist_ok=True)
fig.savefig(FIG_DIR / "step6_hedge.png", dpi=150)
print(f"\nSaved -> {FIG_DIR / 'step6_hedge.png'}")
