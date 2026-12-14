"""Context chart for the report: the 'fixed-rate cliff' in RBA F6.

Run from the project root:  python -m scripts.fixed_rate_cliff
"""
from pathlib import Path

import matplotlib.pyplot as plt

from src.data import load_rba_table

f6 = load_rba_table(Path("data/raw/f06hist.xlsx"))
series = {
    # series id: (label, colour, vertical label nudge in points so end labels don't collide)
    "FLRHOOVA": ("Variable, outstanding", "#257de0", -8),
    "FLRHOFFA": ("Fixed ≤3y, new loans", "#f47230", 8),
    "FLRHOOFA": ("Fixed ≤3y, outstanding", "#00b894", 0),
}

fig, ax = plt.subplots(figsize=(10, 4))
for sid, (label, color, nudge) in series.items():
    s = f6[sid].dropna()
    ax.plot(s.index, s, color=color, lw=2)
    ax.annotate(label, (s.index[-1], s.iloc[-1]), xytext=(6, nudge), textcoords="offset points",
                va="center", color="#191919", fontsize=9)
ax.set_title("Owner-occupied housing rates, % (RBA F6)", loc="left")
ax.grid(axis="y", color="#e6e6e6", lw=0.8)
ax.spines[["top", "right"]].set_visible(False)
ax.set_xlim(right=ax.get_xlim()[1] + 330)  # room for end labels
fig.tight_layout()
Path("report/figures").mkdir(parents=True, exist_ok=True)
fig.savefig("report/figures/fixed_rate_cliff.png", dpi=150)
print("Saved -> report/figures/fixed_rate_cliff.png")
