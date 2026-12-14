# AUD Interest Rate Swap & Mortgage-Book Hedging

Bootstraps an AUD swap curve, prices fixed-for-floating swaps, measures the
parallel and key-rate DV01 of a synthetic $500m fixed-rate mortgage book,
and designs and stress-tests a pay-fixed swap hedge.

*Work in progress.*

## Setup
```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest
```

## Conventions (to be confirmed as the build goes)
- Swaps of 3y and under: quarterly fixed vs 3M BBSW; over 3y: semi-annual fixed vs 6M BBSW
- Day count ACT/365F
- Single-curve pricing (OIS discounting as an optional extension)
