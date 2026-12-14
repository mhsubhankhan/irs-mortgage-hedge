# Hedging the Interest Rate Risk of an Australian Fixed-Rate Mortgage Book

A from-scratch Python model of how an Australian bank protects its lending margin with interest rate swaps:
bootstrapping an AUD yield curve, pricing swaps, measuring a mortgage book's DV01, designing a key-rate hedge,
and stress-testing it, including the 2022 RBA tightening cycle and borrower prepayment.

**Full write-up:** [`report/report.pdf`](report/report.pdf)

## Headline results

Synthetic $500m fixed-rate mortgage book at 5.67% (RBA F6), curve as at 30 November 2026 (RBA F17).

| | Unhedged | Hedged |
| --- | --- | --- |
| Parallel DV01 ($ per bp) | −76,118 | −84 |
| Value change, +100bp ($m) | −7.53 | −0.01 |
| Value change, 2022 cycle: Dec 2021 → Dec 2022 curve move ($m) | −21.48 | −0.04 |
| 3-year net interest income after the 2022 shock ($m) | −13.8 | +8.9 |

With borrower prepayment, the hedge becomes over-hedged when rates fall. At −200bp the residual loss is
$4.1m in a US-style refinancing case and $1.0m in an Australian case where break costs on fixed loans
discourage refinancing.

![Stress test results](report/figures/step7_stress.png)

## What the code does

| Module | Purpose |
| --- | --- |
| `src/data.py` | Reads any RBA statistical table; converts F17 zero rates to par rates; looks up F6 mortgage rates |
| `src/schedule.py` | AUD swap conventions and payment schedules |
| `src/curve.py` | `DiscountCurve` (log-linear on discount factors) and the bootstrapper (Brent root-finding, pillar by pillar) |
| `src/swap.py` | Swap pricer: fixed and floating leg PVs, par rate, annuity, DV01 |
| `src/book.py` | Mortgage book: monthly P&I cash flows by cohort, with optional prepayment (CPR) |
| `src/risk.py` | Parallel and key-rate DV01 by bumping par quotes and re-bootstrapping |
| `src/hedge.py` | Sizes one par pay-fixed swap per pillar to offset the book's key-rate DV01 |
| `src/stress.py` | Parallel, twist and historical scenarios; economic value (EVE) and 3-year net interest income (NII) |
| `src/prepay.py` | Prepayment model (stress and Australian cases) and over-hedging analysis |
| `scripts/` | One script per step, printing results and saving the figures in `report/figures/` |
| `tests/` | 48 pytest tests: every input swap reprices, DV01 signs and sizes, key rates sum to parallel, the hedge holds |

## How to run

Python 3.10+ with pandas, NumPy, SciPy and Matplotlib. No paid libraries; QuantLib is not used.

```bash
git clone https://github.com/<your-username>/irs-mortgage-hedge.git
cd irs-mortgage-hedge
python3 -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**Data** is not stored in the repo. Download two free spreadsheets from the
[RBA statistical tables](https://www.rba.gov.au/statistics/tables/) into `data/raw/`:

- F17 *Zero-coupon Interest Rates – Analytical Series – 2017 to Current* → `data/raw/f17hist.xlsx`
- F6 *Housing Lending Rates* → `data/raw/f06hist.xlsx`

Then, from the project root:

```bash
pytest                                  # 48 tests
python -m scripts.step2_curve           # bootstrap and chart the curve
python -m scripts.step3_swaps           # price example swaps, DV01
python -m scripts.step4_book            # value the mortgage book
python -m scripts.step5_risk            # parallel and key-rate DV01
python -m scripts.step6_hedge           # design the hedge
python -m scripts.step7_stress          # stress tests, EVE and NII
python -m scripts.step8_prepay          # prepayment and over-hedging
python -m scripts.fixed_rate_cliff      # context chart from RBA F6
```

## Conventions and assumptions

**Market conventions**
- Swaps of 3 years and under: quarterly fixed vs 3M BBSW. Over 3 years: semi-annual fixed vs 6M BBSW.
- Accrual periods are exactly 0.25 or 0.5 years (a simplification of ACT/365F with real dates).
- Single-curve pricing: one curve both projects floating rates and discounts.
- Interpolation: log-linear on discount factors (piecewise-constant forward rates).
- DV01 = V(par quotes + 1bp) − V(base), re-bootstrapping the curve.

**Data choices**
- The curve is RBA F17, a **government** zero curve, not a swap curve. A swap-spread parameter
  (`spread_bp`, default 0) shifts the par rates. A Bloomberg AUD swap curve would plug straight into
  the bootstrapper.
- Mortgage rate: RBA F6 series FLRHOOFA (outstanding owner-occupied fixed loans, ≤3 years left), 5.67% in Oct 2026.

**Modelling assumptions** (labelled in the code)
- Book: $150m / $200m / $150m with 0.5–1, 1–2 and 2–3 years of fixed term left, split into monthly
  cohorts, 25 years of amortisation remaining. At the end of the fixed term the loan reverts to variable
  and is treated as repaid at par.
- Stress tests: instant shocks, funding at BBSW flat, no new lending.
- Prepayment: base CPR 10%; +10 points per 100bp fall in rates, capped at 40% (stress case), or
  +2.5 points, capped at 20% (Australian case).

## Limitations and extensions

Government rather than swap curve · single-curve rather than OIS discounting · simplified day counts ·
static book with instant shocks · no deposit pricing model · prepayment parameters not calibrated ·
no hedge accounting (AASB 9) · no swaption hedge for the remaining prepayment risk. See the report for details.

## Repository layout

```
irs-mortgage-hedge/
├── data/raw/            # RBA downloads (not committed)
├── data/processed/      # outputs (not committed)
├── src/                 # model code
├── scripts/             # one runnable script per step
├── tests/               # pytest suite
├── report/report.pdf    # write-up
├── report/figures/      # charts used in the report
└── README.md
```

*Muhammad Subhan Khan · BSc Financial Mathematics and Statistics, The University of Sydney*
