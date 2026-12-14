"""Step 8 tests: the CPR model, cash flows with prepayment, and over-hedging when rates fall."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.book import DEFAULT_BOOK, book_cashflows, loan_cashflows
from src.data import load_f17_yields, par_rates_from_zeros, zero_curve_on
from src.prepay import AUSTRALIAN_MODEL, STRESS_MODEL, PrepaymentModel, build_hedge, outstanding_balance, scenario_pnl
from src.stress import parallel

F17_PATH = Path("data/raw/f17hist.xlsx")


def test_cpr_model():
    m = PrepaymentModel()
    assert m.cpr(0) == pytest.approx(0.10)
    assert m.cpr(+200) == pytest.approx(0.10)  # rising rates don't cut CPR below base
    assert m.cpr(-100) == pytest.approx(0.20)
    assert m.cpr(-500) == pytest.approx(0.40)  # capped


def test_zero_cpr_matches_contractual():
    a = loan_cashflows(1e6, 0.06, 24, 25, cpr=0.0)
    assert a["prepayment"].abs().max() == 0
    assert a["total"].sum() == pytest.approx(loan_cashflows(1e6, 0.06, 24, 25)["total"].sum())


def test_prepayment_conserves_balance_and_shrinks_book():
    cf = book_cashflows(DEFAULT_BOOK, cpr=0.20)
    repaid = cf["principal"].sum() + cf["prepayment"].sum() + cf["balloon"].sum()
    assert repaid == pytest.approx(500e6)  # every dollar lent comes back, just sooner
    assert outstanding_balance(cf)[12] < outstanding_balance(book_cashflows(DEFAULT_BOOK))[12]


@pytest.fixture(scope="module")
def par():
    if F17_PATH.exists():
        return par_rates_from_zeros(zero_curve_on(load_f17_yields(F17_PATH), "2026-11-30"))
    return par_rates_from_zeros(pd.Series(0.045, index=np.arange(0, 10.25, 0.25).round(2)))


def test_over_hedged_when_rates_fall(par):
    model = PrepaymentModel()
    hedges = build_hedge(DEFAULT_BOOK, par, cpr=0.0)  # Step 6 hedge, contractual balances
    down = scenario_pnl(DEFAULT_BOOK, par, parallel(par, -200), model, hedges)
    assert down["net"] < 0  # book gains less than the swaps lose


def test_expected_balance_hedge_is_asymmetric(par):
    """Hedging expected balances fixes the rates-up side, but not the rates-down side."""
    model = PrepaymentModel()
    hedges = build_hedge(DEFAULT_BOOK, par, cpr=model.base_cpr)
    up = scenario_pnl(DEFAULT_BOOK, par, parallel(par, 200), model, hedges)["net"]
    down = scenario_pnl(DEFAULT_BOOK, par, parallel(par, -200), model, hedges)["net"]
    assert abs(up) < 0.2e6
    assert down < -1e6


def test_australian_case_hurts_less(par):
    """Weaker refinancing (break costs) -> smaller over-hedging loss when rates fall."""
    assert AUSTRALIAN_MODEL.cpr(-200) == pytest.approx(0.15)
    hedges = build_hedge(DEFAULT_BOOK, par, cpr=0.10)
    shift = parallel(par, -200)
    au = scenario_pnl(DEFAULT_BOOK, par, shift, AUSTRALIAN_MODEL, hedges)["net"]
    stress = scenario_pnl(DEFAULT_BOOK, par, shift, STRESS_MODEL, hedges)["net"]
    assert stress < au < 0
