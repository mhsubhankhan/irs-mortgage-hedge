"""Step 3: price a vanilla fixed-for-floating interest rate swap off a DiscountCurve.

Per $1 notional, single-curve:

    fixed leg PV = K * sum_i tau_i * D(t_i)          (K = fixed rate)
    float leg PV = 1 - D(T)

Why is the floating leg just 1 - D(T)? Picture a floating-rate note: you lend $1,
receive BBSW interest each period, get $1 back at T. Because the coupon always
resets to the market rate, the note is worth exactly $1 today. Its value is
(floating coupons) + (the $1 at T), so the coupons alone are worth 1 - D(T).

Signs, from the bank's point of view:
    pay-fixed  (payer swap):    PV = float - fixed   -> gains when rates RISE
    receive-fixed (receiver):   PV = fixed - float   -> gains when rates FALL

The mortgage book is like a receive-fixed position (it receives the fixed mortgage
rate), so the bank hedges with pay-fixed swaps. That's Step 6.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.curve import DiscountCurve, par_swap_rate
from src.schedule import payment_times


@dataclass(frozen=True)
class SwapValue:
    pv: float  # value to us, in dollars
    fixed_leg_pv: float  # PV of all fixed payments (positive number)
    float_leg_pv: float  # PV of all floating payments (positive number)


def annuity(curve: DiscountCurve, maturity: float) -> float:
    """sum_i tau_i * D(t_i): the PV of receiving 1 per year on the fixed schedule.
    Also called PV01 per unit rate; it shows up in the par rate, leg PVs and DV01."""
    times = payment_times(maturity)
    tau = np.diff(np.concatenate([[0.0], times]))
    return float(np.sum(tau * curve.df(times)))


def price_swap(
    notional: float,
    fixed_rate: float,
    maturity: float,
    pay_fixed: bool,
    curve: DiscountCurve,
) -> SwapValue:
    """Value of a spot-starting swap. fixed_rate in decimals (4.5% -> 0.045)."""
    fixed_leg = notional * fixed_rate * annuity(curve, maturity)
    float_leg = notional * (1 - curve.df(maturity))
    pv = float_leg - fixed_leg if pay_fixed else fixed_leg - float_leg
    return SwapValue(pv=pv, fixed_leg_pv=fixed_leg, float_leg_pv=float_leg)


def par_rate(maturity: float, curve: DiscountCurve) -> float:
    """The fixed rate that makes the swap worth zero today."""
    return par_swap_rate(curve, maturity)


def dv01(
    notional: float,
    fixed_rate: float,
    maturity: float,
    pay_fixed: bool,
    curve: DiscountCurve,
    bump_bp: float = 1.0,
) -> float:
    """Change in PV for a +1bp parallel shift of zero rates: V(curve + 1bp) - V(curve).
    Positive for pay-fixed (gains as rates rise), negative for receive-fixed."""
    base = price_swap(notional, fixed_rate, maturity, pay_fixed, curve).pv
    bumped = price_swap(notional, fixed_rate, maturity, pay_fixed, curve.shifted(bump_bp)).pv
    return (bumped - base) / bump_bp
