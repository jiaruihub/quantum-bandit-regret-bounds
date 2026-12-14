"""Normalized estimator query budgets for A1, QMAB and QSLB."""

from __future__ import annotations

import math
from fractions import Fraction

_E_POW_E = math.exp(math.e)


def g(u: float) -> float:
    """Guarded QMC2 overhead g(u) = log^{3/2}(e+u) * log log(e^e+u), u >= 0."""
    if not (u >= 0.0) or math.isinf(u):
        raise ValueError(f"g(u) needs a finite u >= 0, got {u!r}")
    return math.log(math.e + u) ** 1.5 * math.log(math.log(_E_POW_E + u))


def confidence_factor(delta: float) -> float:
    """log(e/delta) >= 1 for delta in (0, 1)."""
    if not (0.0 < delta < 1.0):
        raise ValueError(f"delta must lie in (0,1), got {delta!r}")
    return math.log(math.e / delta)


def _check(eps: float, sigma: float) -> float:
    if not (eps > 0.0) or math.isinf(eps) or not (sigma > 0.0):
        raise ValueError(f"need eps > 0 finite and sigma > 0, got eps={eps!r}, sigma={sigma!r}")
    return sigma / eps


def ko_budget(eps: float, delta: float, sigma: float, c_ko: float) -> int:
    """B_KO = ceil(c_KO max{1,u} log(e/delta)), u = sigma/eps."""
    u = _check(eps, sigma)
    return max(1, math.ceil(c_ko * max(1.0, u) * confidence_factor(delta)))


def qmc2_budget(eps: float, delta: float, sigma: float, c_2: float) -> int:
    """B_2 = ceil(c_2 max{1,u} g(u) log(e/delta)), u = sigma/eps."""
    u = _check(eps, sigma)
    return max(1, math.ceil(c_2 * max(1.0, u) * g(u) * confidence_factor(delta)))


def qslb_stage_bound(d: int, T: int, L: float, lam: float) -> int:
    """M = max{1, ceil(d log2(L^2 T^2/(d lam) + 1))}, computed exactly.

    ceil(d log2 y) is the smallest integer m with 2^m >= y^d.
    """
    y = Fraction(L) ** 2 * Fraction(int(T)) ** 2 / (int(d) * Fraction(lam)) + 1
    target = y ** int(d)
    m = max(0, int(d * math.log2(float(y))) - 3)
    while Fraction(2) ** m < target:
        m += 1
    while m > 0 and Fraction(2) ** (m - 1) >= target:
        m -= 1
    return max(1, m)


def qslb_confidence_log(M: int, delta: float) -> float:
    """ell = log(e M / delta)."""
    return math.log(math.e * M / delta)


def qslb_ko_budget(eps: float, sigma: float, ell: float, c_ko: float) -> int:
    """Algorithm 2 padded base budget ceil(c_KO (sigma+1) ell / eps)."""
    _check(eps, sigma)
    return max(1, math.ceil(c_ko * (sigma + 1.0) * ell / eps))


def qslb_qmc2_budget(eps: float, sigma: float, ell: float, c_2: float) -> int:
    """Same padded base budget times g(sigma/eps): ceil(c_2 (sigma+1) ell g(sigma/eps) / eps)."""
    u = _check(eps, sigma)
    return max(1, math.ceil(c_2 * (sigma + 1.0) * ell * g(u) / eps))


def qmab_budget(
    method: str, eps: float, delta: float, sigma: float, c_ko: float, c_2: float
) -> int:
    if method == "KO":
        return ko_budget(eps, delta, sigma, c_ko)
    if method == "QMC2":
        return qmc2_budget(eps, delta, sigma, c_2)
    raise ValueError(f"unknown method {method!r}")


def qslb_budget(method: str, eps: float, sigma: float, ell: float, c_ko: float, c_2: float) -> int:
    if method == "KO":
        return qslb_ko_budget(eps, sigma, ell, c_ko)
    if method == "QMC2":
        return qslb_qmc2_budget(eps, sigma, ell, c_2)
    raise ValueError(f"unknown method {method!r}")
