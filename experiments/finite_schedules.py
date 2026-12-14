"""Numerical finite-schedule caps for A2; transcendental decisions remain uncertified."""

from __future__ import annotations

import math
from fractions import Fraction
from functools import lru_cache
from typing import Callable

import mpmath

DPS = 60
REFERENCE_MAX_PHASE_BITS = 62
REFERENCE_MAX_MAJORITY_VOTES = 2 * 10**7 + 1
NUMERICAL_PRECISIONS_USED = set()


def numerical_status():
    return dict(
        numerical_certification="not_certified",
        error_bound=None,
        base_decimal_precision=DPS,
        decimal_precisions_used=sorted(NUMERICAL_PRECISIONS_USED),
        comparison_method="empirical_binary64_screen_and_mpmath_comparisons",
        exact_components=["rational width DP", "rational log2", "r2 and r_out rational tails"],
        uncertified_components=[
            "KO loglog constant",
            "KO phase bits",
            "KO R logarithm",
            "KO majority log-tail",
            "QMC2 r1",
            "QMC2 t0 ceiling",
        ],
    )


def _mpf(x) -> "mpmath.mpf":
    if isinstance(x, Fraction):
        return mpmath.mpf(x.numerator) / x.denominator
    return mpmath.mpf(x)


def numerical_ceil(
    expr: Callable[[int], "mpmath.mpf"], min_dps: int = 50, max_dps: int = 1600
) -> int:
    """Heuristic precision-guarded ceiling; NOT an enclosure certificate."""
    dps = min_dps
    while dps <= max_dps:
        with mpmath.workdps(dps):
            NUMERICAL_PRECISIONS_USED.add(dps)
            x = expr(dps)
            near = mpmath.nint(x)
            thr = max(mpmath.mpf(1), abs(x)) * mpmath.mpf(10) ** (-dps + 10)
            if abs(x - near) > thr:
                return int(mpmath.ceil(x))
        dps *= 2
    raise ArithmeticError("ceiling unresolved")


def ceil_log2_fraction(x: Fraction) -> int:
    k = x.numerator.bit_length() - x.denominator.bit_length()
    while Fraction(2) ** k < x:
        k += 1
    while Fraction(2) ** (k - 1) >= x:
        k -= 1
    return k


def power_of_two_exponent(x: Fraction):
    n, d = x.numerator, x.denominator
    if x <= 0 or n & (n - 1) or d & (d - 1):
        return None
    return (n.bit_length() - 1) - (d.bit_length() - 1)


def smallest_odd_majority_count_exact(p: Fraction, delta: Fraction) -> int:
    """Find the smallest odd r satisfying the exact rational binomial-tail bound."""
    q = 1 - p
    pq, slope = p * q, 1 - 2 * p
    tail, pq_power, r = p, pq, 1
    while tail > delta:
        tail -= math.comb(r, (r - 1) // 2) * pq_power * slope
        r += 2
        pq_power *= pq
    return r


KO_P6_BASE_FAILURE = Fraction(1, 3)
KO_P6_CHEBYSHEV = Fraction(1, 4)
KO_P3_BETA = KO_P6_BASE_FAILURE - KO_P6_CHEBYSHEV
KO_P6_EPS_FACTOR = Fraction(1, 4)
KO_P2_SCALE = 32
KO_MT_PHASE_CONSTANT = 60
KO_WRAP_FACTOR = 18
LOGLOG_GRID = 1024
LOGLOG_TERMS = 200
LOGLOG_MARGIN_DIGITS = 45
MAJORITY_TIE_DIGITS = 40


def loglog_bound_numeric(C: Fraction) -> "mpmath.mpf":
    """60-digit analytic-tail expression for S(C), with unproved rounding margin."""
    with mpmath.workdps(DPS):
        NUMERICAL_PRECISIONS_USED.add(DPS)
        rho = mpmath.root(mpmath.mpf(4) / 3, 2)
        c = _mpf(C)
        total, rk = mpmath.mpf(0), mpmath.mpf(1)
        for _ in range(LOGLOG_TERMS):
            total += mpmath.exp(-c * rk)
            rk *= rho
        x = c * rk
        total += mpmath.exp(-x) / (-mpmath.expm1(-x * mpmath.log(rho)))
        return total * (1 + mpmath.mpf(10) ** (-LOGLOG_MARGIN_DIGITS))


@lru_cache(maxsize=None)
def loglog_constant(beta: Fraction) -> Fraction:
    """First grid value accepted by the numerical S(C) comparison; not certified."""
    with mpmath.workdps(DPS):
        target = _mpf(beta) * (1 - mpmath.mpf(10) ** (-LOGLOG_MARGIN_DIGITS))

    def ok(m: int) -> bool:
        with mpmath.workdps(DPS):
            return bool(loglog_bound_numeric(Fraction(m, LOGLOG_GRID)) <= target)

    first = numerical_ceil(lambda d: LOGLOG_GRID * mpmath.log(1 / _mpf(beta)))
    lo = max(0, first - 1)
    step = 1
    hi = lo + step
    while not ok(hi):
        lo = hi
        step *= 2
        hi = lo + step
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if ok(mid):
            hi = mid
        else:
            lo = mid
    return Fraction(hi, LOGLOG_GRID)


_LN_P = math.log(1.0 / 3.0)
_LN_Q = math.log(2.0 / 3.0)


def _neglog_tail_float(K: int):
    """Binary64 log-tail estimate and EMPIRICAL screening threshold, not an error bound."""
    h = (K + 1) // 2
    a, b_, c = math.lgamma(K + 1), math.lgamma(h + 1), math.lgamma(K - h + 1)
    lt = a - b_ - c + h * _LN_P + (K - h) * _LN_Q
    s, term, i = 1.0, 1.0, h
    while i < K:
        term *= (K - i) / (2.0 * (i + 1))
        s += term
        if term < 1e-18 * s:
            break
        i += 1
    f = -(lt + math.log(s))
    err = 1e-13 * (abs(a) + abs(b_) + abs(c) + h * abs(_LN_P) + (K - h) * abs(_LN_Q)) + 1e-12
    return f, err


def _neglog_tail_mp(K: int) -> "mpmath.mpf":
    """-ln P[Bin(K,1/3) >= (K+1)/2] at DPS digits (direct series, ratios <= 1/2)."""
    with mpmath.workdps(DPS + 10):
        NUMERICAL_PRECISIONS_USED.add(DPS + 10)
        h = (K + 1) // 2
        p = mpmath.mpf(1) / 3
        lt = (
            mpmath.loggamma(K + 1)
            - mpmath.loggamma(h + 1)
            - mpmath.loggamma(K - h + 1)
            + h * mpmath.log(p)
            + (K - h) * mpmath.log(1 - p)
        )
        s, term, i = mpmath.mpf(1), mpmath.mpf(1), h
        eps = mpmath.mpf(10) ** (-(DPS + 8))
        while i < K:
            term *= mpmath.mpf(K - i) / (2 * (i + 1))
            s += term
            if term < eps * s:
                break
            i += 1
        return -(lt + mpmath.log(s))


def majority_votes(neg_log_delta: Callable[[int], "mpmath.mpf"]) -> int:
    """Find the first odd count passing the heuristic log-tail rule; exact equality is rejected."""
    with mpmath.workdps(DPS):
        L = neg_log_delta(DPS)
        tol = mpmath.mpf(10) ** (-MAJORITY_TIE_DIGITS) * max(mpmath.mpf(1), abs(L))
    Lf = float(L)

    def sat(K: int) -> bool:
        f, err = _neglog_tail_float(K)
        err += 1e-15 * abs(Lf) + 1e-12
        if f - Lf > err:
            return True
        if f - Lf < -err:
            return False
        with mpmath.workdps(DPS):
            return bool(_neglog_tail_mp(K) - L > tol)

    D = 0.5 * math.log(1.125)
    m = max(0, int(Lf / D / 2) - 10)
    if not sat(2 * m + 1):
        step = 1
        while not sat(2 * (m + step) + 1):
            m += step
            step *= 2
        lo, hi = m, m + step
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if sat(2 * mid + 1):
                hi = mid
            else:
                lo = mid
        K = 2 * hi + 1
    else:
        K = 2 * m + 1
    while K >= 3 and sat(K - 2):
        K -= 2
    return K


@lru_cache(maxsize=None)
def main_task_phase_bits(eps_main: Fraction) -> int:
    """Compute ceil(log2(60 pi / eps_main)) using the numerical ceiling rule."""
    return numerical_ceil(
        lambda d: mpmath.log(KO_MT_PHASE_CONSTANT * mpmath.pi / _mpf(eps_main), 2)
    )


@lru_cache(maxsize=8192)
def problem3_stage(width: Fraction, eps: Fraction, c_ll: Fraction):
    """(votes K, phase bits b, stage cost K (2^(b+1)-1)) of the Problem-3 stage of this width."""
    eps_j = width / 2
    eps_main = eps_j / KO_P2_SCALE
    bits = main_task_phase_bits(eps_main)
    ratio = width / eps
    votes = majority_votes(lambda d: _mpf(c_ll) * mpmath.sqrt(_mpf(ratio)))
    run_cost = 2 ** (bits + 1) - 1
    return votes, bits, votes * run_cost


def problem3_worst_case(eps: Fraction, beta: Fraction):
    """Exact integer DP over far/close paths, conditional on numerical stage costs."""
    c_ll = loglog_constant(beta)
    memo = {}
    stats = {"states": 0, "max_votes": 0, "max_bits": 0}

    def solve(a: int, c: int) -> int:
        key = (a, c)
        if key in memo:
            return memo[key]
        w = Fraction(2 * 3**c, 2**a * 4**c)
        if w <= eps:
            val = 0
        else:
            votes, bits, cost = problem3_stage(w, eps, c_ll)
            stats["states"] += 1
            stats["max_votes"] = max(stats["max_votes"], votes)
            stats["max_bits"] = max(stats["max_bits"], bits)
            val = cost + max(solve(a + 1, c), solve(a, c + 1))
        memo[key] = val
        return val

    return solve(0, 0), stats


def ko_wrapper_n(sigma: Fraction, eps: Fraction) -> int:
    q = sigma / eps
    return q.numerator // q.denominator + 1


def ko_wrapper_R(delta: Fraction) -> int:
    r = max(1, numerical_ceil(lambda d: KO_WRAP_FACTOR * mpmath.log(1 / _mpf(delta))))
    return r if r % 2 == 1 else r + 1


def ko_cap(sigma: Fraction, eps: Fraction, delta: Fraction) -> dict:
    n = ko_wrapper_n(sigma, eps)
    R = ko_wrapper_R(delta)
    w3, st = problem3_worst_case(KO_P6_EPS_FACTOR / n, KO_P3_BETA)
    cap = R * (1 + w3)
    return dict(
        n=n,
        R=R,
        W3=w3,
        cap=cap,
        states=st["states"],
        max_votes=st["max_votes"],
        max_phase_bits=st["max_bits"],
        within_reference_limits=(
            st["max_bits"] <= REFERENCE_MAX_PHASE_BITS
            and st["max_votes"] <= REFERENCE_MAX_MAJORITY_VOTES
        ),
    )


MO_R2_BASE_FAILURE = Fraction(1, 5)
MO_R2_TARGET = Fraction(1, 9)
MO_OUTER_BASE_FAILURE = Fraction(1, 3)
MO_LEVEL0_DELTA = Fraction(1, 10)
MO_LEVEL_DELTA_FACTOR = 10
MO_ACCURACY_DIVISOR = 32
MO_TAIL_MARGIN_DIGITS = 40
MO_CEIL_GUARD_DIGITS = 12


@lru_cache(maxsize=None)
def r1(delta: Fraction) -> int:
    """Smallest odd r with P[Bin(r, 1-8/pi^2) >= (r+1)/2] <= delta (1 - 10^-40), 60 digits."""
    with mpmath.workdps(DPS):
        NUMERICAL_PRECISIONS_USED.add(DPS)
        gamma = 1 - mpmath.mpf(8) / mpmath.pi**2
        thr = _mpf(delta) * (1 - mpmath.mpf(10) ** (-MO_TAIL_MARGIN_DIGITS))
        r = 1
        while True:
            tail = mpmath.mpf(0)
            for j in range((r + 1) // 2, r + 1):
                tail += math.comb(r, j) * gamma**j * (1 - gamma) ** (r - j)
            if tail <= thr:
                return r
            r += 2


@lru_cache(maxsize=None)
def r2() -> int:
    return smallest_odd_majority_count_exact(MO_R2_BASE_FAILURE, MO_R2_TARGET)


@lru_cache(maxsize=None)
def r_out(delta: Fraction) -> int:
    return smallest_odd_majority_count_exact(MO_OUTER_BASE_FAILURE, delta)


@lru_cache(maxsize=None)
def algorithm2_schedule(eps_inner: Fraction) -> dict:
    inv = 1 / eps_inner
    k = ceil_log2_fraction(inv)
    expo = power_of_two_exponent(inv)
    int_digits = len(str(inv.numerator // inv.denominator))
    guard = int_digits + 4 + MO_CEIL_GUARD_DIGITS

    def expr(dps):
        with mpmath.workdps(dps + guard):
            NUMERICAL_PRECISIONS_USED.add(dps + guard)
            L = mpmath.mpf(expo) if expo is not None else mpmath.log(_mpf(inv), 2)
            D = mpmath.pi * (1 + mpmath.sqrt(5))
            return D * mpmath.sqrt(L) * _mpf(inv)

    t0 = numerical_ceil(expr, min_dps=50 + int_digits, max_dps=max(1600, 4 * (50 + int_digits)))
    bits = max(1, (t0 - 1).bit_length())
    return dict(
        k=k,
        t0=t0,
        bits=bits,
        M=1 << bits,
        r1_level0=r1(MO_LEVEL0_DELTA),
        r1_level=r1(Fraction(1, MO_LEVEL_DELTA_FACTOR * k)),
    )


def qmc2_cap(sigma: Fraction, eps: Fraction, delta: Fraction) -> dict:
    if not (eps < 4 * sigma):
        raise ValueError("Montanaro Algorithm 3 needs eps < 4 sigma")
    inner = eps / (MO_ACCURACY_DIVISOR * sigma)
    if not (inner < Fraction(1, 2)):
        raise ValueError("Montanaro Algorithm 2 needs eps' < 1/2")
    s2 = algorithm2_schedule(inner)
    rr2 = r2()
    ae_runs_alg2 = s2["r1_level0"] + s2["k"] * s2["r1_level"]
    A3 = 1 + 2 * rr2 * ae_runs_alg2 * (2 * s2["M"] - 1)
    ro = r_out(delta)
    return dict(
        k=s2["k"],
        t0=s2["t0"],
        phase_bits=s2["bits"],
        M=s2["M"],
        r1_level0=s2["r1_level0"],
        r1_level=s2["r1_level"],
        r2=rr2,
        r_out=ro,
        A3=A3,
        cap=ro * A3,
        within_reference_limits=s2["bits"] <= REFERENCE_MAX_PHASE_BITS,
    )
