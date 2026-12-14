"""Independent QMC2 finite-schedule reference; numerical comparisons remain uncertified."""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from typing import Any, Mapping, Optional

import mpmath

from schedule_reference_numeric import (
    ScheduleDomainError,
    SchedulePrecisionError,
    as_fraction,
    numerical_ceil,
)

MAX_PHASE_BITS = 62

MO_DPS = 50

MIN_PHASE_BITS = 1

AE_SUCCESS_NUMERATOR = 8


def ae_common_cost_for_phase_bits(phase_bits: int) -> int:
    if (
        not isinstance(phase_bits, int)
        or isinstance(phase_bits, bool)
        or phase_bits < MIN_PHASE_BITS
    ):
        raise ScheduleDomainError("BAD_PHASE_BITS", "phase_bits must be an int >= 1")
    return (1 << phase_bits + 1) - 1


def ae_failure_probability(dps: int = MO_DPS) -> "mpmath.mpf":
    with mpmath.workdps(dps):
        return 1 - mpmath.mpf(AE_SUCCESS_NUMERATOR) / mpmath.pi**2


ALG1_LEVEL0_DELTA = Fraction(1, 10)

ALG1_LEVEL_DELTA_FACTOR = 10

ALG2_EPSILON_BOUND = Fraction(1, 2)

ALG2_FAILURE = Fraction(1, 5)

ALG2_TARGET_FAILURE = Fraction(1, 9)

ALG3_ACCURACY_DIVISOR = 32

ALG3_EPS_OVER_SIGMA_BOUND = 4

TAIL_DPS = 60

TAIL_MARGIN_EXPONENT = 40

MAX_ODD_REPETITIONS = 1000001


def _fraction(value: Any, name: str) -> Fraction:
    if isinstance(value, mpmath.mpf):
        raise ScheduleDomainError(
            "INEXACT_PARAMETER", f"{name} must be rational (Fraction/int/float/str), not mpf"
        )
    return as_fraction(value, name=name)


def _to_mp(value: Any) -> "mpmath.mpf":
    if isinstance(value, Fraction):
        return mpmath.mpf(value.numerator) / value.denominator
    if isinstance(value, bool):
        raise ScheduleDomainError("NOT_A_NUMBER", "boolean is not a number")
    if isinstance(value, (int, float)):
        return mpmath.mpf(value)
    if isinstance(value, mpmath.mpf):
        return value
    raise ScheduleDomainError("NOT_A_NUMBER", f"unsupported numeric type {type(value).__name__}")


def power_of_two_exponent(x: Fraction) -> Optional[int]:
    if x <= 0:
        return None
    n, d = (x.numerator, x.denominator)
    if n & n - 1 or d & d - 1:
        return None
    return n.bit_length() - 1 - (d.bit_length() - 1)


def ceil_log2_fraction(x: Fraction) -> int:
    if not isinstance(x, Fraction):
        x = Fraction(x)
    if x <= 0:
        raise ScheduleDomainError("BAD_LOG_ARGUMENT", "log2 needs a positive argument")
    k = x.numerator.bit_length() - x.denominator.bit_length()
    two = Fraction(2)
    while two**k < x:
        k += 1
    while two ** (k - 1) >= x:
        k -= 1
    return k


def log2_mp(x: Any) -> "mpmath.mpf":
    if isinstance(x, (int, Fraction)) and (not isinstance(x, bool)):
        e = power_of_two_exponent(Fraction(x))
        if e is not None:
            return mpmath.mpf(e)
    xv = _to_mp(x)
    if xv <= 0:
        raise ScheduleDomainError("BAD_LOG_ARGUMENT", "log2 needs a positive argument")
    return mpmath.ln(xv) / mpmath.ln(2)


def montanaro_D(dps: int = MO_DPS) -> "mpmath.mpf":
    with mpmath.workdps(dps):
        return mpmath.pi * (1 + mpmath.sqrt(5))


def _require_odd_positive(r: int) -> None:
    if not isinstance(r, int) or isinstance(r, bool) or r < 1 or (r % 2 == 0):
        raise ScheduleDomainError(
            "BAD_REPETITIONS", "repetition count must be a positive odd int", r=repr(r)
        )


def smallest_odd_majority_count_exact(p: Any, delta: Any, max_r: int = MAX_ODD_REPETITIONS) -> int:
    pf = _fraction(p, "p")
    df = _fraction(delta, "delta")
    if not 0 <= pf < Fraction(1, 2):
        raise ScheduleDomainError(
            "BAD_PROBABILITY", "powering needs a base failure p < 1/2", p=str(pf)
        )
    if not df > 0:
        raise ScheduleDomainError("BAD_DELTA", "delta must be > 0", delta=str(df))
    q = 1 - pf
    pq = pf * q
    slope = 1 - 2 * pf
    tail = pf
    pq_power = pq
    r = 1
    while tail > df:
        tail -= math.comb(r, (r - 1) // 2) * pq_power * slope
        r += 2
        pq_power *= pq
        if r > max_r:
            raise SchedulePrecisionError(
                "REPETITION_SEARCH_LIMIT",
                "no odd repetition count below the search cap",
                p=str(pf),
                delta=str(df),
                max_r=max_r,
            )
    return r


def binomial_majority_tail_mp(r: int, p: "mpmath.mpf", dps: int = TAIL_DPS) -> "mpmath.mpf":
    _require_odd_positive(r)
    with mpmath.workdps(dps):
        pv = _to_mp(p)
        qv = 1 - pv
        total = mpmath.mpf(0)
        for j in range((r + 1) // 2, r + 1):
            total += math.comb(r, j) * pv**j * qv ** (r - j)
        return total


@lru_cache(maxsize=None)
def _algorithm1_repetitions_cached(delta: Fraction) -> int:
    with mpmath.workdps(TAIL_DPS):
        d = _to_mp(delta)
        threshold = d * (1 - mpmath.mpf(10) ** (-TAIL_MARGIN_EXPONENT))
        gamma = ae_failure_probability(TAIL_DPS)
        r = 1
        while True:
            tail = binomial_majority_tail_mp(r, gamma, TAIL_DPS)
            if tail <= threshold:
                return r
            r += 2
            if r > MAX_ODD_REPETITIONS:
                raise SchedulePrecisionError(
                    "REPETITION_SEARCH_LIMIT",
                    "Algorithm 1 repetition search exceeded its cap",
                    delta=str(delta),
                )


def algorithm1_repetitions(delta: Any) -> int:
    d = _fraction(delta, "delta")
    if not d > 0:
        raise ScheduleDomainError("BAD_DELTA", "delta must be > 0", delta=str(d))
    return _algorithm1_repetitions_cached(d)


@lru_cache(maxsize=1)
def algorithm2_repetitions() -> int:
    return smallest_odd_majority_count_exact(ALG2_FAILURE, ALG2_TARGET_FAILURE)


r2 = algorithm2_repetitions


@dataclass(frozen=True)
class Algorithm2Schedule:
    epsilon: Fraction
    k: int
    t0: int
    phase_bits: int
    grid_size: int
    level0_delta: Fraction
    level_delta: Fraction
    r1_level0: int
    r1_level: int

    @property
    def ae_runs(self) -> int:
        return self.r1_level0 + self.k * self.r1_level

    @property
    def ae_common_cost(self) -> int:
        return ae_common_cost_for_phase_bits(self.phase_bits)

    @property
    def common_cost(self) -> int:
        return self.ae_runs * self.ae_common_cost

    @property
    def within_register_limit(self) -> bool:
        return MIN_PHASE_BITS <= self.phase_bits <= MAX_PHASE_BITS


CEIL_GUARD_DIGITS = 12


def algorithm2_t0(epsilon: Fraction) -> int:
    inv = 1 / epsilon
    exponent = power_of_two_exponent(inv)
    int_digits = len(str(inv.numerator // inv.denominator))
    guard = int_digits + 4 + CEIL_GUARD_DIGITS
    digits = 50 + int_digits

    def expr(dps: int) -> "mpmath.mpf":
        with mpmath.workdps(dps + guard):
            L = mpmath.mpf(exponent) if exponent is not None else log2_mp(inv)
            return montanaro_D(dps + guard) * mpmath.sqrt(L) * _to_mp(inv)

    return numerical_ceil(expr, min_dps=digits, max_dps=max(1600, 4 * digits))


@lru_cache(maxsize=4096)
def _algorithm2_schedule_cached(epsilon: Fraction) -> Algorithm2Schedule:
    k = ceil_log2_fraction(1 / epsilon)
    t0 = algorithm2_t0(epsilon)
    b = max(MIN_PHASE_BITS, (t0 - 1).bit_length())
    level_delta = Fraction(1, ALG1_LEVEL_DELTA_FACTOR * k)
    return Algorithm2Schedule(
        epsilon=epsilon,
        k=k,
        t0=t0,
        phase_bits=b,
        grid_size=1 << b,
        level0_delta=ALG1_LEVEL0_DELTA,
        level_delta=level_delta,
        r1_level0=algorithm1_repetitions(ALG1_LEVEL0_DELTA),
        r1_level=algorithm1_repetitions(level_delta),
    )


def algorithm2_schedule(epsilon: Any) -> Algorithm2Schedule:
    eps = _fraction(epsilon, "epsilon")
    if not 0 < eps < ALG2_EPSILON_BOUND:
        raise ScheduleDomainError(
            "MONTANARO_ALG2_DOMAIN", "Montanaro Algorithm 2 needs 0 < eps < 1/2", epsilon=str(eps)
        )
    return _algorithm2_schedule_cached(eps)


@dataclass(frozen=True)
class Algorithm3Schedule:
    sigma: Fraction
    epsilon: Fraction
    inner_epsilon: Fraction
    algorithm2: Algorithm2Schedule
    r2: int
    samples: int = 1

    @property
    def u(self) -> Fraction:
        return self.sigma / self.epsilon

    @property
    def ae_runs(self) -> int:
        return 2 * self.r2 * self.algorithm2.ae_runs

    @property
    def grid_size(self) -> int:
        return self.algorithm2.grid_size

    @property
    def common_cost(self) -> int:
        return self.samples + 2 * self.r2 * self.algorithm2.common_cost

    @property
    def common_ordinary(self) -> int:
        return self.samples + self.ae_runs * self.grid_size

    @property
    def common_inverse(self) -> int:
        return self.ae_runs * (self.grid_size - 1)

    @property
    def native(self) -> Mapping[str, int]:
        readouts = self.samples + self.ae_runs
        iterates = self.ae_runs * (self.grid_size - 1)
        return {
            "state_preparations": readouts,
            "measurements": readouts,
            "samples": self.samples,
            "ae_runs": self.ae_runs,
            "reflection_uses": iterates,
            "controlled_iterates": iterates,
        }


def algorithm3_schedule(sigma: Any, epsilon: Any) -> Algorithm3Schedule:
    s = _fraction(sigma, "sigma")
    e = _fraction(epsilon, "epsilon")
    if not s > 0:
        raise ScheduleDomainError("BAD_SIGMA", "sigma must be > 0", sigma=str(s))
    if not e > 0:
        raise ScheduleDomainError("BAD_EPSILON", "epsilon must be > 0", epsilon=str(e))
    if not e < ALG3_EPS_OVER_SIGMA_BOUND * s:
        raise ScheduleDomainError(
            "MONTANARO_ALG3_DOMAIN",
            "Montanaro Algorithm 3 needs eps < 4 sigma",
            sigma=str(s),
            epsilon=str(e),
        )
    inner = e / (ALG3_ACCURACY_DIVISOR * s)
    return Algorithm3Schedule(
        sigma=s,
        epsilon=e,
        inner_epsilon=inner,
        algorithm2=algorithm2_schedule(inner),
        r2=algorithm2_repetitions(),
    )


QMC2_BASE_FAILURE = Fraction(1, 3)


@lru_cache(maxsize=None)
def _qmc2_repetitions_cached(delta: Fraction) -> int:
    return smallest_odd_majority_count_exact(QMC2_BASE_FAILURE, delta)


def qmc2_repetitions(delta: Any) -> int:
    d = as_fraction(delta, name="delta")
    if not 0 < d < 1:
        raise ScheduleDomainError("BAD_DELTA", "delta must lie in (0, 1)", delta=str(d))
    return _qmc2_repetitions_cached(d)


r_out = qmc2_repetitions


@dataclass(frozen=True)
class QMC2Schedule:
    delta: Fraction
    r_out: int
    algorithm3: Algorithm3Schedule

    @property
    def sigma(self) -> Fraction:
        return self.algorithm3.sigma

    @property
    def epsilon(self) -> Fraction:
        return self.algorithm3.epsilon

    @property
    def common_cost(self) -> int:
        return self.r_out * self.algorithm3.common_cost

    @property
    def native(self) -> Mapping[str, int]:
        return {key: self.r_out * value for key, value in self.algorithm3.native.items()}


def qmc2_schedule(sigma: Any, epsilon: Any, delta: Any) -> QMC2Schedule:
    d = as_fraction(delta, name="delta")
    return QMC2Schedule(
        delta=d, r_out=qmc2_repetitions(d), algorithm3=algorithm3_schedule(sigma, epsilon)
    )
