"""Independent KO Problem 6 schedule reference; numerical comparisons remain uncertified."""

from __future__ import annotations

import bisect
import math
import numbers
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from types import MappingProxyType
from typing import Any, Dict, List, Mapping, Optional, Tuple, Callable

import mpmath

from schedule_reference_numeric import (
    ScheduleDomainError,
    SchedulePrecisionError,
    as_fraction,
    numerical_ceil,
    numerical_floor,
    to_mpf,
)

MAX_PHASE_BITS = 62

MT_DECISION_FACTOR = Fraction(142, 100)

MT_PHASE_CONSTANT = 60

MT_EPS_MAX = Fraction(1)

P2_SCALE = 32

P3_RATIO_BASE = Fraction(4, 3)

P3_RATIO_ROOT = 2

P6_CHEBYSHEV_FAILURE = Fraction(1, 4)

P6_EPS_FACTOR = Fraction(1, 4)

KOP6_BASE_FAILURE = Fraction(1, 3)

WRAP_HOEFFDING_FACTOR = 18

WRAP_N_OFFSET = 1

LOGLOG_GRID_DENOMINATOR = 1024

LOGLOG_TERMS = 200

LOGLOG_DPS = 60

LOGLOG_RELATIVE_MARGIN_DIGITS = 45

MAJORITY_FLOAT_MARGIN = Fraction(1, 10**6)

MAJORITY_EXACT_DPS = 60

MAJORITY_MAX_HALF_VOTES = 10**7


def exact(value: Any, *, name: str = "value") -> Fraction:
    return as_fraction(value, name=name)


def require_positive_int(value: Any, *, name: str = "n") -> int:
    if isinstance(value, bool) or not isinstance(value, numbers.Integral) or int(value) < 1:
        raise ScheduleDomainError(
            "BAD_INTEGER", f"{name} must be a positive integer", parameter=name, value=repr(value)
        )
    return int(value)


def require_budget(value: Any, *, name: str = "beta") -> Fraction:
    b = exact(value, name=name)
    if not 0 < b < 1:
        raise ScheduleDomainError(
            "BAD_FAILURE_BUDGET", f"{name} must lie in (0, 1)", parameter=name, value=str(b)
        )
    return b


def require_accuracy(
    value: Any, *, name: str = "epsilon", upper: Fraction = Fraction(1)
) -> Fraction:
    e = exact(value, name=name)
    if not 0 < e <= upper:
        raise ScheduleDomainError(
            "BAD_ACCURACY", f"{name} must lie in (0, {upper}]", parameter=name, value=str(e)
        )
    return e


def _frozen(data: Mapping[str, Any]) -> Mapping[str, Any]:
    return MappingProxyType(dict(data))


@lru_cache(maxsize=None)
def main_task_phase_bits(eps_main: Any) -> int:
    eps = exact(eps_main, name="eps_main")
    if not 0 < eps <= MT_EPS_MAX:
        raise ScheduleDomainError(
            "MAIN_TASK_EPS_DOMAIN", "Main Task accuracy must lie in (0, 1]", eps_main=str(eps)
        )
    const = MT_PHASE_CONSTANT
    bits = numerical_ceil(lambda dps: mpmath.log(const * mpmath.pi / to_mpf(eps, dps), 2))
    if bits > MAX_PHASE_BITS:
        raise ScheduleDomainError(
            "PHASE_BITS_LIMIT",
            "Main Task needs more phase qubits than the register cap",
            phase_bits=bits,
            cap=MAX_PHASE_BITS,
            eps_main=str(eps),
        )
    return bits


def main_task_iterates(phase_bits: int) -> int:
    return (1 << int(phase_bits)) - 1


def main_task_cost(phase_bits: int) -> int:
    return 2 * main_task_iterates(phase_bits) + 1


@lru_cache(maxsize=None)
def main_task_far_index(eps_main: Any, phase_bits: int) -> int:
    eps = exact(eps_main, name="eps_main")
    grid = 1 << int(phase_bits)
    scaled = MT_DECISION_FACTOR * eps * grid
    return numerical_floor(lambda dps: to_mpf(scaled, dps) / (2 * mpmath.pi))


def _require_odd(votes: Any) -> int:
    k = require_positive_int(votes, name="votes")
    if k % 2 == 0:
        raise ScheduleDomainError("EVEN_VOTES", "majority vote counts are odd", votes=k)
    return k


def majority_tail(votes: int) -> Fraction:
    k = _require_odd(votes)
    half = (k + 1) // 2
    num = sum((math.comb(k, i) << k - i for i in range(half, k + 1)))
    return Fraction(num, 3**k)


_LN3 = math.log(3.0)


class _MajorityTable:
    def __init__(self) -> None:
        self._m = 0
        self._num = 1
        self._binom = 1
        self._neglog: List[float] = [_LN3]

    def _step(self) -> None:
        m = self._m
        self._num = 9 * self._num - (self._binom << m + 1)
        self._binom = self._binom * (2 * m + 3) * (2 * m + 2) // ((m + 1) * (m + 2))
        self._m = m + 1
        self._neglog.append((2 * self._m + 1) * _LN3 - math.log(self._num))

    def extend_until(self, target: float) -> None:
        while self._neglog[-1] < target:
            if self._m >= MAJORITY_MAX_HALF_VOTES:
                raise SchedulePrecisionError(
                    "MAJORITY_COUNT_LIMIT",
                    "majority count exceeds the implementation cap",
                    cap=MAJORITY_MAX_HALF_VOTES,
                )
            self._step()

    @property
    def neglog(self) -> List[float]:
        return self._neglog


_MAJORITY_TABLE = _MajorityTable()


def _majority_numerator_direct(m: int) -> int:
    k = 2 * m + 1
    return sum((math.comb(k, i) << k - i for i in range(m + 1, k + 1)))


def _majority_neglog_satisfies(m: int, neg_log_delta: Callable[[int], Any]) -> bool:
    k = 2 * m + 1
    num = _majority_numerator_direct(m)
    dps = MAJORITY_EXACT_DPS
    with mpmath.workdps(dps):
        lhs = k * mpmath.log(3) - mpmath.log(mpmath.mpf(num))
        rhs = mpmath.mpf(neg_log_delta(dps))
        tol = mpmath.mpf(10) ** (-40) * max(mpmath.mpf(1), abs(rhs))
        return bool(lhs - rhs > tol)


def majority_count_neglog(neg_log_delta: Callable[[int], Any]) -> int:
    with mpmath.workdps(30):
        approx = float(neg_log_delta(30))
    if not approx > 0:
        raise ScheduleDomainError(
            "BAD_FAILURE_BUDGET", "majority test needs delta < 1", neg_log_delta=approx
        )
    margin = float(MAJORITY_FLOAT_MARGIN)
    table = _MAJORITY_TABLE
    table.extend_until(approx + margin)
    values = table.neglog
    index = bisect.bisect_left(values, approx - margin)
    while True:
        if index >= len(values):
            table.extend_until(values[-1] + 1.0)
            values = table.neglog
        screen = values[index]
        if screen >= approx + margin:
            return 2 * index + 1
        if _majority_neglog_satisfies(index, neg_log_delta):
            return 2 * index + 1
        index += 1


@dataclass(frozen=True)
class LogLogRatio:
    name: str
    base: Fraction
    root: int


P3_RATIO = LogLogRatio("problem3_binary_search", P3_RATIO_BASE, P3_RATIO_ROOT)


def loglog_bound_upper(
    constant: Any, ratio: LogLogRatio = P3_RATIO, terms: int = LOGLOG_TERMS
) -> "mpmath.mpf":
    c_val = exact(constant, name="C")
    if not c_val > 0:
        raise ScheduleDomainError("BAD_LOGLOG_CONSTANT", "C must be > 0", C=str(c_val))
    dps = LOGLOG_DPS
    with mpmath.workdps(dps):
        rho = mpmath.root(to_mpf(ratio.base, dps), ratio.root)
        c = to_mpf(c_val, dps)
        total = mpmath.mpf(0)
        rk = mpmath.mpf(1)
        for _ in range(int(terms)):
            total += mpmath.exp(-c * rk)
            rk *= rho
        x = c * rk
        tail = mpmath.exp(-x) / -mpmath.expm1(-x * mpmath.log(rho))
        total += tail
        return total * (1 + mpmath.mpf(10) ** (-LOGLOG_RELATIVE_MARGIN_DIGITS))


@lru_cache(maxsize=None)
def loglog_constant(beta: Any, ratio: LogLogRatio = P3_RATIO) -> Fraction:
    b = require_budget(beta, name="beta")
    grid = LOGLOG_GRID_DENOMINATOR
    dps = LOGLOG_DPS
    with mpmath.workdps(dps):
        target = to_mpf(b, dps) * (1 - mpmath.mpf(10) ** (-LOGLOG_RELATIVE_MARGIN_DIGITS))

    def ok(m: int) -> bool:
        with mpmath.workdps(dps):
            return bool(loglog_bound_upper(Fraction(m, grid), ratio) <= target)

    first = numerical_ceil(lambda d: grid * mpmath.log(1 / to_mpf(b, d)))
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
    return Fraction(hi, grid)


def problem3_width(far_steps: int, close_steps: int) -> Fraction:
    return Fraction(2 * 3**close_steps, 2**far_steps * 4**close_steps)


@dataclass(frozen=True)
class Problem3Stage:
    width: Fraction
    epsilon: Fraction
    loglog_C: Fraction
    eps_j: Fraction
    eps_main: Fraction
    phase_bits: int
    far_index: int
    votes: int
    neg_log_delta: float
    run_cost: int
    stage_cost: int


@lru_cache(maxsize=None)
def problem3_stage(width: Any, epsilon: Any, loglog_C: Any) -> Problem3Stage:
    w, eps, c_ll = (exact(width), exact(epsilon), exact(loglog_C))
    if not w > eps:
        raise ScheduleDomainError(
            "NO_STAGE", "Problem 3 stops when |I| <= eps", width=str(w), epsilon=str(eps)
        )
    eps_j = w / 2
    eps_main = eps_j / P2_SCALE
    bits = main_task_phase_bits(eps_main)
    ratio = w / eps

    def neg_log(dps: int) -> Any:
        return to_mpf(c_ll, dps) * mpmath.sqrt(to_mpf(ratio, dps))

    votes = majority_count_neglog(neg_log)
    run_cost = main_task_cost(bits)
    with mpmath.workdps(30):
        display = float(neg_log(30))
    return Problem3Stage(
        width=w,
        epsilon=eps,
        loglog_C=c_ll,
        eps_j=eps_j,
        eps_main=eps_main,
        phase_bits=bits,
        far_index=main_task_far_index(eps_main, bits),
        votes=votes,
        neg_log_delta=display,
        run_cost=run_cost,
        stage_cost=votes * run_cost,
    )


@dataclass(frozen=True)
class Problem3WorstCase:
    epsilon: Fraction
    beta: Fraction
    loglog_C: Fraction
    max_common: int
    max_main_task_runs: int
    max_stages: int
    max_phase_bits: int
    reachable_states: int
    attaining_path: Tuple[bool, ...]
    stage_table: Tuple[Problem3Stage, ...]


@lru_cache(maxsize=None)
def problem3_worst_case(epsilon: Any, beta: Any) -> Problem3WorstCase:
    eps = require_accuracy(epsilon)
    b = require_budget(beta)
    c_ll = loglog_constant(b, P3_RATIO)
    memo: Dict[Tuple[int, int], Tuple[int, int, int, int, Optional[bool]]] = {}

    def solve(far_steps: int, close_steps: int) -> Tuple[int, int, int, int, Optional[bool]]:
        key = (far_steps, close_steps)
        hit = memo.get(key)
        if hit is not None:
            return hit
        w = problem3_width(far_steps, close_steps)
        if w <= eps:
            res: Tuple[int, int, int, int, Optional[bool]] = (0, 0, 0, 0, None)
        else:
            st = problem3_stage(w, eps, c_ll)
            f = solve(far_steps + 1, close_steps)
            c = solve(far_steps, close_steps + 1)
            res = (
                st.stage_cost + max(f[0], c[0]),
                st.votes + max(f[1], c[1]),
                1 + max(f[2], c[2]),
                max(st.phase_bits, f[3], c[3]),
                f[0] >= c[0],
            )
        memo[key] = res
        return res

    top = solve(0, 0)
    path: List[bool] = []
    a = c = 0
    while True:
        node = memo[a, c]
        if node[4] is None:
            break
        path.append(bool(node[4]))
        if node[4]:
            a += 1
        else:
            c += 1
    stages = sorted(
        (
            problem3_stage(problem3_width(k[0], k[1]), eps, c_ll)
            for k, v in memo.items()
            if v[4] is not None
        ),
        key=lambda s: s.width,
        reverse=True,
    )
    return Problem3WorstCase(
        epsilon=eps,
        beta=b,
        loglog_C=c_ll,
        max_common=top[0],
        max_main_task_runs=top[1],
        max_stages=top[2],
        max_phase_bits=top[3],
        reachable_states=len(stages),
        attaining_path=tuple(path),
        stage_table=tuple(stages),
    )


@dataclass(frozen=True)
class Problem3Call:
    role: str
    epsilon: Fraction
    beta: Fraction
    worst: Problem3WorstCase

    @property
    def max_common(self) -> int:
        return self.worst.max_common

    @property
    def max_main_task_runs(self) -> int:
        return self.worst.max_main_task_runs

    @property
    def max_phase_bits(self) -> int:
        return self.worst.max_phase_bits


def problem3_call(role: str, epsilon: Any, beta: Any) -> Problem3Call:
    eps, b = (exact(epsilon), exact(beta))
    return Problem3Call(role, eps, b, problem3_worst_case(eps, b))


@dataclass(frozen=True)
class Problem6Schedule:
    n: int
    beta: Fraction
    sigma_bound: Fraction
    samples: int
    call: Optional[Problem3Call]
    max_common: int
    max_main_task_runs: int
    max_phase_bits: int


@lru_cache(maxsize=None)
def problem6_schedule(n: Any, beta: Any, sigma_bound: Any) -> Problem6Schedule:
    nn = require_positive_int(n)
    b = require_budget(beta)
    sb = exact(sigma_bound, name="sigma_bound")
    if sb < 0:
        raise ScheduleDomainError("BAD_SIGMA_BOUND", "sigma_bound must be >= 0", value=str(sb))
    if sb == 0:
        return Problem6Schedule(nn, b, sb, 1, None, 1, 0, 0)
    if not b > P6_CHEBYSHEV_FAILURE:
        raise ScheduleDomainError(
            "BUDGET_BELOW_CHEBYSHEV", "Problem 6 needs beta > 1/4", beta=str(b)
        )
    call = problem3_call("problem6", P6_EPS_FACTOR / nn, b - P6_CHEBYSHEV_FAILURE)
    return Problem6Schedule(
        nn, b, sb, 1, call, 1 + call.max_common, call.max_main_task_runs, call.max_phase_bits
    )


def wrapper_n(sigma: Any, epsilon: Any) -> int:
    s = exact(sigma, name="sigma")
    e = exact(epsilon, name="epsilon")
    if not s > 0 or not e > 0:
        raise ScheduleDomainError(
            "BAD_WRAPPER_PARAMETERS", "need sigma > 0 and epsilon > 0", sigma=str(s), epsilon=str(e)
        )
    q = s / e
    return q.numerator // q.denominator + WRAP_N_OFFSET


def wrapper_repetitions(delta: Any) -> int:
    d = require_budget(delta, name="delta")
    r = numerical_ceil(lambda dps: WRAP_HOEFFDING_FACTOR * mpmath.log(1 / to_mpf(d, dps)))
    r = max(r, 1)
    return r if r % 2 == 1 else r + 1


@dataclass(frozen=True)
class KOP6Schedule:
    sigma: Fraction
    epsilon: Fraction
    delta: Fraction
    n: int
    repetitions: int
    base_beta: Fraction
    problem6: Problem6Schedule
    max_common_per_run: int
    max_common: int
    max_native: Mapping[str, int]
    max_phase_bits: int
    epsilon_ideal: Fraction
    delta_ideal: Fraction


@lru_cache(maxsize=256)
def _ko_p6_schedule(sigma: Fraction, epsilon: Fraction, delta: Fraction) -> KOP6Schedule:
    n = wrapper_n(sigma, epsilon)
    reps = wrapper_repetitions(delta)
    p6 = problem6_schedule(n, KOP6_BASE_FAILURE, sigma)
    native = {
        "measurements": reps * (p6.samples + p6.max_main_task_runs),
        "qpe_runs": reps * p6.max_main_task_runs,
        "samples": reps * p6.samples,
    }
    return KOP6Schedule(
        sigma=sigma,
        epsilon=epsilon,
        delta=delta,
        n=n,
        repetitions=reps,
        base_beta=KOP6_BASE_FAILURE,
        problem6=p6,
        max_common_per_run=p6.max_common,
        max_common=reps * p6.max_common,
        max_native=_frozen(native),
        max_phase_bits=p6.max_phase_bits,
        epsilon_ideal=sigma / n,
        delta_ideal=majority_tail(reps),
    )


def ko_p6_schedule(sigma: Any, epsilon: Any, delta: Any) -> KOP6Schedule:
    s = exact(sigma, name="sigma")
    if not s > 0:
        raise ScheduleDomainError(
            "BAD_SIGMA", "the KO Problem 6 route needs sigma > 0", sigma=str(s)
        )
    return _ko_p6_schedule(s, exact(epsilon, name="epsilon"), require_budget(delta, name="delta"))
