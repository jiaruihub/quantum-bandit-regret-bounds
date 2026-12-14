import math
from fractions import Fraction

import mpmath
import pytest

import experiment_config as C
import finite_schedules as FS


def test_known_values():
    assert FS.loglog_constant(Fraction(1, 12)) == Fraction(1683, 512)
    assert FS.ko_wrapper_R(Fraction(1, 10_000)) == 167
    assert FS.problem3_worst_case(Fraction(1, 8), Fraction(1, 12))[0] == 51_477_616
    q = FS.qmc2_cap(Fraction(1, 2), Fraction(1, 2), Fraction(1, 10_000))
    assert (q["A3"], q["r_out"], q["cap"]) == (589_537, 117, 68_975_829)
    assert FS.r1(Fraction(1, 10)) == 3 and FS.r2() == 3 and FS.r_out(Fraction(1, 10)) == 15


def _exact_K(delta: Fraction) -> int:
    K = 1
    while True:
        h = (K + 1) // 2
        tail = Fraction(sum(math.comb(K, i) * 2 ** (K - i) for i in range(h, K + 1)), 3**K)
        if tail <= delta:
            return K
        K += 2


@pytest.mark.parametrize(
    "delta",
    [
        Fraction(3, 10),
        Fraction(1, 4),
        Fraction(1, 10),
        Fraction(1, 1000),
        Fraction(1, 10**9),
        Fraction(1, 10**30),
    ],
)
def test_majority_votes_match_exact_rationals(delta):
    got = FS.majority_votes(lambda d: -mpmath.log(mpmath.mpf(delta.numerator) / delta.denominator))
    assert got == _exact_K(delta)


def test_caps_increase_with_u():
    ko = [FS.ko_cap(C.SIGMA_Q, C.SIGMA_Q / 2**e, C.DELTA_Q)["cap"] for e in range(0, 12)]
    q2 = [FS.qmc2_cap(C.SIGMA_Q, C.SIGMA_Q / 2**e, C.DELTA_Q)["cap"] for e in range(0, 12)]
    assert ko == sorted(ko) and q2 == sorted(q2)


def test_reference_schedule_agreement():
    from validate_estimator_schedules import load_reference_status

    state, modules, error = load_reference_status()
    if state == "unavailable":
        pytest.skip(f"reference numerical dependency unavailable: {error}")
    assert state == "passed", error
    KS, Q2 = modules
    for u in (Fraction(1), Fraction(2), Fraction(4), Fraction(16), Fraction(256), Fraction(10_000)):
        eps = C.SIGMA_Q / u
        assert (
            FS.ko_cap(C.SIGMA_Q, eps, C.DELTA_Q)["cap"]
            == KS.ko_p6_schedule(C.SIGMA_Q, eps, C.DELTA_Q).max_common
        )
        assert (
            FS.qmc2_cap(C.SIGMA_Q, eps, C.DELTA_Q)["cap"]
            == Q2.qmc2_schedule(C.SIGMA_Q, eps, C.DELTA_Q).common_cost
        )
