import numpy as np

from kernels import keyed_choice, keyed_symmetric, keyed_uniform01, successful_error


def test_keyed_values_are_deterministic_and_in_range():
    vals = [keyed_uniform01(123, j, "p", 7) for j in range(20000)]
    assert vals == [keyed_uniform01(123, j, "p", 7) for j in range(20000)]
    assert min(vals) >= 0.0 and max(vals) < 1.0
    assert abs(np.mean(vals) - 0.5) < 0.01 and abs(np.var(vals) - 1 / 12) < 0.005
    s = [keyed_symmetric(1, j) for j in range(1000)]
    assert min(s) >= -1.0 and max(s) < 1.0


def test_paired_kernel_ignores_method():
    key = (123, 456, "qmab-gap0.0001", 5, 1)
    u1, e1 = successful_error("paired_uniform", 0.25, "KO", key)
    u2, e2 = successful_error("paired_uniform", 0.25, "QMC2", key)
    assert (u1, e1) == (u2, e2) and abs(e1) <= 0.25


def test_independent_kernel_differs_and_zero_kernel():
    key = (123, 456, "qmab", 5, 1)
    a = successful_error("independent_uniform", 0.25, "KO", key)
    b = successful_error("independent_uniform", 0.25, "QMC2", key)
    assert a != b and abs(a[1]) <= 0.25 and abs(b[1]) <= 0.25
    assert successful_error("zero_error", 0.25, "KO", key) == (0.0, 0.0)


def test_keyed_choice():
    picks = {keyed_choice([3, 5, 9], "tie", j) for j in range(200)}
    assert picks == {3, 5, 9}
    assert keyed_choice([4], "x") == 4
