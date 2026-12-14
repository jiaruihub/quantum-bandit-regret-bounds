import math

import numpy as np
import pytest

import query_budgets as cm
import experiment_config as C


def test_g_values_and_guard():
    assert cm.g(0.0) == pytest.approx(1.0, abs=1e-15)
    u = 37.0
    assert cm.g(u) == pytest.approx(
        math.log(math.e + u) ** 1.5 * math.log(math.log(math.exp(math.e) + u))
    )
    grid = np.logspace(-1, 18, 400)
    vals = [cm.g(x) for x in grid]
    assert all(v >= 1.0 for v in vals)
    assert all(b >= a for a, b in zip(vals, vals[1:]))
    assert all(math.isfinite(v) for v in vals)
    with pytest.raises(ValueError):
        cm.g(-1.0)


def test_qmab_budgets():
    L = math.log(math.e / C.DELTA)
    assert cm.ko_budget(C.SIGMA, C.DELTA, C.SIGMA, 1.0) == math.ceil(L) == 11
    assert cm.qmc2_budget(C.SIGMA, C.DELTA, C.SIGMA, 1.0) == math.ceil(cm.g(1.0) * L) == 16
    prev_ko = prev_2 = 0
    for k in range(0, 40):
        eps = C.SIGMA / 2**k
        u = C.SIGMA / eps
        bko = cm.ko_budget(eps, C.DELTA, C.SIGMA, 1.0)
        b2 = cm.qmc2_budget(eps, C.DELTA, C.SIGMA, 1.0)
        raw_ko, raw_2 = max(1, u) * L, max(1, u) * cm.g(u) * L
        assert isinstance(bko, int) and isinstance(b2, int)
        assert raw_ko <= bko < raw_ko + 1 and raw_2 <= b2 < raw_2 + 1
        assert b2 >= bko
        assert bko >= prev_ko and b2 >= prev_2
        prev_ko, prev_2 = bko, b2

    assert cm.ko_budget(2 * C.SIGMA, C.DELTA, C.SIGMA, 1.0) == 11
    for bad in (0.0, -1.0, float("inf")):
        with pytest.raises(ValueError):
            cm.ko_budget(bad, C.DELTA, C.SIGMA, 1.0)
    for bad in (0.0, 1.0):
        with pytest.raises(ValueError):
            cm.qmc2_budget(0.1, bad, C.SIGMA, 1.0)


def test_qslb_stage_bound_exact():
    for d in (2, 3, 4):
        for T in C.HORIZONS:
            M = cm.qslb_stage_bound(d, T, 1.0, 1.0)
            x = d * math.log2(T**2 / d + 1)
            assert M == max(1, math.ceil(x))
            assert 2**M >= (T**2 / d + 1) ** d * (1 - 1e-12)
    assert [cm.qslb_stage_bound(2, T, 1.0, 1.0) for T in C.HORIZONS] == sorted(
        cm.qslb_stage_bound(2, T, 1.0, 1.0) for T in C.HORIZONS
    )


def test_qslb_budgets_share_base():
    ell = cm.qslb_confidence_log(131, C.DELTA)
    assert ell == pytest.approx(math.log(math.e * 131 / C.DELTA))
    for eps in (1.0, 0.3, 1e-3, 1e-8):
        bko = cm.qslb_ko_budget(eps, C.SIGMA, ell, 1.0)
        b2 = cm.qslb_qmc2_budget(eps, C.SIGMA, ell, 1.0)
        base = (C.SIGMA + 1) * ell / eps
        assert base <= bko < base + 1
        assert base * cm.g(C.SIGMA / eps) <= b2 < base * cm.g(C.SIGMA / eps) + 1
