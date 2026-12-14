import math

import pytest

import experiment_config as C
import qucb as Q
from kernels import successful_error

P = dict(sigma=C.SIGMA, delta=C.DELTA, c_ko=C.C_KO, c_2=C.C_2, master_seed=C.MASTER_SEED)


@pytest.fixture(scope="module")
def trajs():
    out = {}
    for gap in C.QMAB_GAPS:
        inst = Q.make_instance(gap)
        for j in range(3):
            for kernel in ("paired_uniform", "zero_error"):
                out[(gap, j, kernel)] = {
                    m: Q.simulate_trajectory(m, inst, C.trial_seed(j), kernel, max(C.HORIZONS), P)
                    for m in C.METHODS
                }
    return out


def test_instance():
    inst = Q.make_instance(3e-4)
    assert (
        inst.means == (0.5 - 3e-4, 0.5)
        and inst.gaps[1] == 0.0
        and inst.gaps[0] == pytest.approx(3e-4)
    )


def test_initial_radius_is_sigma_and_halving(trajs):
    for tr in trajs.values():
        for t in tr.values():
            assert [c.phase for c in t.calls[:2]] == ["init", "init"]
            assert [c.arm for c in t.calls[:2]] == [0, 1]
            assert all(c.eps == C.SIGMA for c in t.calls[:2])
            last = {0: C.SIGMA, 1: C.SIGMA}
            for c in t.calls[2:]:
                assert c.eps == last[c.arm] / 2
                last[c.arm] = c.eps


def test_rng_key_independent_of_method():
    key = (C.MASTER_SEED, C.trial_seed(4), "qmab-gap0.001", 7, 0)
    assert successful_error("paired_uniform", 0.1, "KO", key) == successful_error(
        "paired_uniform", 0.1, "QMC2", key
    )


def test_common_prefix_identical(trajs):
    for (gap, j, kernel), tr in trajs.items():
        n, ok, msg = Q.common_prefix_check(tr["KO"], tr["QMC2"])
        assert ok, msg
        assert n == min(len(tr["KO"].calls), len(tr["QMC2"].calls)) and n > 10


def test_prefix_check_detects_differences():
    inst = Q.make_instance(1e-3)
    a = Q.simulate_trajectory("KO", inst, C.trial_seed(0), "independent_uniform", 10**8, P)
    b = Q.simulate_trajectory("QMC2", inst, C.trial_seed(0), "independent_uniform", 10**8, P)
    assert not Q.common_prefix_check(a, b)[1]


def test_horizon_reuse_equals_direct_and_exact_accounting(trajs):
    for (gap, j, kernel), tr in trajs.items():
        inst = Q.make_instance(gap)
        for m, t in tr.items():
            for T in C.HORIZONS:
                ev = Q.evaluate_horizon(t, T)
                dr = Q.simulate_direct(m, inst, C.trial_seed(j), kernel, T, P)
                assert ev["completed_calls"] == dr["completed_calls"]
                assert ev["tail_queries"] == dr["tail_queries"]
                assert math.isclose(ev["regret"], dr["regret"], rel_tol=1e-12, abs_tol=1e-9)
                assert ev["total_queries"] == T

                used = sum(c.cost for c in t.calls[: ev["completed_calls"]])
                assert used + ev["tail_queries"] == T
                assert ev["next_call_cost"] > ev["tail_queries"]
                assert ev["tail_regret"] == ev["tail_queries"] * inst.gaps[ev["tail_arm"]]
                assert math.isclose(ev["regret"], ev["pre_tail_regret"] + ev["tail_regret"])


def test_fallback_when_initialization_does_not_fit():
    inst = Q.make_instance(1e-3)
    t = Q.simulate_trajectory("QMC2", inst, C.trial_seed(0), "paired_uniform", 10**6, P)
    ev = Q.evaluate_horizon(t, 20)
    assert ev["fallback"] and ev["regret"] == 20 * inst.gaps[Q.FALLBACK_ARM]
    assert Q.simulate_direct("QMC2", inst, C.trial_seed(0), "paired_uniform", 20, P)["fallback"]
