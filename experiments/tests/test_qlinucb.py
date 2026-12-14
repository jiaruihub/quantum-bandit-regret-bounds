import dataclasses
import math

import numpy as np
import pytest

import query_budgets as cm
import experiment_config as C
import qlinucb as Q

P = dict(
    sigma=C.SIGMA,
    delta=C.DELTA,
    c_ko=C.C_KO,
    c_2=C.C_2,
    master_seed=C.MASTER_SEED,
    lam=C.QSLB_LAMBDA,
    L=C.QSLB_L,
    S=C.QSLB_S,
)


@pytest.mark.parametrize("d", [2, 3, 4])
def test_instance_geometry(d):
    inst = Q.make_instance(d)
    again = Q.make_instance(d)
    assert np.array_equal(inst.X, again.X)
    assert inst.X.shape == (50, d)
    assert np.allclose(np.linalg.norm(inst.X, axis=1), 1.0, atol=1e-13)
    gaps = 1e-4 * 100 ** (np.arange(49) / 48)
    assert np.allclose(inst.gaps[1:], gaps, rtol=1e-14, atol=0)
    assert np.allclose(inst.X @ inst.theta, 0.5 - inst.gaps, atol=1e-15)
    assert np.array_equal(inst.X[0], np.eye(d)[0])
    if d == 2:
        assert set(np.sign(inst.X[1:, 1])) == {-1.0, 1.0}


def test_controller_uses_public_S_not_hidden_norm():
    inst = Q.make_instance(3)
    assert np.linalg.norm(inst.theta) == 0.5 and P["S"] == 1.0
    r1 = Q.run_horizon("KO", inst, C.trial_seed(1), "paired_uniform", 10**8, P)
    hidden = dataclasses.replace(inst, theta=np.array([0.5, 0.3, -0.2]))
    r2 = Q.run_horizon("KO", hidden, C.trial_seed(1), "paired_uniform", 10**8, P)
    assert [s.action for s in r1.stages] == [s.action for s in r2.stages]
    r3 = Q.run_horizon("KO", inst, C.trial_seed(1), "paired_uniform", 10**8, dict(P, S=0.5))
    assert [(s.action, s.eps) for s in r1.stages] != [(s.action, s.eps) for s in r3.stages]


def _independent_reference(method, inst, seed, kernel, T):
    """Direct implementation with explicit V and inverse (no rank-one update)."""
    from kernels import keyed_choice, successful_error

    d, X = inst.d, inst.X
    M = cm.qslb_stage_bound(d, T, 1.0, 1.0)
    ell = math.log(math.e * M / C.DELTA)
    V, b, q, s, out = np.eye(d), np.zeros(d), 0, 0, []
    while True:
        Vi = np.linalg.inv(V)
        beta = 1.0 * 1.0 + math.sqrt(d * s)
        w = np.sqrt(np.einsum("ij,jk,ik->i", X, Vi, X))
        sc = X @ (Vi @ b) + beta * w
        cand = (
            list(range(len(X)))
            if s == 0 and inst.analytic_unit_actions
            else [int(i) for i in np.flatnonzero(sc == sc.max())]
        )
        a = keyed_choice(cand, "tie", C.MASTER_SEED, seed, inst.problem_id, s)
        eps = float(w[a])
        cost = cm.qslb_budget(method, eps, C.SIGMA, ell, 1.0, 1.0)
        if q + cost > T:
            return out, a
        _, err = successful_error(kernel, eps, method, (C.MASTER_SEED, seed, inst.problem_id, s, a))
        weight = 1.0 / (eps * eps)
        V = V + weight * np.outer(X[a], X[a])
        b = b + X[a] * weight * (inst.means[a] + err)
        out.append((a, eps))
        q += cost
        s += 1


@pytest.mark.parametrize("d", [2, 3, 4])
def test_algorithm2_matches_independent_reference(d):
    inst = Q.make_instance(d)
    for method in C.METHODS:
        run = Q.run_horizon(method, inst, C.trial_seed(2), "paired_uniform", 10**7, P)
        ref, tail = _independent_reference(method, inst, C.trial_seed(2), "paired_uniform", 10**7)
        assert [s.action for s in run.stages] == [a for a, _ in ref] and run.tail_action == tail
        assert all(math.isclose(s.eps, e, rel_tol=1e-9) for s, (_, e) in zip(run.stages, ref))


@pytest.mark.parametrize("d", [2, 3, 4])
def test_float64_path_matches_60_digit_reference(d):
    inst = Q.make_instance(d)
    for method in C.METHODS:
        run = Q.run_horizon(method, inst, C.trial_seed(0), "paired_uniform", 10**10, P)
        ref, tail = Q.simulate_reference_mp(
            method, inst, C.trial_seed(0), "paired_uniform", 10**10, P
        )
        assert [s.action for s in run.stages] == [a for a, _ in ref] and run.tail_action == tail
        assert max(abs(s.eps - e) / e for s, (_, e) in zip(run.stages, ref)) < 1e-12


@pytest.mark.parametrize("d", [2, 3, 4])
def test_run_invariants_and_pairing(d):
    inst = Q.make_instance(d)
    for kernel in ("paired_uniform", "zero_error"):
        for T in C.HORIZONS:
            runs = {m: Q.run_horizon(m, inst, C.trial_seed(5), kernel, T, P) for m in C.METHODS}
            for r in runs.values():
                assert r.max_det_err < 1e-9 and r.min_eig_Vinv > 0
                assert all(s.eps > 0 and math.isfinite(s.eps) for s in r.stages)
                assert len(r.stages) <= r.M and r.delta_call == C.DELTA / r.M
                used = sum(s.cost for s in r.stages)
                assert used + r.tail_queries == T and r.tail_cost > r.tail_queries
                assert r.tail_regret == r.tail_queries * inst.gaps[r.tail_action]
                assert [s.stage for s in r.stages] == list(range(1, len(r.stages) + 1))
            n, ok, msg = Q.common_prefix_check(runs["KO"], runs["QMC2"])
            assert ok, msg
            assert n == min(len(runs["KO"].stages), len(runs["QMC2"].stages))
