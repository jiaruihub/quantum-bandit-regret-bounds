import json
import math
from fractions import Fraction

import numpy as np
import pytest

import experiment_config as C
import finite_schedules as FS
import qucb as QM
import qlinucb as QS
import run_figure_a as A
from kernels import keyed_choice
from numerical_diagnostics import experiment_metadata, output_diagnostics
from output_manifest import RunManifest, checked_artifact
from run_figure_b import params as qmab_params, summarize
from run_figure_c import params as qslb_params
from validate_estimator_schedules import load_reference_status


def test_strict_submaximum_never_enters_computed_argmax():
    assert QS._choose(np.array([1.0, 1.0 - 5e-13]), (3,)) == 0
    assert QS._choose(np.array([1.0, 0.1]), (3,)) == 0
    tied = np.array([1.0, 1.0])
    assert QS._choose(tied, (3,)) == keyed_choice([0, 1], "tie", 3)


def test_structural_initial_tie_and_nonunit_input():
    inst = QS.make_instance(3)
    seed = C.trial_seed(3)
    r = QS.run_horizon("KO", inst, seed, "paired_uniform", 10**5, qslb_params())
    assert r.stages[0].action == keyed_choice(
        list(range(50)), "tie", C.MASTER_SEED, seed, inst.problem_id, 0
    )
    nonunit = QS.QSLBInstance(
        2, np.array([[1.0, 0.0], [2.0, 0.0]]), np.zeros(2), np.zeros(2), np.zeros(2)
    )
    tiny = QS.run_horizon("KO", nonunit, seed, "zero_error", 1, qslb_params())
    assert tiny.tail_action == 1 and tiny.geometry_authority == "stored_binary64_actions"


def test_near_tie_threshold_only_changes_diagnostics(monkeypatch):
    inst = QS.make_instance(2)
    args = ("KO", inst, C.trial_seed(0), "paired_uniform", 10**6, qslb_params())
    a = QS.run_horizon(*args)
    monkeypatch.setattr(QS, "NEAR_TIE_DIAGNOSTIC", math.inf)
    b = QS.run_horizon(*args)
    assert b.near_tie_flag
    assert [(s.action, s.eps, s.cost) for s in a.stages] == [
        (s.action, s.eps, s.cost) for s in b.stages
    ]
    assert a.regret == b.regret


def test_requested_weight_matches_explicit_design():
    inst = QS.make_instance(3)
    r = QS.run_horizon("KO", inst, C.trial_seed(0), "paired_uniform", 10**7, qslb_params())
    V, b = np.eye(3), np.zeros(3)
    for s in r.stages:
        x = inst.X[s.action]
        weight = 1 / (s.eps * s.eps)
        V += weight * np.outer(x, x)
        b += weight * x * s.estimate
        vi = np.frombuffer(s.Vinv_after).reshape(3, 3)
        assert np.allclose(vi, np.linalg.inv(V), rtol=1e-9, atol=1e-12)
        assert np.allclose(np.frombuffer(s.b_after), b, rtol=1e-14)


def test_small_ill_conditioned_design_diagnostic():
    inst = QS.QSLBInstance(
        2, np.array([[1.0, 0.0], [1.0, 1e-5]]), np.array([0.5, 0.0]), np.zeros(2), np.full(2, 0.5)
    )
    r = QS.run_horizon("KO", inst, C.trial_seed(0), "zero_error", 10**7, qslb_params())
    assert r.min_eig_Vinv > 0
    assert all(math.isfinite(s.eps) for s in r.stages)
    assert experiment_metadata()["strict_theorem_eligible"] is False


def test_final_y_rounding_violation_is_observed_not_clipped():
    eps, u = 2e-16, 0.9
    y = 1.0 + eps * u
    d = output_diagnostics(y, 1.0, eps, u)
    assert abs(eps * u) <= eps
    assert d["stored_mean_contract_violation"] and d["stored_mean_error_ratio"] > 1
    assert d["output_projection_abs_error"] > 0


def test_allowed_error_endpoint_is_preserved():
    d = output_diagnostics(0.25, 0.5, 0.25, -1.0)
    assert d["stored_mean_error_ratio"] == 1 and not d["stored_mean_contract_violation"]


@pytest.mark.parametrize("method", C.METHODS)
def test_whole_initialization_fallback_boundary(method):
    inst, p = QM.make_instance(1e-3), qmab_params()
    one = QM._budget(method, p["sigma"], p)
    a = QM.simulate_trajectory(method, inst, C.trial_seed(0), "paired_uniform", one, p)
    assert not a.calls and QM.evaluate_horizon(a, one)["fallback"]
    b = QM.simulate_trajectory(method, inst, C.trial_seed(0), "paired_uniform", 2 * one, p)
    assert len(b.calls) == 2 and not QM.evaluate_horizon(b, 2 * one)["fallback"]


def test_a2_grid_rational_nodes_and_no_interpolated_threshold():
    nodes = list(A.a2_grid())
    assert len(nodes) == 481 and nodes[0][1] == 1 and nodes[-1][1] == 2**60
    assert all(u > 0 and isinstance(u, Fraction) for _, u in nodes)
    assert all(nodes[i][1] < nodes[i + 1][1] for i in range(len(nodes) - 1))
    rows = [
        dict(u=i + 1, ko_cap=k, qmc2_cap=10, cap_ratio_ko_over_qmc2=k / 10)
        for i, k in enumerate((11, 9, 12, 8))
    ]
    changes = A.sampled_sign_changes(rows)
    assert len(changes) == 3
    assert all("u_cross_loglinear" not in c for c in changes)


@pytest.mark.parametrize(
    "factor,expected",
    [
        (Fraction(3, 2), 1.4871294450),
        (Fraction(8, 5), 0.7783516185),
        (Fraction(2), 0.9859122393),
        (Fraction(17, 8), 1.0078993907),
        (Fraction(4), 0.9705452726),
    ],
)
def test_a2_offgrid_ordering_regression(factor, expected):
    u = 2**57 * factor
    ko = FS.ko_cap(C.SIGMA_Q, C.SIGMA_Q / u, C.DELTA_Q)
    q2 = FS.qmc2_cap(C.SIGMA_Q, C.SIGMA_Q / u, C.DELTA_Q)
    assert ko["cap"] / q2["cap"] == pytest.approx(expected, rel=1e-9)
    assert FS.numerical_status()["error_bound"] is None
    assert FS.numerical_status()["numerical_certification"] == "not_certified"


def test_a1_constant_sensitivity_uses_integer_ceilings(monkeypatch):
    monkeypatch.setattr(C, "A1_LOG2_U_MAX", 0)
    primary = A.a1_rows()
    sensitivity = A.a1_sensitivity_rows(primary)
    assert len(sensitivity) == 5 * len(primary)
    assert {r["c2_over_cKO"] for r in sensitivity} == set(C.A1_CONSTANT_RATIOS)
    for r in sensitivity:
        assert isinstance(r["B_QMC2"], int)
    assert "unrounded_breakeven_guide" in primary[0]


def _trial_rows():
    return [
        dict(
            kernel="paired_uniform",
            gap=1e-3,
            horizon=100,
            method=m,
            trial=0,
            regret=1.0,
            pre_tail_regret=1.0,
            tail_regret=0.0,
            tail_queries=0,
            completed_calls=2,
            completed_updates=0,
            fallback=False,
        )
        for m in C.METHODS
    ]


def test_summary_rejects_missing_duplicate_or_incomplete_trials():
    rows = _trial_rows()
    with pytest.raises(ValueError, match="differ"):
        summarize(rows[:1], "gap", expected_trials=1)
    with pytest.raises(ValueError, match="duplicate"):
        summarize(rows + rows[:1], "gap", expected_trials=1)
    with pytest.raises(ValueError, match="requested"):
        summarize(rows, "gap", expected_trials=2)
    with pytest.raises(ValueError, match="cells"):
        summarize(rows, "gap", expected_trials=1, expected_cells={("paired_uniform", 1e-3, 200)})
    out = summarize(rows, "gap", expected_trials=1)
    assert out[0]["n_trials"] == 1 and not out[0]["strict_theorem_eligible"]


@pytest.mark.parametrize(
    "exc,state",
    [
        (ModuleNotFoundError("missing", name="mpmath"), "unavailable"),
        (ModuleNotFoundError("broken", name="ko_schedule_reference"), "failed"),
        (ImportError("missing symbol"), "failed"),
        (RuntimeError("broken"), "failed"),
    ],
)
def test_import_failure_is_not_silently_unavailable(exc, state):
    def loader():
        raise exc

    assert load_reference_status(loader)[0] == state


def _manifest(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    (src / "a.py").write_text("x=1\n")
    out = tmp_path / "outputs"
    m = RunManifest(out, src, trials=1)
    artifact = out / "data.csv"
    artifact.write_text("value\n1\n")
    m.register([artifact])
    return m, artifact, src, out


def test_manifest_rejects_unlisted_changed_and_interrupted_outputs(tmp_path):
    m, artifact, src, out = _manifest(tmp_path)
    with pytest.raises(ValueError, match="incomplete"):
        checked_artifact(artifact, output_dir=out, source_dir=src)
    assert checked_artifact(artifact, m.run_id, out, src) == artifact
    m.finish("completed")
    assert checked_artifact(artifact, output_dir=out, source_dir=src) == artifact
    old = out / "old.csv"
    old.write_text("old")
    with pytest.raises(ValueError, match="unlisted"):
        checked_artifact(old, output_dir=out, source_dir=src)
    artifact.write_text("changed")
    with pytest.raises(ValueError, match="changed output"):
        checked_artifact(artifact, output_dir=out, source_dir=src)


def test_manifest_checks_source_and_next_run_invalidates_old_manifest(tmp_path):
    m, artifact, src, out = _manifest(tmp_path)
    m.finish("completed")
    (src / "a.py").write_text("x=2\n")
    with pytest.raises(ValueError, match="source changed"):
        checked_artifact(artifact, output_dir=out, source_dir=src)
    second = RunManifest(out, src, trials=1)
    with pytest.raises(ValueError, match="incomplete"):
        checked_artifact(artifact, output_dir=out, source_dir=src)
    with pytest.raises(ValueError, match="active run"):
        checked_artifact(artifact, m.run_id, out, src)
    second.finish("failed", "interrupted")
    assert json.loads(second.path.read_text())["strict_theorem_eligible"] is False
