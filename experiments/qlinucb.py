"""QLinUCB controller for QSLB with weighted ridge and normalized estimator budgets."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from fractions import Fraction

import numpy as np

import query_budgets as cm
from kernels import keyed_choice, successful_error
from numerical_diagnostics import output_diagnostics

NEAR_TIE_DIAGNOSTIC = 1e-12


def gap_spectrum(n_sub: int = 49, gmin: float = 1e-4, gmax: float = 1e-2) -> np.ndarray:
    j = np.arange(1, n_sub + 1)
    return gmin * (gmax / gmin) ** ((j - 1) / (n_sub - 1))


def directions(d: int, n_sub: int = 49) -> np.ndarray:
    """Deterministic unit directions v_j in R^{d-1}, j = 1..n_sub."""
    j = np.arange(1, n_sub + 1, dtype=float)
    golden = math.pi * (3.0 - math.sqrt(5.0))
    if d == 2:
        return ((-1.0) ** j)[:, None]
    if d == 3:
        phi = j * golden
        return np.stack([np.cos(phi), np.sin(phi)], axis=1)
    if d == 4:
        z = 1.0 - (2.0 * j - 1.0) / n_sub
        r = np.sqrt(1.0 - z**2)
        phi = j * golden
        return np.stack([r * np.cos(phi), r * np.sin(phi), z], axis=1)
    raise ValueError("directions are defined for d in {2,3,4}")


@dataclass(frozen=True)
class QSLBInstance:
    d: int
    X: np.ndarray
    theta: np.ndarray
    gaps: np.ndarray
    means: np.ndarray
    analytic_unit_actions: bool = False

    @property
    def problem_id(self) -> str:
        return f"qslb-d{self.d}"


def make_instance(
    d: int, n_actions: int = 50, gmin: float = 1e-4, gmax: float = 1e-2
) -> QSLBInstance:
    n_sub = n_actions - 1
    gaps_sub = gap_spectrum(n_sub, gmin, gmax)
    v = directions(d, n_sub)
    x1 = 1.0 - 2.0 * gaps_sub
    rad = np.sqrt(1.0 - x1**2)
    X = np.zeros((n_actions, d))
    X[0, 0] = 1.0
    X[1:, 0] = x1
    X[1:, 1:] = rad[:, None] * v
    theta = np.zeros(d)
    theta[0] = 0.5
    means = X @ theta
    gaps = np.concatenate([[0.0], gaps_sub])

    assert np.allclose(np.linalg.norm(v, axis=1), 1.0, rtol=0, atol=1e-13)
    assert np.allclose(np.linalg.norm(X, axis=1), 1.0, rtol=0, atol=1e-13), "actions not unit norm"
    assert np.allclose(means, 0.5 - gaps, rtol=0, atol=1e-15), "gaps not realized"
    assert len({tuple(np.round(r, 15)) for r in X}) == n_actions, "actions not distinct"
    assert np.all(means[1:] < means[0])
    return QSLBInstance(d, X, theta, gaps, means, analytic_unit_actions=True)


@dataclass
class StageRecord:
    stage: int
    action: int
    eps: float
    u: float
    delta: float
    cost: int
    q_start: int
    q_end: int
    U: float
    estimate: float
    Vinv_after: bytes
    b_after: bytes
    stored_mean_error_ratio: float
    stored_mean_contract_violation: bool
    output_projection_abs_error: float


@dataclass
class QSLBRun:
    method: str
    kernel: str
    trial: int
    d: int
    T: int
    M: int
    ell: float
    delta_call: float
    stages: list[StageRecord] = field(default_factory=list)
    regret: float = 0.0
    pre_tail_regret: float = 0.0
    tail_regret: float = 0.0
    tail_queries: int = 0
    tail_action: int = -1
    tail_cost: int = 0
    max_det_err: float = 0.0
    min_eig_Vinv: float = math.inf
    min_relative_top2_gap_after_initial: float | None = None
    near_tie_flag: bool = False
    max_stored_mean_error_ratio: float = 0.0
    stored_mean_contract_violations: int = 0
    max_output_projection_abs_error: float = 0.0
    max_requested_weight_residual: float = 0.0
    geometry_authority: str = "stored_binary64_actions"
    max_squared_norm_residual: float = 0.0
    max_mean_projection_abs_error: float | None = None


def _choose(scores, key, structural_tie=False):
    """Choose among computed maxima; structural ties require explicit instance authority."""
    if not np.all(np.isfinite(scores)):
        raise FloatingPointError("non-finite optimistic score")
    m = float(np.max(scores))
    cand = np.arange(len(scores)) if structural_tie else np.flatnonzero(scores == m)
    return keyed_choice([int(c) for c in cand], "tie", *key)


def _relative_top2_gap(scores):
    if len(scores) < 2:
        return math.inf
    top = np.partition(scores, -2)[-2:]
    return float((max(top) - min(top)) / max(1.0, abs(max(top))))


def _geometry_diagnostics(inst):
    """Measure stored coordinate projections against the declared geometry."""
    diagnostics = dict(
        geometry_authority=(
            "analytic_unit_actions" if inst.analytic_unit_actions else "stored_binary64_actions"
        ),
        max_squared_norm_residual=float(
            max(abs(sum(Fraction.from_float(float(t)) ** 2 for t in x) - 1) for x in inst.X)
        ),
        max_mean_projection_abs_error=None,
    )
    if inst.analytic_unit_actions:
        diagnostics["max_mean_projection_abs_error"] = float(
            max(
                abs(
                    Fraction.from_float(float(mu))
                    - (Fraction(1, 2) - Fraction.from_float(float(g)))
                )
                for mu, g in zip(inst.means, inst.gaps)
            )
        )
    return diagnostics


def _weighted_update(Vinv, b, x, eps, y):
    """Use the requested epsilon in the general Sherman-Morrison update."""
    v = Vinv @ x
    e2 = float(x @ v)
    logdet_before = np.linalg.slogdet(Vinv)[1]
    weight = 1.0 / (eps * eps)
    residual = abs(weight * e2 - 1.0)
    Vinv = Vinv - weight * np.outer(v, v) / (1.0 + weight * e2)
    Vinv = 0.5 * (Vinv + Vinv.T)
    b = b + x * (weight * y)
    sign, logdet_after = np.linalg.slogdet(Vinv)
    eig_min = float(np.linalg.eigvalsh(Vinv)[0])
    if sign <= 0 or eig_min <= 0:
        raise FloatingPointError("design matrix lost positive definiteness")
    det_error = abs(math.exp(logdet_after - logdet_before) - 0.5) / 0.5
    return Vinv, b, residual, eig_min, det_error


def run_horizon(
    method: str,
    inst: QSLBInstance,
    trial_seed: int,
    kernel: str,
    T: int,
    params: dict,
    record_state: bool = True,
) -> QSLBRun:
    """Run a complete query horizon, retaining stage and numerical diagnostics."""
    sigma, delta = params["sigma"], params["delta"]
    lam, L, S = params["lam"], params["L"], params["S"]
    d, X = inst.d, inst.X
    M = cm.qslb_stage_bound(d, T, L, lam)
    ell = cm.qslb_confidence_log(M, delta)
    delta_call = delta / M
    run = QSLBRun(
        method, kernel, trial_seed, d, int(T), M, ell, delta_call, **_geometry_diagnostics(inst)
    )
    Vinv = np.eye(d) / lam
    b = np.zeros(d)
    q = 0
    s = 0
    pre = 0.0
    while True:
        theta_hat = Vinv @ b
        beta = math.sqrt(lam) * S + math.sqrt(d * s)
        w2 = np.einsum("ij,jk,ik->i", X, Vinv, X)
        if not np.all(np.isfinite(w2)) or np.any(w2 <= 0):
            raise FloatingPointError("non-positive or non-finite elliptical width")
        widths = np.sqrt(w2)
        scores = X @ theta_hat + beta * widths

        a = _choose(
            scores,
            (params["master_seed"], trial_seed, inst.problem_id, s),
            structural_tie=(s == 0 and inst.analytic_unit_actions),
        )
        if s > 0:
            gap = _relative_top2_gap(scores)
            run.min_relative_top2_gap_after_initial = min(
                gap,
                run.min_relative_top2_gap_after_initial
                if run.min_relative_top2_gap_after_initial is not None
                else math.inf,
            )
            run.near_tie_flag |= gap < NEAR_TIE_DIAGNOSTIC
        eps = float(widths[a])
        if not (eps > 0 and math.isfinite(eps)):
            raise FloatingPointError("invalid requested accuracy")
        cost = cm.qslb_budget(method, eps, sigma, ell, params["c_ko"], params["c_2"])
        if q + cost > T:
            run.tail_action = a
            run.tail_cost = cost
            run.tail_queries = T - q
            run.tail_regret = (T - q) * float(inst.gaps[a])
            break
        key = (params["master_seed"], trial_seed, inst.problem_id, s, a)
        U, err = successful_error(kernel, eps, method, key)
        y = float(inst.means[a]) + err
        diag = output_diagnostics(y, inst.means[a], eps, U)
        run.max_stored_mean_error_ratio = max(
            run.max_stored_mean_error_ratio, diag["stored_mean_error_ratio"]
        )
        run.stored_mean_contract_violations += int(diag["stored_mean_contract_violation"])
        run.max_output_projection_abs_error = max(
            run.max_output_projection_abs_error, diag["output_projection_abs_error"]
        )
        Vinv, b, residual, eig_min, det_error = _weighted_update(Vinv, b, X[a], eps, y)
        run.max_requested_weight_residual = max(run.max_requested_weight_residual, residual)
        run.min_eig_Vinv = min(run.min_eig_Vinv, eig_min)
        run.max_det_err = max(run.max_det_err, det_error)
        pre += cost * float(inst.gaps[a])
        run.stages.append(
            StageRecord(
                s + 1,
                a,
                eps,
                sigma / eps,
                delta_call,
                cost,
                q,
                q + cost,
                U,
                y,
                Vinv.tobytes() if record_state else b"",
                b.tobytes() if record_state else b"",
                **diag,
            )
        )
        q += cost
        s += 1
        if s > M:
            raise AssertionError("stage count exceeded the theoretical bound M")
    run.pre_tail_regret = pre
    run.regret = pre + run.tail_regret
    if q + run.tail_queries != T:
        raise AssertionError("horizon accounting is not exact")
    return run


def common_prefix_check(a: QSLBRun, b: QSLBRun) -> tuple[int, bool, str]:
    n = min(len(a.stages), len(b.stages))
    if a.delta_call != b.delta_call or a.M != b.M:
        return 0, False, "confidence allocation differs"
    for i in range(n):
        x, y = a.stages[i], b.stages[i]
        if x.action != y.action:
            return i, False, f"stage {i + 1}: action differs"
        if x.eps != y.eps or x.delta != y.delta:
            return i, False, f"stage {i + 1}: requested accuracy/confidence differs"
        if x.U != y.U or x.estimate != y.estimate:
            return i, False, f"stage {i + 1}: successful estimate differs"
        if x.Vinv_after != y.Vinv_after or x.b_after != y.b_after:
            return i, False, f"stage {i + 1}: controller state differs"
    return n, True, "ok"


def simulate_reference_mp(
    method: str,
    inst: QSLBInstance,
    trial_seed: int,
    kernel: str,
    T: int,
    params: dict,
    dps: int = 60,
):
    """High precision direct solves with binary64 request and output projections; not a certificate."""
    import mpmath

    sigma, delta = params["sigma"], params["delta"]
    lam, L, S = params["lam"], params["L"], params["S"]
    d = inst.d
    M = cm.qslb_stage_bound(d, T, L, lam)
    ell = cm.qslb_confidence_log(M, delta)
    out = []
    with mpmath.workdps(dps):
        Xm = [mpmath.matrix([mpmath.mpf(float(t)) for t in row]) for row in inst.X]
        V = mpmath.eye(d) * lam
        b = mpmath.matrix(d, 1)
        q, s = 0, 0
        while True:
            th = mpmath.lu_solve(V, b)
            beta = mpmath.sqrt(lam) * S + mpmath.sqrt(d * s)
            sc, ws = [], []
            for x in Xm:
                w = mpmath.sqrt((x.T * mpmath.lu_solve(V, x))[0])
                ws.append(w)
                sc.append((x.T * th)[0] + beta * w)
            m = max(sc)
            cand = (
                list(range(len(sc)))
                if s == 0 and inst.analytic_unit_actions
                else [i for i in range(len(sc)) if sc[i] == m]
            )
            a = keyed_choice(cand, "tie", params["master_seed"], trial_seed, inst.problem_id, s)
            eps = float(ws[a])
            cost = cm.qslb_budget(method, eps, sigma, ell, params["c_ko"], params["c_2"])
            if q + cost > T:
                return out, a
            _, err = successful_error(
                kernel, eps, method, (params["master_seed"], trial_seed, inst.problem_id, s, a)
            )
            y = mpmath.mpf(float(inst.means[a]) + err)
            x = Xm[a]
            weight = 1 / mpmath.mpf(eps) ** 2
            V = V + weight * (x * x.T)
            b = b + weight * x * y
            out.append((a, eps))
            q += cost
            s += 1
