"""QUCB controller for QMAB with normalized estimator budgets and query-time regret."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import query_budgets as cm
from kernels import keyed_choice, successful_error
from numerical_diagnostics import output_diagnostics

N_ARMS = 2
SUBOPT_ARM = 0
OPT_ARM = 1
FALLBACK_ARM = 0


@dataclass(frozen=True)
class QMABInstance:
    gap: float
    means: tuple[float, float]
    gaps: tuple[float, float]

    @property
    def problem_id(self) -> str:
        return f"qmab-gap{self.gap:.6g}"


def make_instance(gap: float, opt_mean: float = 0.5) -> QMABInstance:
    means = (opt_mean - gap, opt_mean)
    gaps = (opt_mean - means[0], 0.0)
    assert gaps[0] > 0 and means[0] >= 0.0
    return QMABInstance(gap=gap, means=means, gaps=gaps)


@dataclass
class CallRecord:
    call_id: int
    phase: str
    arm: int
    eps: float
    u: float
    delta: float
    cost: int
    q_start: int
    q_end: int
    U: float
    estimate: float
    est_after: tuple[float, ...]
    rad_after: tuple[float, ...]
    stored_mean_error_ratio: float
    stored_mean_contract_violation: bool
    output_projection_abs_error: float


@dataclass
class Trajectory:
    method: str
    kernel: str
    trial: int
    instance: QMABInstance
    init_cost: int
    calls: list[CallRecord] = field(default_factory=list)
    pending_arm: int | None = None
    pending_cost: int | None = None
    T_cap: int = 0


def _budget(method, eps, p):
    return cm.qmab_budget(method, eps, p["delta"], p["sigma"], p["c_ko"], p["c_2"])


def _select(est, rad, key):
    scores = [est[i] + rad[i] for i in range(N_ARMS)]
    best = max(scores)
    cand = [i for i in range(N_ARMS) if scores[i] == best]
    return keyed_choice(cand, "tie", *key)


def simulate_trajectory(
    method: str, inst: QMABInstance, trial_seed: int, kernel: str, T_cap: int, params: dict
) -> Trajectory:
    """Run Algorithm 1 until the first call whose full budget does not fit in T_cap."""
    sigma, delta = params["sigma"], params["delta"]
    est = [math.nan] * N_ARMS
    rad = [sigma] * N_ARMS
    n0 = _budget(method, sigma, params)
    traj = Trajectory(method, kernel, trial_seed, inst, init_cost=N_ARMS * n0, T_cap=int(T_cap))
    if traj.init_cost > T_cap:
        traj.pending_arm, traj.pending_cost = FALLBACK_ARM, traj.init_cost
        return traj
    q = 0
    cid = 0

    def do_call(arm, eps, phase):
        nonlocal q, cid
        cost = _budget(method, eps, params)
        if q + cost > T_cap:
            traj.pending_arm, traj.pending_cost = arm, cost
            return False
        key = (params["master_seed"], trial_seed, inst.problem_id, cid, arm)
        U, err = successful_error(kernel, eps, method, key)
        est[arm] = inst.means[arm] + err
        rad[arm] = eps
        traj.calls.append(
            CallRecord(
                call_id=cid,
                phase=phase,
                arm=arm,
                eps=eps,
                u=sigma / eps,
                delta=delta,
                cost=cost,
                q_start=q,
                q_end=q + cost,
                U=U,
                estimate=est[arm],
                est_after=tuple(est),
                rad_after=tuple(rad),
                **output_diagnostics(est[arm], inst.means[arm], eps, U),
            )
        )
        q += cost
        cid += 1
        return True

    for arm in range(N_ARMS):
        if not do_call(arm, sigma, "init"):
            return traj
    while True:
        arm = _select(est, rad, (params["master_seed"], trial_seed, inst.problem_id, cid))
        if not do_call(arm, rad[arm] / 2.0, "adaptive"):
            return traj


def evaluate_horizon(traj: Trajectory, T: int) -> dict:
    """Exact regret accounting of Algorithm 1 at horizon T from a T-independent trajectory."""
    if T > traj.T_cap:
        raise ValueError("horizon beyond the simulated trajectory")
    gaps = traj.instance.gaps
    if traj.init_cost > T:
        return dict(
            regret=T * gaps[FALLBACK_ARM],
            pre_tail_regret=0.0,
            tail_regret=T * gaps[FALLBACK_ARM],
            tail_queries=T,
            tail_arm=FALLBACK_ARM,
            completed_calls=0,
            completed_updates=0,
            total_queries=T,
            fallback=True,
            max_u=float("nan"),
            next_call_cost=traj.init_cost,
        )
    k = 0
    pre = 0.0
    q = 0
    for c in traj.calls:
        if c.q_end > T:
            break
        pre += c.cost * gaps[c.arm]
        q = c.q_end
        k += 1
    if k < len(traj.calls):
        tail_arm, next_cost = traj.calls[k].arm, traj.calls[k].cost
    else:
        tail_arm, next_cost = traj.pending_arm, traj.pending_cost
    tail_q = T - q
    tail = tail_q * gaps[tail_arm]
    upd = max(0, k - N_ARMS)
    max_u = max((c.u for c in traj.calls[:k]), default=float("nan"))
    return dict(
        regret=pre + tail,
        pre_tail_regret=pre,
        tail_regret=tail,
        tail_queries=tail_q,
        tail_arm=tail_arm,
        completed_calls=k,
        completed_updates=upd,
        total_queries=q + tail_q,
        fallback=False,
        max_u=max_u,
        next_call_cost=next_cost,
    )


def simulate_direct(
    method: str, inst: QMABInstance, trial_seed: int, kernel: str, T: int, params: dict
) -> dict:
    """Independent per-horizon implementation of Algorithm 1 (validation only)."""
    sigma = params["sigma"]
    gaps = inst.gaps
    n0 = _budget(method, sigma, params)
    if N_ARMS * n0 > T:
        return dict(regret=T * gaps[FALLBACK_ARM], completed_calls=0, tail_queries=T, fallback=True)
    est = [math.nan] * N_ARMS
    rad = [sigma] * N_ARMS
    q, regret, cid = 0, 0.0, 0
    for arm in range(N_ARMS):
        key = (params["master_seed"], trial_seed, inst.problem_id, cid, arm)
        _, err = successful_error(kernel, sigma, method, key)
        est[arm] = inst.means[arm] + err
        q += n0
        regret += n0 * gaps[arm]
        cid += 1
    while True:
        arm = _select(est, rad, (params["master_seed"], trial_seed, inst.problem_id, cid))
        r_new = rad[arm] / 2.0
        cost = _budget(method, r_new, params)
        if q + cost > T:
            regret += (T - q) * gaps[arm]
            return dict(regret=regret, completed_calls=cid, tail_queries=T - q, fallback=False)
        key = (params["master_seed"], trial_seed, inst.problem_id, cid, arm)
        _, err = successful_error(kernel, r_new, method, key)
        est[arm] = inst.means[arm] + err
        rad[arm] = r_new
        q += cost
        regret += cost * gaps[arm]
        cid += 1


def common_prefix_check(a: Trajectory, b: Trajectory) -> tuple[int, bool, str]:
    """Compare two trajectories call by call on their common logical prefix."""
    n = min(len(a.calls), len(b.calls))
    for i in range(n):
        x, y = a.calls[i], b.calls[i]
        if (x.call_id, x.phase, x.arm) != (y.call_id, y.phase, y.arm):
            return i, False, f"call {i}: action differs"
        if x.eps != y.eps or x.delta != y.delta:
            return i, False, f"call {i}: requested (eps, delta) differs"
        if x.U != y.U or x.estimate != y.estimate:
            return i, False, f"call {i}: successful estimate differs"
        if x.est_after != y.est_after or x.rad_after != y.rad_after:
            return i, False, f"call {i}: controller state differs"
    return n, True, "ok"
