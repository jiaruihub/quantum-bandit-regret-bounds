"""Generate QSLB trial, stage, geometry and paired-summary tables."""

from __future__ import annotations

import argparse
import time

import numpy as np

import experiment_config as C
import qlinucb as Q
from experiment_io import write_csv
from experiment_summary import summarize
from numerical_diagnostics import experiment_metadata


def params():
    return C.qslb_params()


def instance_rows(inst):
    rows = []
    for i in range(inst.X.shape[0]):
        rows.append(
            dict(
                d=inst.d,
                action=i,
                **{f"x{k + 1}": float(inst.X[i, k]) for k in range(inst.d)},
                norm=float(np.linalg.norm(inst.X[i])),
                mean=float(inst.means[i]),
                gap=float(inst.gaps[i]),
            )
        )
    return rows


def run(kernel: str, trials: int, dims=None, horizons=None, log=print, keep_calls=True):
    dims = dims or C.QSLB_DIMS
    horizons = horizons or C.HORIZONS
    p = params()
    T_max = max(horizons)
    trial_rows, call_rows, geom_rows, n_prefix = [], [], [], 0
    for d in dims:
        inst = Q.make_instance(d, C.QSLB_N_ACTIONS, C.QSLB_GAP_MIN, C.QSLB_GAP_MAX)
        geom_rows += instance_rows(inst)
        for j in range(trials):
            seed = C.trial_seed(j)
            for T in horizons:
                runs = {m: Q.run_horizon(m, inst, seed, kernel, T, p) for m in C.METHODS}
                if kernel in ("paired_uniform", "zero_error"):
                    n_common, ok, msg = Q.common_prefix_check(runs["KO"], runs["QMC2"])
                    if not ok:
                        raise AssertionError(
                            f"common-prefix check failed (d={d}, trial={j}, T={T}): {msg}"
                        )
                    n_prefix += n_common
                else:
                    n_common, ok = 0, None
                for m, r in runs.items():
                    trial_rows.append(
                        dict(
                            kernel=kernel,
                            d=d,
                            trial=j,
                            trial_seed=seed,
                            horizon=T,
                            method=m,
                            M=r.M,
                            delta_call=r.delta_call,
                            ell=r.ell,
                            regret=r.regret,
                            pre_tail_regret=r.pre_tail_regret,
                            tail_regret=r.tail_regret,
                            tail_queries=r.tail_queries,
                            tail_action=r.tail_action,
                            tail_gap=float(inst.gaps[r.tail_action]),
                            completed_calls=len(r.stages),
                            completed_updates=len(r.stages),
                            total_queries=(r.stages[-1].q_end if r.stages else 0) + r.tail_queries,
                            fallback=False,
                            max_det_rel_err=r.max_det_err,
                            min_eig_Vinv=r.min_eig_Vinv,
                            max_u_completed=max((s.u for s in r.stages), default=float("nan")),
                            common_prefix_calls=n_common,
                            prefix_ok=ok,
                            min_relative_top2_gap_after_initial=r.min_relative_top2_gap_after_initial,
                            near_tie_flag=r.near_tie_flag,
                            max_stored_mean_error_ratio=r.max_stored_mean_error_ratio,
                            stored_mean_contract_violations=r.stored_mean_contract_violations,
                            max_output_projection_abs_error=r.max_output_projection_abs_error,
                            max_requested_weight_residual=r.max_requested_weight_residual,
                            geometry_authority=r.geometry_authority,
                            max_squared_norm_residual=r.max_squared_norm_residual,
                            max_mean_projection_abs_error=r.max_mean_projection_abs_error,
                            **experiment_metadata(),
                        )
                    )
                    if keep_calls and T == T_max:
                        for s in r.stages:
                            call_rows.append(
                                dict(
                                    kernel=kernel,
                                    d=d,
                                    trial=j,
                                    horizon=T,
                                    method=m,
                                    stage=s.stage,
                                    action=s.action,
                                    action_gap=float(inst.gaps[s.action]),
                                    epsilon=s.eps,
                                    u=s.u,
                                    delta=s.delta,
                                    budget=s.cost,
                                    q_start=s.q_start,
                                    q_end=s.q_end,
                                    U=s.U,
                                    estimate=s.estimate,
                                    stored_mean_error_ratio=s.stored_mean_error_ratio,
                                    stored_mean_contract_violation=s.stored_mean_contract_violation,
                                    output_projection_abs_error=s.output_projection_abs_error,
                                )
                            )
        log(f"[C:{kernel}] d={d}: {trials} paired trials x {len(horizons)} horizons done")
    log(f"[C:{kernel}] common-prefix stages checked: {n_prefix}")
    return trial_rows, call_rows, geom_rows


def main(kernel=C.PRIMARY_KERNEL, trials=C.MAIN_TRIALS, prefix="fig_c", log=print):
    t0 = time.time()
    rows, calls, geom = run(kernel, trials, log=log, keep_calls=(kernel == C.PRIMARY_KERNEL))
    for r in rows:
        if r["total_queries"] != r["horizon"]:
            raise AssertionError("horizon accounting is not exact")
    summ = summarize(
        rows,
        "d",
        expected_trials=trials,
        expected_cells={(kernel, d, T) for d in C.QSLB_DIMS for T in C.HORIZONS},
    )
    write_csv(C.DATA_DIR / f"{prefix}_trials.csv", rows)
    write_csv(C.DATA_DIR / f"{prefix}_summary.csv", summ)
    if calls:
        write_csv(C.DATA_DIR / f"{prefix}_stages_tmax.csv", calls)
        write_csv(C.DATA_DIR / "fig_c_instances.csv", geom)
    log(f"[C:{kernel}] wrote {prefix}_*.csv in {time.time() - t0:.1f}s")
    return summ


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--kernel", default=C.PRIMARY_KERNEL)
    ap.add_argument("--trials", type=int, default=C.MAIN_TRIALS)
    ap.add_argument("--prefix", default="fig_c")
    a = ap.parse_args()
    main(a.kernel, a.trials, a.prefix)
