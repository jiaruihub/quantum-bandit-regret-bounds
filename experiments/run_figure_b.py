"""Generate QMAB trial, call and paired-summary tables."""

from __future__ import annotations

import argparse
import math
import time

import experiment_config as C
import qucb as Q
from experiment_io import write_csv
from experiment_summary import summarize
from numerical_diagnostics import experiment_metadata


def params():
    return C.qmab_params()


def run(kernel: str, trials: int, gaps=None, horizons=None, log=print, keep_calls=True):
    gaps = gaps or C.QMAB_GAPS
    horizons = horizons or C.HORIZONS
    p = params()
    T_max = max(horizons)
    trial_rows, call_rows, n_prefix_checked = [], [], 0
    for gap in gaps:
        inst = Q.make_instance(gap, C.QMAB_OPT_MEAN)
        for j in range(trials):
            seed = C.trial_seed(j)
            traj = {m: Q.simulate_trajectory(m, inst, seed, kernel, T_max, p) for m in C.METHODS}
            if kernel in ("paired_uniform", "zero_error"):
                n_common, ok, msg = Q.common_prefix_check(traj["KO"], traj["QMC2"])
                if not ok:
                    raise AssertionError(
                        f"common-prefix check failed (gap={gap}, trial={j}): {msg}"
                    )
                n_prefix_checked += n_common
            else:
                n_common, ok = 0, None
            for T in horizons:
                for m in C.METHODS:
                    ev = Q.evaluate_horizon(traj[m], T)
                    direct = Q.simulate_direct(m, inst, seed, kernel, T, p)
                    if (
                        direct["completed_calls"] != ev["completed_calls"]
                        or direct["tail_queries"] != ev["tail_queries"]
                        or not math.isclose(
                            direct["regret"], ev["regret"], rel_tol=1e-12, abs_tol=1e-9
                        )
                    ):
                        raise AssertionError(
                            f"trajectory reuse differs from direct run (gap={gap}, T={T}, {m})"
                        )
                    if ev["total_queries"] != T:
                        raise AssertionError("horizon accounting is not exact")
                    trial_rows.append(
                        dict(
                            kernel=kernel,
                            gap=gap,
                            trial=j,
                            trial_seed=seed,
                            horizon=T,
                            method=m,
                            regret=ev["regret"],
                            pre_tail_regret=ev["pre_tail_regret"],
                            tail_regret=ev["tail_regret"],
                            tail_queries=ev["tail_queries"],
                            tail_arm=ev["tail_arm"],
                            completed_calls=ev["completed_calls"],
                            completed_updates=ev["completed_updates"],
                            total_queries=ev["total_queries"],
                            fallback=ev["fallback"],
                            max_u_completed=ev["max_u"],
                            common_prefix_calls=n_common,
                            prefix_ok=ok,
                            max_stored_mean_error_ratio=max(
                                (
                                    c.stored_mean_error_ratio
                                    for c in traj[m].calls[: ev["completed_calls"]]
                                ),
                                default=0.0,
                            ),
                            stored_mean_contract_violations=sum(
                                c.stored_mean_contract_violation
                                for c in traj[m].calls[: ev["completed_calls"]]
                            ),
                            max_output_projection_abs_error=max(
                                (
                                    c.output_projection_abs_error
                                    for c in traj[m].calls[: ev["completed_calls"]]
                                ),
                                default=0.0,
                            ),
                            **experiment_metadata(),
                        )
                    )
            if keep_calls:
                for m in C.METHODS:
                    for c in traj[m].calls:
                        call_rows.append(
                            dict(
                                kernel=kernel,
                                gap=gap,
                                trial=j,
                                method=m,
                                call_id=c.call_id,
                                phase=c.phase,
                                arm=c.arm,
                                epsilon=c.eps,
                                u=c.u,
                                delta=c.delta,
                                budget=c.cost,
                                q_start=c.q_start,
                                q_end=c.q_end,
                                U=c.U,
                                estimate=c.estimate,
                                stored_mean_error_ratio=c.stored_mean_error_ratio,
                                stored_mean_contract_violation=c.stored_mean_contract_violation,
                                output_projection_abs_error=c.output_projection_abs_error,
                            )
                        )
        log(f"[B:{kernel}] gap={gap:g}: {trials} paired trials done")
    log(
        f"[B:{kernel}] common-prefix calls checked: {n_prefix_checked}; "
        f"trajectory reuse == direct per-horizon run for all {len(trial_rows)} (trial, horizon, method) cells"
    )
    return trial_rows, call_rows


def main(kernel=C.PRIMARY_KERNEL, trials=C.MAIN_TRIALS, prefix="fig_b", log=print):
    t0 = time.time()
    rows, calls = run(kernel, trials, log=log, keep_calls=(kernel == C.PRIMARY_KERNEL))
    summ = summarize(
        rows,
        "gap",
        expected_trials=trials,
        expected_cells={(kernel, g, T) for g in C.QMAB_GAPS for T in C.HORIZONS},
    )
    write_csv(C.DATA_DIR / f"{prefix}_trials.csv", rows)
    write_csv(C.DATA_DIR / f"{prefix}_summary.csv", summ)
    if calls:
        write_csv(C.DATA_DIR / f"{prefix}_calls.csv", calls)
    log(f"[B:{kernel}] wrote {prefix}_*.csv in {time.time() - t0:.1f}s")
    return summ


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--kernel", default=C.PRIMARY_KERNEL)
    ap.add_argument("--trials", type=int, default=C.MAIN_TRIALS)
    ap.add_argument("--prefix", default="fig_b")
    a = ap.parse_args()
    main(a.kernel, a.trials, a.prefix)
