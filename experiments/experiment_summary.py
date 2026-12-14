"""Paired trial validation and regret summaries for QMAB and QSLB."""

from __future__ import annotations

import math

import numpy as np

import experiment_config as C
from bootstrap_stats import cell_seed, paired_bootstrap
from numerical_diagnostics import experiment_metadata

SUMMARY_FIELDS = [
    "regret",
    "pre_tail_regret",
    "tail_regret",
    "tail_queries",
    "completed_calls",
    "completed_updates",
]


def summarize(trial_rows, group_key, expected_trials=None, expected_cells=None):
    cells = {}
    for record in trial_rows:
        if record["method"] not in C.METHODS:
            raise ValueError(f"unexpected method {record['method']!r}")
        cell = (record["kernel"], record[group_key], record["horizon"])
        trials = cells.setdefault(cell, {}).setdefault(record["method"], {})
        if record["trial"] in trials:
            raise ValueError("duplicate trial record")
        trials[record["trial"]] = record
    if not cells or (expected_cells is not None and set(cells) != set(expected_cells)):
        raise ValueError("missing or unexpected experiment cells")

    rows = []
    for (kernel, group, horizon), methods in sorted(cells.items()):
        if set(methods) != set(C.METHODS) or set(methods["KO"]) != set(methods["QMC2"]):
            raise ValueError("method trial ID sets differ")
        trial_ids = sorted(methods["KO"])
        if expected_trials is not None and set(trial_ids) != set(range(expected_trials)):
            raise ValueError("trial IDs do not match the requested trial count")
        ko = [methods["KO"][trial] for trial in trial_ids]
        qmc2 = [methods["QMC2"][trial] for trial in trial_ids]
        a = np.array([record["regret"] for record in ko])
        b = np.array([record["regret"] for record in qmc2])
        bootstrap = paired_bootstrap(
            a,
            b,
            C.BOOTSTRAP_RESAMPLES,
            cell_seed(C.BOOTSTRAP_SEED, kernel, group_key, group, horizon),
            C.CI_LEVEL,
        )
        row = dict(
            kernel=kernel,
            **{group_key: group},
            horizon=horizon,
            n_trials=len(trial_ids),
            mean_regret_KO=bootstrap["mean_a"],
            ci_lo_KO=bootstrap["lo_a"],
            ci_hi_KO=bootstrap["hi_a"],
            sd_KO=bootstrap["sd_a"],
            mean_regret_QMC2=bootstrap["mean_b"],
            ci_lo_QMC2=bootstrap["lo_b"],
            ci_hi_QMC2=bootstrap["hi_b"],
            sd_QMC2=bootstrap["sd_b"],
            mean_diff_QMC2_minus_KO=bootstrap["mean_diff"],
            ci_lo_diff=bootstrap["lo_diff"],
            ci_hi_diff=bootstrap["hi_diff"],
            sd_diff=bootstrap["sd_diff"],
            frac_trials_QMC2_above_KO=float(np.mean(b > a)),
            ratio_of_means_QMC2_over_KO=(bootstrap["mean_b"] / bootstrap["mean_a"])
            if bootstrap["mean_a"] > 0
            else math.nan,
            **experiment_metadata(),
        )
        for field in SUMMARY_FIELDS[1:]:
            row[f"mean_{field}_KO"] = float(np.mean([record[field] for record in ko]))
            row[f"mean_{field}_QMC2"] = float(np.mean([record[field] for record in qmc2]))
        row["fallback_trials_KO"] = int(sum(bool(record["fallback"]) for record in ko))
        row["fallback_trials_QMC2"] = int(sum(bool(record["fallback"]) for record in qmc2))
        rows.append(row)
    return rows
