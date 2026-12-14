# Experiment guide

[Back to the repository](../README.md) · [Parameters](../experiments/experiment_config.py) · [Reference data](../reference/data/)

## What the comparison isolates

Hold the controller, problem instance, horizon, and error model fixed. Change the number of queries charged for each mean estimate. A completed estimate permits one update. If the next estimate cannot fit, the controller spends the remaining queries on its chosen arm or action without another update. Regret accumulates at the chosen gap **per query**, so a budget change can affect both the number of completed estimates and the final action.

The experiments supply a standard deviation bound $\sigma=0.5$, confidence parameter $\delta=10^{-4}$ and unit coefficients for both budgets. For requested precision $\varepsilon$, write $u=\sigma/\varepsilon$. The [budget functions](../experiments/query_budgets.py) multiply the unrounded KO cost by the following overhead for QMC₂, then round up to the next integer.

$$
g(u)=\big[\log(e+u)\big]^{3/2}\log\log(e^e+u).
$$

| Panel | Setup | Unrounded KO cost |
| --- | --- | --- |
| [QMAB](../experiments/qucb.py) | Two arms with means $0.5-\Delta$ and $0.5$ | $\max(1,u)\log(e/\delta)$ |
| [QSLB](../experiments/qlinucb.py) | 50 unit actions in each of dimensions 2, 3 and 4, with 49 fixed gaps from $10^{-4}$ to $10^{-2}$ | $(\sigma+1)\log(eM/\delta)/\varepsilon$ |

For QSLB, $L=\lambda=S=1$ and $M=\max(1,\lceil d\log_2(1+T^2/d)\rceil)$. Stage $s$ starts at one and uses confidence radius $\sqrt{\lambda}S+\sqrt{d(s-1)}$. The controller fits a weighted ridge estimate with weights $1/\varepsilon^2$. Since $M$ depends on $T$, the simulation restarts at every horizon.

For QMAB, the controller starts at precision $\sigma$ and halves the chosen arm's radius at each subsequent update. It reuses a trajectory simulated up to the largest horizon and checks the result against a separate simulation at every horizon.

## Paired trials

Each instance uses 100 paired trials at each power of ten from $10^5$ through $10^{10}$. Trial $j$ has seed $123+1000003j$, starting at zero. The [error generator](../experiments/kernels.py) produces a synthetic estimate $\mu+\varepsilon U$. For the main experiment, $U$ is uniform on $[-1,1)$ and shared between matching calls. The key depends on the trial, instance, logical call or stage, and chosen arm or action. Matching calls also share the tie-breaking rule.

The [bootstrap](../experiments/bootstrap_stats.py) jointly resamples the KO and QMC₂ entries for each trial. There are 2,000 resamples per configuration, with base seed 20261006. The plotted bands are pointwise percentile intervals for each mean. For a paired comparison, use `mean_diff_QMC2_minus_KO`, `ci_lo_diff`, and `ci_hi_diff` in the summary files. The reported ratio divides the two sample means.

## Sensitivity checks

The two additional runs either set $U=0$ or draw method-specific uniform errors. The following links open their summary tables.

| Error model | QMAB | QSLB |
| --- | --- | --- |
| Shared uniform | [Main results](../reference/data/fig_b_summary.csv) | [Main results](../reference/data/fig_c_summary.csv) |
| Zero error | [QMAB](../reference/data/sensitivity_qmab_zero_error_summary.csv) | [QSLB](../reference/data/sensitivity_qslb_zero_error_summary.csv) |
| Independent uniform | [QMAB](../reference/data/sensitivity_qmab_independent_uniform_summary.csv) | [QSLB](../reference/data/sensitivity_qslb_independent_uniform_summary.csv) |

KO has lower mean regret in every displayed primary configuration. With zero error at $T=10^5$ and $\Delta=10^{-4}$, QMAB gives **4.1816 for KO and 3.5299 for QMC₂**. This reversal illustrates why a per-call budget comparison alone cannot predict the regret ordering.

## Reading the tables

Names beginning with `fig_b` and `fig_c` identify the two experiments that supply panels (a) and (b). The three error models produce 108 configurations, each with 100 trials and two methods, for 21,600 trial rows in total.

| File or suffix | One row represents |
| --- | --- |
| `*_trials.csv` | One method in one trial at one horizon. Pair by kernel, gap or dimension, horizon, and trial ID. Check that `total_queries` equals `horizon` and that `regret` is the sum of `pre_tail_regret` and `tail_regret`. |
| `*_summary.csv` | A paired summary for one error model, gap or dimension, and horizon. |
| [fig_b_calls.csv](../reference/data/fig_b_calls.csv) | A completed QMAB call on the longest trajectory. In the trial table, `common_prefix_calls` refers to that trajectory. Use `completed_calls` for a specific horizon. |
| [fig_c_instances.csv](../reference/data/fig_c_instances.csv) | One QSLB action, its coordinates, mean, and gap. Blank coordinates correspond to lower dimensions. |
| [fig_c_stages_tmax.csv](../reference/data/fig_c_stages_tmax.csv) | One completed QSLB stage at $T=10^{10}$. |

The auxiliary A1 tables show normalized budgets and sensitivity to leading coefficients. Very large $u$ can make integer ceilings sensitive to floating-point rounding. A2 evaluates [finite schedules](../experiments/finite_schedules.py) on a sampled grid, separately from the controller runs. The independent schedule check compares integer outputs at 23 inputs by default. Its agreement gives a numerical check only. The sampled ordering changes do not establish exact crossover thresholds.

## Comparing a fresh run

```sh
python experiments/run_all.py
python experiments/compare_outputs.py
```

The comparison checks the reference archive, verifies the new tables against the new run's manifest and compares 15 controller CSVs by row position. It reports structural changes, integer fields, and absolute differences in summary values. Check row counts and method or action changes before interpreting floating-point drift. The JSON report includes example differences. Differences are informational. A missing or altered registered file fails verification.

The [archived manifest](../reference/manifest.json) preserves the original run on Windows with Python 3.11. Its source digests describe the historical code before reorganization, including a standalone plotting example unrelated to the experiments. The recorded data run skipped tests and the authors later refreshed the figures. The public runner executes the tests by default and records a fresh manifest for the code in this repository. The [reference checker](../experiments/reference_results.py) verifies the original artifact bytes independently of those source changes.

For a different trial count, run `python experiments/run_all.py --quick --trials 10`. To redraw figures from a completed local full run, use `python experiments/refresh_figures.py`. After changing controller logic or experiment parameters, regenerate the data first. Use `python experiments/reference_results.py --plot` to redraw the archived panels in a separate directory.

### Reproduction across platforms

A full run with Python 3.12 on Apple silicon reproduced all six summary CSVs and both Figure 1 PNGs byte for byte against the Windows reference. The 15 controller tables had identical row counts, columns, integer decisions, and trial regrets. Ten matched byte for byte. Five QSLB tables differed in floating-point coordinates, estimates, precision values, or numerical diagnostics.

The auxiliary A2 cap table matched at all 481 sampled points. In A1, the computed overhead at $u=2^{49.25}$ differed in the last displayed digit, 704.1594648902483 versus 704.1594648902482. This changed one QMC₂ budget and the five coefficient variants at that input. The input lies outside the range used for Figure 1. The controller comparison command excludes these auxiliary A1 and A2 grids.
