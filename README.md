# On Regret Bounds of Quantum Bandit Algorithms

**Jiarui Hu, Wenzhi Chen, Sourav Chakraborty, and Lijun Chen**

This repository reproduces **Figure 1** and the sensitivity checks in Section 6 and Appendix G. It asks how the regret of two bandit controllers changes when the query budget for each estimate changes. Both controllers use synthetic estimates with bounded errors. The experiments run on a CPU and require no external data or quantum hardware.

| (a) Two-armed bandit · QUCB | (b) Linear bandit · QLinUCB |
| :---: | :---: |
| [![Mean regret for three arm gaps under KO and QMC2 budgets](reference/figures/fig_qmab_regret.png)](reference/figures/fig_qmab_regret.pdf) | [![Mean regret for dimensions two through four under KO and QMC2 budgets](reference/figures/fig_qslb_regret.png)](reference/figures/fig_qslb_regret.pdf) |
| [Trial data](reference/data/fig_b_trials.csv) · [Summary](reference/data/fig_b_summary.csv) | [Trial data](reference/data/fig_c_trials.csv) · [Summary](reference/data/fig_c_summary.csv) |

Solid lines use the KO budget and dashed lines use the QMC₂ budget. Shading gives pointwise 95% bootstrap confidence intervals for the sample mean. Select a panel to open its PDF.

## Check the paper results

With Python 3.11 or 3.12, you can verify the saved results using only the standard library. Run all commands from the repository root.

```sh
git clone https://github.com/jiaruihub/quantum-bandit-regret-bounds.git
cd quantum-bandit-regret-bounds
python experiments/reference_results.py
```

The command verifies 31 files against their SHA-256 digests, checks the paired trial IDs and query totals, and recomputes the regret means and their ratios for 108 configurations. At $T=10^{10}$ the primary experiment gives the following ratios of **QMC₂ mean regret divided by KO mean regret**.

| QMAB gap $\Delta$ | Ratio | QSLB dimension $d$ | Ratio |
| ---: | ---: | ---: | ---: |
| 0.0001 | 47.7 | 2 | 46.8 |
| 0.0003 | 37.6 | 3 | 47.4 |
| 0.0010 | 26.1 | 4 | 50.2 |

The leading budget coefficients are both set to one. These ratios describe the simulated controllers under that normalization. They do not measure the speed of a quantum implementation. The ordering can reverse at shorter horizons under other error models. See the [zero-error example](docs/experiments.md#sensitivity-checks).

## Run the code

Create a virtual environment and install the pinned dependencies.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows PowerShell, activate the environment with `.\.venv\Scripts\Activate.ps1`.

| Goal | Command | Output |
| --- | --- | --- |
| Redraw Figure 1 from verified tables | `python experiments/reference_results.py --plot` | `outputs/redrawn/` |
| Test the implementation | `python -m pytest -q` | Test report in the terminal |
| Try three paired trials per configuration | `python experiments/run_all.py --quick` | `outputs/quick/` |
| Reproduce the full experiment | `python experiments/run_all.py` | `outputs/data/`, `outputs/figures/`, `outputs/logs/` |
| Compare a full run with the archive | `python experiments/compare_outputs.py` | `outputs/logs/output_comparison.json` |

The full run takes several minutes. It runs the tests, checks the finite schedules, simulates all three error models with 100 paired trials per configuration, and generates both panels. The quick run skips the finite-schedule diagnostics. Use it to check the installation before the full run.

Each mode reuses its own output paths. Save any local runs you want to keep before repeating them. The [reference archive](reference/) is separate from all generated files.

## Explore the implementation

- [QUCB](experiments/qucb.py) and [QLinUCB](experiments/qlinucb.py) implement the controllers.
- [Query budgets](experiments/query_budgets.py) and [error models](experiments/kernels.py) specify what changes between runs. [Configuration](experiments/experiment_config.py) holds the seeds, horizons, and instance parameters.
- [Experiment guide](docs/experiments.md) explains the protocol, how to interpret each table, and how to compare a rerun with the archived data.

If you use the results, please cite *On Regret Bounds of Quantum Bandit Algorithms* by Jiarui Hu, Wenzhi Chen, Sourav Chakraborty, and Lijun Chen.

## License

The code and accompanying documentation are available under the [MIT License](LICENSE). You may use, modify, and redistribute the software, including commercially, with the copyright and permission notices retained.
