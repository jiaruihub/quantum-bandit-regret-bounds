"""Scientific parameters and project paths."""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path

CODES_DIR = Path(__file__).resolve().parent
OUT_DIR = CODES_DIR.parent / "outputs"
FIG_DIR = OUT_DIR / "figures"
DATA_DIR = OUT_DIR / "data"
LOG_DIR = OUT_DIR / "logs"

SIGMA = 0.5
SIGMA_Q = Fraction(1, 2)
DELTA = 1e-4
DELTA_Q = Fraction(1, 10_000)
C_KO = 1.0
C_2 = 1.0
MASTER_SEED = 123
MAIN_TRIALS = 100
HORIZONS = [10**5, 10**6, 10**7, 10**8, 10**9, 10**10]
METHODS = ("KO", "QMC2")

QMAB_GAPS = [1e-4, 3e-4, 1e-3]
QMAB_OPT_MEAN = 0.5
QSLB_DIMS = [2, 3, 4]
QSLB_N_ACTIONS = 50
QSLB_GAP_MIN = 1e-4
QSLB_GAP_MAX = 1e-2
QSLB_LAMBDA = 1.0
QSLB_L = 1.0
QSLB_S = 1.0

PRIMARY_KERNEL = "paired_uniform"
SENSITIVITY_KERNELS = ("zero_error", "independent_uniform")
BOOTSTRAP_RESAMPLES = 2000
BOOTSTRAP_SEED = 20261006
CI_LEVEL = 0.95

A1_LOG2_U_MIN = -1
A1_LOG2_U_MAX = 60
A1_POINTS_PER_OCTAVE = 16
A1_CONSTANT_RATIOS = (0.25, 0.5, 1.0, 2.0, 4.0)
A2_POINTS_PER_OCTAVE = 8
A2_LOG2_U_MIN = 0
A2_LOG2_U_MAX = 60
A2_U_SIGNIFICANT_DIGITS = 12


def trial_seed(j: int) -> int:
    return MASTER_SEED + 1_000_003 * int(j)


def qmab_params() -> dict:
    return dict(sigma=SIGMA, delta=DELTA, c_ko=C_KO, c_2=C_2, master_seed=MASTER_SEED)


def qslb_params() -> dict:
    return dict(qmab_params(), lam=QSLB_LAMBDA, L=QSLB_L, S=QSLB_S)
