"""Compare finite integer schedules with independent bundled KO and QMC2 references."""

from __future__ import annotations

import argparse
import time
from fractions import Fraction

import experiment_config as C
import finite_schedules as FS
from experiment_io import log_file, write_csv


OPTIONAL_MODULE_ROOTS = {"mpmath"}


def load_reference_status(loader=None):
    """Missing known optional modules are unavailable; broken imports are failures."""
    try:
        return "passed", (loader or load_reference_schedules)(), None
    except ModuleNotFoundError as exc:
        root = (exc.name or "").split(".")[0]

        if root in OPTIONAL_MODULE_ROOTS and exc.name == root:
            return "unavailable", None, repr(exc)
        return "failed", None, repr(exc)
    except Exception as exc:
        return "failed", None, repr(exc)


def load_reference_schedules():
    import ko_schedule_reference as KS
    import qmc2_schedule_reference as Q2

    return KS, Q2


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-exp", type=int, default=20, help="check u = 2^0 .. 2^max_exp")
    ap.add_argument("--tag", default="", help="suffix of the output file names")
    args = ap.parse_args(argv)
    with log_file(C.LOG_DIR / f"estimator_schedule_crosscheck{args.tag}.log") as say:
        state, modules, error = load_reference_status()
        if state != "passed":
            say(f"{state.upper()}: bundled schedule reference import: {error}")
            return 2 if state == "unavailable" else 1
        KS, Q2 = modules

        sigma, delta = C.SIGMA_Q, C.DELTA_Q
        rows, ok_all = [], True
        c_local, c_reference = (
            FS.loglog_constant(FS.KO_P3_BETA),
            KS.loglog_constant(Fraction(1, 12)),
        )
        r_local, r_reference = FS.ko_wrapper_R(delta), KS.wrapper_repetitions(delta)
        say(f"C_ll(1/12): local {c_local}  reference {c_reference}  equal={c_local == c_reference}")
        say(
            f"R(delta=1e-4): local {r_local}  reference {r_reference}  equal={r_local == r_reference}"
        )
        ok_all &= (c_local == c_reference) and (r_local == r_reference)

        us = [Fraction(2) ** e for e in range(0, args.max_exp + 1)] + [
            Fraction(3),
            Fraction(10_000),
        ]
        for u in us:
            eps = sigma / u
            t0 = time.time()
            k_local = FS.ko_cap(sigma, eps, delta)
            q_local = FS.qmc2_cap(sigma, eps, delta)
            t_local = time.time() - t0
            t0 = time.time()
            ks = KS.ko_p6_schedule(sigma, eps, delta)
            w3_reference = KS.problem3_worst_case(Fraction(1, 4 * ks.n), Fraction(1, 12)).max_common
            qs = Q2.qmc2_schedule(sigma, eps, delta)
            a2 = qs.algorithm3.algorithm2
            t_reference = time.time() - t0
            row = dict(
                u=str(u),
                n_local=k_local["n"],
                n_reference=ks.n,
                R_local=k_local["R"],
                R_reference=ks.repetitions,
                W3_local=k_local["W3"],
                W3_reference=w3_reference,
                ko_cap_local=k_local["cap"],
                ko_cap_reference=ks.max_common,
                qmc2_k_local=q_local["k"],
                qmc2_k_reference=a2.k,
                qmc2_t0_local=q_local["t0"],
                qmc2_t0_reference=a2.t0,
                qmc2_M_local=q_local["M"],
                qmc2_M_reference=a2.grid_size,
                qmc2_r1_local=f"{q_local['r1_level0']}/{q_local['r1_level']}",
                qmc2_r1_reference=f"{a2.r1_level0}/{a2.r1_level}",
                qmc2_rout_local=q_local["r_out"],
                qmc2_rout_reference=qs.r_out,
                qmc2_cap_local=q_local["cap"],
                qmc2_cap_reference=qs.common_cost,
                seconds_local=round(t_local, 3),
                seconds_reference=round(t_reference, 3),
            )
            eq_ko = (row["n_local"], row["R_local"], row["W3_local"], row["ko_cap_local"]) == (
                row["n_reference"],
                row["R_reference"],
                row["W3_reference"],
                row["ko_cap_reference"],
            )
            eq_q = (
                row["qmc2_k_local"],
                row["qmc2_t0_local"],
                row["qmc2_M_local"],
                row["qmc2_r1_local"],
                row["qmc2_rout_local"],
                row["qmc2_cap_local"],
            ) == (
                row["qmc2_k_reference"],
                row["qmc2_t0_reference"],
                row["qmc2_M_reference"],
                row["qmc2_r1_reference"],
                row["qmc2_rout_reference"],
                row["qmc2_cap_reference"],
            )
            row["ko_equal"], row["qmc2_equal"] = eq_ko, eq_q
            ok_all &= eq_ko and eq_q
            rows.append(row)
            say(
                f"u={str(u):>8}  KO cap local={row['ko_cap_local']:.6e} reference={row['ko_cap_reference']:.6e} equal={eq_ko}  "
                f"QMC2 cap local={row['qmc2_cap_local']:.6e} reference={row['qmc2_cap_reference']:.6e} equal={eq_q}  "
                f"[{t_local:.2f}s / {t_reference:.2f}s]"
            )
        write_csv(C.LOG_DIR / f"estimator_schedule_crosscheck{args.tag}.csv", rows)
        say(f"RESULT: {'ALL EXACTLY EQUAL' if ok_all else 'MISMATCH FOUND'} ({len(rows)} u values)")
        return 0 if ok_all else 1


if __name__ == "__main__":
    raise SystemExit(main())
