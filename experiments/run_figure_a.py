"""Generate normalized budget tables and numerical finite-schedule comparisons."""

from __future__ import annotations

import math
import time
from fractions import Fraction

import query_budgets as cm
import experiment_config as C
import finite_schedules as FS
from experiment_io import write_csv, write_json


def a1_rows():
    rows = []
    n = (C.A1_LOG2_U_MAX - C.A1_LOG2_U_MIN) * C.A1_POINTS_PER_OCTAVE
    for i in range(n + 1):
        log2u = C.A1_LOG2_U_MIN + i / C.A1_POINTS_PER_OCTAVE
        u = 2.0**log2u
        eps = C.SIGMA / u
        b_ko = cm.ko_budget(eps, C.DELTA, C.SIGMA, C.C_KO)
        b_2 = cm.qmc2_budget(eps, C.DELTA, C.SIGMA, C.C_2)
        rows.append(
            dict(
                log2_u=log2u,
                u=u,
                g_u=cm.g(u),
                B_KO=b_ko,
                B_QMC2=b_2,
                budget_ratio=b_2 / b_ko,
                unrounded_breakeven_guide=1.0 / cm.g(u),
            )
        )
    return rows


def a1_sensitivity_rows(primary):
    rows = []
    for row in primary:
        for r in C.A1_CONSTANT_RATIOS:
            b2 = cm.qmc2_budget(C.SIGMA / row["u"], C.DELTA, C.SIGMA, C.C_KO * r)
            rows.append(
                dict(
                    log2_u=row["log2_u"],
                    u=row["u"],
                    c2_over_cKO=r,
                    B_KO=row["B_KO"],
                    B_QMC2=b2,
                    budget_ratio=b2 / row["B_KO"],
                )
            )
    return rows


def a2_grid():
    """Exact dyadic nodes; other nodes rounded to a stored decimal rational."""
    n = (C.A2_LOG2_U_MAX - C.A2_LOG2_U_MIN) * C.A2_POINTS_PER_OCTAVE
    for i in range(n + 1):
        e = Fraction(C.A2_LOG2_U_MIN) + Fraction(i, C.A2_POINTS_PER_OCTAVE)
        u = (
            Fraction(2) ** int(e)
            if e.denominator == 1
            else Fraction(format(2.0 ** float(e), f".{C.A2_U_SIGNIFICANT_DIGITS}g"))
        )
        yield e, u


def a2_rows(log=print):
    rows = []
    started = time.monotonic()
    log(f"A2: {C.A2_POINTS_PER_OCTAVE} rational samples per octave; numerical, not certified")
    for e, u in a2_grid():
        if time.monotonic() - started > 600:
            raise TimeoutError("A2 schedule generation exceeded 10 minutes")
        eps = C.SIGMA_Q / u
        t0 = time.time()
        k = FS.ko_cap(C.SIGMA_Q, eps, C.DELTA_Q)
        q = FS.qmc2_cap(C.SIGMA_Q, eps, C.DELTA_Q)
        ratio = Fraction(k["cap"], q["cap"])
        rows.append(
            dict(
                log2_u_target=float(e),
                u=float(u),
                u_numerator=u.numerator,
                u_denominator=u.denominator,
                numerical_certification="not_certified",
                ko_n=k["n"],
                ko_R=k["R"],
                ko_W3=k["W3"],
                ko_cap=k["cap"],
                ko_max_votes=k["max_votes"],
                ko_max_phase_bits=k["max_phase_bits"],
                ko_within_reference_limits=k["within_reference_limits"],
                qmc2_k=q["k"],
                qmc2_M=q["M"],
                qmc2_phase_bits=q["phase_bits"],
                qmc2_r1=f"{q['r1_level0']}/{q['r1_level']}",
                qmc2_r2=q["r2"],
                qmc2_r_out=q["r_out"],
                qmc2_A3=q["A3"],
                qmc2_cap=q["cap"],
                qmc2_within_reference_limits=q["within_reference_limits"],
                cap_ratio_ko_over_qmc2=float(ratio),
                ko_cap_per_u_log=k["cap"] / (max(1.0, float(u)) * math.log(math.e / C.DELTA)),
                qmc2_cap_per_u_g_log=q["cap"]
                / (max(1.0, float(u)) * cm.g(float(u)) * math.log(math.e / C.DELTA)),
            )
        )
        if e.denominator == 1:
            log(
                f"A2 progress log2(u)~{float(e):.3f}, samples={len(rows)} ratio={float(ratio):.4f} "
                f"[last node {time.time() - t0:.2f}s]"
            )
    return rows


def sampled_sign_changes(rows):
    """Ordering changes between samples; no interpolation or completeness claim."""
    out = []
    for r0, r1 in zip(rows[:-1], rows[1:]):
        a = int(r0["ko_cap"]) - int(r0["qmc2_cap"])
        b = int(r1["ko_cap"]) - int(r1["qmc2_cap"])
        if (a >= 0) != (b >= 0):
            out.append(
                dict(
                    u_left=r0["u"],
                    u_right=r1["u"],
                    ratio_left=r0["cap_ratio_ko_over_qmc2"],
                    ratio_right=r1["cap_ratio_ko_over_qmc2"],
                    direction="KO cheaper at right sample"
                    if b < 0
                    else "KO not cheaper at right sample",
                )
            )
    return out


def main(log=print, include_a2=True):
    t0 = time.time()
    a1 = a1_rows()
    write_csv(C.DATA_DIR / "fig_a1_normalized_query_budgets.csv", a1)
    write_csv(C.DATA_DIR / "fig_a1_constant_sensitivity.csv", a1_sensitivity_rows(a1))
    if not include_a2:
        return {"A2": "not_generated"}
    a2 = a2_rows(log)
    write_csv(C.DATA_DIR / "fig_a2_finite_query_caps.csv", a2)
    changes = sampled_sign_changes(a2)
    first_out_ko = next((r["u"] for r in a2 if not r["ko_within_reference_limits"]), None)
    first_out_q = next((r["u"] for r in a2 if not r["qmc2_within_reference_limits"]), None)
    summary = dict(
        delta=C.DELTA,
        sigma=C.SIGMA,
        sampled_sign_changes=changes,
        points_per_octave=C.A2_POINTS_PER_OCTAVE,
        n_samples=len(a2),
        rational_node_significant_digits=C.A2_U_SIGNIFICANT_DIGITS,
        first_sample_KO_cheaper=next((r["u"] for r in a2 if r["ko_cap"] < r["qmc2_cap"]), None),
        last_sample_KO_not_cheaper=next(
            (r["u"] for r in reversed(a2) if r["ko_cap"] >= r["qmc2_cap"]), None
        ),
        interpretation="sampled ordering only; no uniform lower bound or exact crossover threshold",
        cost_model="explicit_finite_schedule",
        numerical_status=FS.numerical_status(),
        first_u_beyond_reference_limits_KO=first_out_ko,
        first_u_beyond_reference_limits_QMC2=first_out_q,
        seconds=time.time() - t0,
    )
    write_json(C.DATA_DIR / "fig_a2_sampled_ordering_changes.json", summary)
    log(f"A2 sampled sign changes: {len(changes)}; NOT exact crossover thresholds")
    return summary


if __name__ == "__main__":
    main()
