"""Check small paired QMAB and QSLB trajectories before production."""

from __future__ import annotations

import math

import numpy as np

import experiment_config as C
import qucb as QM
import qlinucb as QS
from experiment_config import qmab_params, qslb_params
from experiment_io import log_file


def pilot_qmab(trials=3, gap=1e-4):
    with log_file(C.LOG_DIR / "pilot_qmab.log") as say:
        p = qmab_params()
        inst = QM.make_instance(gap)
        say(f"QMAB pilot: gap={gap}, kernel=paired_uniform, trials={trials}, horizons={C.HORIZONS}")
        say(
            f"means={inst.means}, sigma={p['sigma']}, delta={p['delta']}, c_KO={p['c_ko']}, c_2={p['c_2']}"
        )
        ok_all = True
        for j in range(trials):
            seed = C.trial_seed(j)
            tr = {
                m: QM.simulate_trajectory(m, inst, seed, "paired_uniform", max(C.HORIZONS), p)
                for m in C.METHODS
            }
            n, ok, msg = QM.common_prefix_check(tr["KO"], tr["QMC2"])
            ok_all &= ok
            say(
                f"\ntrial {j} (seed {seed}): common-prefix calls={n} ok={ok} ({msg}); "
                f"init cost KO={tr['KO'].init_cost} QMC2={tr['QMC2'].init_cost}"
            )
            if j == 0:
                say("  first calls (method, id, phase, arm, eps, budget, U, estimate):")
                for m in C.METHODS:
                    for c in tr[m].calls[:6]:
                        say(
                            f"    {m:4s} {c.call_id:2d} {c.phase:8s} arm={c.arm} eps={c.eps:.6g} budget={c.cost} "
                            f"U={c.U:+.6f} est={c.estimate:.8f}"
                        )
            for T in C.HORIZONS:
                parts = []
                for m in C.METHODS:
                    ev = QM.evaluate_horizon(tr[m], T)
                    dr = QM.simulate_direct(m, inst, seed, "paired_uniform", T, p)
                    same = (
                        dr["completed_calls"] == ev["completed_calls"]
                        and dr["tail_queries"] == ev["tail_queries"]
                        and math.isclose(dr["regret"], ev["regret"], rel_tol=1e-12, abs_tol=1e-9)
                    )
                    exact = ev["total_queries"] == T
                    ok_all &= same and exact
                    parts.append(
                        f"{m}: R={ev['regret']:.3f} calls={ev['completed_calls']} upd={ev['completed_updates']} "
                        f"tailQ={ev['tail_queries']} tailR={ev['tail_regret']:.3f} fallback={ev['fallback']} "
                        f"exactT={exact} direct==reuse={same}"
                    )
                say(f"  T=1e{int(math.log10(T))}: " + " | ".join(parts))
        say(f"\nQMAB PILOT RESULT: {'PASS' if ok_all else 'FAIL'}")
        return ok_all


def pilot_qslb(trials=3, d=2):
    with log_file(C.LOG_DIR / "pilot_qslb.log") as say:
        p = qslb_params()
        inst = QS.make_instance(d, C.QSLB_N_ACTIONS, C.QSLB_GAP_MIN, C.QSLB_GAP_MAX)
        X = inst.X
        dist = min(np.linalg.norm(X[i] - X[k]) for i in range(len(X)) for k in range(i))
        say(f"QSLB pilot: d={d}, kernel=paired_uniform, trials={trials}, horizons={C.HORIZONS}")
        say(
            f"geometry: {X.shape[0]} actions, max|norm-1|={np.max(np.abs(np.linalg.norm(X, axis=1) - 1)):.2e}, "
            f"max|x'theta-(0.5-gap)|={np.max(np.abs(X @ inst.theta - (0.5 - inst.gaps))):.2e}, "
            f"min pairwise distance={dist:.3e}, gaps in [{inst.gaps[1]:.1e}, {inst.gaps[-1]:.1e}]"
        )
        say(
            f"controller constants: lambda={p['lam']}, L={p['L']}, S={p['S']} (public), "
            f"hidden ||theta||={np.linalg.norm(inst.theta)} (not used)"
        )
        ok_all = True
        for j in range(trials):
            seed = C.trial_seed(j)
            say(f"\ntrial {j} (seed {seed})")
            for T in C.HORIZONS:
                runs = {m: QS.run_horizon(m, inst, seed, "paired_uniform", T, p) for m in C.METHODS}
                n, ok, msg = QS.common_prefix_check(runs["KO"], runs["QMC2"])
                ok_all &= ok
                parts = []
                for m, r in runs.items():
                    used = sum(s.cost for s in r.stages)
                    exact = used + r.tail_queries == T and r.tail_cost > r.tail_queries
                    ok_all &= exact and r.max_det_err < 1e-9 and r.min_eig_Vinv > 0
                    parts.append(
                        f"{m}: R={r.regret:.1f} stages={len(r.stages)}/M={r.M} tailQ={r.tail_queries} "
                        f"tailR={r.tail_regret:.1f} detErr={r.max_det_err:.1e} minEig={r.min_eig_Vinv:.1e} "
                        f"exactT={exact}"
                    )
                say(f"  T=1e{int(math.log10(T))}: prefix={n} ok={ok} | " + " | ".join(parts))
        say(f"\nQSLB PILOT RESULT: {'PASS' if ok_all else 'FAIL'}")
        return ok_all


def main():
    a = pilot_qmab()
    b = pilot_qslb()
    return a and b


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
