"""Run the validated data and figure pipeline."""

from __future__ import annotations

import argparse
import platform
import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from importlib.metadata import PackageNotFoundError, version

import experiment_config as C
from experiment_io import log_file, write_json
from output_manifest import RunManifest


def _run_process(command, log_path, log):
    try:
        result = subprocess.run(
            command,
            cwd=C.CODES_DIR,
            capture_output=True,
            text=True,
            timeout=120,
        )
    except subprocess.TimeoutExpired as exc:
        output = "".join(
            chunk.decode("utf-8", errors="replace") if isinstance(chunk, bytes) else (chunk or "")
            for chunk in (exc.stdout, exc.stderr)
        )
        log_path.write_text(output + "\nProcess exceeded 120 seconds.\n", encoding="utf-8")
        raise
    log_path.write_text(result.stdout + result.stderr, encoding="utf-8")
    lines = result.stdout.strip().splitlines()
    log(lines[-1] if lines else result.stderr[-500:])
    return result.returncode


def _run_tests(log):
    with TemporaryDirectory(prefix="pytest-", dir=C.LOG_DIR) as temporary:
        command = [
            sys.executable,
            "-B",
            "-m",
            "pytest",
            "tests",
            "-q",
            "-rs",
            "-p",
            "no:cacheprovider",
            "--basetemp",
            str(Path(temporary) / "tests"),
        ]
        returncode = _run_process(command, C.LOG_DIR / "unit_tests.log", log)
    if returncode:
        raise RuntimeError(f"Unit tests failed (exit {returncode})")


def _environment():
    packages = {}
    for name in ("numpy", "matplotlib", "mpmath", "pytest"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    return dict(python=sys.version, platform=platform.platform(), **packages)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run three trials per cell without A2 diagnostics in outputs/quick/.",
    )
    parser.add_argument("--trials", type=int, help="Override the number of paired trials per cell.")
    parser.add_argument("--skip-tests", action="store_true", help="Skip the pytest suite.")
    parser.add_argument(
        "--skip-schedule-check",
        action="store_true",
        help="Skip only the independent cross-check, still generating A2 data.",
    )
    parser.add_argument("--schedule-max-exp", type=int, default=20)
    args = parser.parse_args(argv)
    if args.trials is None:
        args.trials = 3 if args.quick else C.MAIN_TRIALS
    if args.trials < 1 or args.schedule_max_exp < 0:
        parser.error("trials must be positive and schedule-max-exp nonnegative")
    if not args.quick:
        return _run_pipeline(args)

    # Keep quick runs isolated even if the caller runs the pipeline twice in one process.
    original = C.OUT_DIR, C.FIG_DIR, C.DATA_DIR, C.LOG_DIR
    try:
        C.OUT_DIR = C.OUT_DIR / "quick"
        C.FIG_DIR = C.OUT_DIR / "figures"
        C.DATA_DIR = C.OUT_DIR / "data"
        C.LOG_DIR = C.OUT_DIR / "logs"
        args.skip_schedule_check = True
        return _run_pipeline(args)
    finally:
        C.OUT_DIR, C.FIG_DIR, C.DATA_DIR, C.LOG_DIR = original


def _run_pipeline(args) -> int:
    for directory in (C.FIG_DIR, C.DATA_DIR, C.LOG_DIR):
        directory.mkdir(parents=True, exist_ok=True)
    manifest = RunManifest(trials=args.trials)
    manifest.data["configuration"].update(
        schedule_max_exp=args.schedule_max_exp,
        skip_tests=args.skip_tests,
        skip_schedule_check=args.skip_schedule_check,
        quick=args.quick,
    )
    manifest.write()
    timings, status, errors = {}, {}, []
    started = time.monotonic()

    with log_file(C.LOG_DIR / "run_all.log") as write_log:

        def log(message=""):
            write_log(f"[{time.strftime('%H:%M:%S')}] {message}")

        def step(name, function, artifacts=()):
            before = time.monotonic()
            manifest.data["steps"][name] = dict(state="running")
            manifest.write()
            log(f"Starting {name}")
            try:
                result = function()
                manifest.register([C.OUT_DIR / relative for relative in artifacts])
            except Exception as exc:
                manifest.data["steps"][name] = dict(
                    state="failed",
                    seconds=time.monotonic() - before,
                    error=repr(exc),
                )
                manifest.write()
                raise
            elapsed = round(time.monotonic() - before, 2)
            timings[name] = elapsed
            manifest.data["steps"][name] = dict(state="passed", seconds=elapsed)
            manifest.write()
            log(f"Finished {name}: {elapsed:.2f}s")
            return result

        try:
            if args.skip_tests:
                status["unit_tests"] = "not_run"
            else:
                step("unit tests", lambda: _run_tests(log), ["logs/unit_tests.log"])
                status["unit_tests"] = "passed"

            if args.skip_schedule_check:
                agreement = "not_run"
            else:
                command = [
                    sys.executable,
                    "-B",
                    "validate_estimator_schedules.py",
                    "--max-exp",
                    str(args.schedule_max_exp),
                ]
                returncode = step(
                    "A2 schedule cross-check",
                    lambda: _run_process(command, C.LOG_DIR / "crosscheck_process.log", log),
                    ["logs/crosscheck_process.log"],
                )
                agreement = {0: "passed", 2: "unavailable"}.get(returncode, "failed")
                manifest.data["steps"]["A2 schedule cross-check"]["state"] = agreement
                if returncode == 0:
                    manifest.register(
                        [
                            C.LOG_DIR / "estimator_schedule_crosscheck.csv",
                            C.LOG_DIR / "estimator_schedule_crosscheck.log",
                        ]
                    )
                elif returncode == 2:
                    manifest.register([C.LOG_DIR / "estimator_schedule_crosscheck.log"])
                else:
                    errors.append("reference schedule cross-check failed")
            status.update(reference_agreement=agreement, numerical_certification="not_certified")
            manifest.data["validation"] = dict(
                reference_agreement=agreement,
                numerical_certification="not_certified",
            )
            manifest.write()

            import run_pilots

            def pilot():
                if not run_pilots.main():
                    raise RuntimeError("Controller pilots failed")

            step("pilots", pilot, ["logs/pilot_qmab.log", "logs/pilot_qslb.log"])
            status["pilots"] = "passed"

            import run_figure_a

            a2_allowed = not args.quick and agreement != "failed"
            a_files = [
                "data/fig_a1_normalized_query_budgets.csv",
                "data/fig_a1_constant_sensitivity.csv",
            ]
            if a2_allowed:
                a_files += [
                    "data/fig_a2_finite_query_caps.csv",
                    "data/fig_a2_sampled_ordering_changes.json",
                ]
            summary = step(
                "Figure A data", lambda: run_figure_a.main(log, include_a2=a2_allowed), a_files
            )
            if a2_allowed:
                summary.update(reference_agreement=agreement, schedule_generation="passed")
                metadata = C.DATA_DIR / "fig_a2_sampled_ordering_changes.json"
                write_json(metadata, summary)
                manifest.register([metadata])
            status["A2_schedule_generation"] = "passed" if a2_allowed else "not_generated"
            manifest.data["validation"]["A2_schedule_generation"] = status["A2_schedule_generation"]
            manifest.write()

            import run_figure_b
            import run_figure_c

            jobs = [(C.PRIMARY_KERNEL, "fig_b", "fig_c")] + [
                (kernel, f"sensitivity_qmab_{kernel}", f"sensitivity_qslb_{kernel}")
                for kernel in C.SENSITIVITY_KERNELS
            ]
            for kernel, prefix_b, prefix_c in jobs:
                b_files = [f"data/{prefix_b}_{suffix}.csv" for suffix in ("trials", "summary")]
                c_files = [f"data/{prefix_c}_{suffix}.csv" for suffix in ("trials", "summary")]
                if kernel == C.PRIMARY_KERNEL:
                    b_files += ["data/fig_b_calls.csv"]
                    c_files += ["data/fig_c_stages_tmax.csv", "data/fig_c_instances.csv"]
                step(
                    f"QMAB {kernel}",
                    lambda k=kernel, p=prefix_b: run_figure_b.main(k, args.trials, p, log),
                    b_files,
                )
                step(
                    f"QSLB {kernel}",
                    lambda k=kernel, p=prefix_c: run_figure_c.main(k, args.trials, p, log),
                    c_files,
                )

            import make_figures

            figure_jobs = [
                (
                    "QMAB regret figure",
                    make_figures.figure_qmab_regret,
                    make_figures.FIGURE_STEMS[0],
                ),
                (
                    "QSLB regret figure",
                    make_figures.figure_qslb_regret,
                    make_figures.FIGURE_STEMS[1],
                ),
            ]
            for name, function, stem in figure_jobs:
                artifacts = [f"figures/{stem}.{extension}" for extension in ("pdf", "png")]
                step(name, lambda fn=function: fn(manifest.run_id), artifacts)

            total = round(time.monotonic() - started, 2)
            write_json(
                C.LOG_DIR / "runtime.json",
                dict(total_seconds=total, steps=timings, status=status, trials=args.trials),
            )
            write_json(C.LOG_DIR / "environment.json", _environment())
            manifest.register([C.LOG_DIR / "runtime.json", C.LOG_DIR / "environment.json"])
            log(
                f"TOTAL wall-clock: {total}s; reference_schedule_check={agreement}; numerical certification=not_certified"
            )
            manifest.register([C.LOG_DIR / "run_all.log"])
            manifest.finish(
                "completed_with_errors" if errors else "completed",
                "; ".join(errors) if errors else None,
            )
            print(f"Results saved in {C.OUT_DIR}")
            return 1 if errors else 0
        except Exception as exc:
            log(f"FAILED: {exc!r}")
            manifest.register([C.LOG_DIR / "run_all.log"])
            manifest.finish("failed", repr(exc))
            return 1


if __name__ == "__main__":
    sys.exit(main())
