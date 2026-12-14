"""Refresh figures from manifested data with source and artifact checks."""

from __future__ import annotations

import copy
import json
import os
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import experiment_config as C
from experiment_io import write_json
from make_figures import FIGURE_STEMS
from output_manifest import sha256, source_hashes as _source_hashes, utc_now as _now


NEW_FIGURE_STEMS = set(FIGURE_STEMS)
OBSOLETE_FIGURE_STEMS = {
    "fig_a1_normalized_query_budgets",
    "fig_a2_finite_query_caps",
    "fig_b_qmab_regret",
    "fig_c_qslb_regret",
    "fig_combined_1x4",
    "fig_combined_1x3",
}


ALLOWED_SOURCE_CHANGES = {
    "make_figures.py",
    "plot_style.py",
    "refresh_figures.py",
    "run_all.py",
    "tests/test_project_interfaces.py",
}


def _write_manifest(path: Path, data: dict) -> None:
    write_json(path, data, atomic=True)


def _verify_previous_manifest(data: dict, source_hashes: dict[str, str]) -> None:
    if data.get("state") not in {"completed", "completed_with_errors", "failed"}:
        raise ValueError("the current output manifest is not in a refreshable state")
    old_sources = data.get("source_sha256", {})
    if set(old_sources) - set(source_hashes):
        raise ValueError("source files were removed since the manifested run")
    changed = {name for name, digest in old_sources.items() if source_hashes.get(name) != digest}
    added = set(source_hashes) - set(old_sources)
    if changed - ALLOWED_SOURCE_CHANGES or added - {"refresh_figures.py"}:
        raise ValueError(
            f"unexpected source changes for a figure-only refresh: {sorted(changed | added)}"
        )

    for relative, record in data.get("artifacts", {}).items():
        path = (C.OUT_DIR / relative).resolve()
        path.relative_to(C.OUT_DIR.resolve())
        if not path.is_file() or sha256(path) != record["sha256"]:
            raise ValueError(f"existing artifact is missing or changed: {relative}")


def main() -> None:
    manifest_path = C.OUT_DIR / "manifest.json"
    original = json.loads(manifest_path.read_text(encoding="utf-8"))
    current_sources = _source_hashes(C.CODES_DIR)
    _verify_previous_manifest(original, current_sources)

    figure_paths = [C.FIG_DIR / f"{stem}.{ext}" for stem in FIGURE_STEMS for ext in ("pdf", "png")]
    figure_names = [
        path.resolve().relative_to(C.OUT_DIR.resolve()).as_posix() for path in figure_paths
    ]
    obsolete_names = [
        f"figures/{stem}.{ext}"
        for stem in OBSOLETE_FIGURE_STEMS
        for ext in ("pdf", "png")
        if f"figures/{stem}.{ext}" in original.get("artifacts", {})
    ]
    for name in figure_names:
        if name not in original.get("artifacts", {}) and Path(name).stem not in NEW_FIGURE_STEMS:
            raise ValueError(f"current manifest does not register the expected figure: {name}")
        if name not in original.get("artifacts", {}) and (C.OUT_DIR / name).exists():
            raise ValueError(f"unmanifested target already exists: {name}")

    started = time.monotonic()
    run_id = original["run_id"]
    working = copy.deepcopy(original)
    working["state"] = "running"
    working["source_sha256"] = current_sources
    working["figure_refresh"] = dict(state="running", started_utc=_now(), run_id=run_id)
    _write_manifest(manifest_path, working)

    old_figure_bytes = {
        name: (C.OUT_DIR / name).read_bytes()
        for name in figure_names
        if name in original.get("artifacts", {})
    }
    old_obsolete_bytes = {name: (C.OUT_DIR / name).read_bytes() for name in obsolete_names}
    replaced: list[str] = []
    original_fig_dir = C.FIG_DIR
    try:
        import make_figures

        with TemporaryDirectory(prefix="figure_refresh_", dir=C.OUT_DIR) as temporary:
            C.FIG_DIR = Path(temporary)
            make_figures.make_all(run_id)

            for name in figure_names:
                generated = C.FIG_DIR / Path(name).name
                if not generated.is_file() or generated.stat().st_size == 0:
                    raise RuntimeError(f"figure generation did not produce {name}")

            for name in figure_names:
                target = C.OUT_DIR / name
                os.replace(C.FIG_DIR / target.name, target)
                replaced.append(name)

        for name in figure_names:
            path = C.OUT_DIR / name
            working["artifacts"][name] = dict(sha256=sha256(path), size_bytes=path.stat().st_size)
        for name in obsolete_names:
            working["artifacts"].pop(name, None)
        elapsed = round(time.monotonic() - started, 2)
        working["steps"]["figure refresh"] = dict(state="passed", seconds=elapsed)
        working["figure_refresh"].update(
            state="completed",
            finished_utc=_now(),
            seconds=elapsed,
            figures=figure_names,
            retired_figures=obsolete_names,
        )
        working["state"] = original.get("state", "completed")
        working["finished_utc"] = _now()
        _write_manifest(manifest_path, working)
        for name in obsolete_names:
            (C.OUT_DIR / name).unlink(missing_ok=True)
        print(f"Refreshed {len(figure_names)} figure files from manifested data in {elapsed:.2f}s")
    except Exception as exc:
        for name in replaced:
            target = C.OUT_DIR / name
            if name in old_figure_bytes:
                rollback = target.with_suffix(target.suffix + ".rollback")
                rollback.write_bytes(old_figure_bytes[name])
                os.replace(rollback, target)
            else:
                target.unlink(missing_ok=True)
        for name, contents in old_obsolete_bytes.items():
            target = C.OUT_DIR / name
            if not target.exists():
                target.write_bytes(contents)
        failed = copy.deepcopy(original)
        failed["source_sha256"] = current_sources
        failed["state"] = "failed"
        failed["figure_refresh"] = dict(
            state="failed", finished_utc=_now(), error=repr(exc), run_id=run_id
        )
        failed["finished_utc"] = _now()
        _write_manifest(manifest_path, failed)
        raise
    finally:
        C.FIG_DIR = original_fig_dir


if __name__ == "__main__":
    main()
