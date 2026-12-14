import json
import subprocess
from pathlib import Path

import pytest

from compare_outputs import compare
import experiment_config as C
import make_figures
import refresh_figures
import run_all
import run_figure_a
import run_figure_b
import run_figure_c
import run_pilots
from experiment_io import read_csv, write_csv
from output_manifest import RunManifest, checked_artifact, source_hashes


@pytest.fixture
def output_root(tmp_path, monkeypatch):
    root = tmp_path / "outputs"
    for name, value in {
        "OUT_DIR": root,
        "DATA_DIR": root / "data",
        "FIG_DIR": root / "figures",
        "LOG_DIR": root / "logs",
    }.items():
        monkeypatch.setattr(C, name, value)
        value.mkdir(parents=True, exist_ok=True)
    return root


def test_mixed_dimension_tables_preserve_all_columns(tmp_path):
    rows = [{"d": 2, "x1": 1.0, "x2": 0.0}, {"d": 3, "x1": 1.0, "x2": 0.0, "x3": 0.0}]
    path = tmp_path / "instances.csv"
    write_csv(path, rows)
    loaded = read_csv(path)
    assert list(loaded[0]) == ["d", "x1", "x2", "x3"]
    assert loaded[0]["x3"] == "" and loaded[1]["x3"] == "0.0"


def test_comparison_maps_explicit_archived_names_to_current_artifacts(output_root, tmp_path):
    baseline = tmp_path / "baseline"
    baseline.mkdir()
    manifest = RunManifest(trials=1)
    for old, current in (
        ("fig_B_summary.csv", "fig_b_summary.csv"),
        ("fig_C_calls_T1e10.csv", "fig_c_stages_tmax.csv"),
    ):
        rows = [{"action": 2, "budget": 100, "regret": 0.125}]
        write_csv(baseline / old, rows)
        target = C.DATA_DIR / current
        write_csv(target, rows)
        manifest.register([target])
    manifest.finish("completed")
    result = compare(baseline)
    assert result["file_count"] == 2
    assert result["integer_policy_fields_changed"] == []
    assert {entry["file"] for entry in result["files"]} == {
        "fig_b_summary.csv",
        "fig_c_stages_tmax.csv",
    }
    assert all(entry["byte_identical"] and not entry["fields_changed"] for entry in result["files"])


def test_adding_source_invalidates_manifest_but_archive_does_not(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "a.py").write_text("value = 1\n")
    manifest = RunManifest(tmp_path / "outputs", source, trials=1)
    artifact = manifest.output_dir / "result.csv"
    artifact.write_text("value\n1\n")
    manifest.register([artifact])
    manifest.finish("completed")
    archived = source / "archive" / "snapshot"
    archived.mkdir(parents=True)
    (archived / "old.py").write_text("value = 0\n")
    assert list(source_hashes(source)) == ["a.py"]
    checked_artifact(artifact, output_dir=manifest.output_dir, source_dir=source)
    (source / "b.py").write_text("value = 2\n")
    with pytest.raises(ValueError, match="source file set"):
        checked_artifact(artifact, output_dir=manifest.output_dir, source_dir=source)


def _mock_pipeline(monkeypatch):
    def save(relative):
        path = C.OUT_DIR / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("pipeline fixture\n", encoding="utf-8")

    def pilot():
        save("logs/pilot_qmab.log")
        save("logs/pilot_qslb.log")
        return True

    def data_a(log, include_a2=True):
        save("data/fig_a1_normalized_query_budgets.csv")
        save("data/fig_a1_constant_sensitivity.csv")
        if include_a2:
            save("data/fig_a2_finite_query_caps.csv")
            save("data/fig_a2_sampled_ordering_changes.json")
        return {}

    def data_b(kernel, trials, prefix, log):
        for suffix in ("trials", "summary"):
            save(f"data/{prefix}_{suffix}.csv")
        if kernel == C.PRIMARY_KERNEL:
            save("data/fig_b_calls.csv")

    def data_c(kernel, trials, prefix, log):
        for suffix in ("trials", "summary"):
            save(f"data/{prefix}_{suffix}.csv")
        if kernel == C.PRIMARY_KERNEL:
            save("data/fig_c_stages_tmax.csv")
            save("data/fig_c_instances.csv")

    names = ("figure_qmab_regret", "figure_qslb_regret")
    for name, stem in zip(names, make_figures.FIGURE_STEMS):

        def draw(run_id=None, stem=stem):
            for extension in ("pdf", "png"):
                (C.FIG_DIR / f"{stem}.{extension}").write_bytes(b"figure fixture")

        monkeypatch.setattr(make_figures, name, draw)
    monkeypatch.setattr(run_pilots, "main", pilot)
    monkeypatch.setattr(run_figure_a, "main", data_a)
    monkeypatch.setattr(run_figure_b, "main", data_b)
    monkeypatch.setattr(run_figure_c, "main", data_c)


def test_pipeline_registers_both_regret_figures(output_root, monkeypatch):
    _mock_pipeline(monkeypatch)
    assert run_all.main(["--skip-tests", "--skip-schedule-check", "--trials", "1"]) == 0
    manifest = json.loads((output_root / "manifest.json").read_text())
    assert manifest["state"] == "completed"
    assert manifest["validation"]["reference_agreement"] == "not_run"
    assert manifest["strict_theorem_eligible"] is False
    figures = [name for name in manifest["artifacts"] if name.startswith("figures/")]
    assert len(figures) == 4
    for name in manifest["artifacts"]:
        checked_artifact(output_root / name)


@pytest.mark.parametrize(
    "returncode,agreement,count,state",
    [
        (1, "failed", 4, "completed_with_errors"),
        (2, "unavailable", 4, "completed"),
    ],
)
def test_optional_schedule_check_gates_only_a2_data(
    output_root,
    monkeypatch,
    returncode,
    agreement,
    count,
    state,
):
    _mock_pipeline(monkeypatch)

    def crosscheck(command, log_path, log):
        log_path.write_text("crosscheck fixture\n")
        (C.LOG_DIR / "estimator_schedule_crosscheck.log").write_text("crosscheck fixture\n")
        return returncode

    monkeypatch.setattr(run_all, "_run_process", crosscheck)
    result = run_all.main(["--skip-tests", "--trials", "1"])
    manifest = json.loads((output_root / "manifest.json").read_text())
    assert result == (1 if returncode == 1 else 0)
    assert manifest["state"] == state
    assert manifest["validation"]["reference_agreement"] == agreement
    assert len([name for name in manifest["artifacts"] if name.startswith("figures/")]) == count
    assert "data/fig_b_trials.csv" in manifest["artifacts"]
    assert "data/fig_c_trials.csv" in manifest["artifacts"]


@pytest.mark.parametrize("fail_replacement", [False, True])
def test_refresh_restores_directory_and_rolls_back_replaced_files(
    output_root,
    monkeypatch,
    fail_replacement,
):
    _mock_pipeline(monkeypatch)
    assert run_all.main(["--skip-tests", "--skip-schedule-check", "--trials", "1"]) == 0
    original_directory = C.FIG_DIR
    before = {path.name: path.read_bytes() for path in original_directory.iterdir()}
    if fail_replacement:
        replace = refresh_figures.os.replace
        replacements = 0

        def interrupted(source, target):
            nonlocal replacements
            if Path(source).parent.name.startswith("figure_refresh_"):
                replacements += 1
                if replacements == 2:
                    raise OSError("injected file replacement failure")
            return replace(source, target)

        monkeypatch.setattr(refresh_figures.os, "replace", interrupted)
        with pytest.raises(OSError, match="injected"):
            refresh_figures.main()
    else:
        refresh_figures.main()
    assert C.FIG_DIR == original_directory
    assert {path.name: path.read_bytes() for path in original_directory.iterdir()} == before
    manifest = json.loads((output_root / "manifest.json").read_text())
    assert manifest["state"] == ("failed" if fail_replacement else "completed")
    assert manifest["strict_theorem_eligible"] is False


def test_process_timeout_retains_diagnostic_output(tmp_path, monkeypatch):
    def timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired(
            ["python"], 120, output=b"partial output", stderr=b"details"
        )

    monkeypatch.setattr(run_all.subprocess, "run", timeout)
    log_path = tmp_path / "process.log"
    with pytest.raises(subprocess.TimeoutExpired):
        run_all._run_process(["python"], log_path, lambda _: None)
    output = log_path.read_text()
    assert "partial output" in output and "details" in output and "120 seconds" in output


def test_quick_run_preserves_full_run_and_skips_schedule_generation(output_root, monkeypatch):
    _mock_pipeline(monkeypatch)
    sentinel = output_root / "manifest.json"
    sentinel.write_text("previous full run")
    assert run_all.main(["--quick", "--skip-tests"]) == 0
    assert C.OUT_DIR == output_root and sentinel.read_text() == "previous full run"
    quick = json.loads((output_root / "quick" / "manifest.json").read_text())
    assert quick["configuration"]["requested_trials"] == 3
    assert quick["validation"]["A2_schedule_generation"] == "not_generated"
    assert "A2 schedule cross-check" not in quick["steps"]
    assert not any("fig_a2" in name for name in quick["artifacts"])
    assert len([name for name in quick["artifacts"] if name.endswith("_summary.csv")]) == 6
