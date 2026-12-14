import json

import pytest

from compare_outputs import compare, main
from output_manifest import RunManifest


def _tables(tmp_path, before, after, name="fig_b_summary.csv"):
    baseline = tmp_path / "baseline"
    baseline.mkdir()
    (baseline / name).write_text(before, encoding="utf-8")
    current = tmp_path / "outputs" / "data"
    current.mkdir(parents=True)
    target = current / name
    target.write_text(after, encoding="utf-8")
    manifest = RunManifest(output_dir=current.parent)
    manifest.register([target])
    manifest.finish("completed")
    return baseline, current


def test_structure_includes_integer_fields_and_empty_table_headers(tmp_path):
    baseline, current = _tables(tmp_path, "arm,budget\n2,50\n", "action,budget\n")
    result = compare(baseline, current)
    assert result["files_with_structure_changes"] == ["fig_b_summary.csv"]
    assert result["integer_policy_fields_changed"] == ["action", "arm"]
    entry = result["files"][0]
    assert entry["added_columns"] == ["action"]
    assert entry["removed_columns"] == ["arm"]
    assert entry["row_count_changed"] and (entry["rows_before"], entry["rows_after"]) == (1, 0)


def test_extra_rows_do_not_hide_a_changed_budget(tmp_path):
    baseline, current = _tables(tmp_path, "budget\n42\n", "budget\n43\n44\n", "fig_b_calls.csv")
    result = compare(baseline, current)
    assert result["files_with_structure_changes"] == ["fig_b_calls.csv"]
    assert result["integer_policy_fields_changed"] == ["budget"]
    assert result["max_abs_summary_differences"] == {}


def test_integer_and_float_drift_are_reported_separately(tmp_path):
    baseline, current = _tables(
        tmp_path,
        "n_trials,mean_regret_KO,ci_lo_KO\n100,2,0\n100,1,1\n100,3,2\n",
        "n_trials,mean_regret_KO,ci_lo_KO\n99,2.125,1\n99,1.25,nan\n99,3.25,inf\n",
    )
    result = compare(baseline, current)
    assert result["files_with_structure_changes"] == []
    assert result["integer_policy_fields_changed"] == ["n_trials"]
    assert result["max_abs_summary_differences"]["mean_regret_KO"] == 0.25
    fields = result["files"][0]["fields_changed"]
    assert fields["mean_regret_KO"]["max_relative_difference"] == 0.25
    assert fields["ci_lo_KO"]["unquantified_changes"] == 2
    assert "max_relative_difference" not in fields["ci_lo_KO"]
    assert fields["n_trials"]["rows_changed"] == 3
    assert len(fields["n_trials"]["examples"]) == 2
    json.dumps(result, allow_nan=False)


def test_changed_output_after_run_is_rejected(tmp_path):
    baseline, current = _tables(tmp_path, "arm\n1\n", "arm\n2\n")
    (current / "fig_b_summary.csv").write_text("arm\n3\n")
    with pytest.raises(ValueError, match="changed output"):
        compare(baseline, current)


def test_default_baseline_covers_all_experiment_tables(tmp_path):
    current = tmp_path / "outputs" / "data"
    current.mkdir(parents=True)
    manifest = RunManifest(output_dir=current.parent)
    expected = {"fig_b_calls.csv", "fig_c_instances.csv", "fig_c_stages_tmax.csv"}
    for prefix in (
        "fig_b",
        "fig_c",
        "sensitivity_qmab_zero_error",
        "sensitivity_qslb_zero_error",
        "sensitivity_qmab_independent_uniform",
        "sensitivity_qslb_independent_uniform",
    ):
        expected.update({f"{prefix}_trials.csv", f"{prefix}_summary.csv"})
    for name in expected:
        (current / name).write_text("trial\n0\n")
    manifest.register(current.glob("*.csv"))
    manifest.finish("completed")
    report = tmp_path / "report.json"
    main(["--current", str(current), "--output", str(report)])
    result = json.loads(report.read_text())
    assert result["file_count"] == 15
    assert set(result["files_with_structure_changes"]) == expected
