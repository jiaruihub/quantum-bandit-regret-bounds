"""Compare verified QMAB and QSLB outputs with the saved reference tables."""

from __future__ import annotations

import argparse
import csv
import math
from itertools import zip_longest
from pathlib import Path

import experiment_config as C
from experiment_io import write_json
from output_manifest import checked_artifact, sha256
from reference_results import REFERENCE, verify_archive

INTEGER_POLICY_FIELDS = {
    "arm",
    "action",
    "budget",
    "q_start",
    "q_end",
    "tail_arm",
    "tail_action",
    "tail_queries",
    "completed_calls",
    "completed_updates",
    "total_queries",
    "common_prefix_calls",
    "M",
    "horizon",
    "trial",
    "call_id",
    "stage",
    "d",
    "trial_seed",
    "n_trials",
    "fallback_trials_KO",
    "fallback_trials_QMC2",
    "stored_mean_contract_violations",
}


def _record_change(changes, column, index, old, new):
    record = changes.setdefault(column, dict(rows_changed=0, examples=[]))
    record["rows_changed"] += 1
    if len(record["examples"]) < 2:
        record["examples"].append((index, old, new))
    parse = int if column in INTEGER_POLICY_FIELDS else float
    try:
        x, y = parse(old), parse(new)
        diff = abs(y - x)
        if not math.isfinite(diff):
            raise ValueError
    except (TypeError, ValueError, OverflowError):
        record["unquantified_changes"] = record.get("unquantified_changes", 0) + 1
        return
    record["max_abs_difference"] = max(record.get("max_abs_difference", 0), diff)
    if x and math.isfinite(relative := diff / abs(x)):
        record["max_relative_difference"] = max(record.get("max_relative_difference", 0), relative)


def _compare_table(previous, current):
    changes = {}
    rows_before = rows_after = 0
    with (
        previous.open(newline="", encoding="utf-8-sig") as a,
        current.open(newline="", encoding="utf-8-sig") as b,
    ):
        before, after = csv.DictReader(a), csv.DictReader(b)
        old = set(before.fieldnames or ())
        new = set(after.fieldnames or ())
        common = sorted(old & new)
        for i, (left, right) in enumerate(zip_longest(before, after)):
            rows_before += left is not None
            rows_after += right is not None
            if left is None or right is None:
                continue
            for column in common:
                if left[column] != right[column]:
                    _record_change(changes, column, i, left[column], right[column])
    return dict(
        file=current.name,
        baseline_file=previous.name,
        rows_before=rows_before,
        rows_after=rows_after,
        byte_identical=sha256(previous) == sha256(current),
        fields_changed=changes,
        added_columns=sorted(new - old),
        removed_columns=sorted(old - new),
        row_count_changed=rows_before != rows_after,
    )


def compare(baseline_dir, output_dir=None):
    output_dir = Path(output_dir or C.DATA_DIR)
    results, structural = [], []
    integer_changes, summary_drift = set(), {}
    for previous in sorted(Path(baseline_dir).glob("*.csv")):
        current_name = previous.name.lower().replace("_calls_t1e10.csv", "_stages_tmax.csv")
        if not current_name.startswith(("fig_b_", "fig_c_", "sensitivity_")):
            continue
        current = output_dir / current_name
        checked_artifact(current, output_dir=output_dir.parent)
        entry = _compare_table(previous, current)
        results.append(entry)
        columns = set(entry["added_columns"] + entry["removed_columns"])
        if columns or entry["row_count_changed"]:
            structural.append(current_name)
        changed = entry["fields_changed"]
        integer_changes.update(INTEGER_POLICY_FIELDS & (columns | changed.keys()))
        if current_name.endswith("_summary.csv"):
            for field, stats in changed.items():
                if "max_abs_difference" in stats:
                    summary_drift[field] = max(
                        summary_drift.get(field, 0), stats["max_abs_difference"]
                    )
    if not results:
        raise ValueError("no baseline B/C files to compare")
    return dict(
        files=results,
        file_count=len(results),
        byte_identical_count=sum(entry["byte_identical"] for entry in results),
        files_with_structure_changes=structural,
        integer_policy_fields_changed=sorted(integer_changes),
        max_abs_summary_differences=summary_drift,
        interpretation=(
            "Rows are compared by position over the shared range. All changed cells are reported "
            "without tolerances. Relative differences exclude zero baselines and nonfinite ratios. "
            "This comparison does not certify numerical accuracy."
        ),
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=REFERENCE / "data")
    parser.add_argument("--current", type=Path, default=C.DATA_DIR)
    parser.add_argument("--output", type=Path, default=C.LOG_DIR / "output_comparison.json")
    args = parser.parse_args(argv)
    if args.baseline.resolve() == (REFERENCE / "data").resolve():
        verify_archive()
    result = compare(args.baseline, args.current)
    write_json(args.output, result)
    print(
        f"Compared {result['file_count']} CSV files ({result['byte_identical_count']} byte-identical)"
    )
    print("Files with changed row counts or columns", result["files_with_structure_changes"])
    print("Changed integer fields", result["integer_policy_fields_changed"])
    print("Largest absolute differences by summary field", result["max_abs_summary_differences"])
    print(f"Full comparison saved to {args.output}")


if __name__ == "__main__":
    main()
