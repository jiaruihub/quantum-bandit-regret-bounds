"""Verify the paper's archived results and optionally redraw the two panels."""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from statistics import fmean

import experiment_config as C
from experiment_io import read_csv
from output_manifest import sha256

REFERENCE = C.CODES_DIR.parent / "reference"
MANIFEST_SHA256 = "009550b78bee31cd6d11914f92bb5d31a6cb0ea6cfc464aa2c71c00e26f93de9"


def verify_archive(root=REFERENCE):
    """Check the historical manifest and each artifact, independent of current code."""
    manifest = root / "manifest.json"
    if sha256(manifest) != MANIFEST_SHA256:
        raise ValueError("The reference manifest has changed.")
    data = json.loads(manifest.read_text(encoding="utf-8"))
    for name, record in data["artifacts"].items():
        path = root / name
        if not path.is_file() or sha256(path) != record["sha256"]:
            raise ValueError(f"Missing or changed reference file: {name}")
    return data


def verify_means(trials, summary, group, n):
    """Recompute each method's mean from the paired trials without NumPy."""
    cells = defaultdict(dict)
    for row in trials:
        key = row["kernel"], row[group], row["horizon"], row["method"]
        trial = int(row["trial"])
        if trial in cells[key] or int(row["total_queries"]) != int(row["horizon"]):
            raise ValueError(f"Duplicate trial or invalid query count in {key}, trial {trial}")
        cells[key][trial] = float(row["regret"])

    expected = set(range(n))
    for row in summary:
        key = row["kernel"], row[group], row["horizon"]
        means = {}
        for method in ("KO", "QMC2"):
            values = cells.pop((*key, method), {})
            if values.keys() != expected or int(row["n_trials"]) != n:
                raise ValueError(f"Unexpected trial IDs or sample size for {method} in {key}")
            means[method] = fmean(values.values())
            if not math.isclose(means[method], float(row[f"mean_regret_{method}"]), rel_tol=1e-12):
                raise ValueError(f"Incorrect {method} sample mean in {key}")
        ratio = means["QMC2"] / means["KO"]
        if not math.isclose(ratio, float(row["ratio_of_means_QMC2_over_KO"]), rel_tol=1e-12):
            raise ValueError(f"Incorrect ratio of means in {key}")
    if cells:
        raise ValueError("Some trials have no corresponding summary.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--plot", action="store_true", help="Redraw Figure 1 under outputs/redrawn/."
    )
    args = parser.parse_args(argv)
    manifest = verify_archive()
    print(f"Verified {len(manifest['artifacts'])} archived files against their SHA-256 digests.")
    config = manifest["configuration"]
    directory = REFERENCE / "data"
    panels = {}
    count = 0
    for name in sorted(manifest["artifacts"]):
        if not name.endswith("_summary.csv"):
            continue
        path = REFERENCE / name
        prefix = path.name.removesuffix("_summary.csv")
        rows = read_csv(path)
        group = "gap" if "gap" in rows[0] else "d"
        verify_means(
            read_csv(directory / f"{prefix}_trials.csv"), rows, group, config["requested_trials"]
        )
        count += len(rows)
        if prefix in ("fig_b", "fig_c"):
            panels[prefix] = rows
    print(f"Checked paired trial IDs, query totals, means and ratios for {count} configurations.")
    horizon = max(config["HORIZONS"])
    print(f"QMC2 / KO sample mean regret at T = {horizon:,}")
    for prefix, label, group in (("fig_b", "QMAB", "gap"), ("fig_c", "QSLB", "d")):
        for row in panels[prefix]:
            if int(row["horizon"]) == horizon:
                ratio = float(row["ratio_of_means_QMC2_over_KO"])
                print(f"  {label}  {group}={row[group]:<7}  {ratio:.6f}")

    if args.plot:
        from make_figures import draw_qmab, draw_qslb

        target = C.OUT_DIR / "redrawn"
        draw_qmab(panels["fig_b"], target)
        draw_qslb(panels["fig_c"], target)
        print(f"Redrawn figures saved in {target}")


if __name__ == "__main__":
    main()
