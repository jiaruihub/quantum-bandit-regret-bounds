import pytest

import make_figures
import reference_results as ref


def test_paper_ratios_and_trial_counts(capsys):
    ref.main([])
    output = capsys.readouterr().out
    assert "31 archived files" in output and "108 configurations" in output
    for ratio in ("47.694745", "37.632981", "26.099223", "46.763713", "47.378944", "50.223748"):
        assert ratio in output


def test_modified_reference_manifest_is_rejected(tmp_path):
    (tmp_path / "manifest.json").write_text("{}")
    with pytest.raises(ValueError, match="manifest has changed"):
        ref.verify_archive(tmp_path)


def test_reference_check_refuses_incomplete_and_changed_trials():
    trial = dict(kernel="paired_uniform", gap="0.001", horizon="10", total_queries="10", trial="0")
    trials = [dict(trial, method="KO", regret="2"), dict(trial, method="QMC2", regret="3")]
    summary = [
        dict(
            trial,
            n_trials="1",
            mean_regret_KO="2",
            mean_regret_QMC2="3",
            ratio_of_means_QMC2_over_KO="1.5",
        )
    ]
    ref.verify_means(trials, summary, "gap", 1)
    with pytest.raises(ValueError, match="trial IDs"):
        ref.verify_means(trials[:1], summary, "gap", 1)
    trials[0]["regret"] = "3"
    with pytest.raises(ValueError, match="sample mean"):
        ref.verify_means(trials, summary, "gap", 1)


def test_plot_limits_accommodate_one_trial_and_preserve_paper_range():
    bounds = make_figures.QMAB_YLIM
    assert make_figures._fit_limits(bounds, 3, 600) == bounds
    low, high = make_figures._fit_limits(bounds, 1.277, 1090.485)
    assert 0 < low < 1.277 and high > 1090.485
