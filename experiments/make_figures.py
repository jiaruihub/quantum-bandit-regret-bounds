"""Plot the QMAB and QSLB regret figures from verified tables.

Each figure is a single panel without a title or panel label; the paper adds
the subcaptions. Both figures use the same canvas and the same axes rectangle,
so the two panels have identical size when placed side by side. The legend is
a single column to the right of the axes. Text uses Computer Modern
(Matplotlib's bundled cmr10 and mathtext "cm"), matching the LaTeX body text.
"""

from __future__ import annotations

import logging

import numpy as np
import matplotlib

matplotlib.use("Agg")
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import experiment_config as C
import plot_style as S
from experiment_io import read_csv as _read_csv
from output_manifest import checked_artifact

import matplotlib.pyplot as plt

S.apply_style()

# Embedding the bundled cmr10 font makes fontTools log harmless timestamp notices.
logging.getLogger("fontTools").setLevel(logging.ERROR)


FIGURE_STEMS = (
    "fig_qmab_regret",
    "fig_qslb_regret",
)

# Shared geometry for both figures, drawn at the printed size: each panel is included
# at 0.49\textwidth = 0.49 * 6.75 in with width=\linewidth, i.e. without
# scaling, so font sizes below are the sizes on the page (body text is 10 pt).
FIGURE_WIDTH_IN = 0.49 * 6.75
FIGURE_HEIGHT_IN = 1.95
FIGURE_SIZE = (FIGURE_WIDTH_IN, FIGURE_HEIGHT_IN)
MARGINS_IN = dict(left=0.62, right=1.05, bottom=0.42, top=0.05)  # right margin holds the legend
AXES_RECT = (
    MARGINS_IN["left"] / FIGURE_WIDTH_IN,
    MARGINS_IN["bottom"] / FIGURE_HEIGHT_IN,
    1 - (MARGINS_IN["left"] + MARGINS_IN["right"]) / FIGURE_WIDTH_IN,
    1 - (MARGINS_IN["bottom"] + MARGINS_IN["top"]) / FIGURE_HEIGHT_IN,
)
LEGEND_ANCHOR = (1.03, 1.0)  # axes fraction: just right of the top-right corner

LABEL_FONT_SIZE = 10  # same size, and hence same stroke weight, as the cmr10 body text
TICK_FONT_SIZE = 9
LEGEND_FONT_SIZE = 9
LINE_WIDTH = 1.3
MARKER_SIZE = 3.0
AXIS_LINE_WIDTH = 0.6
BAND_ALPHA = 0.16
QMC2_DASH = (0, (4.5, 1.8))
X_PAD_DECADES = 0.06  # keeps the end markers at T=10^5 and T=10^10 unclipped

X_LABEL = r"Normalized query horizon $T$ (log scale)"
Y_LABEL = "Sample mean of $R(T)$\n(log scale)"

# Keep the paper's framing unless a different trial sample needs more room.
QMAB_YLIM = (2.5, 650.0)
QSLB_YLIM = (3.0e2, 6.0e5)


def read_csv(path, run_id=None):
    checked_artifact(path, run_id)
    return _read_csv(path)


def _legend(ax, color_handles, style_handles):
    """Single-column legend to the right of the axes: instance colors, then line styles."""
    return ax.legend(
        handles=list(color_handles) + list(style_handles),
        loc="upper left",
        bbox_to_anchor=LEGEND_ANCHOR,
        bbox_transform=ax.transAxes,
        ncol=1,
        frameon=False,
        fontsize=LEGEND_FONT_SIZE,
        handlelength=1.7,
        labelspacing=0.45,
        borderpad=0.0,
        borderaxespad=0.0,
        handletextpad=0.45,
    )


def _check_layout(fig, ax, legend):
    """Reject layouts whose labels or legend leave the canvas or overlap the axes."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    canvas = fig.bbox
    legend_box = legend.get_window_extent(renderer)
    for name, box in (
        ("x-axis labels", ax.xaxis.get_tightbbox(renderer)),
        ("y-axis labels", ax.yaxis.get_tightbbox(renderer)),
        ("legend", legend_box),
    ):
        if (
            box.x0 < canvas.x0 - 0.5
            or box.y0 < canvas.y0 - 0.5
            or box.x1 > canvas.x1 + 0.5
            or box.y1 > canvas.y1 + 0.5
        ):
            raise ValueError(f"{name} extend beyond the figure canvas")
    if legend_box.x0 < ax.get_window_extent(renderer).x1:
        raise ValueError("legend overlaps the plotting area")
    for axis in (ax.xaxis, ax.yaxis):
        boxes = sorted(
            (
                t.get_window_extent(renderer)
                for t in axis.get_ticklabels()
                if t.get_visible() and t.get_text()
            ),
            key=lambda b: (b.x0, b.y0),
        )
        for a, b in zip(boxes, boxes[1:]):
            if a.overlaps(b):
                raise ValueError("tick labels overlap")


def _fit_limits(ylim, low, high):
    """Extend only the sides that would clip a confidence band on the log scale."""
    return (low / 1.1 if low < ylim[0] else ylim[0], high * 1.1 if high > ylim[1] else ylim[1])


def _draw_regret(stem, summary, group_key, groups, group_label, ylim):
    rows = [r for r in summary if r["kernel"] == C.PRIMARY_KERNEL]
    color_handles = []
    plot_specs = []
    for i, grp in enumerate(groups, start=1):
        sub = sorted(
            (r for r in rows if float(r[group_key]) == float(grp)), key=lambda r: int(r["horizon"])
        )
        horizons = [int(r["horizon"]) for r in sub]
        if horizons != list(C.HORIZONS):
            raise ValueError(f"missing horizons for {group_key}={grp}: {horizons}")
        T = np.array(horizons, dtype=float)
        col = S.palette_comp[i]
        for m, ls in (("KO", "-"), ("QMC2", QMC2_DASH)):
            mean = np.array([float(r[f"mean_regret_{m}"]) for r in sub])
            lo = np.array([float(r[f"ci_lo_{m}"]) for r in sub])
            hi = np.array([float(r[f"ci_hi_{m}"]) for r in sub])
            if (
                np.any(~np.isfinite(mean))
                or np.any(~np.isfinite(lo))
                or np.any(~np.isfinite(hi))
                or np.any(lo <= 0)
                or np.any(lo > mean)
                or np.any(mean > hi)
            ):
                raise ValueError(f"invalid bootstrap mean interval for the log axis ({m}, {grp})")
            ylim = _fit_limits(ylim, lo.min(), hi.max())
            plot_specs.append((T, mean, lo, hi, col, ls))
        color_handles.append(
            Line2D([0], [0], color=col, linewidth=LINE_WIDTH, label=group_label(grp))
        )

    fig = plt.figure(figsize=FIGURE_SIZE)
    ax = fig.add_axes(AXES_RECT)
    for T, _, lo, hi, col, _ in plot_specs:
        ax.fill_between(T, lo, hi, color=col, alpha=BAND_ALPHA, linewidth=0, zorder=1)
    for T, mean, _, _, col, ls in plot_specs:
        ax.plot(
            T,
            mean,
            color=col,
            linestyle=ls,
            marker="o",
            markersize=MARKER_SIZE,
            linewidth=LINE_WIDTH,
            alpha=0.95,
            zorder=3,
        )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(min(C.HORIZONS) * 10**-X_PAD_DECADES, max(C.HORIZONS) * 10**X_PAD_DECADES)
    ax.set_ylim(*ylim)
    ax.set_xticks(C.HORIZONS)  # label every evaluated horizon, 10^5 through 10^10
    ax.set_xlabel(X_LABEL, fontsize=LABEL_FONT_SIZE)
    ax.set_ylabel(Y_LABEL, fontsize=LABEL_FONT_SIZE, labelpad=3.0)
    ax.tick_params(
        axis="both",
        which="major",
        labelsize=TICK_FONT_SIZE,
        width=AXIS_LINE_WIDTH,
        length=3.0,
        pad=2.0,
    )
    ax.tick_params(axis="both", which="minor", width=0.5, length=1.8)
    for spine in ax.spines.values():
        spine.set_linewidth(AXIS_LINE_WIDTH)
    ax.grid(True, linewidth=0.5, **S.GRID_KW)

    style_handles = [
        Line2D([0], [0], color="k", linestyle="-", linewidth=LINE_WIDTH, label="KO"),
        Line2D([0], [0], color="k", linestyle=QMC2_DASH, linewidth=LINE_WIDTH, label=r"QMC$_2$"),
        Patch(facecolor="0.45", alpha=0.3, edgecolor="none", label=r"95% CI"),
    ]
    legend = _legend(ax, color_handles, style_handles)
    _check_layout(fig, ax, legend)
    S.save_figure(fig, stem, tight=False)


def draw_qmab(summary, directory):
    """QMAB: sample mean regret for the KO and QMC2 query budgets."""
    labels = {
        1e-4: r"$\Delta=10^{-4}$",
        3e-4: r"$\Delta=3\times10^{-4}$",
        1e-3: r"$\Delta=10^{-3}$",
    }
    _draw_regret(
        directory / FIGURE_STEMS[0], summary, "gap", C.QMAB_GAPS, lambda g: labels[g], QMAB_YLIM
    )


def draw_qslb(summary, directory):
    """QSLB: sample mean regret for the KO and QMC2 query budgets."""
    _draw_regret(
        directory / FIGURE_STEMS[1], summary, "d", C.QSLB_DIMS, lambda d: rf"$d={d}$", QSLB_YLIM
    )


def figure_qmab_regret(run_id=None):
    draw_qmab(read_csv(C.DATA_DIR / "fig_b_summary.csv", run_id), C.FIG_DIR)


def figure_qslb_regret(run_id=None):
    draw_qslb(read_csv(C.DATA_DIR / "fig_c_summary.csv", run_id), C.FIG_DIR)


def make_all(run_id=None):
    figure_qmab_regret(run_id)
    figure_qslb_regret(run_id)


if __name__ == "__main__":
    # A standalone redraw must also update the output hashes.
    from refresh_figures import main

    main()
