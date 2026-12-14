"""Shared fonts, colors and figure export settings."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


palette_comp = {
    1: "#1f77b4",
    2: "#ff7f0e",
    3: "#2ca02c",
    4: "#9467bd",
    5: "#7f7f0f",
}
PLOT_RC = {
    "font.family": "serif",
    "font.serif": ["Times New Roman", "CMU Serif", "DejaVu Serif"],
    "axes.titlesize": 16,
    "axes.labelsize": 14,
    "xtick.labelsize": 13,
    "ytick.labelsize": 13,
    "legend.fontsize": 12,
    "figure.dpi": 300,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": False,
}

PANEL_SIZE = (6, 5)
TITLE_FS = 16
LABEL_FS = 14
TICK_FS = 12
LEGEND_FS = 12
LEGEND_TITLE_FS = 14
BAND_ALPHA = 0.2
GRID_KW = dict(axis="y", linestyle="--", alpha=0.7)


def apply_style() -> None:
    plt.rcParams.update(PLOT_RC)
    plt.style.use("seaborn-v0_8-paper")
    # Computer Modern, matching the LaTeX body text of the paper. The cmr10 font ships
    # with Matplotlib, so the output does not depend on installed fonts or on LaTeX.
    plt.rcParams["font.family"] = "serif"
    plt.rcParams["font.serif"] = ["cmr10"]
    plt.rcParams["mathtext.fontset"] = "cm"
    plt.rcParams["axes.formatter.use_mathtext"] = True
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["ps.fonttype"] = 42
    plt.rcParams["savefig.dpi"] = 300


def style_axes(ax, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_title(title, fontsize=TITLE_FS)
    ax.set_xlabel(xlabel, fontsize=LABEL_FS)
    ax.set_ylabel(ylabel, fontsize=LABEL_FS)
    ax.tick_params(labelsize=TICK_FS)
    ax.grid(True, **GRID_KW)


def legend(ax, handles=None, title=None, loc="upper left", bbox=(0.07, 0.98), fontsize=LEGEND_FS):
    kw = dict(frameon=False, loc=loc, fontsize=fontsize)
    if bbox is not None:
        kw.update(bbox_to_anchor=bbox, bbox_transform=ax.transAxes)
    if title is not None:
        kw.update(title=title, title_fontsize=LEGEND_TITLE_FS)
    return ax.legend(handles=handles, **kw) if handles is not None else ax.legend(**kw)


def save_figure(fig, stem: Path, *, tight: bool = True) -> None:
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    bbox_inches = "tight" if tight else None
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches=bbox_inches)
    fig.savefig(stem.with_suffix(".png"), bbox_inches=bbox_inches, dpi=300)
    plt.close(fig)
