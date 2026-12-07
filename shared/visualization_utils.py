"""Shared plotting helpers so all six programs use one consistent visual style.

The categorical palette is a colour-vision-deficiency (CVD) checked 8-slot
palette, assigned in a fixed order (never cycled). Sequential data (heatmaps,
confusion matrices) uses a single blue ramp from light to dark.
"""
from __future__ import annotations

import os
from typing import Dict, Iterable, List, Optional, Sequence

import matplotlib

try:  # Inside Jupyter/IPython keep the inline backend; plain scripts use Agg.
    get_ipython  # type: ignore[name-defined]  # noqa: F821
except NameError:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

# Fixed categorical order (slot 1 .. 8).
PALETTE: List[str] = [
    "#257de0",  # blue
    "#f47230",  # orange
    "#00b894",  # aqua
    "#f2a600",  # yellow
    "#ee7fac",  # magenta
    "#008a17",  # green
    "#6a4ce2",  # violet
    "#ec4647",  # red
]
INK = "#191919"
INK_2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"

BLUE_RAMP = ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced",
             "#2370cd", "#1757ac", "#0e3d7e"]
SEQ_CMAP = LinearSegmentedColormap.from_list("seq_blue", BLUE_RAMP)
DIV_CMAP = LinearSegmentedColormap.from_list(
    "div_blue_red", ["#1757ac", "#6aabf1", "#efefef", "#f08a8a", "#c42f30"])


def set_style() -> None:
    """Apply the shared Matplotlib style (call once at the top of each program)."""
    from matplotlib import font_manager
    available = {f.name for f in font_manager.fontManager.ttflist}
    family = [f for f in ["Segoe UI", "DejaVu Sans"] if f in available] or ["sans-serif"]
    plt.rcParams.update({
        "figure.dpi": 110,
        "savefig.dpi": 160,
        "savefig.bbox": "tight",
        "font.family": family,
        "font.size": 10.5,
        "axes.titlesize": 12.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "axes.edgecolor": AXIS,
        "axes.labelcolor": INK,
        "axes.titlecolor": INK,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.prop_cycle": matplotlib.cycler(color=PALETTE),
        "xtick.color": INK_2,
        "ytick.color": INK_2,
        "legend.frameon": False,
        "legend.fontsize": 9.5,
        "lines.linewidth": 2.0,
        "lines.markersize": 5,
        "figure.titlesize": 14,
        "figure.titleweight": "bold",
    })


def color(i: int) -> str:
    """Return categorical slot i (0-based). Raises if more than 8 series are used."""
    if i >= len(PALETTE):
        raise ValueError("More than 8 categorical series: fold into 'Other' or facet.")
    return PALETTE[i]


def save_fig(fig, path: str, show: bool = True) -> str:
    """Save a figure as high-resolution PNG and optionally display it."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fig.savefig(path, facecolor="white")
    if show and _in_notebook():
        plt.show()
    else:
        plt.close(fig)
    print(f"[saved] {os.path.relpath(path)}")
    return path


def _in_notebook() -> bool:
    try:
        shell = get_ipython().__class__.__name__  # type: ignore[name-defined]  # noqa: F821
        return shell == "ZMQInteractiveShell"
    except NameError:
        return False


def plot_curves(ax, curves: Dict[str, Sequence[float]], xlabel: str, ylabel: str,
                title: str, x: Optional[Sequence[float]] = None, logy: bool = False,
                styles: Optional[Dict[str, str]] = None, colors: Optional[Dict[str, str]] = None):
    """Plot several named curves on one axis with a legend."""
    for i, (name, ys) in enumerate(curves.items()):
        xs = x if x is not None else np.arange(1, len(ys) + 1)
        ax.plot(xs, ys, label=name,
                color=(colors or {}).get(name, color(i % 8)),
                linestyle=(styles or {}).get(name, "-"))
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    if logy:
        ax.set_yscale("log")
    if len(curves) > 1:
        ax.legend()
    return ax


def plot_confusion_matrix(cm: np.ndarray, class_names: Iterable[str], title: str,
                          path: Optional[str] = None, normalize: bool = True, figsize=(7, 6)):
    """Confusion matrix heatmap (row-normalised by default) with counts annotated."""
    import seaborn as sns
    class_names = list(class_names)
    cm = np.asarray(cm)
    data = cm / cm.sum(axis=1, keepdims=True).clip(min=1) if normalize else cm
    fig, ax = plt.subplots(figsize=figsize)
    annot = np.empty_like(cm, dtype=object)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            annot[i, j] = f"{cm[i, j]}" if not normalize else f"{data[i, j]*100:.0f}%\n({cm[i, j]})"
    sns.heatmap(data, annot=annot, fmt="", cmap=SEQ_CMAP, cbar=True, ax=ax,
                xticklabels=class_names, yticklabels=class_names,
                linewidths=1.5, linecolor="white", vmin=0, vmax=1 if normalize else None,
                annot_kws={"fontsize": 8 if len(class_names) > 5 else 10})
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title(title)
    ax.grid(False)
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    plt.setp(ax.get_yticklabels(), rotation=0)
    fig.tight_layout()
    if path:
        save_fig(fig, path)
    return fig


def bar_compare(ax, names: Sequence[str], values: Sequence[float], ylabel: str, title: str,
                fmt: str = "{:.3f}", colors: Optional[Sequence[str]] = None, ylim=None):
    """Simple labelled bar chart (one series, one colour unless colors given)."""
    cols = colors or [PALETTE[0]] * len(names)
    bars = ax.bar(names, values, color=cols, width=0.6, edgecolor="white", linewidth=2)
    for b, v in zip(bars, values):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height(), fmt.format(v),
                ha="center", va="bottom", fontsize=9, color=INK)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(axis="x", visible=False)
    if ylim:
        ax.set_ylim(*ylim)
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
    return ax
