"""Evaluation metrics, classification reports, confusion matrices and comparison plots."""
from __future__ import annotations

import os
from typing import Dict, List, Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             precision_recall_fscore_support)

from shared.visualization_utils import PALETTE, SEQ_CMAP, save_fig  # repository-wide plot style


def predict(model, ds: tf.data.Dataset):
    """Return true labels, predicted labels and class probabilities for a dataset."""
    ys, logits = [], []
    for xb, yb in ds:
        logits.append(model(xb, training=False).numpy())
        ys.append(yb.numpy())
    logits = np.concatenate(logits)
    probs = tf.nn.softmax(logits).numpy()
    return np.concatenate(ys), probs.argmax(1), probs


def compute_metrics(y_true, y_pred) -> Dict[str, float]:
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    return {"test_accuracy": accuracy_score(y_true, y_pred), "precision_macro": p,
            "recall_macro": r, "f1_macro": f}


def report_text(y_true, y_pred, class_names: Sequence[str]) -> str:
    return classification_report(y_true, y_pred, target_names=list(class_names), digits=4,
                                 zero_division=0)


def most_confused(cm: np.ndarray, class_names: Sequence[str], k: int = 3) -> List[str]:
    off = cm.copy()
    np.fill_diagonal(off, 0)
    pairs = np.dstack(np.unravel_index(np.argsort(off.ravel())[::-1], off.shape))[0][:k]
    return [f"{class_names[i]} -> {class_names[j]} ({off[i, j]})" for i, j in pairs]


# ----------------------------------------------------------------------------- plots
def plot_histories(histories: Dict[str, Dict[str, List[float]]], title: str, path: str,
                   styles: Optional[Dict[str, str]] = None, show: bool = True):
    """Two panels (accuracy, loss) for several models: one colour per model,
    solid = training, dashed = validation."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    for i, (name, h) in enumerate(histories.items()):
        c = PALETTE[i]
        ep = np.arange(1, len(h["loss"]) + 1)
        axes[0].plot(ep, h["accuracy"], color=c, label=f"{name} – train")
        axes[0].plot(ep, h["val_accuracy"], color=c, ls="--", label=f"{name} – validation")
        axes[1].plot(ep, h["loss"], color=c, label=f"{name} – train")
        axes[1].plot(ep, h["val_loss"], color=c, ls="--", label=f"{name} – validation")
    axes[0].set(title="Accuracy", xlabel="Epoch", ylabel="Accuracy")
    axes[1].set(title="Loss", xlabel="Epoch", ylabel="Cross-entropy loss")
    for ax in axes:
        ax.legend(fontsize=8.5)
    fig.suptitle(title)
    fig.tight_layout()
    return save_fig(fig, path, show)


def plot_confusion_matrices(cms: Dict[str, np.ndarray], class_names: Sequence[str], path: str,
                            show: bool = True):
    n = len(cms)
    cols = min(n, 2)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(6.4 * cols, 5.6 * rows))
    axes = np.atleast_1d(axes).ravel()
    for ax, (name, cm) in zip(axes, cms.items()):
        ax.imshow(cm, cmap=SEQ_CMAP)
        ax.grid(False)
        thr = cm.max() / 2
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=7.5,
                        color="white" if cm[i, j] > thr else "#191919")
        ax.set_xticks(range(len(class_names)), class_names, rotation=45, ha="right", fontsize=8)
        ax.set_yticks(range(len(class_names)), class_names, fontsize=8)
        ax.set(title=name, xlabel="Predicted", ylabel="True")
    for ax in axes[n:]:
        ax.axis("off")
    fig.tight_layout()
    return save_fig(fig, path, show)


def bar_panel(ax, names: Sequence[str], values: Sequence[float], title: str, fmt: str = "{:.3f}",
              ylim=None, ylabel: str = ""):
    ax.set_axisbelow(True)
    bars = ax.bar(range(len(names)), values, color=[PALETTE[i] for i in range(len(names))], width=0.65)
    for b, v in zip(bars, values):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height(), fmt.format(v), ha="center",
                va="bottom", fontsize=9)
    ax.set_xticks(range(len(names)), names, rotation=15, ha="right", fontsize=9)
    ax.set(title=title, ylabel=ylabel)
    if ylim:
        ax.set_ylim(*ylim)
    ax.grid(axis="x", visible=False)


def save_table(df: pd.DataFrame, csv_path: str, md_path: Optional[str] = None) -> None:
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    df.to_csv(csv_path, index=False)
    if md_path:
        with open(md_path, "w", encoding="utf-8") as f:
            f.write(df.to_markdown(index=False, floatfmt=".4f"))
            f.write("\n")
    print(f"[saved] {os.path.relpath(csv_path)}" + (f", {os.path.relpath(md_path)}" if md_path else ""))
