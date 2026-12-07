"""Evaluation helpers shared by the classification programs."""
from __future__ import annotations

import os
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score)


def classification_metrics(y_true: Sequence[int], y_pred: Sequence[int]) -> Dict[str, float]:
    """Accuracy plus macro / weighted precision, recall and F1."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_macro": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "precision_weighted": precision_score(y_true, y_pred, average="weighted", zero_division=0),
        "recall_weighted": recall_score(y_true, y_pred, average="weighted", zero_division=0),
        "f1_weighted": f1_score(y_true, y_pred, average="weighted", zero_division=0),
    }


def print_classification_report(y_true, y_pred, class_names: List[str]) -> str:
    report = classification_report(y_true, y_pred, target_names=class_names, digits=4, zero_division=0)
    print(report)
    return report


def get_confusion_matrix(y_true, y_pred, n_classes: int) -> np.ndarray:
    return confusion_matrix(y_true, y_pred, labels=list(range(n_classes)))


def count_parameters(model) -> int:
    """Number of trainable parameters of a PyTorch model."""
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def save_metrics(rows: List[Dict], path: str, show: bool = True) -> pd.DataFrame:
    """Save a list of metric dictionaries as CSV and return the DataFrame."""
    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    df.to_csv(path, index=False)
    print(f"[saved] {os.path.relpath(path)} ({len(df)} rows)")
    if show:
        with pd.option_context("display.max_columns", 30, "display.width", 200,
                               "display.float_format", "{:.4f}".format):
            print(df.to_string(index=False))
    return df


def format_table(df: pd.DataFrame, floatfmt: str = ".4f") -> str:
    """Markdown table (used to paste measured results into READMEs)."""
    try:
        return df.to_markdown(index=False, floatfmt=floatfmt)
    except ImportError:
        return df.to_string(index=False)
