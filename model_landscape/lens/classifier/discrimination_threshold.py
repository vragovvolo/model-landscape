"""Discrimination threshold — precision/recall/F1/queue-rate over thresholds (binary only)."""

from __future__ import annotations

from typing import Any

import numpy as np
import plotly.graph_objects as go

from model_landscape.lens._plotly_theme import lens_layout
from model_landscape.lens._quickfn import quickfn
from model_landscape.lens.classifier._utils import (
    binary_indicator,
    class_labels,
    extract_binary_scores,
    is_binary,
    predict_scores,
)


def _candidate_thresholds(scores_pos: np.ndarray, n_thresholds: int) -> np.ndarray:
    if n_thresholds < 1:
        raise ValueError(f"n_thresholds must be >= 1, got {n_thresholds}")
    if scores_pos.size == 0:
        raise ValueError("y_score must be non-empty")
    if not np.all(np.isfinite(scores_pos)):
        raise ValueError("y_score must contain only finite values")

    lo = float(np.min(scores_pos))
    hi = float(np.max(scores_pos))
    if lo >= 0.0 and hi <= 1.0:
        return np.linspace(0.0, 1.0, n_thresholds + 1)

    unique_scores = np.unique(scores_pos)
    if unique_scores.size <= n_thresholds + 1:
        return unique_scores
    return np.unique(np.quantile(scores_pos, np.linspace(0.0, 1.0, n_thresholds + 1)))


def _sweep(
    y_true: np.ndarray, scores_pos: np.ndarray, pos_label: Any, n_thresholds: int
) -> list[dict]:
    thresholds = _candidate_thresholds(scores_pos, n_thresholds)
    rows = []
    y_pos = binary_indicator(y_true, pos_label)
    for t in thresholds:
        y_pred = (scores_pos >= t).astype(int)
        tp = int(((y_pred == 1) & (y_pos == 1)).sum())
        fp = int(((y_pred == 1) & (y_pos == 0)).sum())
        fn = int(((y_pred == 0) & (y_pos == 1)).sum())
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        queue_rate = float(y_pred.mean())
        rows.append(
            {
                "threshold": float(t),
                "precision": float(precision),
                "recall": float(recall),
                "f1": float(f1),
                "queue_rate": queue_rate,
            }
        )
    return rows


def _build(
    y_true: Any,
    scores_pos: np.ndarray,
    pos_label: Any,
    *,
    n_thresholds: int,
    **layout: Any,
) -> tuple:
    y_true_arr = np.asarray(y_true)
    if y_true_arr.ndim == 2 and y_true_arr.shape[1] == 1:
        y_true_arr = y_true_arr[:, 0]
    scores_1d = np.asarray(scores_pos, dtype=float)
    if y_true_arr.shape[0] != scores_1d.shape[0]:
        raise ValueError(
            f"y_true and y_score length mismatch: {y_true_arr.shape[0]} vs {scores_1d.shape[0]}"
        )
    rows = _sweep(y_true_arr, scores_1d, pos_label, n_thresholds)
    thresholds = [r["threshold"] for r in rows]
    f1_values = [r["f1"] for r in rows]
    best_idx = int(np.argmax(f1_values))
    best_threshold = thresholds[best_idx]

    fig = go.Figure()
    for metric in ("precision", "recall", "f1", "queue_rate"):
        fig.add_trace(
            go.Scatter(
                x=thresholds,
                y=[r[metric] for r in rows],
                mode="lines",
                name=metric,
                hovertemplate=f"threshold=%{{x:.2f}}<br>{metric}=%{{y:.3f}}<extra></extra>",
            )
        )
    fig.add_vline(
        x=best_threshold,
        line=dict(dash="dash"),
        annotation_text=f"best F1 @ {best_threshold:.2f}",
        annotation_position="top right",
    )
    fig.update_layout(
        **lens_layout(
            title=layout.pop("title", "Discrimination Threshold"),
            xaxis_title="Decision Threshold",
            yaxis_title="Score",
            **layout,
        )
    )

    data = {
        "thresholds": rows,
        "best_threshold": best_threshold,
        "best_f1": f1_values[best_idx],
    }
    return fig, data


@quickfn(panel_type="discrimination_threshold")
def discrimination_threshold(
    model: Any,
    X: Any,
    y: Any,
    *,
    n_thresholds: int = 50,
    **layout: Any,
) -> tuple:
    """Sweep decision thresholds and plot precision/recall/F1/queue-rate.

    Binary classifiers only.
    """
    classes = class_labels(model, y)
    if not is_binary(classes):
        raise ValueError(
            "discrimination_threshold supports binary classifiers only "
            f"(got {len(classes)} classes)"
        )
    scores = predict_scores(model, X)
    scores_pos = extract_binary_scores(scores, pos_idx=1)
    return _build(y, scores_pos, classes[1], n_thresholds=n_thresholds, **layout)


@quickfn(panel_type="discrimination_threshold")
def _from_scores(
    y_true: Any,
    y_score: Any,
    *,
    pos_label: Any = None,
    n_thresholds: int = 50,
    **layout: Any,
) -> tuple:
    """Discrimination threshold sweep from pre-computed positive-class scores."""
    y_true_arr = np.asarray(y_true)
    if y_true_arr.ndim == 2 and y_true_arr.shape[1] == 1:
        y_true_arr = y_true_arr[:, 0]
    unique_labels = sorted(set(y_true_arr.tolist()))
    if len(unique_labels) > 2:
        raise ValueError(
            "discrimination_threshold supports binary classifiers only "
            f"(got {len(unique_labels)} classes)"
        )

    resolved_pos_label = pos_label
    if resolved_pos_label is None:
        if len(unique_labels) < 2:
            raise ValueError(
                "discrimination_threshold.from_scores requires at least 2 classes in y_true "
                "when pos_label is None; pass pos_label explicitly."
            )
        resolved_pos_label = unique_labels[1]

    y_score_arr = np.asarray(y_score, dtype=float)
    pos_idx = 1
    if (
        y_score_arr.ndim == 2
        and y_score_arr.shape[1] == 2
        and len(unique_labels) == 2
        and resolved_pos_label == unique_labels[0]
    ):
        pos_idx = 0
    scores_pos = extract_binary_scores(y_score_arr, pos_idx=pos_idx)
    return _build(y_true_arr, scores_pos, resolved_pos_label, n_thresholds=n_thresholds, **layout)


discrimination_threshold.from_scores = _from_scores
