"""ROC curve + AUC for binary and multi-class classifiers."""

from __future__ import annotations

from typing import Any

import numpy as np
import plotly.graph_objects as go
from sklearn.metrics import auc, roc_curve
from sklearn.preprocessing import label_binarize

from model_landscape.lens._plotly_theme import LENS_DIAGONAL_COLOR, lens_layout
from model_landscape.lens._quickfn import quickfn
from model_landscape.lens.classifier._utils import (
    class_labels,
    extract_binary_scores,
    infer_classes_from_scores,
    is_binary,
    predict_scores,
)


def _build(y_true: Any, y_score: np.ndarray, classes: list[Any], **layout: Any) -> tuple:
    y_true = np.asarray(y_true)
    if y_true.ndim == 2 and y_true.shape[1] == 1:
        y_true = y_true[:, 0]
    y_score = np.asarray(y_score, dtype=float)

    if len(classes) < 2:
        raise ValueError(
            f"roc_auc requires at least 2 classes (got {len(classes)}); "
            "pass classes=[neg, pos] when y_true contains only one class."
        )

    curves: list[dict] = []
    if is_binary(classes):
        scores_pos = extract_binary_scores(y_score, pos_idx=1)
        fpr, tpr, _ = roc_curve(y_true, scores_pos, pos_label=classes[1])
        curves.append(
            {
                "label": str(classes[1]),
                "fpr": fpr.tolist(),
                "tpr": tpr.tolist(),
                "auc": float(auc(fpr, tpr)),
            }
        )
    else:
        if y_score.ndim != 2 or y_score.shape[1] != len(classes):
            raise ValueError(
                f"Expected 2-D score array with {len(classes)} columns for multi-class ROC, "
                f"got shape {y_score.shape}"
            )
        y_bin = label_binarize(y_true, classes=classes)
        for i, cls in enumerate(classes):
            fpr, tpr, _ = roc_curve(y_bin[:, i], y_score[:, i])
            curves.append(
                {
                    "label": str(cls),
                    "fpr": fpr.tolist(),
                    "tpr": tpr.tolist(),
                    "auc": float(auc(fpr, tpr)),
                }
            )
        # Micro-average
        fpr_micro, tpr_micro, _ = roc_curve(y_bin.ravel(), y_score.ravel())
        curves.append(
            {
                "label": "micro-average",
                "fpr": fpr_micro.tolist(),
                "tpr": tpr_micro.tolist(),
                "auc": float(auc(fpr_micro, tpr_micro)),
            }
        )

    fig = go.Figure()
    for c in curves:
        fig.add_trace(
            go.Scatter(
                x=c["fpr"],
                y=c["tpr"],
                mode="lines",
                name=f"{c['label']} (AUC={c['auc']:.3f})",
                hovertemplate="FPR=%{x:.3f}<br>TPR=%{y:.3f}<extra></extra>",
            )
        )
    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            line=dict(color=LENS_DIAGONAL_COLOR, dash="dash"),
            name="chance",
            hoverinfo="skip",
            showlegend=False,
        )
    )
    fig.update_layout(
        **lens_layout(
            title=layout.pop("title", "ROC Curve"),
            xaxis_title="False Positive Rate",
            yaxis_title="True Positive Rate",
            **layout,
        )
    )

    per_class_aucs = [c["auc"] for c in curves if c["label"] != "micro-average"]
    finite_aucs = [a for a in per_class_aucs if np.isfinite(a)]
    macro_auc = float(np.mean(finite_aucs)) if finite_aucs else float("nan")

    data = {
        "classes": curves,
        "n_classes": len(classes),
        "macro_auc": macro_auc,
    }
    return fig, data


@quickfn(panel_type="roc_curve")
def roc_auc(
    model: Any,
    X: Any,
    y: Any,
    **layout: Any,
) -> tuple:
    """Plot ROC curve(s) and AUC for a fitted classifier.

    Args:
        model: A fitted classifier with ``predict_proba`` or ``decision_function``.
        X: Feature matrix used for scoring.
        y: True labels.
        **layout: Forwarded to :func:`lens_layout` (e.g. ``title``).
    """
    classes = class_labels(model, y)
    scores = predict_scores(model, X)
    return _build(y, scores, classes, **layout)


@quickfn(panel_type="roc_curve")
def _from_scores(
    y_true: Any,
    y_score: Any,
    *,
    classes: list[Any] | None = None,
    **layout: Any,
) -> tuple:
    """ROC from pre-computed scores. Pass per-class probabilities/scores."""
    y_score_arr = np.asarray(y_score, dtype=float)
    if classes is None:
        classes = infer_classes_from_scores(y_true, y_score_arr)
    return _build(y_true, y_score_arr, classes, **layout)


roc_auc.from_scores = _from_scores
