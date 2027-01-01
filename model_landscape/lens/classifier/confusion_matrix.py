"""Confusion matrix heatmap."""

from __future__ import annotations

from typing import Any

import plotly.graph_objects as go
from sklearn.metrics import confusion_matrix as sk_confusion_matrix

from model_landscape.lens._models import is_booster
from model_landscape.lens._plotly_theme import lens_layout
from model_landscape.lens._quickfn import quickfn
from model_landscape.lens.classifier._utils import class_labels, predict_labels, squeeze_1d


def _build(
    y_true: Any,
    y_pred: Any,
    classes: list[Any],
    *,
    normalize: str | None = None,
    **layout: Any,
) -> tuple:
    y_true_1d = squeeze_1d(y_true)
    y_pred_1d = squeeze_1d(y_pred)
    cm = sk_confusion_matrix(y_true_1d, y_pred_1d, labels=classes, normalize=normalize)
    text_fmt = ".2f" if normalize else "d"
    text = [[format(v, text_fmt) for v in row] for row in cm]
    label_strs = [str(c) for c in classes]

    fig = go.Figure(
        data=go.Heatmap(
            z=cm,
            x=label_strs,
            y=label_strs,
            text=text,
            texttemplate="%{text}",
            colorscale="Blues",
            colorbar=dict(title="count" if not normalize else "rate"),
            hovertemplate=(
                "true=%{y}<br>predicted=%{x}<br>"
                + ("rate" if normalize else "count")
                + "=%{z}<extra></extra>"
            ),
        )
    )
    fig.update_layout(
        **lens_layout(
            title=layout.pop("title", "Confusion Matrix"),
            xaxis_title="Predicted",
            yaxis_title="True",
            **layout,
        )
    )
    fig.update_yaxes(autorange="reversed")

    data = {"matrix": cm.tolist(), "normalize": normalize}
    return fig, data


@quickfn(panel_type="confusion_matrix")
def confusion_matrix(
    model: Any,
    X: Any,
    y: Any,
    *,
    normalize: str | None = None,
    labels: list[Any] | None = None,
    **layout: Any,
) -> tuple:
    """Confusion matrix heatmap for a fitted classifier.

    Args:
        model: Fitted classifier.
        X: Feature matrix.
        y: True labels.
        normalize: Pass through to :func:`sklearn.metrics.confusion_matrix`
            (``None``, ``"true"``, ``"pred"``, or ``"all"``).
        labels: Explicit class label ordering (defaults to ``model.classes_``).
    """
    model_classes = class_labels(model, y)
    display_classes = labels if labels is not None else model_classes
    if is_booster(model) and labels is not None and len(model_classes) < len(display_classes):
        model_classes = sorted(display_classes)
    y_pred = predict_labels(model, X, model_classes)
    return _build(y, y_pred, display_classes, normalize=normalize, **layout)


@quickfn(panel_type="confusion_matrix")
def _from_predictions(
    y_true: Any,
    y_pred: Any,
    *,
    labels: list[Any] | None = None,
    normalize: str | None = None,
    **layout: Any,
) -> tuple:
    """Confusion matrix from pre-computed predictions."""
    y_true_1d = squeeze_1d(y_true)
    y_pred_1d = squeeze_1d(y_pred)
    classes = (
        labels if labels is not None else sorted(set(y_true_1d.tolist()) | set(y_pred_1d.tolist()))
    )
    return _build(y_true_1d, y_pred_1d, classes, normalize=normalize, **layout)


confusion_matrix.from_predictions = _from_predictions
