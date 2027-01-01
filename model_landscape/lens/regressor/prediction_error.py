"""Prediction error: y_true vs y_pred scatter with identity + best-fit lines."""

from __future__ import annotations

from typing import Any

import numpy as np
import plotly.graph_objects as go
from sklearn.metrics import r2_score

from model_landscape.lens._plotly_theme import LENS_DIAGONAL_COLOR, lens_layout
from model_landscape.lens._quickfn import quickfn
from model_landscape.lens.regressor._utils import as_1d_float, predict_values


def _build(y_true: Any, y_pred: Any, **layout: Any) -> tuple:
    y_true_1d = as_1d_float(y_true, "y_true")
    y_pred_1d = as_1d_float(y_pred, "y_pred")
    if y_true_1d.shape != y_pred_1d.shape:
        raise ValueError(
            f"y_true and y_pred length mismatch: {y_true_1d.shape[0]} vs {y_pred_1d.shape[0]}"
        )
    if y_true_1d.size == 0:
        raise ValueError("y_true and y_pred must be non-empty")
    r2 = float(r2_score(y_true_1d, y_pred_1d))

    lo = float(min(y_true_1d.min(), y_pred_1d.min()))
    hi = float(max(y_true_1d.max(), y_pred_1d.max()))

    # Best-fit line via least squares (guard constant y_true)
    if float(np.ptp(y_true_1d)) == 0.0:
        slope, intercept = 0.0, float(np.mean(y_pred_1d))
    else:
        slope, intercept = (float(v) for v in np.polyfit(y_true_1d, y_pred_1d, 1))
    line_x = np.array([lo, hi])
    line_y = slope * line_x + intercept

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=y_true_1d,
            y=y_pred_1d,
            mode="markers",
            name=f"predictions (R²={r2:.3f})",
            marker=dict(size=6, opacity=0.6),
            hovertemplate="y_true=%{x:.3f}<br>y_pred=%{y:.3f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=line_x,
            y=line_y,
            mode="lines",
            name=f"best fit (slope={slope:.2f})",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[lo, hi],
            y=[lo, hi],
            mode="lines",
            line=dict(color=LENS_DIAGONAL_COLOR, dash="dash"),
            name="identity",
            hoverinfo="skip",
        )
    )
    fig.update_layout(
        **lens_layout(
            title=layout.pop("title", "Prediction Error"),
            xaxis_title="y_true",
            yaxis_title="y_pred",
            **layout,
        )
    )

    data = {
        "points": [{"y_true": float(t), "y_pred": float(p)} for t, p in zip(y_true_1d, y_pred_1d)],
        "r2": r2,
        "slope": float(slope),
        "intercept": float(intercept),
    }
    return fig, data


@quickfn(panel_type="prediction_error")
def prediction_error(
    model: Any,
    X: Any,
    y: Any,
    **layout: Any,
) -> tuple:
    """Scatter of true vs predicted with identity and best-fit lines."""
    y_pred = predict_values(model, X)
    return _build(y, y_pred, **layout)


@quickfn(panel_type="prediction_error")
def _from_predictions(y_true: Any, y_pred: Any, **layout: Any) -> tuple:
    """Prediction error from pre-computed predictions."""
    return _build(y_true, y_pred, **layout)


prediction_error.from_predictions = _from_predictions
