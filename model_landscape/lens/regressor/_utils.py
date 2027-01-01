"""Shared helpers for regressor panels."""

from __future__ import annotations

from typing import Any

import numpy as np

from model_landscape.lens._models import booster_predict_raw, is_booster


def as_1d_float(values: Any, name: str) -> np.ndarray:
    """Validate and coerce a 1-D or single-column ``(n, 1)`` array to 1-D float."""
    arr = np.asarray(values, dtype=float)
    if arr.ndim == 2 and arr.shape[1] == 1:
        return arr[:, 0]
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1-D or shape (n, 1), got shape {arr.shape}")
    return arr


def predict_values(model: Any, X: Any) -> np.ndarray:
    """Return numeric predictions from a fitted regressor.

    Handles sklearn-compatible ``model.predict(X)`` plus low-level
    ``xgboost.Booster`` (wraps ``X`` in :class:`xgboost.DMatrix`
    automatically) and ``lightgbm.Booster`` (passes ``X`` directly).
    """
    if is_booster(model):
        return as_1d_float(booster_predict_raw(model, X), "y_pred")
    if hasattr(model, "predict"):
        return as_1d_float(model.predict(X), "y_pred")
    raise AttributeError(
        f"{type(model).__name__} has no predict() method. "
        "Compute predictions yourself and call <panel>.from_predictions(y_true, y_pred)."
    )
