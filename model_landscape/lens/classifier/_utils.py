"""Shared helpers for classifier panels."""

from __future__ import annotations

from typing import Any

import numpy as np

from model_landscape.lens._models import (
    booster_class_scores,
    booster_predict_labels,
    is_booster,
    is_hard_label_booster,
)


def squeeze_1d(values: Any) -> np.ndarray:
    """Convert a 1-D or single-column ``(n, 1)`` array-like to a 1-D numpy array."""
    arr = np.asarray(values)
    if arr.ndim == 2 and arr.shape[1] == 1:
        return arr[:, 0]
    return arr


def extract_binary_scores(scores: Any, *, pos_idx: int = 1) -> np.ndarray:
    """Extract 1-D positive-class scores from 1-D, ``(n, 1)``, or ``(n, 2)`` arrays."""
    arr = np.asarray(scores, dtype=float)
    if arr.ndim == 1:
        return arr
    if arr.ndim == 2:
        if arr.shape[1] == 1:
            return arr[:, 0]
        if arr.shape[1] == 2:
            return arr[:, pos_idx]
        raise ValueError(f"Expected binary scores with 1 or 2 columns, got shape {arr.shape}")
    raise ValueError(f"Expected 1-D or 2-D score array, got shape {arr.shape}")


def infer_classes_from_scores(y_true: Any, y_score: np.ndarray) -> list[Any]:
    """Infer class labels from ``y_true`` and score array shape when ``classes`` is omitted."""
    unique_y = sorted(set(np.asarray(y_true).ravel().tolist()))
    if y_score.ndim == 1 or (y_score.ndim == 2 and y_score.shape[1] == 1):
        return unique_y
    if y_score.ndim == 2 and len(unique_y) == y_score.shape[1]:
        return unique_y
    if y_score.ndim == 2:
        return list(range(y_score.shape[1]))
    return unique_y


def binary_indicator(y_true: Any, pos_label: Any) -> np.ndarray:
    """Return a 1-D binary ``{0, 1}`` array comparing each element of ``y_true`` to ``pos_label``."""
    arr = np.asarray(y_true)
    if arr.ndim == 2 and arr.shape[1] == 1:
        arr = arr[:, 0]
    values = arr.tolist()
    return np.fromiter((v == pos_label for v in values), dtype=int, count=len(values))


def predict_scores(model: Any, X: Any) -> np.ndarray:
    """Return per-class scores from a fitted classifier.

    Accepted shapes (in priority order):

    1. sklearn-style ``predict_proba`` → returns its output directly.
    2. sklearn-style ``decision_function`` → for binary problems with 1-D
       or ``(n, 1)`` output, returns ``(n, 2)`` with columns ``[-score, score]``
       so binary and multi-class callers can share code.
    3. ``xgboost.Booster`` (from ``xgb.train``) → wraps ``X`` in
       :class:`xgboost.DMatrix`, calls ``predict``, reshapes binary
       output to ``(n, 2)``.
    4. ``lightgbm.Booster`` (from ``lgb.train``) → calls ``predict``,
       reshapes binary output to ``(n, 2)``.

    For anything else, callers should pre-compute scores and use the
    panel's ``.from_scores`` entry point.
    """
    if hasattr(model, "predict_proba"):
        return np.asarray(model.predict_proba(X))
    if hasattr(model, "decision_function"):
        dec = np.asarray(model.decision_function(X))
        if dec.ndim == 2 and dec.shape[1] == 1:
            dec = dec[:, 0]
        if dec.ndim == 1:
            return np.column_stack([-dec, dec])
        return dec
    if is_booster(model):
        return booster_class_scores(model, X)
    raise AttributeError(
        f"{type(model).__name__} has no predict_proba, decision_function, "
        "or recognized Booster API. "
        "Compute scores yourself and call <panel>.from_scores(y_true, y_score)."
    )


def predict_labels(model: Any, X: Any, classes: list[Any]) -> np.ndarray:
    """Return predicted class labels from a fitted classifier.

    For sklearn-compatible models calls ``model.predict(X)`` directly. For
    Booster instances, maps hard-label objectives (such as ``binary:hinge``
    and ``multi:softmax``) directly through ``classes``, and otherwise derives
    labels from :func:`booster_class_scores` — either comparing class-1 vs
    class-0 scores for binary (0.5 for probabilities, 0.0 for margins) or
    ``argmax`` for multi-class — and maps the resulting indices back through
    ``classes``.
    """
    if is_booster(model):
        if is_hard_label_booster(model):
            return booster_predict_labels(model, X, classes)
        scores = booster_class_scores(model, X)
        if len(classes) == 2:
            if scores.ndim == 2 and scores.shape[1] == 2:
                idx = (scores[:, 1] >= scores[:, 0]).astype(int)
            else:
                pos = extract_binary_scores(scores)
                finite = pos[np.isfinite(pos)]
                is_margin = finite.size > 0 and (np.min(finite) < 0.0 or np.max(finite) > 1.0)
                idx = (pos >= (0.0 if is_margin else 0.5)).astype(int)
        else:
            idx = np.argmax(scores, axis=1)
        return np.asarray([classes[i] for i in idx])
    if hasattr(model, "predict"):
        preds = np.asarray(model.predict(X))
        if preds.ndim == 2 and preds.shape[1] == 1:
            preds = preds[:, 0]
        return preds
    raise AttributeError(
        f"{type(model).__name__} has no predict() method. "
        "Compute predictions yourself and call <panel>.from_predictions(y_true, y_pred)."
    )


def class_labels(model: Any, y: Any) -> list[Any]:
    """Get the class label list from the model or fall back to y.

    Booster instances don't carry classes_ (they're low-level and operate
    on numeric arrays), so we derive from y in that case.
    """
    if not is_booster(model) and hasattr(model, "classes_"):
        return list(model.classes_)
    return sorted(set(squeeze_1d(y).tolist()))


def is_binary(classes: list[Any]) -> bool:
    return len(classes) == 2
