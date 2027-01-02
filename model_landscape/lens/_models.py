"""Cross-framework model introspection.

The Lens panels work primarily against sklearn-compatible estimators
(``predict_proba`` / ``decision_function`` / ``predict``), but the two big
gradient-boosting libraries — XGBoost and LightGBM — also expose a
*low-level* ``Booster`` API (``xgb.train(...)`` / ``lgb.train(...)``) that
doesn't conform to that contract. This module detects those Booster
instances and translates their predictions into the shape the panels
expect, so a Booster can be passed straight to ``roc_auc(booster, X, y)``
just like an ``XGBClassifier``.

For any model outside this list, callers should drop down to the
``.from_scores`` / ``.from_predictions`` / ``.from_values`` entry points
on the panel quick functions and pass pre-computed outputs.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Sequence
from typing import Any

import numpy as np


def _xgboost_booster_module() -> Any:
    """Return the loaded xgboost module if present in sys.modules, else None."""
    return sys.modules.get("xgboost")


def _lightgbm_booster_module() -> Any:
    """Return the loaded lightgbm module if present in sys.modules, else None."""
    return sys.modules.get("lightgbm")


def is_xgboost_booster(model: Any) -> bool:
    xgb = _xgboost_booster_module()
    return xgb is not None and hasattr(xgb, "Booster") and isinstance(model, xgb.Booster)


def is_lightgbm_booster(model: Any) -> bool:
    lgb = _lightgbm_booster_module()
    return lgb is not None and hasattr(lgb, "Booster") and isinstance(model, lgb.Booster)


def is_booster(model: Any) -> bool:
    """True if `model` is a low-level Booster from xgboost or lightgbm."""
    return is_xgboost_booster(model) or is_lightgbm_booster(model)


def _has_categorical_columns(X: Any) -> bool:
    dtypes = getattr(X, "dtypes", None)
    if dtypes is None:
        return False
    try:
        return any(getattr(dt, "name", "") == "category" for dt in dtypes)
    except TypeError:
        return False


def _xgboost_objective(model: Any) -> str:
    if is_xgboost_booster(model) and hasattr(model, "save_config"):
        try:
            config = json.loads(model.save_config())
            return str(config.get("learner", {}).get("objective", {}).get("name", ""))
        except Exception:
            return ""
    return ""


def is_hard_label_booster(model: Any) -> bool:
    """True if ``model`` is a Booster whose default ``predict`` outputs hard class labels."""
    return _xgboost_objective(model) in {"binary:hinge", "multi:softmax"}


def _is_raw_margin_booster(model: Any, raw: np.ndarray) -> bool:
    if _xgboost_objective(model) == "binary:logitraw":
        return True
    finite = raw[np.isfinite(raw)]
    return bool(finite.size > 0 and (np.min(finite) < 0.0 or np.max(finite) > 1.0))


def booster_predict_raw(model: Any, X: Any) -> np.ndarray:
    """Call ``predict`` on a Booster, wrapping ``X`` in a DMatrix for XGBoost.

    Returns the raw output of ``booster.predict`` — shape ``(n,)`` for binary
    classification with the standard objectives (``binary:logistic``,
    LightGBM ``binary``), or ``(n, k)`` for multi-class
    (``multi:softprob`` / LightGBM ``multiclass``).
    """
    if is_xgboost_booster(model):
        xgb = _xgboost_booster_module()
        if isinstance(X, xgb.DMatrix):
            dmat = X
        elif _has_categorical_columns(X):
            dmat = xgb.DMatrix(X, enable_categorical=True)
        else:
            dmat = xgb.DMatrix(X)
        return np.asarray(model.predict(dmat))
    if is_lightgbm_booster(model):
        return np.asarray(model.predict(X))
    raise TypeError(f"not a supported Booster: {type(model).__name__}")


def booster_class_scores(model: Any, X: Any) -> np.ndarray:
    """Booster output as per-class scores, shape ``(n, k)``.

    Binary output of shape ``(n,)`` or ``(n, 1)`` is expanded to ``(n, 2)``
    with columns ``[1 - p, p]`` for probabilities or ``[-m, m]`` for raw
    margins so downstream code can treat binary and multi-class uniformly.
    """
    objective = _xgboost_objective(model)
    if objective == "multi:softmax":
        raise ValueError(
            "XGBoost Booster with objective='multi:softmax' outputs class indices rather than "
            "class scores. Train with objective='multi:softprob' for score-based panels, or "
            "pass predicted labels to <panel>.from_predictions(y_true, y_pred)."
        )
    if objective == "binary:hinge":
        raise ValueError(
            "XGBoost Booster with objective='binary:hinge' outputs hard class labels (0/1) "
            "rather than continuous scores or calibrated probabilities. Train with "
            "objective='binary:logistic' or 'binary:logitraw' for score-based panels, compute "
            "raw margins with predict(..., output_margin=True) and call "
            "<panel>.from_scores(y_true, y_score), or use label-based panels such as "
            "confusion_matrix or classification_report."
        )
    raw = booster_predict_raw(model, X)
    if raw.ndim == 2 and raw.shape[1] == 1:
        raw = raw[:, 0]
    if raw.ndim == 1:
        if _is_raw_margin_booster(model, raw):
            return np.column_stack([-raw, raw])
        return np.column_stack([1.0 - raw, raw])
    return raw


def booster_predict_labels(model: Any, X: Any, classes: Sequence[Any]) -> np.ndarray:
    """Map hard class indices from a Booster's ``predict`` output through ``classes``."""
    if len(classes) == 0:
        raise ValueError("classes must be a non-empty sequence.")
    raw = booster_predict_raw(model, X)
    if raw.ndim == 2 and raw.shape[1] == 1:
        raw = raw[:, 0]
    if raw.ndim != 1:
        raise ValueError(
            f"Expected 1-D hard class index predictions from Booster, got shape {raw.shape}."
        )
    if raw.size == 0:
        return np.asarray([], dtype=np.asarray(classes).dtype)
    arr = np.asarray(raw, dtype=float)
    if not np.all(np.isfinite(arr)):
        raise ValueError("Booster predicted non-finite class indices.")
    rounded = np.rint(arr)
    if not np.allclose(arr, rounded, rtol=0.0, atol=1e-6):
        raise ValueError(
            "Expected integer-valued class indices from hard-label Booster predictions."
        )
    n_classes = len(classes)
    if np.any((rounded < 0.0) | (rounded >= n_classes)):
        raise ValueError(
            f"Booster predicted class indices outside [0, {n_classes - 1}]: "
            f"min={float(np.min(rounded)):g}, max={float(np.max(rounded)):g}."
        )
    indices = rounded.astype(int)
    return np.asarray([classes[int(i)] for i in indices])
