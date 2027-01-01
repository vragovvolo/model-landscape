"""SHAP-based global feature importance panel.

Computes global feature importance as the mean absolute SHAP value per feature.
The explainer is auto-selected from the model type:

* tree-based models (scikit-learn ensembles, XGBoost, LightGBM, CatBoost) use
  :class:`shap.TreeExplainer` — fast and exact;
* everything else falls back to :class:`shap.KernelExplainer`, which is
  model-agnostic but slow, so it runs against a summarized background sample
  and a bounded number of explained rows.

Produces the same ``feature_importance`` panel type as
:func:`model_landscape.lens.model_selection.feature_importances`, so the two are
interchangeable in the Lens UI.

Requires the ``[shap]`` extra::

    pip install "model-landscape[shap]"
"""

from __future__ import annotations

from typing import Any

import numpy as np

from model_landscape.lens._quickfn import quickfn
from model_landscape.lens.model_selection.feature_importances import _build

__all__ = ["shap_importance"]

# Class-name fragments that identify tree ensembles across frameworks. Module
# names are unreliable (sklearn trees live under ``sklearn.ensemble``/``.tree``),
# so we match on the estimator class name instead.
_TREE_CLASS_HINTS = (
    "RandomForest",
    "ExtraTrees",
    "GradientBoosting",
    "HistGradientBoosting",
    "DecisionTree",
    "XGB",
    "LGBM",
    "CatBoost",
    "Booster",  # native xgboost / lightgbm boosters
)


def _is_tree_model(model: Any) -> bool:
    """Best-effort detection of tree-based estimators for explainer selection."""
    if type(model).__module__.split(".")[0] in {"xgboost", "lightgbm", "catboost"}:
        return True
    name = type(model).__name__
    return any(hint in name for hint in _TREE_CLASS_HINTS)


def _resolve_names(X: Any, feature_names: list[str] | None) -> list[str]:
    if feature_names is not None:
        return list(feature_names)
    if hasattr(X, "columns"):
        return list(X.columns)
    raise ValueError("feature_names is required when X is not a pandas DataFrame")


def _subsample(X: Any, n: int, *, random_state: int = 0) -> Any:
    """Return up to ``n`` rows using reproducible random subsampling."""
    if n < 1:
        raise ValueError(f"max_samples must be >= 1, got {n}")
    total = _len(X)
    if total <= n:
        return X
    rng = np.random.default_rng(random_state)
    indices = np.sort(rng.choice(total, size=n, replace=False))
    if hasattr(X, "iloc"):
        return X.iloc[indices]
    if hasattr(X, "shape"):
        return X[indices]
    return np.asarray(X)[indices]


def _is_explanation(obj: Any) -> bool:
    """True when ``obj`` looks like a ``shap.Explanation`` (carries non-callable ``.values``)."""
    return (
        obj is not None
        and not isinstance(obj, (np.ndarray, dict, list, tuple))
        and hasattr(obj, "values")
        and not callable(obj.values)
    )


def _unwrap_shap_values(shap_values: Any) -> Any:
    if isinstance(shap_values, list):
        return [_unwrap_shap_values(v) for v in shap_values]
    if _is_explanation(shap_values):
        return shap_values.values
    return shap_values


def _mean_abs_shap(shap_values: Any) -> np.ndarray:
    """Reduce SHAP output of any shape to one mean-|value| per feature.

    Handles ``shap.Explanation`` objects as well as the standard array shapes:

    * a list of ``(n_samples, n_features)`` arrays (one per class),
    * a single ``(n_samples, n_features)`` or 1-D ``(n_features,)`` array,
    * a ``(n_samples, n_features, n_classes)`` array (newer multi-class trees).
    """
    unwrapped = _unwrap_shap_values(shap_values)
    if isinstance(unwrapped, list):
        stacked = np.stack([np.abs(np.asarray(v, dtype=float)) for v in unwrapped], axis=0)
        if stacked.ndim == 2:
            return stacked.mean(axis=0)
        return stacked.mean(axis=(0, 1))
    arr = np.abs(np.asarray(unwrapped, dtype=float))
    if arr.ndim == 1:
        return arr
    if arr.ndim == 3:
        return arr.mean(axis=(0, 2))
    return arr.mean(axis=0)


@quickfn(panel_type="feature_importance")
def shap_importance(
    model: Any,
    X: Any,
    *,
    feature_names: list[str] | None = None,
    explainer: str | None = None,
    max_samples: int = 100,
    background_samples: int = 100,
    nsamples: int | str = "auto",
    random_state: int = 0,
    top_n: int | None = None,
    **layout: Any,
) -> tuple:
    """Global feature importance from SHAP values for a fitted model.

    Args:
        model: Fitted estimator.
        X: Feature matrix to explain. A pandas DataFrame supplies feature names
            automatically; otherwise pass ``feature_names``.
        feature_names: Column names (required when ``X`` is not a DataFrame).
        explainer: Force ``"tree"`` or ``"kernel"``. Defaults to auto-detection
            (tree models -> :class:`shap.TreeExplainer`, else
            :class:`shap.KernelExplainer`).
        max_samples: Upper bound on rows explained. When ``X`` exceeds
            ``max_samples``, rows are selected via reproducible random
            subsampling seeded by ``random_state``.
        background_samples: Rows sampled as the KernelExplainer background
            (ignored for the tree explainer).
        nsamples: KernelExplainer coalition budget per row (its "number of
            trials"); ``"auto"`` uses ``2 * n_features + 2048``.
        random_state: Seed for reproducible subsampling.
        top_n: Keep only the top-N features by importance.
        **layout: Forwarded to :func:`lens_layout` (e.g. ``title``).
    """
    import shap

    names = _resolve_names(X, feature_names)
    X_explain = _subsample(X, max_samples, random_state=random_state)

    kind = explainer or ("tree" if _is_tree_model(model) else "kernel")
    if kind == "tree":
        expl = shap.TreeExplainer(model)
        shap_values = expl.shap_values(X_explain)
    elif kind == "kernel":
        predict = getattr(model, "predict_proba", None) or model.predict
        n_bg = min(background_samples, _len(X))
        background = shap.sample(X, n_bg, random_state=random_state)
        expl = shap.KernelExplainer(predict, background)
        shap_values = expl.shap_values(X_explain, nsamples=nsamples, silent=True)
    else:
        raise ValueError(f"explainer must be 'tree', 'kernel', or None; got {explainer!r}")

    importances = _mean_abs_shap(shap_values)
    if len(importances) != len(names):
        raise ValueError(f"got {len(importances)} SHAP importances but {len(names)} feature names")
    return _build(names, importances, top_n=top_n, **layout)


def _len(X: Any) -> int:
    if hasattr(X, "shape"):
        return int(X.shape[0])
    return len(X)


@quickfn(panel_type="feature_importance")
def _from_shap_values(
    feature_names: list[str] | Any | None,
    shap_values: Any = None,
    *,
    top_n: int | None = None,
    **layout: Any,
) -> tuple:
    """Feature importance from pre-computed SHAP values or a ``shap.Explanation``.

    Accepts either ``(feature_names, shap_values)`` or a single
    ``shap.Explanation`` object carrying ``.values`` and ``.feature_names``.
    ``shap_values`` may be an Explanation, a single array, a per-class list,
    or a 3-D ``(samples, features, classes)`` array; it is reduced to
    mean-|value| per feature.
    """
    if shap_values is None and _is_explanation(feature_names):
        shap_values = feature_names
        feature_names = getattr(shap_values, "feature_names", None)
    elif feature_names is None and _is_explanation(shap_values):
        feature_names = getattr(shap_values, "feature_names", None)

    if shap_values is None:
        raise ValueError("shap_values is required")
    if feature_names is None:
        raise ValueError("feature_names is required when shap_values does not carry feature_names")

    importances = _mean_abs_shap(shap_values)
    names = list(feature_names)
    if len(importances) != len(names):
        raise ValueError(f"got {len(importances)} SHAP importances but {len(names)} feature names")
    return _build(names, importances, top_n=top_n, **layout)


shap_importance.from_shap_values = _from_shap_values
