"""Training-run drift detection across MLflow experiments.

Computes feature drift (via PSI, KL, JS, KS) and prediction shift between a
reference run and the current run. Scoped to training-run drift, not
production inference monitoring.
"""

from __future__ import annotations

import json
import math
import tempfile
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import pandas as pd

from model_landscape._version import __version__
from model_landscape.analytics.drift import EPSILON, compute_categorical_distribution_metrics
from model_landscape.analytics.drift import compute_psi as _analytics_psi
from model_landscape.lens._artifacts import log_json_artifact

DRIFT_ARTIFACT_PATH = "lens/drift.json"
DRIFT_SNAPSHOT_ARTIFACT_PATH = "lens/drift_snapshot.json"
SNAPSHOT_SCHEMA_VERSION = "2"

PSI_THRESHOLDS = {"low": 0.1, "moderate": 0.25}

_QUANTILE_LEVELS: tuple[tuple[str, float], ...] = (
    ("p01", 0.01),
    ("p05", 0.05),
    ("p10", 0.10),
    ("p25", 0.25),
    ("p50", 0.50),
    ("p75", 0.75),
    ("p90", 0.90),
    ("p95", 0.95),
    ("p99", 0.99),
)
_OTHER_BUCKET = "__OTHER__"
_NULL_BUCKET = "__NULL__"

__all__ = [
    "DRIFT_ARTIFACT_PATH",
    "DRIFT_SNAPSHOT_ARTIFACT_PATH",
    "PSI_THRESHOLDS",
    "classify_drift",
    "compute_psi",
    "log_drift",
    "save_snapshot",
]


def save_snapshot(
    features: pd.DataFrame,
    predictions: pd.Series | np.ndarray | None = None,
    *,
    n_bins: int = 20,
    top_k: int = 50,
    include_raw_sample: bool = False,
    max_sample_size: int = 1000,
) -> dict[str, Any]:
    """Build and log a compact versioned distribution snapshot to the active run.

    Stores histograms, quantiles, moments, null/non-finite counts for numeric
    columns and bounded Top-K value counts for categorical columns as
    ``lens/drift_snapshot.json``. Raw records are omitted unless
    ``include_raw_sample=True`` is explicitly requested.

    Args:
        features: Feature DataFrame for the current run.
        predictions: Optional 1-D predictions array or Series.
        n_bins: Number of histogram bins for numeric features/predictions.
        top_k: Maximum distinct categories kept per categorical feature.
        include_raw_sample: If ``True``, include a bounded deterministic sample
            of finite numeric values.
        max_sample_size: Maximum sampled values per numeric column when
            ``include_raw_sample=True``.

    Returns:
        The snapshot payload that was logged.
    """
    _validate_snapshot_params(features, n_bins=n_bins, top_k=top_k, max_sample_size=max_sample_size)
    snapshot = _build_snapshot(
        features,
        predictions,
        n_bins=n_bins,
        top_k=top_k,
        include_raw_sample=include_raw_sample,
        max_sample_size=max_sample_size,
    )
    log_json_artifact(snapshot, artifact_path="lens", filename="drift_snapshot.json")
    mlflow.set_tag("lens.version", __version__)
    return snapshot


def log_drift(
    reference_run_id: str,
    features: pd.DataFrame,
    predictions: pd.Series | np.ndarray | None = None,
    reference_features: pd.DataFrame | None = None,
    reference_predictions: pd.Series | np.ndarray | None = None,
    n_bins: int = 20,
    *,
    top_k: int = 50,
    include_raw_sample: bool = False,
    max_sample_size: int = 1000,
) -> dict[str, Any]:
    """Log training-run drift relative to a reference run.

    If *reference_features* / *reference_predictions* are not provided, they
    are loaded from the reference run's ``lens/drift_snapshot.json`` artifact.

    Stores the result as ``lens/drift.json`` on the active run and a compact
    distribution snapshot as ``lens/drift_snapshot.json`` for future comparisons.
    """
    _validate_snapshot_params(features, n_bins=n_bins, top_k=top_k, max_sample_size=max_sample_size)
    if reference_features is not None and not isinstance(reference_features, pd.DataFrame):
        raise TypeError("reference_features must be a pandas DataFrame or None")

    loaded_snapshot: dict[str, Any] | None = None
    if reference_features is None:
        loaded_snapshot = _load_snapshot(reference_run_id, n_bins=n_bins)
        ref_feature_sketches = loaded_snapshot["feature_stats"]
    else:
        ref_feature_sketches = _build_feature_sketches(
            reference_features,
            n_bins=n_bins,
            top_k=top_k,
            include_raw_sample=False,
            max_sample_size=0,
        )

    cur_feature_sketches, cur_raw_numeric = _build_feature_sketches_with_raw(
        features,
        n_bins=n_bins,
        top_k=top_k,
        include_raw_sample=include_raw_sample,
        max_sample_size=max_sample_size,
    )

    feature_drift, schema_changes = _compute_feature_drift_from_sketches(
        ref_feature_sketches,
        cur_feature_sketches,
        cur_raw_numeric=cur_raw_numeric,
        n_bins=n_bins,
    )

    prediction_shift = None
    cur_pred_sketch: dict[str, Any] | None = None
    if predictions is not None:
        cur_pred_sketch, cur_pred_raw = _build_prediction_sketch_with_raw(
            predictions,
            n_bins=n_bins,
            top_k=top_k,
            include_raw_sample=include_raw_sample,
            max_sample_size=max_sample_size,
        )
        if reference_predictions is not None:
            ref_pred_sketch, _ = _build_prediction_sketch_with_raw(
                reference_predictions,
                n_bins=n_bins,
                top_k=top_k,
                include_raw_sample=False,
                max_sample_size=0,
            )
        elif loaded_snapshot is not None:
            ref_pred_sketch = loaded_snapshot.get("prediction_stats")
        else:
            try:
                ref_snapshot = _load_snapshot(reference_run_id, n_bins=n_bins)
                ref_pred_sketch = ref_snapshot.get("prediction_stats")
            except FileNotFoundError:
                ref_pred_sketch = None

        if ref_pred_sketch is not None:
            prediction_shift = _compute_prediction_shift_from_sketches(
                ref_pred_sketch,
                cur_pred_sketch,
                cur_raw=cur_pred_raw,
                n_bins=n_bins,
            )

    payload: dict[str, Any] = {
        "lens_version": __version__,
        "schema_version": "2",
        "reference_run_id": reference_run_id,
        "features": feature_drift,
        "prediction_shift": prediction_shift,
        "schema_changes": schema_changes,
    }

    snapshot: dict[str, Any] = {
        "lens_version": __version__,
        "schema_version": SNAPSHOT_SCHEMA_VERSION,
        "n_rows": int(len(features)),
        "n_bins": int(n_bins),
        "feature_stats": cur_feature_sketches,
        "prediction_stats": cur_pred_sketch,
    }

    log_json_artifact(payload, artifact_path="lens", filename="drift.json")
    log_json_artifact(snapshot, artifact_path="lens", filename="drift_snapshot.json")

    mlflow.set_tag("lens.version", __version__)
    mlflow.set_tag("lens.has_drift", "true")

    return payload


def compute_psi(reference: np.ndarray, current: np.ndarray, n_bins: int = 20) -> float:
    """Population Stability Index between two 1-D distributions."""
    ref_arr = np.asarray(reference, dtype=float).ravel()
    cur_arr = np.asarray(current, dtype=float).ravel()
    ref_finite = ref_arr[np.isfinite(ref_arr)]
    cur_finite = cur_arr[np.isfinite(cur_arr)]
    return _analytics_psi(ref_finite, cur_finite, n_bins)


def classify_drift(psi: float) -> str:
    if psi < PSI_THRESHOLDS["low"]:
        return "low"
    if psi < PSI_THRESHOLDS["moderate"]:
        return "moderate"
    return "high"


# ---------------------------------------------------------------------------
# Snapshot construction
# ---------------------------------------------------------------------------


def _validate_snapshot_params(
    features: Any,
    *,
    n_bins: int,
    top_k: int,
    max_sample_size: int,
) -> None:
    if not isinstance(features, pd.DataFrame):
        raise TypeError("features must be a pandas DataFrame")
    if n_bins < 1:
        raise ValueError(f"n_bins must be >= 1, got {n_bins}")
    if top_k < 1:
        raise ValueError(f"top_k must be >= 1, got {top_k}")
    if max_sample_size < 0:
        raise ValueError(f"max_sample_size must be >= 0, got {max_sample_size}")


def _is_numeric_series(series: pd.Series) -> bool:
    return bool(
        pd.api.types.is_numeric_dtype(series.dtype) and not pd.api.types.is_bool_dtype(series.dtype)
    )


def _to_float_array(values: Any) -> np.ndarray:
    if isinstance(values, pd.Series):
        return pd.to_numeric(values, errors="coerce").to_numpy(dtype=float, na_value=np.nan)
    try:
        return np.asarray(values, dtype=float).ravel()
    except (TypeError, ValueError):
        return pd.to_numeric(pd.Series(list(values)), errors="coerce").to_numpy(
            dtype=float, na_value=np.nan
        )


def _build_numeric_sketch(
    values: Any,
    *,
    n_bins: int,
    include_raw_sample: bool = False,
    max_sample_size: int = 1000,
) -> tuple[dict[str, Any], np.ndarray]:
    arr = _to_float_array(values)
    total_count = int(arr.size)
    null_count = int(np.isnan(arr).sum())
    non_finite_count = int(np.isinf(arr).sum())
    finite = arr[np.isfinite(arr)]
    count = int(finite.size)

    if count == 0:
        sketch: dict[str, Any] = {
            "kind": "numeric",
            "total_count": total_count,
            "count": 0,
            "null_count": null_count,
            "non_finite_count": non_finite_count,
            "mean": None,
            "std": None,
            "min": None,
            "max": None,
            "quantiles": {},
            "histogram": {"edges": [], "counts": []},
        }
        if include_raw_sample:
            sketch["sample"] = []
        return sketch, finite

    min_val = float(np.min(finite))
    max_val = float(np.max(finite))
    mean_val = float(np.mean(finite))
    std_val = float(np.std(finite))

    q_values = np.quantile(finite, [q for _, q in _QUANTILE_LEVELS])
    quantiles = {label: float(val) for (label, _), val in zip(_QUANTILE_LEVELS, q_values)}

    if min_val == max_val or not math.isfinite(max_val - min_val):
        edges = [min_val, max_val]
        counts = [count]
    else:
        bin_edges = np.histogram_bin_edges(finite, bins=n_bins).astype(float)
        if not np.all(np.isfinite(bin_edges)) or not np.all(np.diff(bin_edges) > 0):
            bin_edges = np.unique(bin_edges[np.isfinite(bin_edges)])
        if bin_edges.size < 2:
            edges = [min_val, max_val]
            counts = [count]
        else:
            hist_counts, _ = np.histogram(finite, bins=bin_edges)
            edges = [float(e) for e in bin_edges]
            counts = [int(c) for c in hist_counts]

    sketch = {
        "kind": "numeric",
        "total_count": total_count,
        "count": count,
        "null_count": null_count,
        "non_finite_count": non_finite_count,
        "mean": mean_val if math.isfinite(mean_val) else None,
        "std": std_val if math.isfinite(std_val) else None,
        "min": min_val,
        "max": max_val,
        "quantiles": quantiles,
        "histogram": {"edges": edges, "counts": counts},
    }

    if include_raw_sample:
        if max_sample_size == 0:
            sketch["sample"] = []
        elif count <= max_sample_size:
            sketch["sample"] = [float(v) for v in finite]
        else:
            rng = np.random.default_rng(0)
            indices = np.sort(rng.choice(count, size=max_sample_size, replace=False))
            sketch["sample"] = [float(v) for v in finite[indices]]

    return sketch, finite


def _build_categorical_sketch(series: pd.Series, *, top_k: int) -> dict[str, Any]:
    total_count = int(len(series))
    null_mask = series.isna()
    null_count = int(null_mask.sum())
    non_null = series[~null_mask].astype(str)
    count = int(len(non_null))

    vc = non_null.value_counts()
    items = sorted(((str(k), int(v)) for k, v in vc.items()), key=lambda kv: (-kv[1], kv[0]))
    n_unique = len(items)

    if len(items) <= top_k:
        value_counts = dict(items)
    else:
        value_counts = dict(items[:top_k])
        other_count = sum(v for _, v in items[top_k:])
        value_counts[_OTHER_BUCKET] = value_counts.get(_OTHER_BUCKET, 0) + other_count

    return {
        "kind": "categorical",
        "total_count": total_count,
        "count": count,
        "null_count": null_count,
        "top_k": int(top_k),
        "n_unique": n_unique,
        "value_counts": value_counts,
    }


def _build_feature_sketches_with_raw(
    features: pd.DataFrame,
    *,
    n_bins: int,
    top_k: int,
    include_raw_sample: bool,
    max_sample_size: int,
) -> tuple[dict[str, dict[str, Any]], dict[str, np.ndarray]]:
    sketches: dict[str, dict[str, Any]] = {}
    raw_numeric: dict[str, np.ndarray] = {}
    for col in features.columns:
        col_name = str(col)
        series = features[col]
        if _is_numeric_series(series):
            sketch, finite = _build_numeric_sketch(
                series,
                n_bins=n_bins,
                include_raw_sample=include_raw_sample,
                max_sample_size=max_sample_size,
            )
            sketches[col_name] = sketch
            raw_numeric[col_name] = finite
        else:
            sketches[col_name] = _build_categorical_sketch(series, top_k=top_k)
    return sketches, raw_numeric


def _build_feature_sketches(
    features: pd.DataFrame,
    *,
    n_bins: int,
    top_k: int,
    include_raw_sample: bool,
    max_sample_size: int,
) -> dict[str, dict[str, Any]]:
    sketches, _ = _build_feature_sketches_with_raw(
        features,
        n_bins=n_bins,
        top_k=top_k,
        include_raw_sample=include_raw_sample,
        max_sample_size=max_sample_size,
    )
    return sketches


def _build_prediction_sketch_with_raw(
    predictions: pd.Series | np.ndarray,
    *,
    n_bins: int,
    top_k: int,
    include_raw_sample: bool,
    max_sample_size: int,
) -> tuple[dict[str, Any], np.ndarray | None]:
    if isinstance(predictions, pd.Series):
        series = predictions
    else:
        arr = np.asarray(predictions)
        if arr.ndim > 1:
            arr = arr.ravel()
        series = pd.Series(arr)

    if _is_numeric_series(series):
        sketch, finite = _build_numeric_sketch(
            series,
            n_bins=n_bins,
            include_raw_sample=include_raw_sample,
            max_sample_size=max_sample_size,
        )
        return sketch, finite
    return _build_categorical_sketch(series, top_k=top_k), None


def _build_snapshot(
    features: pd.DataFrame,
    predictions: pd.Series | np.ndarray | None,
    *,
    n_bins: int,
    top_k: int,
    include_raw_sample: bool,
    max_sample_size: int,
) -> dict[str, Any]:
    feature_sketches = _build_feature_sketches(
        features,
        n_bins=n_bins,
        top_k=top_k,
        include_raw_sample=include_raw_sample,
        max_sample_size=max_sample_size,
    )
    prediction_sketch: dict[str, Any] | None = None
    if predictions is not None:
        prediction_sketch, _ = _build_prediction_sketch_with_raw(
            predictions,
            n_bins=n_bins,
            top_k=top_k,
            include_raw_sample=include_raw_sample,
            max_sample_size=max_sample_size,
        )
    return {
        "lens_version": __version__,
        "schema_version": SNAPSHOT_SCHEMA_VERSION,
        "n_rows": int(len(features)),
        "n_bins": int(n_bins),
        "feature_stats": feature_sketches,
        "prediction_stats": prediction_sketch,
    }


# ---------------------------------------------------------------------------
# Snapshot loading & validation (v2 + legacy v1)
# ---------------------------------------------------------------------------


def _load_snapshot(run_id: str, *, n_bins: int = 20) -> dict[str, Any]:
    """Download, parse, and validate a run's drift snapshot.

    Raises:
        FileNotFoundError: If ``lens/drift_snapshot.json`` does not exist for
            ``run_id``.
        ValueError: If the snapshot exists but contains invalid JSON or a
            malformed schema.
    """
    client = mlflow.tracking.MlflowClient()
    with tempfile.TemporaryDirectory(prefix="model_landscape_lens_") as tmp_dir:
        try:
            local_path = client.download_artifacts(
                run_id, DRIFT_SNAPSHOT_ARTIFACT_PATH, dst_path=tmp_dir
            )
        except (FileNotFoundError, OSError, mlflow.exceptions.MlflowException) as e:
            raise FileNotFoundError(
                f"No drift snapshot found for run {run_id}. "
                "Pass reference_features explicitly or ensure the reference run "
                "was created with save_snapshot() or log_drift()."
            ) from e

        try:
            raw_text = Path(local_path).read_text(encoding="utf-8")
            snapshot = json.loads(raw_text)
        except json.JSONDecodeError as e:
            raise ValueError(f"Malformed drift snapshot JSON for run {run_id}: {e}") from e

    return _parse_snapshot(snapshot, run_id=run_id, n_bins=n_bins)


def _parse_snapshot(snapshot: Any, *, run_id: str, n_bins: int) -> dict[str, Any]:
    if not isinstance(snapshot, dict):
        raise ValueError(f"Malformed drift snapshot for run {run_id}: root must be a JSON object")

    schema_version = str(snapshot.get("schema_version", "1"))
    raw_features = snapshot.get("feature_stats")
    if not isinstance(raw_features, dict):
        raise ValueError(
            f"Malformed drift snapshot for run {run_id}: 'feature_stats' must be an object"
        )

    if schema_version == "2":
        feature_stats = {
            str(col): _validate_v2_sketch(sketch, label=f"feature {col!r}", run_id=run_id)
            for col, sketch in raw_features.items()
        }
        raw_preds = snapshot.get("prediction_stats")
        prediction_stats = (
            _validate_v2_sketch(raw_preds, label="prediction_stats", run_id=run_id)
            if raw_preds is not None
            else None
        )
        return {"feature_stats": feature_stats, "prediction_stats": prediction_stats}

    if schema_version == "1":
        feature_stats = {}
        for col, stats in raw_features.items():
            feature_stats[str(col)] = _convert_v1_sketch(
                stats, label=f"feature {col!r}", run_id=run_id, n_bins=n_bins
            )
        raw_preds = snapshot.get("prediction_stats")
        prediction_stats = (
            _convert_v1_sketch(raw_preds, label="prediction_stats", run_id=run_id, n_bins=n_bins)
            if raw_preds is not None
            else None
        )
        return {"feature_stats": feature_stats, "prediction_stats": prediction_stats}

    raise ValueError(
        f"Unsupported drift snapshot schema_version {schema_version!r} for run {run_id}"
    )


def _convert_v1_sketch(stats: Any, *, label: str, run_id: str, n_bins: int) -> dict[str, Any]:
    if not isinstance(stats, dict) or not isinstance(stats.get("values"), list):
        raise ValueError(
            f"Malformed v1 drift snapshot for run {run_id}: {label} must contain a 'values' list"
        )
    sketch, _ = _build_numeric_sketch(stats["values"], n_bins=n_bins)
    return sketch


def _validate_v2_sketch(sketch: Any, *, label: str, run_id: str) -> dict[str, Any]:
    if not isinstance(sketch, dict):
        raise ValueError(f"Malformed drift snapshot for run {run_id}: {label} must be an object")

    kind = sketch.get("kind")
    if kind == "numeric":
        histogram = sketch.get("histogram")
        if not isinstance(histogram, dict):
            raise ValueError(
                f"Malformed drift snapshot for run {run_id}: {label} missing 'histogram'"
            )
        edges = histogram.get("edges")
        counts = histogram.get("counts")
        if not isinstance(edges, list) or not isinstance(counts, list):
            raise ValueError(
                f"Malformed drift snapshot for run {run_id}: {label} histogram must have "
                "'edges' and 'counts' lists"
            )
        if counts:
            if len(edges) != len(counts) + 1:
                raise ValueError(
                    f"Malformed drift snapshot for run {run_id}: {label} histogram edge/count "
                    "length mismatch"
                )
            try:
                edges_arr = np.asarray(edges, dtype=float)
                counts_arr = np.asarray(counts, dtype=float)
            except (TypeError, ValueError) as e:
                raise ValueError(
                    f"Malformed drift snapshot for run {run_id}: {label} histogram edges and "
                    "counts must be numeric 1-D arrays"
                ) from e
            if edges_arr.ndim != 1 or counts_arr.ndim != 1:
                raise ValueError(
                    f"Malformed drift snapshot for run {run_id}: {label} histogram edges and "
                    "counts must be 1-D arrays"
                )
            if not np.all(np.isfinite(edges_arr)) or np.any(np.diff(edges_arr) < 0):
                raise ValueError(
                    f"Malformed drift snapshot for run {run_id}: {label} histogram edges must be "
                    "finite and non-decreasing"
                )
            if not np.all(np.isfinite(counts_arr)) or np.any(counts_arr < 0):
                raise ValueError(
                    f"Malformed drift snapshot for run {run_id}: {label} histogram counts must be "
                    "non-negative"
                )
        count = sketch.get("count")
        if not isinstance(count, (int, np.integer)) or isinstance(count, bool) or count < 0:
            raise ValueError(
                f"Malformed drift snapshot for run {run_id}: {label} missing valid 'count'"
            )
        if count > 0 and not counts:
            raise ValueError(
                f"Malformed drift snapshot for run {run_id}: {label} has non-zero count "
                "with empty histogram"
            )
        return sketch

    if kind == "categorical":
        value_counts = sketch.get("value_counts")
        if not isinstance(value_counts, dict):
            raise ValueError(
                f"Malformed drift snapshot for run {run_id}: {label} missing 'value_counts'"
            )
        for cat, cnt in value_counts.items():
            if (
                not isinstance(cat, str)
                or not isinstance(cnt, (int, float, np.number))
                or isinstance(cnt, bool)
                or not math.isfinite(float(cnt))
                or float(cnt) < 0
            ):
                raise ValueError(
                    f"Malformed drift snapshot for run {run_id}: {label} has invalid category "
                    f"count for {cat!r}"
                )
        null_count = sketch.get("null_count", 0)
        if (
            not isinstance(null_count, (int, np.integer))
            or isinstance(null_count, bool)
            or null_count < 0
        ):
            raise ValueError(
                f"Malformed drift snapshot for run {run_id}: {label} has invalid 'null_count'"
            )
        return sketch

    raise ValueError(
        f"Malformed drift snapshot for run {run_id}: {label} has unknown kind {kind!r}"
    )


# ---------------------------------------------------------------------------
# Drift computation from sketches
# ---------------------------------------------------------------------------


def _null_rate(sketch: dict[str, Any]) -> float:
    total = int(sketch.get("total_count") or 0)
    if total <= 0:
        return 0.0
    return float(sketch.get("null_count", 0)) / float(total)


def _compute_feature_drift_from_sketches(
    ref_sketches: dict[str, dict[str, Any]],
    cur_sketches: dict[str, dict[str, Any]],
    *,
    cur_raw_numeric: dict[str, np.ndarray],
    n_bins: int,
) -> tuple[list[dict[str, Any]], dict[str, list[str]]]:
    ref_cols = list(ref_sketches.keys())
    cur_cols = list(cur_sketches.keys())
    ref_set = set(ref_cols)
    cur_set = set(cur_cols)

    schema_changes = {
        "added": [c for c in cur_cols if c not in ref_set],
        "removed": [c for c in ref_cols if c not in cur_set],
    }

    results: list[dict[str, Any]] = []
    for col in ref_cols:
        if col not in cur_set:
            continue
        ref_sketch = ref_sketches[col]
        cur_sketch = cur_sketches[col]
        if ref_sketch["kind"] != cur_sketch["kind"]:
            continue

        if ref_sketch["kind"] == "numeric":
            metrics = _compare_numeric_sketches(
                ref_sketch,
                cur_sketch,
                cur_raw=cur_raw_numeric.get(col),
                n_bins=n_bins,
            )
            if metrics is None:
                continue
            ref_mean = ref_sketch.get("mean")
            cur_mean = cur_sketch.get("mean")
            mean_delta = (
                round(float(cur_mean) - float(ref_mean), 4)
                if ref_mean is not None and cur_mean is not None
                else None
            )
            results.append(
                {
                    "name": col,
                    "kind": "numeric",
                    "psi": round(metrics["psi"], 4),
                    "kl_divergence": round(metrics["kl"], 4),
                    "js_divergence": round(metrics["js"], 4),
                    "ks_statistic": round(metrics["ks"], 4),
                    "status": classify_drift(metrics["psi"]),
                    "ref_mean": round(float(ref_mean), 4) if ref_mean is not None else None,
                    "cur_mean": round(float(cur_mean), 4) if cur_mean is not None else None,
                    "mean_delta": mean_delta,
                    "ref_null_rate": round(_null_rate(ref_sketch), 4),
                    "cur_null_rate": round(_null_rate(cur_sketch), 4),
                }
            )
        else:
            metrics = _compare_categorical_sketches(ref_sketch, cur_sketch)
            if metrics is None:
                continue
            results.append(
                {
                    "name": col,
                    "kind": "categorical",
                    "psi": round(metrics["psi"], 4),
                    "kl_divergence": round(metrics["kl"], 4),
                    "js_divergence": round(metrics["js"], 4),
                    "ks_statistic": None,
                    "status": classify_drift(metrics["psi"]),
                    "ref_mean": None,
                    "cur_mean": None,
                    "mean_delta": None,
                    "ref_null_rate": round(_null_rate(ref_sketch), 4),
                    "cur_null_rate": round(_null_rate(cur_sketch), 4),
                }
            )
    return results, schema_changes


def _compute_prediction_shift_from_sketches(
    ref_sketch: dict[str, Any],
    cur_sketch: dict[str, Any],
    *,
    cur_raw: np.ndarray | None,
    n_bins: int,
) -> dict[str, Any] | None:
    if ref_sketch["kind"] != cur_sketch["kind"]:
        return None
    if ref_sketch["kind"] == "numeric":
        metrics = _compare_numeric_sketches(ref_sketch, cur_sketch, cur_raw=cur_raw, n_bins=n_bins)
        if metrics is None:
            return None
        ref_mean = ref_sketch.get("mean")
        cur_mean = cur_sketch.get("mean")
        mean_delta = (
            round(float(cur_mean) - float(ref_mean), 4)
            if ref_mean is not None and cur_mean is not None
            else None
        )
        return {
            "psi": round(metrics["psi"], 4),
            "kl_divergence": round(metrics["kl"], 4),
            "js_divergence": round(metrics["js"], 4),
            "ks_statistic": round(metrics["ks"], 4),
            "status": classify_drift(metrics["psi"]),
            "mean_delta": mean_delta,
            "ref_mean": round(float(ref_mean), 4) if ref_mean is not None else None,
            "cur_mean": round(float(cur_mean), 4) if cur_mean is not None else None,
        }

    metrics = _compare_categorical_sketches(ref_sketch, cur_sketch)
    if metrics is None:
        return None
    return {
        "psi": round(metrics["psi"], 4),
        "kl_divergence": round(metrics["kl"], 4),
        "js_divergence": round(metrics["js"], 4),
        "ks_statistic": None,
        "status": classify_drift(metrics["psi"]),
        "mean_delta": None,
        "ref_mean": None,
        "cur_mean": None,
    }


def _compare_numeric_sketches(
    ref_sketch: dict[str, Any],
    cur_sketch: dict[str, Any],
    *,
    cur_raw: np.ndarray | None,
    n_bins: int,
) -> dict[str, float] | None:
    if ref_sketch.get("count", 0) == 0 or cur_sketch.get("count", 0) == 0:
        return None

    ref_edges = np.asarray(ref_sketch["histogram"]["edges"], dtype=float)
    cur_edges = np.asarray(cur_sketch["histogram"]["edges"], dtype=float)
    if ref_edges.size < 2 or cur_edges.size < 2:
        return None

    ref_is_const = bool(ref_edges[0] == ref_edges[-1])
    cur_is_const = bool(cur_edges[0] == cur_edges[-1])

    if ref_is_const and cur_is_const and ref_edges[0] == cur_edges[0]:
        return {"psi": 0.0, "kl": 0.0, "js": 0.0, "ks": 0.0}

    common_edges = _common_edges(ref_edges, cur_edges, n_bins=n_bins)
    ref_masses = _sketch_bin_masses(ref_sketch, common_edges, raw=None)
    cur_masses = _sketch_bin_masses(cur_sketch, common_edges, raw=cur_raw)

    if ref_masses.sum() <= 0 or cur_masses.sum() <= 0:
        return None

    ref_props = ref_masses / ref_masses.sum() + EPSILON
    cur_props = cur_masses / cur_masses.sum() + EPSILON
    ref_props = ref_props / ref_props.sum()
    cur_props = cur_props / cur_props.sum()
    midpoint = 0.5 * (ref_props + cur_props)

    psi = max(0.0, float(np.sum((cur_props - ref_props) * np.log(cur_props / ref_props))))
    kl = max(0.0, float(np.sum(cur_props * np.log(cur_props / ref_props))))
    js = max(
        0.0,
        float(
            0.5 * np.sum(ref_props * np.log2(ref_props / midpoint))
            + 0.5 * np.sum(cur_props * np.log2(cur_props / midpoint))
        ),
    )
    ks = _compute_ks_from_sketches(ref_sketch, cur_sketch)
    return {"psi": psi, "kl": kl, "js": js, "ks": ks}


def _common_edges(ref_edges: np.ndarray, cur_edges: np.ndarray, *, n_bins: int) -> np.ndarray:
    ref_is_const = bool(ref_edges[0] == ref_edges[-1])
    cur_is_const = bool(cur_edges[0] == cur_edges[-1])

    if ref_is_const and cur_is_const:
        lo = min(float(ref_edges[0]), float(cur_edges[0]))
        hi = max(float(ref_edges[0]), float(cur_edges[0]))
        mid = 0.5 * lo + 0.5 * hi
        if lo < mid < hi:
            return np.array([lo, mid, hi], dtype=float)
        return np.array([lo, hi], dtype=float)

    base = cur_edges.copy() if ref_is_const else ref_edges.copy()
    if not np.all(np.diff(base) > 0):
        base = np.linspace(float(base[0]), float(base[-1]), num=max(2, n_bins + 1), dtype=float)

    overall_lo = min(float(ref_edges[0]), float(cur_edges[0]))
    overall_hi = max(float(ref_edges[-1]), float(cur_edges[-1]))

    parts: list[np.ndarray] = []
    if overall_lo < base[0]:
        parts.append(np.array([overall_lo], dtype=float))
    parts.append(base)
    if overall_hi > base[-1]:
        parts.append(np.array([overall_hi], dtype=float))
    return np.concatenate(parts)


def _sketch_bin_masses(
    sketch: dict[str, Any],
    edges: np.ndarray,
    *,
    raw: np.ndarray | None,
) -> np.ndarray:
    if raw is not None and raw.size > 0:
        counts, _ = np.histogram(raw, bins=edges)
        total = float(counts.sum())
        return counts.astype(float) / total if total > 0 else counts.astype(float)

    s_edges = np.asarray(sketch["histogram"]["edges"], dtype=float)
    s_counts = np.asarray(sketch["histogram"]["counts"], dtype=float)
    if s_counts.sum() <= 0:
        return np.zeros(len(edges) - 1, dtype=float)

    if s_edges[0] == s_edges[-1]:
        masses = np.zeros(len(edges) - 1, dtype=float)
        idx = int(np.searchsorted(edges, float(s_edges[0]), side="right")) - 1
        idx = min(max(idx, 0), len(masses) - 1)
        masses[idx] = 1.0
        return masses

    cdf = np.concatenate([[0.0], np.cumsum(s_counts) / float(s_counts.sum())])
    cdf_at_edges = np.interp(edges, s_edges, cdf, left=0.0, right=1.0)
    masses = np.maximum(np.diff(cdf_at_edges), 0.0)
    total = float(masses.sum())
    return masses / total if total > 0 else masses


def _cdf_limits(sketch: dict[str, Any], x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    edges = np.asarray(sketch["histogram"]["edges"], dtype=float)
    counts = np.asarray(sketch["histogram"]["counts"], dtype=float)
    if edges[0] == edges[-1]:
        v = float(edges[0])
        return (x > v).astype(float), (x >= v).astype(float)
    cdf = np.concatenate([[0.0], np.cumsum(counts) / float(counts.sum())])
    vals = np.interp(x, edges, cdf, left=0.0, right=1.0)
    return vals, vals


def _compute_ks_from_sketches(ref_sketch: dict[str, Any], cur_sketch: dict[str, Any]) -> float:
    ref_edges = np.asarray(ref_sketch["histogram"]["edges"], dtype=float)
    cur_edges = np.asarray(cur_sketch["histogram"]["edges"], dtype=float)
    knots = np.unique(np.concatenate([ref_edges, cur_edges]))
    ref_left, ref_right = _cdf_limits(ref_sketch, knots)
    cur_left, cur_right = _cdf_limits(cur_sketch, knots)
    dist = max(
        float(np.max(np.abs(ref_left - cur_left))),
        float(np.max(np.abs(ref_right - cur_right))),
    )
    return min(max(dist, 0.0), 1.0)


def _compare_categorical_sketches(
    ref_sketch: dict[str, Any],
    cur_sketch: dict[str, Any],
) -> dict[str, float] | None:
    ref_counts: dict[str, float] = {k: float(v) for k, v in ref_sketch["value_counts"].items()}
    cur_counts: dict[str, float] = {k: float(v) for k, v in cur_sketch["value_counts"].items()}
    if ref_sketch.get("null_count", 0) > 0:
        ref_counts[_NULL_BUCKET] = ref_counts.get(_NULL_BUCKET, 0.0) + float(
            ref_sketch["null_count"]
        )
    if cur_sketch.get("null_count", 0) > 0:
        cur_counts[_NULL_BUCKET] = cur_counts.get(_NULL_BUCKET, 0.0) + float(
            cur_sketch["null_count"]
        )

    if not ref_counts or not cur_counts:
        return None

    psi, kl, js = compute_categorical_distribution_metrics(ref_counts, cur_counts)
    if not (math.isfinite(psi) and math.isfinite(kl) and math.isfinite(js)):
        return None
    return {
        "psi": max(0.0, float(psi)),
        "kl": max(0.0, float(kl)),
        "js": max(0.0, float(js)),
    }
