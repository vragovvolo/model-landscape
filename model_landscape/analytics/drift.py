from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

EPSILON = 1e-10
HISTOGRAM_SCHEMA_VERSION = 1


@dataclass(frozen=True)
class NumericHistogram:
    edges: np.ndarray
    counts: np.ndarray
    schema_version: int = HISTOGRAM_SCHEMA_VERSION

    @property
    def total_count(self) -> float:
        return float(self.counts.sum())


def _coerce_finite_float_array(values: object) -> np.ndarray | None:
    if not isinstance(values, list | tuple | np.ndarray):
        return None
    if len(values) == 0:
        return np.array([], dtype=float)
    coerced: list[float] = []
    for item in values:
        if isinstance(item, bool) or item is None:
            return None
        try:
            numeric = float(item)
        except (TypeError, ValueError):
            return None
        if not np.isfinite(numeric):
            return None
        coerced.append(numeric)
    return np.asarray(coerced, dtype=float)


def parse_numeric_histogram(payload: Mapping[str, Any] | str | None) -> NumericHistogram | None:
    if payload in (None, ""):
        return None
    parsed: object = payload
    if isinstance(payload, str):
        try:
            parsed = json.loads(payload)
        except json.JSONDecodeError:
            return None
    if not isinstance(parsed, Mapping):
        return None
    if "schema_version" not in parsed:
        version = HISTOGRAM_SCHEMA_VERSION
    else:
        raw_version = parsed["schema_version"]
        if isinstance(raw_version, bool) or not isinstance(raw_version, int):
            return None
        if raw_version != HISTOGRAM_SCHEMA_VERSION:
            return None
        version = raw_version
    edges = _coerce_finite_float_array(parsed.get("edges"))
    counts = _coerce_finite_float_array(parsed.get("counts"))
    if edges is None or counts is None:
        return None
    if len(edges) < 2 or len(counts) != len(edges) - 1:
        return None
    if np.any(np.diff(edges) < 0.0) or np.any(counts < 0.0):
        return None
    if float(counts.sum()) <= 0.0:
        return None
    return NumericHistogram(edges=edges, counts=counts, schema_version=version)


def _local_edge_widths(arr_a: np.ndarray, arr_b: np.ndarray) -> np.ndarray:
    diffs_a = np.diff(arr_a)
    diffs_b = np.diff(arr_b)
    span_a = float(arr_a[-1] - arr_a[0])
    span_b = float(arr_b[-1] - arr_b[0])
    finite_spans = [s for s in (span_a, span_b) if math.isfinite(s) and s > 0.0]
    fallback = min(finite_spans) if finite_spans else float(np.finfo(float).max)
    n_edges = len(arr_a)
    widths = np.empty(n_edges, dtype=float)
    for i in range(n_edges):
        candidates: list[float] = []
        if i > 0:
            left_a = float(diffs_a[i - 1])
            left_b = float(diffs_b[i - 1])
            if left_a > 0.0 and math.isfinite(left_a):
                candidates.append(left_a)
            if left_b > 0.0 and math.isfinite(left_b):
                candidates.append(left_b)
        if i < n_edges - 1:
            right_a = float(diffs_a[i])
            right_b = float(diffs_b[i])
            if right_a > 0.0 and math.isfinite(right_a):
                candidates.append(right_a)
            if right_b > 0.0 and math.isfinite(right_b):
                candidates.append(right_b)
        widths[i] = min(candidates) if candidates else fallback
    return widths


def histogram_edges_compatible(
    edges_a: np.ndarray,
    edges_b: np.ndarray,
    *,
    rtol: float = 1e-5,
    atol: float = 1e-8,
) -> bool:
    arr_a = np.asarray(edges_a, dtype=float)
    arr_b = np.asarray(edges_b, dtype=float)
    if arr_a.ndim != 1 or arr_b.ndim != 1 or len(arr_a) < 2 or len(arr_a) != len(arr_b):
        return False
    if not (np.all(np.isfinite(arr_a)) and np.all(np.isfinite(arr_b))):
        return False
    diffs_a = np.diff(arr_a)
    diffs_b = np.diff(arr_b)
    if np.any(diffs_a < 0.0) or np.any(diffs_b < 0.0):
        return False
    if np.array_equal(arr_a, arr_b):
        return True

    rtol_eff = max(float(rtol), 0.0)
    atol_eff = max(float(atol), 0.0)
    if rtol_eff == 0.0 and atol_eff == 0.0:
        return False

    span_a = float(arr_a[-1] - arr_a[0])
    span_b = float(arr_b[-1] - arr_b[0])
    if span_a == 0.0 and span_b == 0.0:
        max_mag = max(abs(float(arr_a[0])), abs(float(arr_b[0])))
        if max_mag == 0.0:
            return True
        const_tol = atol_eff if rtol_eff == 0.0 else float(32.0 * np.spacing(max_mag))
        return bool(abs(float(arr_a[0]) - float(arr_b[0])) <= const_tol)
    if span_a == 0.0 or span_b == 0.0:
        return False

    if float(arr_a[-1]) < float(arr_b[0]) or float(arr_b[-1]) < float(arr_a[0]):
        return False

    zero_a = diffs_a == 0.0
    zero_b = diffs_b == 0.0
    if np.any(zero_a != zero_b):
        return False

    local_widths = _local_edge_widths(arr_a, arr_b)
    max_mags = np.maximum(np.abs(arr_a), np.abs(arr_b))
    ulp_floor = 16.0 * np.spacing(max_mags)
    if rtol_eff == 0.0:
        tol = np.minimum(atol_eff, 0.01 * local_widths)
    else:
        base_tol = np.minimum(rtol_eff * local_widths, 0.01 * local_widths)
        tol = np.minimum(np.maximum(base_tol, ulp_floor), 0.01 * local_widths)

    if np.any(zero_a):
        incident_zero = np.zeros(len(arr_a), dtype=bool)
        incident_zero[:-1] |= zero_a
        incident_zero[1:] |= zero_a
        tol = np.where(incident_zero, np.minimum(tol, ulp_floor), tol)

    return bool(np.all(np.abs(arr_a - arr_b) <= tol))


def _merge_common_edges(edge_arrays: Sequence[np.ndarray], *, atol: float = 1e-9) -> np.ndarray:
    arrays = [np.asarray(arr, dtype=float) for arr in edge_arrays if len(arr) > 0]
    if not arrays:
        return np.array([], dtype=float)
    combined = np.sort(np.concatenate(arrays))
    if len(combined) == 0:
        return np.array([], dtype=float)

    pos_widths: list[float] = []
    for arr in arrays:
        if len(arr) >= 2:
            diffs = np.diff(arr)
            positive = diffs[(diffs > 0.0) & np.isfinite(diffs)]
            if positive.size > 0:
                pos_widths.append(float(np.min(positive)))
    min_pos_width = min(pos_widths) if pos_widths else 0.0
    rel_tol = max(float(atol), 0.0)

    deduped = [float(combined[0])]
    for edge in combined[1:]:
        value = float(edge)
        prev = deduped[-1]
        ulp_tol = float(16.0 * np.spacing(max(abs(value), abs(prev))))
        if min_pos_width > 0.0:
            width_tol = min(rel_tol * min_pos_width, 0.01 * min_pos_width)
            edge_tol = min(max(ulp_tol, width_tol), 0.01 * min_pos_width)
        else:
            edge_tol = ulp_tol
        if value - prev > edge_tol:
            deduped.append(value)

    if len(deduped) == 1:
        return np.array([deduped[0], deduped[0]], dtype=float)
    if len(deduped) == 2 and any(
        len(arr) >= 2 and bool(np.any(np.diff(arr) <= 0.0)) for arr in arrays
    ):
        midpoint = deduped[0] + 0.5 * (deduped[1] - deduped[0])
        if deduped[0] < midpoint < deduped[1]:
            return np.array([deduped[0], midpoint, deduped[1]], dtype=float)
    return np.asarray(deduped, dtype=float)


def reproject_histogram_counts(
    source_edges: np.ndarray,
    source_counts: np.ndarray,
    target_edges: np.ndarray,
) -> np.ndarray:
    src_edges = np.asarray(source_edges, dtype=float)
    src_counts = np.asarray(source_counts, dtype=float)
    tgt_edges = np.asarray(target_edges, dtype=float)
    if src_edges.ndim != 1 or len(src_edges) < 2:
        raise ValueError("source_edges must be a 1D array with at least 2 edges.")
    if tgt_edges.ndim != 1 or len(tgt_edges) < 2:
        raise ValueError("target_edges must be a 1D array with at least 2 edges.")
    if src_counts.ndim != 1 or len(src_counts) != len(src_edges) - 1:
        raise ValueError("source_counts length must equal len(source_edges) - 1.")
    if (
        not np.all(np.isfinite(src_edges))
        or not np.all(np.isfinite(tgt_edges))
        or not np.all(np.isfinite(src_counts))
    ):
        raise ValueError("Histogram edges and counts must be finite.")
    if np.any(np.diff(src_edges) < 0.0) or np.any(np.diff(tgt_edges) < 0.0):
        raise ValueError("Histogram edges must be monotonically non-decreasing.")
    if np.any(src_counts < 0.0):
        raise ValueError("source_counts must be non-negative.")
    if histogram_edges_compatible(src_edges, tgt_edges):
        return src_counts.astype(float, copy=True)
    n_target_bins = len(tgt_edges) - 1
    projected = np.zeros(n_target_bins, dtype=float)
    tgt_left = tgt_edges[:-1]
    tgt_right = tgt_edges[1:]
    tgt_min = float(tgt_edges[0])
    tgt_max = float(tgt_edges[-1])
    for index, raw_count in enumerate(src_counts):
        count = float(raw_count)
        if count <= 0.0:
            continue
        s_left = float(src_edges[index])
        s_right = float(src_edges[index + 1])
        width = s_right - s_left
        if width <= 0.0:
            bin_index = int(np.searchsorted(tgt_edges, s_left, side="right")) - 1
            bin_index = max(0, min(bin_index, n_target_bins - 1))
            projected[bin_index] += count
            continue
        overlaps = np.maximum(0.0, np.minimum(s_right, tgt_right) - np.maximum(s_left, tgt_left))
        projected += count * (overlaps / width)
        left_tail = max(0.0, min(s_right, tgt_min) - s_left)
        if left_tail > 0.0:
            projected[0] += count * (left_tail / width)
        right_tail = max(0.0, s_right - max(s_left, tgt_max))
        if right_tail > 0.0:
            projected[-1] += count * (right_tail / width)
    return projected


def pool_numeric_histograms(
    histograms: Sequence[NumericHistogram],
) -> tuple[NumericHistogram | None, bool]:
    valid = [hist for hist in histograms if hist.total_count > 0.0]
    if not valid:
        return None, True
    anchor_edges = valid[0].edges
    if all(histogram_edges_compatible(anchor_edges, hist.edges) for hist in valid[1:]):
        pooled_counts = np.zeros(len(anchor_edges) - 1, dtype=float)
        for hist in valid:
            pooled_counts += hist.counts
        return NumericHistogram(edges=anchor_edges.copy(), counts=pooled_counts), True
    common_edges = _merge_common_edges([hist.edges for hist in valid])
    pooled_counts = np.zeros(len(common_edges) - 1, dtype=float)
    for hist in valid:
        pooled_counts += reproject_histogram_counts(hist.edges, hist.counts, common_edges)
    return NumericHistogram(edges=common_edges, counts=pooled_counts), False


def _aligned_histogram_counts(
    reference: NumericHistogram, current: NumericHistogram
) -> tuple[np.ndarray, np.ndarray]:
    if reference.total_count <= 0.0 or current.total_count <= 0.0:
        return np.array([]), np.array([])
    if histogram_edges_compatible(reference.edges, current.edges):
        return reference.counts.astype(float, copy=False), current.counts.astype(float, copy=False)
    common_edges = _merge_common_edges([reference.edges, current.edges])
    if len(common_edges) < 2:
        return np.array([]), np.array([])
    ref_counts = reproject_histogram_counts(reference.edges, reference.counts, common_edges)
    cur_counts = reproject_histogram_counts(current.edges, current.counts, common_edges)
    return ref_counts, cur_counts


def compute_histogram_distribution_metrics(
    reference: NumericHistogram,
    current: NumericHistogram,
) -> tuple[float, float, float]:
    ref_counts, cur_counts = _aligned_histogram_counts(reference, current)
    if len(ref_counts) == 0 or ref_counts.sum() <= 0.0 or cur_counts.sum() <= 0.0:
        return float("nan"), float("nan"), float("nan")
    ref_props = ref_counts / ref_counts.sum() + EPSILON
    cur_props = cur_counts / cur_counts.sum() + EPSILON
    ref_props = ref_props / ref_props.sum()
    cur_props = cur_props / cur_props.sum()
    midpoint = 0.5 * (ref_props + cur_props)
    psi = float(np.sum((cur_props - ref_props) * np.log(cur_props / ref_props)))
    kl = float(np.sum(cur_props * np.log(cur_props / ref_props)))
    js = float(
        0.5 * np.sum(ref_props * np.log2(ref_props / midpoint))
        + 0.5 * np.sum(cur_props * np.log2(cur_props / midpoint))
    )
    return psi, kl, js


def compute_histogram_ks(reference: NumericHistogram, current: NumericHistogram) -> float:
    ref_counts, cur_counts = _aligned_histogram_counts(reference, current)
    if len(ref_counts) == 0 or ref_counts.sum() <= 0.0 or cur_counts.sum() <= 0.0:
        return float("nan")
    ref_cdf = np.cumsum(ref_counts / ref_counts.sum())
    cur_cdf = np.cumsum(cur_counts / cur_counts.sum())
    return float(np.max(np.abs(ref_cdf - cur_cdf)))


def _stable_histogram_edges(reference: np.ndarray, current: np.ndarray, n_bins: int) -> np.ndarray:
    edges = np.histogram_bin_edges(reference, bins=n_bins).astype(float, copy=True)
    if edges.ndim != 1 or len(edges) < 2:
        return np.array([])
    current_min = float(np.nanmin(current))
    current_max = float(np.nanmax(current))
    edges[0] = min(edges[0], current_min)
    edges[-1] = max(edges[-1], current_max)
    if np.all(np.diff(edges) > 0):
        return edges
    lower = float(min(np.nanmin(reference), current_min))
    upper = float(max(np.nanmax(reference), current_max))
    if lower == upper:
        padding = max(abs(lower) * 0.01, 0.5)
        lower -= padding
        upper += padding
    return np.linspace(lower, upper, num=max(2, n_bins + 1), dtype=float)


def _histogram(
    reference: np.ndarray, current: np.ndarray, n_bins: int = 20
) -> tuple[np.ndarray, np.ndarray]:
    ref = reference[~np.isnan(reference)]
    cur = current[~np.isnan(current)]
    if len(ref) == 0 or len(cur) == 0:
        return np.array([]), np.array([])
    edges = _stable_histogram_edges(ref, cur, n_bins)
    if len(edges) == 0:
        return np.array([]), np.array([])
    ref_counts, _ = np.histogram(ref, bins=edges)
    cur_counts, _ = np.histogram(cur, bins=edges)
    if ref_counts.sum() == 0 or cur_counts.sum() == 0:
        return np.array([]), np.array([])
    ref_props = ref_counts / ref_counts.sum() + EPSILON
    cur_props = cur_counts / cur_counts.sum() + EPSILON
    ref_props = ref_props / ref_props.sum()
    cur_props = cur_props / cur_props.sum()
    return ref_props, cur_props


def compute_psi(reference: np.ndarray, current: np.ndarray, n_bins: int = 20) -> float:
    ref_props, cur_props = _histogram(reference, current, n_bins)
    if len(ref_props) == 0:
        return float("nan")
    return float(np.sum((cur_props - ref_props) * np.log(cur_props / ref_props)))


def compute_kl(reference: np.ndarray, current: np.ndarray, n_bins: int = 20) -> float:
    ref_props, cur_props = _histogram(reference, current, n_bins)
    if len(ref_props) == 0:
        return float("nan")
    return float(np.sum(cur_props * np.log(cur_props / ref_props)))


def compute_js(reference: np.ndarray, current: np.ndarray, n_bins: int = 20) -> float:
    ref_props, cur_props = _histogram(reference, current, n_bins)
    if len(ref_props) == 0:
        return float("nan")
    midpoint = 0.5 * (ref_props + cur_props)
    return float(
        0.5 * np.sum(ref_props * np.log2(ref_props / midpoint))
        + 0.5 * np.sum(cur_props * np.log2(cur_props / midpoint))
    )


def _numeric_feature_frame(df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    available_features = [feature for feature in features if feature in df.columns]
    if not available_features:
        return pd.DataFrame()
    frame = df.loc[:, available_features].copy()
    for feature in available_features:
        if pd.api.types.is_numeric_dtype(frame[feature]):
            continue
        frame[feature] = pd.to_numeric(frame[feature], errors="coerce")
    return frame


def _categorical_distribution(
    reference: pd.Series, current: pd.Series
) -> tuple[np.ndarray, np.ndarray]:
    ref = reference.astype("string").fillna("__NULL__")
    cur = current.astype("string").fillna("__NULL__")
    categories = sorted(set(ref.tolist()) | set(cur.tolist()))
    if not categories:
        return np.array([]), np.array([])
    ref_counts = ref.value_counts().reindex(categories, fill_value=0).to_numpy(dtype=float)
    cur_counts = cur.value_counts().reindex(categories, fill_value=0).to_numpy(dtype=float)
    if ref_counts.sum() == 0 or cur_counts.sum() == 0:
        return np.array([]), np.array([])
    ref_props = ref_counts / ref_counts.sum() + EPSILON
    cur_props = cur_counts / cur_counts.sum() + EPSILON
    ref_props = ref_props / ref_props.sum()
    cur_props = cur_props / cur_props.sum()
    return ref_props, cur_props


def _categorical_psi(reference: pd.Series, current: pd.Series) -> float:
    ref_props, cur_props = _categorical_distribution(reference, current)
    if len(ref_props) == 0:
        return float("nan")
    return float(np.sum((cur_props - ref_props) * np.log(cur_props / ref_props)))


def _categorical_kl(reference: pd.Series, current: pd.Series) -> float:
    ref_props, cur_props = _categorical_distribution(reference, current)
    if len(ref_props) == 0:
        return float("nan")
    return float(np.sum(cur_props * np.log(cur_props / ref_props)))


def _categorical_js(reference: pd.Series, current: pd.Series) -> float:
    ref_props, cur_props = _categorical_distribution(reference, current)
    if len(ref_props) == 0:
        return float("nan")
    midpoint = 0.5 * (ref_props + cur_props)
    return float(
        0.5 * np.sum(ref_props * np.log2(ref_props / midpoint))
        + 0.5 * np.sum(cur_props * np.log2(cur_props / midpoint))
    )


def compute_categorical_distribution_metrics(
    reference_counts: dict[str, float],
    current_counts: dict[str, float],
) -> tuple[float, float, float]:
    categories = sorted(set(reference_counts) | set(current_counts))
    if not categories:
        return float("nan"), float("nan"), float("nan")
    ref_counts = np.array(
        [float(reference_counts.get(category, 0.0)) for category in categories], dtype=float
    )
    cur_counts = np.array(
        [float(current_counts.get(category, 0.0)) for category in categories], dtype=float
    )
    if ref_counts.sum() == 0 or cur_counts.sum() == 0:
        return float("nan"), float("nan"), float("nan")
    ref_props = ref_counts / ref_counts.sum() + EPSILON
    cur_props = cur_counts / cur_counts.sum() + EPSILON
    ref_props = ref_props / ref_props.sum()
    cur_props = cur_props / cur_props.sum()
    midpoint = 0.5 * (ref_props + cur_props)
    psi = float(np.sum((cur_props - ref_props) * np.log(cur_props / ref_props)))
    kl = float(np.sum(cur_props * np.log(cur_props / ref_props)))
    js = float(
        0.5 * np.sum(ref_props * np.log2(ref_props / midpoint))
        + 0.5 * np.sum(cur_props * np.log2(cur_props / midpoint))
    )
    return psi, kl, js


def compute_feature_drift(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    features: list[str],
    categorical_features: list[str] | None = None,
) -> pd.DataFrame:
    ref_numeric = _numeric_feature_frame(reference_df, features)
    cur_numeric = _numeric_feature_frame(current_df, features)
    categorical_set = set(categorical_features or [])
    shared_features = [
        feature
        for feature in features
        if (
            feature in categorical_set
            and feature in reference_df.columns
            and feature in current_df.columns
        )
        or (
            feature not in categorical_set
            and feature in ref_numeric.columns
            and feature in cur_numeric.columns
        )
    ]
    rows: list[dict] = []
    for feature in shared_features:
        if feature in categorical_set:
            ref_values = (
                reference_df[feature]
                if feature in reference_df.columns
                else pd.Series(dtype="string")
            )
            cur_values = (
                current_df[feature] if feature in current_df.columns else pd.Series(dtype="string")
            )
            if ref_values.empty or cur_values.empty:
                continue
            rows.append(
                {
                    "feature_name": feature,
                    "psi": round(_categorical_psi(ref_values, cur_values), 6),
                    "kl_divergence": round(_categorical_kl(ref_values, cur_values), 6),
                    "js_divergence": round(_categorical_js(ref_values, cur_values), 6),
                    "ref_mean": float("nan"),
                    "cur_mean": float("nan"),
                    "ref_std": float("nan"),
                    "cur_std": float("nan"),
                    "ref_null_pct": round(float(ref_values.isna().mean() * 100), 2),
                    "cur_null_pct": round(float(cur_values.isna().mean() * 100), 2),
                    "ref_count": int(ref_values.notna().sum()),
                    "cur_count": int(cur_values.notna().sum()),
                }
            )
            continue
        ref_values = ref_numeric[feature].to_numpy(dtype=float, copy=False)
        cur_values = cur_numeric[feature].to_numpy(dtype=float, copy=False)
        if (~np.isnan(ref_values)).sum() < 2 or (~np.isnan(cur_values)).sum() < 2:
            continue
        rows.append(
            {
                "feature_name": feature,
                "psi": round(compute_psi(ref_values, cur_values), 6),
                "kl_divergence": round(compute_kl(ref_values, cur_values), 6),
                "js_divergence": round(compute_js(ref_values, cur_values), 6),
                "ref_mean": float(np.nanmean(ref_values)),
                "cur_mean": float(np.nanmean(cur_values)),
                "ref_std": float(np.nanstd(ref_values)),
                "cur_std": float(np.nanstd(cur_values)),
                "ref_null_pct": round(float(np.isnan(ref_values).mean() * 100), 2),
                "cur_null_pct": round(float(np.isnan(cur_values).mean() * 100), 2),
                "ref_count": int((~np.isnan(ref_values)).sum()),
                "cur_count": int((~np.isnan(cur_values)).sum()),
            }
        )
    return pd.DataFrame(rows)
