from __future__ import annotations

import json
import warnings

import numpy as np
import pandas as pd
import pytest

from model_landscape.analytics.drift import (
    HISTOGRAM_SCHEMA_VERSION,
    NumericHistogram,
    compute_feature_drift,
    compute_histogram_distribution_metrics,
    compute_histogram_ks,
    compute_js,
    compute_kl,
    compute_psi,
    histogram_edges_compatible,
    parse_numeric_histogram,
    pool_numeric_histograms,
    reproject_histogram_counts,
)
from model_landscape.domain.models import BaselinePolicy, InferenceContract, MonitorConfig
from model_landscape.services.refresh_engine import (
    _aggregate_numeric_profile_rows,
    derive_refresh_result_from_daily_profiles,
)


def test_numeric_drift_metrics_remain_finite_when_current_values_fall_outside_reference_range() -> (
    None
):
    reference = np.linspace(0.0, 10.0, 101)
    current = np.linspace(100.0, 110.0, 101)

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        psi = compute_psi(reference, current)
        kl = compute_kl(reference, current)
        js = compute_js(reference, current)

    assert np.isfinite(psi)
    assert np.isfinite(kl)
    assert np.isfinite(js)
    assert psi > 0.0
    assert kl > 0.0
    assert js > 0.0


def test_compute_feature_drift_handles_sparse_numeric_windows_without_runtime_warnings() -> None:
    reference_df = pd.DataFrame({"amount": [0.0, 1.0]})
    current_df = pd.DataFrame({"amount": [10.0, 11.0]})

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        drift = compute_feature_drift(reference_df, current_df, ["amount"])

    assert list(drift["feature_name"]) == ["amount"]
    assert np.isfinite(float(drift.iloc[0]["psi"]))
    assert np.isfinite(float(drift.iloc[0]["kl_divergence"]))
    assert np.isfinite(float(drift.iloc[0]["js_divergence"]))


def test_numeric_drift_metrics_return_nan_only_when_no_comparable_data_exists() -> None:
    assert np.isnan(compute_psi(np.array([np.nan, np.nan]), np.array([1.0, 2.0])))
    assert np.isnan(compute_kl(np.array([1.0, 2.0]), np.array([np.nan, np.nan])))
    assert np.isnan(compute_js(np.array([]), np.array([1.0, 2.0])))

    drift = compute_feature_drift(
        pd.DataFrame({"amount": [np.nan, np.nan]}),
        pd.DataFrame({"amount": [1.0, np.nan]}),
        ["amount"],
    )

    assert drift.empty


def test_parse_numeric_histogram_validates_schema_version_edges_and_counts() -> None:
    valid = parse_numeric_histogram(
        {
            "schema_version": HISTOGRAM_SCHEMA_VERSION,
            "edges": [0.0, 1.0, 2.0],
            "counts": [40, 60],
            "sample_values": [],
        }
    )
    assert valid is not None
    assert valid.total_count == 100.0
    assert valid.schema_version == 1

    # Payloads without explicit schema_version remain backwards-compatible.
    unversioned = parse_numeric_histogram({"edges": [0, 1, 2], "counts": [10, 20]})
    assert unversioned is not None
    assert unversioned.total_count == 30.0

    # Unsupported schema_version, zero-mass histograms, bad edges, and bad lengths are rejected.
    assert parse_numeric_histogram({"schema_version": 99, "edges": [0, 1], "counts": [10]}) is None
    assert parse_numeric_histogram({"edges": [0, 1, 2], "counts": [0, 0]}) is None
    assert parse_numeric_histogram({"edges": [2, 1, 0], "counts": [5, 5]}) is None
    assert parse_numeric_histogram({"edges": [0, 1], "counts": [5, 5]}) is None
    assert parse_numeric_histogram({"edges": [0, 1, 2], "counts": [-1, 5]}) is None


def test_histogram_native_metrics_produce_large_positive_drift_with_empty_samples() -> None:
    baseline = parse_numeric_histogram(
        {"edges": [0, 1, 2], "counts": [100, 0], "sample_values": []}
    )
    current = parse_numeric_histogram({"edges": [0, 1, 2], "counts": [0, 100], "sample_values": []})
    assert baseline is not None and current is not None

    psi, kl, js = compute_histogram_distribution_metrics(baseline, current)
    ks = compute_histogram_ks(baseline, current)

    assert np.isfinite(psi) and psi > 10.0
    assert np.isfinite(kl) and kl > 10.0
    assert np.isfinite(js) and js == pytest.approx(1.0, abs=1e-4)
    assert ks == pytest.approx(1.0, abs=1e-6)


def test_reproject_and_pool_handle_incompatible_and_disjoint_histogram_edges() -> None:
    h1 = NumericHistogram(edges=np.array([0.0, 1.0, 2.0]), counts=np.array([100.0, 0.0]))
    h2 = NumericHistogram(edges=np.array([0.0, 0.5, 1.5, 2.0]), counts=np.array([0.0, 50.0, 50.0]))
    assert not histogram_edges_compatible(h1.edges, h2.edges)

    projected = reproject_histogram_counts(h2.edges, h2.counts, h1.edges)
    assert projected.sum() == pytest.approx(100.0)
    assert projected.tolist() == pytest.approx([25.0, 75.0])

    pooled, compatible = pool_numeric_histograms([h1, h2])
    assert pooled is not None
    assert compatible is False
    assert pooled.total_count == pytest.approx(200.0)

    # Disjoint support must still produce large drift rather than colliding into one edge bin.
    far_current = NumericHistogram(
        edges=np.array([10.0, 11.0, 12.0]),
        counts=np.array([50.0, 50.0]),
    )
    psi, kl, js = compute_histogram_distribution_metrics(h1, far_current)
    ks = compute_histogram_ks(h1, far_current)
    assert psi > 10.0
    assert kl > 10.0
    assert js > 0.9
    assert ks == pytest.approx(1.0, abs=1e-6)


def test_derive_refresh_result_from_daily_profiles_supports_histogram_only_numeric_rows() -> None:
    config = MonitorConfig(
        model_key="spark_hist_model",
        display_name="Spark Histogram Model",
        source_table="catalog.schema.inference",
        contract=InferenceContract(
            timestamp_col="event_ts",
            prediction_col="prediction",
            label_col="label",
            feature_columns=("amount",),
        ),
        baseline=BaselinePolicy(kind="rolling", n_days=1),
    )
    metadata_list = [
        {
            "window_id": "spark_hist_model|rolling|2026-01-01|2026-01-01|2026-01-02|2026-01-02",
            "baseline_kind": "rolling",
            "baseline_start": "2026-01-01",
            "baseline_end": "2026-01-01",
            "window_start": "2026-01-02",
            "window_end": "2026-01-02",
            "window_grain": "daily",
        }
    ]
    daily_feature_rows = [
        {
            "model_key": "spark_hist_model",
            "profile_date": "2026-01-01",
            "feature_name": "amount",
            "feature_kind": "numeric",
            "row_count": 100,
            "non_null_count": 100,
            "null_pct": 0.0,
            "mean": 0.5,
            "std": 0.25,
            "distribution_json": json.dumps(
                {"edges": [0, 1, 2], "counts": [100, 0], "sample_values": []}
            ),
        },
        {
            "model_key": "spark_hist_model",
            "profile_date": "2026-01-02",
            "feature_name": "amount",
            "feature_kind": "numeric",
            "row_count": 100,
            "non_null_count": 100,
            "null_pct": 0.0,
            "mean": 1.5,
            "std": 0.25,
            "distribution_json": json.dumps(
                {"edges": [0, 1, 2], "counts": [0, 100], "sample_values": []}
            ),
        },
    ]

    result = derive_refresh_result_from_daily_profiles(
        config=config,
        metadata_list=metadata_list,
        daily_quality_profile_rows=[],
        daily_feature_profile_rows=daily_feature_rows,
        daily_performance_profile_rows=[],
        computed_at="2026-01-03T00:00:00+00:00",
        include_drift_quality=True,
        include_performance=False,
    )

    metrics = {row["metric_name"]: row["metric_value"] for row in result.drift_rows}
    assert set(metrics) == {"psi", "kl_divergence", "js_divergence"}
    assert metrics["psi"] > 10.0
    assert metrics["kl_divergence"] > 10.0
    assert metrics["js_divergence"] == pytest.approx(1.0, abs=1e-4)


def test_derive_refresh_result_handles_incompatible_edges_and_empty_counts() -> None:
    config = MonitorConfig(
        model_key="spark_hist_edge_cases",
        display_name="Spark Histogram Edge Cases",
        source_table="catalog.schema.inference",
        contract=InferenceContract(
            timestamp_col="event_ts",
            prediction_col="prediction",
            feature_columns=("amount", "empty_feat"),
        ),
        baseline=BaselinePolicy(kind="rolling", n_days=1),
    )
    metadata_list = [
        {
            "window_id": "w1",
            "baseline_kind": "rolling",
            "baseline_start": "2026-01-01",
            "baseline_end": "2026-01-01",
            "window_start": "2026-01-02",
            "window_end": "2026-01-02",
            "window_grain": "daily",
        }
    ]
    daily_feature_rows = [
        {
            "model_key": "spark_hist_edge_cases",
            "profile_date": "2026-01-01",
            "feature_name": "amount",
            "feature_kind": "numeric",
            "row_count": 100,
            "non_null_count": 100,
            "null_pct": 0.0,
            "mean": 0.5,
            "std": 0.25,
            "distribution_json": json.dumps(
                {"edges": [0, 1, 2], "counts": [100, 0], "sample_values": []}
            ),
        },
        {
            "model_key": "spark_hist_edge_cases",
            "profile_date": "2026-01-02",
            "feature_name": "amount",
            "feature_kind": "numeric",
            "row_count": 100,
            "non_null_count": 100,
            "null_pct": 0.0,
            "mean": 1.6,
            "std": 0.25,
            "distribution_json": json.dumps(
                {"edges": [0, 0.5, 1.5, 2], "counts": [0, 20, 80], "sample_values": []}
            ),
        },
        {
            "model_key": "spark_hist_edge_cases",
            "profile_date": "2026-01-01",
            "feature_name": "empty_feat",
            "feature_kind": "numeric",
            "row_count": 10,
            "non_null_count": 0,
            "null_pct": 100.0,
            "mean": None,
            "std": None,
            "distribution_json": json.dumps(
                {"edges": [0, 1, 2], "counts": [0, 0], "sample_values": []}
            ),
        },
        {
            "model_key": "spark_hist_edge_cases",
            "profile_date": "2026-01-02",
            "feature_name": "empty_feat",
            "feature_kind": "numeric",
            "row_count": 10,
            "non_null_count": 10,
            "null_pct": 0.0,
            "mean": 1.0,
            "std": 0.1,
            "distribution_json": json.dumps(
                {"edges": [0, 1, 2], "counts": [5, 5], "sample_values": []}
            ),
        },
    ]

    result = derive_refresh_result_from_daily_profiles(
        config=config,
        metadata_list=metadata_list,
        daily_quality_profile_rows=[],
        daily_feature_profile_rows=daily_feature_rows,
        daily_performance_profile_rows=[],
        computed_at="2026-01-03T00:00:00+00:00",
        include_drift_quality=True,
        include_performance=False,
    )

    features = {row["feature_name"] for row in result.drift_rows}
    assert features == {"amount"}
    metrics = {row["metric_name"]: row["metric_value"] for row in result.drift_rows}
    assert metrics["psi"] > 1.0
    assert np.isfinite(metrics["kl_divergence"])
    assert np.isfinite(metrics["js_divergence"])


def test_point_mass_histograms_detect_shifts_and_preserve_zero_for_identical() -> None:
    # Shifted point masses must land in distinct bins rather than collapsing into one bin.
    point_5 = NumericHistogram(edges=np.array([5.0, 5.0]), counts=np.array([100.0]))
    point_10 = NumericHistogram(edges=np.array([10.0, 10.0]), counts=np.array([100.0]))

    psi, kl, js = compute_histogram_distribution_metrics(point_5, point_10)
    ks = compute_histogram_ks(point_5, point_10)
    assert np.isfinite(psi) and psi > 10.0
    assert np.isfinite(kl) and kl > 10.0
    assert js == pytest.approx(1.0, abs=1e-4)
    assert ks == pytest.approx(1.0, abs=1e-6)

    # Endpoint point mass vs interval must also remain distinguishable.
    interval = NumericHistogram(edges=np.array([0.0, 10.0]), counts=np.array([100.0]))
    psi_ep, kl_ep, js_ep = compute_histogram_distribution_metrics(interval, point_10)
    ks_ep = compute_histogram_ks(interval, point_10)
    assert psi_ep > 1.0
    assert kl_ep > 0.5
    assert js_ep > 0.1
    assert ks_ep == pytest.approx(0.5, abs=1e-6)

    # Identical point masses remain zero drift via the compatible-edges fast path.
    psi_same, kl_same, js_same = compute_histogram_distribution_metrics(point_5, point_5)
    ks_same = compute_histogram_ks(point_5, point_5)
    assert psi_same == pytest.approx(0.0, abs=1e-9)
    assert kl_same == pytest.approx(0.0, abs=1e-9)
    assert js_same == pytest.approx(0.0, abs=1e-9)
    assert ks_same == pytest.approx(0.0, abs=1e-9)


@pytest.mark.parametrize(
    ("src_edges", "src_counts", "tgt_edges"),
    [
        ([2.0, 1.0, 0.0], [10.0, 10.0], [2.0, 1.0, 0.0]),
        ([0.0, 1.0, 2.0], [10.0, 10.0], [2.0, 1.0, 0.0]),
        ([0.0, float("nan"), 2.0], [10.0, 10.0], [0.0, 1.0, 2.0]),
        ([0.0, 1.0, 2.0], [10.0, float("inf")], [0.0, 1.0, 2.0]),
        ([0.0, 1.0, 2.0], [-1.0, 10.0], [0.0, 1.0, 2.0]),
        ([0.0, 1.0], [10.0, 10.0], [0.0, 1.0, 2.0]),
        ([0.0], [], [0.0, 1.0]),
    ],
)
def test_reproject_histogram_counts_rejects_malformed_inputs(
    src_edges: list[float],
    src_counts: list[float],
    tgt_edges: list[float],
) -> None:
    with pytest.raises(ValueError):
        reproject_histogram_counts(
            np.asarray(src_edges, dtype=float),
            np.asarray(src_counts, dtype=float),
            np.asarray(tgt_edges, dtype=float),
        )


def test_aggregate_numeric_profile_rows_keeps_all_rows_have_samples_with_all_null_day() -> None:
    rows = [
        {
            "row_count": 3,
            "non_null_count": 3,
            "mean": 2.0,
            "std": 1.0,
            "distribution_json": json.dumps({"sample_values": [1.0, 2.0, 3.0]}),
        },
        {
            "row_count": 5,
            "non_null_count": 0,
            "mean": None,
            "std": None,
            "distribution_json": json.dumps({}),
        },
    ]

    stats = _aggregate_numeric_profile_rows(rows)

    assert stats["all_rows_have_samples"] is True
    assert stats["sample_values"].tolist() == [1.0, 2.0, 3.0]
