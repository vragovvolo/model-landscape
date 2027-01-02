from __future__ import annotations

import json
import warnings

import numpy as np
import pandas as pd
import pytest

from model_landscape.analytics.drift import (
    HISTOGRAM_SCHEMA_VERSION,
    NumericHistogram,
    _merge_common_edges,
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
    build_daily_feature_profile_rows,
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


def test_histogram_metrics_are_translation_invariant_for_disjoint_and_overlapping_supports() -> (
    None
):
    base_a = np.linspace(0.0, 1.0, 11)
    base_b = np.linspace(3.0, 4.0, 11)
    counts = np.full(10, 10.0)

    h_a0 = NumericHistogram(edges=base_a, counts=counts)
    h_b0 = NumericHistogram(edges=base_b, counts=counts)
    assert not histogram_edges_compatible(h_a0.edges, h_b0.edges)
    ref_psi, ref_kl, ref_js = compute_histogram_distribution_metrics(h_a0, h_b0)
    ref_ks = compute_histogram_ks(h_a0, h_b0)
    assert ref_ks == pytest.approx(1.0, abs=1e-9)
    assert ref_psi > 10.0
    assert ref_js == pytest.approx(1.0, abs=1e-4)

    for offset in (1_000_000.0, -1_000_000.0):
        h_a = NumericHistogram(edges=base_a + offset, counts=counts)
        h_b = NumericHistogram(edges=base_b + offset, counts=counts)
        assert not histogram_edges_compatible(h_a.edges, h_b.edges)
        psi, kl, js = compute_histogram_distribution_metrics(h_a, h_b)
        ks = compute_histogram_ks(h_a, h_b)
        assert psi == pytest.approx(ref_psi, rel=1e-6, abs=1e-6)
        assert kl == pytest.approx(ref_kl, rel=1e-6, abs=1e-6)
        assert js == pytest.approx(ref_js, rel=1e-6, abs=1e-6)
        assert ks == pytest.approx(ref_ks, abs=1e-6)

    ov_a = np.linspace(0.0, 1.0, 11)
    ov_b = np.linspace(0.25, 1.25, 11)
    counts_a = np.arange(1.0, 11.0)
    counts_b = np.arange(10.0, 0.0, -1.0)
    ov_ref_psi, ov_ref_kl, ov_ref_js = compute_histogram_distribution_metrics(
        NumericHistogram(edges=ov_a, counts=counts_a),
        NumericHistogram(edges=ov_b, counts=counts_b),
    )
    ov_ref_ks = compute_histogram_ks(
        NumericHistogram(edges=ov_a, counts=counts_a),
        NumericHistogram(edges=ov_b, counts=counts_b),
    )

    for offset in (1_000_000.0, -1_000_000.0):
        h_a = NumericHistogram(edges=ov_a + offset, counts=counts_a)
        h_b = NumericHistogram(edges=ov_b + offset, counts=counts_b)
        assert not histogram_edges_compatible(h_a.edges, h_b.edges)
        psi, kl, js = compute_histogram_distribution_metrics(h_a, h_b)
        ks = compute_histogram_ks(h_a, h_b)
        assert psi == pytest.approx(ov_ref_psi, rel=1e-6, abs=1e-6)
        assert kl == pytest.approx(ov_ref_kl, rel=1e-6, abs=1e-6)
        assert js == pytest.approx(ov_ref_js, rel=1e-6, abs=1e-6)
        assert ks == pytest.approx(ov_ref_ks, abs=1e-6)


def test_histogram_metrics_are_positive_scale_invariant() -> None:
    base_a = np.linspace(0.0, 1.0, 11)
    base_b = np.linspace(0.4, 1.4, 11)
    counts_a = np.array([5.0, 10.0, 15.0, 20.0, 25.0, 20.0, 15.0, 10.0, 5.0, 5.0])
    counts_b = counts_a[::-1].copy()

    ref_h_a = NumericHistogram(edges=base_a, counts=counts_a)
    ref_h_b = NumericHistogram(edges=base_b, counts=counts_b)
    ref_psi, ref_kl, ref_js = compute_histogram_distribution_metrics(ref_h_a, ref_h_b)
    ref_ks = compute_histogram_ks(ref_h_a, ref_h_b)

    for scale in (1e-9, 1e-6, 1e6):
        h_a = NumericHistogram(edges=base_a * scale, counts=counts_a)
        h_b = NumericHistogram(edges=base_b * scale, counts=counts_b)
        assert not histogram_edges_compatible(h_a.edges, h_b.edges)
        psi, kl, js = compute_histogram_distribution_metrics(h_a, h_b)
        ks = compute_histogram_ks(h_a, h_b)
        assert psi == pytest.approx(ref_psi, rel=1e-6, abs=1e-6)
        assert kl == pytest.approx(ref_kl, rel=1e-6, abs=1e-6)
        assert js == pytest.approx(ref_js, rel=1e-6, abs=1e-6)
        assert ks == pytest.approx(ref_ks, abs=1e-6)

    tiny_a = NumericHistogram(edges=base_a * 1e-9, counts=counts_a)
    tiny_b = NumericHistogram(edges=(base_a + 3.0) * 1e-9, counts=counts_a)
    assert not histogram_edges_compatible(tiny_a.edges, tiny_b.edges)
    tiny_psi, _, _ = compute_histogram_distribution_metrics(tiny_a, tiny_b)
    assert tiny_psi > 10.0
    assert compute_histogram_ks(tiny_a, tiny_b) == pytest.approx(1.0, abs=1e-6)


def test_histogram_compatibility_and_merge_edge_cases() -> None:
    narrow = 1_000_000.0 + np.linspace(0.0, 1e-4, 11)
    assert not histogram_edges_compatible(narrow, narrow + 1e-4)
    assert not histogram_edges_compatible(narrow, narrow + 5e-6)
    assert histogram_edges_compatible(narrow, narrow + 1e-9)

    assert not histogram_edges_compatible(np.array([1e-10, 1e-10]), np.array([2e-10, 2e-10]))
    assert not histogram_edges_compatible(np.array([0.0, 0.0]), np.array([1e-12, 1e-12]))
    assert not histogram_edges_compatible(np.array([1e6, 1e6]), np.array([1e6 + 3.0, 1e6 + 3.0]))
    assert histogram_edges_compatible(np.array([1e6, 1e6]), np.array([1e6 + 1e-10, 1e6 + 1e-10]))
    assert not histogram_edges_compatible(np.array([5.0, 5.0]), np.array([5.0, 6.0]))
    assert not histogram_edges_compatible(np.array([0.0, np.nan]), np.array([0.0, np.nan]))
    assert not histogram_edges_compatible(np.array([2.0, 1.0]), np.array([2.0, 1.0]))

    merged_tiny = _merge_common_edges([np.array([1e-10, 1e-10]), np.array([2e-10, 2e-10])])
    assert len(merged_tiny) == 3
    assert merged_tiny[0] == pytest.approx(1e-10)
    assert merged_tiny[-1] == pytest.approx(2e-10)

    merged_large = _merge_common_edges(
        [1e12 + np.array([0.0, 1.0, 2.0]), 1e12 + np.array([3.0, 4.0, 5.0])]
    )
    assert len(merged_large) == 6

    tiny_const_a = NumericHistogram(edges=np.array([1e-10, 1e-10]), counts=np.array([50.0]))
    tiny_const_b = NumericHistogram(edges=np.array([2e-10, 2e-10]), counts=np.array([50.0]))
    assert compute_histogram_ks(tiny_const_a, tiny_const_b) == pytest.approx(1.0, abs=1e-9)


def test_histogram_metrics_identity_symmetry_and_reprojection_mass_conservation() -> None:
    for offset in (0.0, 1_000_000.0):
        for scale in (1e-6, 1.0):
            edges = offset + scale * np.array([0.0, 1.0, 3.0, 6.0])
            hist = NumericHistogram(edges=edges, counts=np.array([10.0, 35.0, 55.0]))
            psi, kl, js = compute_histogram_distribution_metrics(hist, hist)
            ks = compute_histogram_ks(hist, hist)
            assert psi == pytest.approx(0.0, abs=1e-12)
            assert kl == pytest.approx(0.0, abs=1e-12)
            assert js == pytest.approx(0.0, abs=1e-12)
            assert ks == pytest.approx(0.0, abs=1e-12)

    h1 = NumericHistogram(
        edges=np.array([0.0, 1.0, 4.0, 5.0]),
        counts=np.array([30.0, 50.0, 20.0]),
    )
    h2 = NumericHistogram(
        edges=np.array([0.5, 2.0, 3.5, 6.0]),
        counts=np.array([10.0, 60.0, 30.0]),
    )
    psi_12, _, js_12 = compute_histogram_distribution_metrics(h1, h2)
    psi_21, _, js_21 = compute_histogram_distribution_metrics(h2, h1)
    assert psi_12 == pytest.approx(psi_21, rel=1e-9, abs=1e-12)
    assert js_12 == pytest.approx(js_21, rel=1e-9, abs=1e-12)
    assert compute_histogram_ks(h1, h2) == pytest.approx(compute_histogram_ks(h2, h1), abs=1e-12)

    common = _merge_common_edges([h1.edges, h2.edges])
    assert reproject_histogram_counts(h1.edges, h1.counts, common).sum() == pytest.approx(
        h1.total_count
    )
    assert reproject_histogram_counts(h2.edges, h2.counts, common).sum() == pytest.approx(
        h2.total_count
    )


def test_histogram_edges_compatible_degenerate_interior_and_large_offset_shifts() -> None:
    # Shared zero-width interior bins require ULP-tight matching rather than neighbor width.
    base_zero = np.array([0.0, 5.0, 5.0, 10.0])
    assert not histogram_edges_compatible(base_zero, np.array([0.0, 5.00001, 5.00001, 10.0]))
    assert not histogram_edges_compatible(base_zero, np.array([0.0, 5.0, 5.0001, 10.0]))
    assert histogram_edges_compatible(base_zero, np.array([0.0, 5.0 + 1e-15, 5.0 + 1e-15, 10.0]))

    # 20% and 7% bin shifts at offset 1e12 must be rejected for both narrow and unit bins.
    narrow_1e12 = 1e12 + np.linspace(0.0, 0.1, 11)
    assert not histogram_edges_compatible(narrow_1e12, narrow_1e12 + 0.002)
    assert not histogram_edges_compatible(narrow_1e12, narrow_1e12 + 0.0007)

    unit_1e12 = 1e12 + np.linspace(0.0, 10.0, 11)
    assert not histogram_edges_compatible(unit_1e12, unit_1e12 + 0.2)
    assert not histogram_edges_compatible(unit_1e12, unit_1e12 + 0.07)

    # Explicit rtol=0.0 honors atol (still capped at 1% of local bin width for positive spans).
    assert histogram_edges_compatible(
        np.array([0.0, 1.0]), np.array([0.0, 1.0 + 5e-9]), rtol=0.0, atol=1e-8
    )
    assert not histogram_edges_compatible(
        np.array([0.0, 1.0]), np.array([0.0, 1.0 + 5e-8]), rtol=0.0, atol=1e-8
    )
    assert histogram_edges_compatible(
        np.array([5.0, 5.0]), np.array([5.0 + 5e-9, 5.0 + 5e-9]), rtol=0.0, atol=1e-8
    )
    assert not histogram_edges_compatible(
        np.array([5.0, 5.0]), np.array([5.0 + 5e-8, 5.0 + 5e-8]), rtol=0.0, atol=1e-8
    )
    assert not histogram_edges_compatible(
        np.array([0.0, 1.0]), np.array([0.0, 1.0 + 1e-12]), rtol=0.0, atol=0.0
    )


@pytest.mark.parametrize(
    "bad_version",
    [None, "1", "99", 99, 0, True, False, 1.0, 1.5, [1], {"version": 1}],
)
def test_parse_numeric_histogram_rejects_invalid_or_null_schema_version(
    bad_version: object,
) -> None:
    payload = {
        "schema_version": bad_version,
        "edges": [0.0, 1.0, 2.0],
        "counts": [40, 60],
        "sample_values": [],
    }

    assert parse_numeric_histogram(payload) is None
    assert parse_numeric_histogram(json.dumps(payload)) is None


def test_parse_numeric_histogram_accepts_absent_key_and_integer_schema_version() -> None:
    unversioned = {"edges": [0.0, 1.0, 2.0], "counts": [40, 60]}
    versioned = {
        "schema_version": HISTOGRAM_SCHEMA_VERSION,
        "edges": [0.0, 1.0, 2.0],
        "counts": [40, 60],
    }

    for candidate in (unversioned, json.dumps(unversioned), versioned, json.dumps(versioned)):
        parsed = parse_numeric_histogram(candidate)
        assert parsed is not None
        assert parsed.schema_version == HISTOGRAM_SCHEMA_VERSION
        assert parsed.total_count == 100.0


def test_daily_profile_drift_detects_binary_two_value_and_disjoint_epoch_shifts() -> None:
    config = MonitorConfig(
        model_key="binary_drift",
        display_name="Binary and Epoch Drift",
        source_table="catalog.schema.inference",
        contract=InferenceContract(
            timestamp_col="event_ts",
            prediction_col="prediction",
            feature_columns=("binary_5_to_95", "int_1_2_swap", "epoch_seconds"),
        ),
        baseline=BaselinePolicy(kind="rolling", n_days=1),
    )
    n_rows = 201
    baseline_df = pd.DataFrame(
        {
            "event_ts": pd.date_range("2026-01-01 00:00:00", periods=n_rows, freq="min"),
            "prediction": np.full(n_rows, 0.25),
            "binary_5_to_95": [0] * 191 + [1] * 10,
            "int_1_2_swap": [1] * 181 + [2] * 20,
            "epoch_seconds": 1_700_000_000.0 + np.linspace(0.0, 8000.0, n_rows),
        }
    )
    current_df = pd.DataFrame(
        {
            "event_ts": pd.date_range("2026-01-02 00:00:00", periods=n_rows, freq="min"),
            "prediction": np.full(n_rows, 0.75),
            "binary_5_to_95": [0] * 10 + [1] * 191,
            "int_1_2_swap": [1] * 20 + [2] * 181,
            "epoch_seconds": 1_700_000_000.0 + np.linspace(8000.0, 16000.0, n_rows),
        }
    )
    inference_df = pd.concat([baseline_df, current_df], ignore_index=True)

    daily_feature_rows = build_daily_feature_profile_rows(
        config=config,
        inference_df=inference_df,
        computed_at="2026-01-03T00:00:00+00:00",
    )

    # Confirm the two-value features serialize to 1-bin histograms so this test exercises the guard.
    for feature_name in ("binary_5_to_95", "int_1_2_swap"):
        feature_histograms = [
            json.loads(str(row["distribution_json"]))
            for row in daily_feature_rows
            if row["feature_name"] == feature_name
        ]
        assert len(feature_histograms) == 2
        assert all(len(payload["counts"]) == 1 for payload in feature_histograms)

    metadata_list = [
        {
            "window_id": "binary_drift|rolling|2026-01-01|2026-01-01|2026-01-02|2026-01-02",
            "baseline_kind": "rolling",
            "baseline_start": "2026-01-01",
            "baseline_end": "2026-01-01",
            "window_start": "2026-01-02",
            "window_end": "2026-01-02",
            "window_grain": "daily",
        }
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

    psi_by_feature = {
        str(row["feature_name"]): float(row["metric_value"])
        for row in result.drift_rows
        if row["metric_name"] == "psi"
    }
    assert psi_by_feature["binary_5_to_95"] > 4.0
    assert psi_by_feature["int_1_2_swap"] > 3.0
    assert psi_by_feature["epoch_seconds"] > 20.0

    assert any(
        row["feature_name"] == "binary_5_to_95"
        and row["metric_name"] == "psi"
        and row["severity"] == "critical"
        for row in result.incident_rows
    )
    assert any(
        row["feature_name"] == "binary_5_to_95"
        and row["metric_name"] == "psi"
        and row["event_type"] == "opened"
        for row in result.incident_history_rows
    )
