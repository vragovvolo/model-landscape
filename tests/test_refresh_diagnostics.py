from __future__ import annotations

from datetime import UTC, datetime

from model_landscape.services.refresh_diagnostics import build_refresh_diagnostics


def test_build_refresh_diagnostics_reports_no_runs_cleanly() -> None:
    diagnostics = build_refresh_diagnostics([])

    assert diagnostics["state"] == "no_runs"
    assert diagnostics["summary"]["dominant_bottleneck"] == "No Runs Yet"
    assert diagnostics["summary"]["compute_footprint"] == "No compute footprint data yet"
    assert diagnostics["summary"]["recommendations"] == [
        "Run the first refresh to start collecting diagnostics."
    ]


def test_build_refresh_diagnostics_classifies_source_scan_bound_runs() -> None:
    runs = [
        {
            "status": "completed",
            "scope": "drift_quality",
            "started_at": "2026-01-21T10:00:00",
            "source_metadata_ms": 220_000,
            "daily_profiles_ms": 90_000,
            "derivation_ms": 80_000,
            "persistence_ms": 50_000,
            "total_duration_ms": 440_000,
            "rows_scanned": 2_000_000,
        },
        {
            "status": "completed",
            "scope": "drift_quality",
            "started_at": "2026-01-20T10:00:00",
            "source_metadata_ms": 240_000,
            "daily_profiles_ms": 80_000,
            "derivation_ms": 70_000,
            "persistence_ms": 50_000,
            "total_duration_ms": 440_000,
            "rows_scanned": 2_500_000,
        },
        {
            "status": "completed",
            "scope": "drift_quality",
            "started_at": "2026-01-19T10:00:00",
            "source_metadata_ms": 210_000,
            "daily_profiles_ms": 95_000,
            "derivation_ms": 85_000,
            "persistence_ms": 50_000,
            "total_duration_ms": 440_000,
            "rows_scanned": 1_800_000,
        },
    ]

    diagnostics = build_refresh_diagnostics(runs)

    assert diagnostics["state"] == "ready"
    assert diagnostics["summary"]["dominant_bottleneck"] == "Source Scan Bound"
    assert diagnostics["summary"]["compute_footprint"] == "Low"
    assert "Source scans dominate" in diagnostics["summary"]["recommendations"][0]
    assert diagnostics["recent_runs"][0]["bottleneck_category"] == "source_scan_bound"


def test_build_refresh_diagnostics_detects_degrading_trend() -> None:
    runs = [
        {
            "status": "completed",
            "scope": "drift_quality",
            "started_at": f"2026-01-{day:02d}T10:00:00",
            "source_metadata_ms": duration // 4,
            "daily_profiles_ms": duration // 4,
            "derivation_ms": duration // 4,
            "persistence_ms": duration // 4,
            "total_duration_ms": duration,
        }
        for day, duration in (
            (21, 240_000),
            (20, 250_000),
            (19, 260_000),
            (18, 270_000),
            (17, 280_000),
            (16, 180_000),
            (15, 190_000),
            (14, 200_000),
        )
    ]

    diagnostics = build_refresh_diagnostics(runs)

    assert diagnostics["summary"]["trend"] == "Degrading"


def test_build_refresh_diagnostics_flags_elevated_compute_footprint() -> None:
    runs = [
        {
            "status": "completed",
            "scope": "drift_quality",
            "started_at": "2026-01-21T10:00:00",
            "source_metadata_ms": 200_000,
            "daily_profiles_ms": 200_000,
            "derivation_ms": 200_000,
            "persistence_ms": 100_000,
            "total_duration_ms": 700_000,
            "rows_scanned": 6_500_000,
        },
        {
            "status": "completed",
            "scope": "drift_quality",
            "started_at": "2026-01-20T10:00:00",
            "source_metadata_ms": 180_000,
            "daily_profiles_ms": 180_000,
            "derivation_ms": 180_000,
            "persistence_ms": 80_000,
            "total_duration_ms": 620_000,
            "rows_scanned": 5_100_000,
        },
        {
            "status": "completed",
            "scope": "drift_quality",
            "started_at": "2026-01-19T10:00:00",
            "source_metadata_ms": 170_000,
            "daily_profiles_ms": 170_000,
            "derivation_ms": 170_000,
            "persistence_ms": 80_000,
            "total_duration_ms": 590_000,
            "rows_scanned": 4_900_000,
        },
    ]

    diagnostics = build_refresh_diagnostics(runs)

    assert diagnostics["summary"]["compute_footprint"] == "Elevated"


def test_build_refresh_diagnostics_flags_failure_heavy_history() -> None:
    runs = [
        {
            "status": "failed",
            "scope": "bootstrap",
            "started_at": "2026-01-21T10:00:00",
            "total_duration_ms": 0,
        },
        {
            "status": "failed",
            "scope": "bootstrap",
            "started_at": "2026-01-20T10:00:00",
            "total_duration_ms": 0,
        },
        {
            "status": "completed",
            "scope": "drift_quality",
            "started_at": "2026-01-19T10:00:00",
            "source_metadata_ms": 40_000,
            "daily_profiles_ms": 120_000,
            "derivation_ms": 40_000,
            "persistence_ms": 20_000,
            "total_duration_ms": 220_000,
        },
    ]

    diagnostics = build_refresh_diagnostics(runs)

    assert diagnostics["state"] == "insufficient_data"
    assert diagnostics["summary"]["success_rate_pct"] == 33.3
    assert diagnostics["summary"]["recommendations"][0].startswith(
        "Recent failures limit timing guidance"
    )


def test_build_refresh_diagnostics_derives_duration_for_timestamp_only_completed_runs() -> None:
    runs = [
        {
            "run_id": f"run-{index}",
            "status": "completed",
            "scope": "drift_quality",
            "started_at": f"2026-01-2{index}T10:00:00+00:00",
            "completed_at": f"2026-01-2{index}T10:01:00+00:00",
        }
        for index in (4, 3, 2, 1)
    ]

    diagnostics = build_refresh_diagnostics(runs)

    assert diagnostics["state"] == "incomplete_telemetry"
    assert diagnostics["summary"]["success_rate_pct"] == 100.0
    assert diagnostics["summary"]["successful_run_count"] == 4
    assert diagnostics["summary"]["median_duration_ms"] == 60_000
    assert diagnostics["summary"]["dominant_bottleneck"] == "Incomplete Telemetry"
    assert diagnostics["summary"]["compute_footprint"] == "Low"
    recommendations = diagnostics["summary"]["recommendations"]
    assert recommendations
    assert "stage timing telemetry is unavailable" in recommendations[0].lower()
    for misleading in (
        "source scans dominate",
        "daily profile generation dominates",
        "window derivation dominates",
        "persistence dominates",
        "no single stage dominates",
        "recent failures",
    ):
        assert all(misleading not in item.lower() for item in recommendations)
    assert all(run["total_duration_ms"] == 60_000 for run in diagnostics["recent_runs"])
    assert all(run["dominant_stage"] == "Unavailable" for run in diagnostics["recent_runs"])
    assert all(
        run["bottleneck_category"] == "incomplete_telemetry" for run in diagnostics["recent_runs"]
    )


def test_build_refresh_diagnostics_marks_untimed_completed_runs_as_incomplete_telemetry() -> None:
    runs = [
        {
            "run_id": f"run-{index}",
            "status": "completed",
            "scope": "drift_quality",
        }
        for index in range(4)
    ]

    diagnostics = build_refresh_diagnostics(runs)

    assert diagnostics["state"] == "incomplete_telemetry"
    assert diagnostics["summary"]["success_rate_pct"] == 100.0
    assert diagnostics["summary"]["successful_run_count"] == 4
    assert diagnostics["summary"]["median_duration_ms"] == 0
    assert diagnostics["summary"]["compute_footprint_category"] == "no_data"
    assert diagnostics["summary"]["dominant_bottleneck"] == "Incomplete Telemetry"
    assert all(
        "recent failures" not in item.lower() for item in diagnostics["summary"]["recommendations"]
    )


def test_build_refresh_diagnostics_handles_mixed_timestamps_and_zero_duration() -> None:
    runs = [
        {
            "status": "completed",
            "scope": "drift_quality",
            "started_at": datetime(2026, 1, 21, 10, 0, 0, tzinfo=UTC),
            "completed_at": datetime(2026, 1, 21, 10, 1, 0, tzinfo=UTC),
            "total_duration_ms": 0,
            "source_metadata_ms": float("nan"),
        },
        {
            "status": "completed",
            "scope": "drift_quality",
            "started_at": "2026-01-20 10:00:00",
            "completed_at": "2026-01-20T10:01:00Z",
            "total_duration_ms": None,
        },
        {
            "status": "completed",
            "scope": "drift_quality",
            "started_at": "2026-01-19T10:05:00+00:00",
            "completed_at": "2026-01-19T10:00:00+00:00",
            "total_duration_ms": None,
        },
    ]

    diagnostics = build_refresh_diagnostics(runs)

    assert diagnostics["state"] == "incomplete_telemetry"
    assert diagnostics["summary"]["success_rate_pct"] == 100.0
    assert diagnostics["summary"]["median_duration_ms"] == 60_000
    assert diagnostics["recent_runs"][0]["total_duration_ms"] == 60_000
    assert diagnostics["recent_runs"][1]["total_duration_ms"] == 60_000
    assert diagnostics["recent_runs"][2]["total_duration_ms"] == 0


def test_build_refresh_diagnostics_flags_all_failed_runs_as_failure_heavy() -> None:
    runs = [
        {
            "status": "failed",
            "scope": "bootstrap",
            "started_at": f"2026-01-2{index}T10:00:00+00:00",
            "completed_at": f"2026-01-2{index}T10:00:10+00:00",
        }
        for index in (3, 2, 1)
    ]

    diagnostics = build_refresh_diagnostics(runs)

    assert diagnostics["state"] == "failure_heavy"
    assert diagnostics["summary"]["success_rate_pct"] == 0.0
    assert diagnostics["summary"]["median_duration_ms"] == 0
    assert diagnostics["summary"]["recommendations"][0].startswith(
        "Recent failures limit timing guidance"
    )


def test_build_refresh_diagnostics_handles_pandas_na_zero_timings_and_mixed_history() -> None:
    import numpy as np
    import pandas as pd

    # Nullable PyArrow/Int64 pd.NA, pd.NaT, np.bool_, and all-zero timings must not crash.
    na_runs = [
        {
            "run_id": f"na-{idx}",
            "status": "completed",
            "scope": pd.NA,
            "started_at": pd.NaT,
            "completed_at": pd.NaT,
            "source_metadata_ms": pd.NA,
            "daily_profiles_ms": 0,
            "derivation_ms": np.bool_(True),
            "persistence_ms": 0,
            "total_duration_ms": 0,
            "rows_scanned": pd.NA,
        }
        for idx in range(4)
    ]
    na_diag = build_refresh_diagnostics(na_runs)
    assert na_diag["state"] == "incomplete_telemetry"
    assert na_diag["summary"]["success_rate_pct"] == 100.0
    assert na_diag["summary"]["median_duration_ms"] == 0
    assert all(run["rows_scanned"] == 0 for run in na_diag["recent_runs"])

    # Mixed history: 1 legacy timestamp-only run + 3 stage-timed runs reaches "ready".
    mixed_runs = [
        {
            "status": "completed",
            "scope": "drift_quality",
            "started_at": f"2026-01-2{idx}T10:00:00+00:00",
            "completed_at": f"2026-01-2{idx}T10:00:10+00:00",
            "source_metadata_ms": 1000,
            "daily_profiles_ms": 7000,
            "derivation_ms": 1000,
            "persistence_ms": 1000,
            "total_duration_ms": 10_000,
        }
        for idx in (4, 3, 2)
    ] + [
        {
            "status": "completed",
            "scope": "drift_quality",
            "started_at": "2026-01-21T10:00:00+00:00",
            "completed_at": "2026-01-21T10:01:00+00:00",
            "source_metadata_ms": pd.NA,
            "total_duration_ms": pd.NA,
        }
    ]
    mixed_diag = build_refresh_diagnostics(mixed_runs)
    assert mixed_diag["state"] == "ready"
    assert mixed_diag["summary"]["dominant_bottleneck"] == "Daily Profiles Bound"

    # Mixed failure (<60% success) with >=3 legacy timestamp-only completed runs stays aligned.
    mixed_fail_runs = [
        {
            "status": "completed",
            "scope": "drift_quality",
            "started_at": f"2026-01-2{idx}T10:00:00+00:00",
            "completed_at": f"2026-01-2{idx}T10:01:00+00:00",
        }
        for idx in (1, 2, 3)
    ] + [{"status": "failed", "scope": "drift_quality"} for _ in range(5)]
    mixed_fail_diag = build_refresh_diagnostics(mixed_fail_runs)
    assert mixed_fail_diag["state"] == "incomplete_telemetry"
    assert mixed_fail_diag["summary"]["dominant_bottleneck_category"] == "incomplete_telemetry"


def test_build_refresh_diagnostics_marks_partial_stage_telemetry_as_incomplete() -> None:
    runs = [
        {
            "run_id": f"partial-{index}",
            "status": "completed",
            "scope": "drift_quality",
            "started_at": "2026-11-01T00:00:00Z",
            "completed_at": "2026-11-01T00:01:00Z",
            "source_metadata_ms": 100,
            "total_duration_ms": None,
        }
        for index in range(3)
    ]

    diagnostics = build_refresh_diagnostics(runs)

    assert diagnostics["state"] == "incomplete_telemetry"
    assert diagnostics["summary"]["median_duration_ms"] == 60_000
    assert diagnostics["summary"]["dominant_bottleneck_category"] == "incomplete_telemetry"
    assert diagnostics["summary"]["dominant_bottleneck"] == "Incomplete Telemetry"
    assert all(run["total_duration_ms"] == 60_000 for run in diagnostics["recent_runs"])
    assert all(
        run["bottleneck_category"] == "incomplete_telemetry" for run in diagnostics["recent_runs"]
    )
    assert all(run["dominant_stage"] == "Unavailable" for run in diagnostics["recent_runs"])

    negative_runs = [
        {
            "run_id": f"neg-{index}",
            "status": "completed",
            "scope": "drift_quality",
            "started_at": "2026-11-01T00:00:00Z",
            "completed_at": "2026-11-01T00:01:00Z",
            "source_metadata_ms": 100,
            "daily_profiles_ms": -10,
            "derivation_ms": 0,
            "persistence_ms": 0,
        }
        for index in range(3)
    ]
    negative_diag = build_refresh_diagnostics(negative_runs)
    assert negative_diag["state"] == "incomplete_telemetry"
    assert negative_diag["summary"]["median_duration_ms"] == 60_000
    assert negative_diag["summary"]["dominant_bottleneck_category"] == "incomplete_telemetry"


def test_build_refresh_diagnostics_accepts_complete_stages_with_measured_zeros() -> None:
    runs = [
        {
            "run_id": f"zero-stage-{index}",
            "status": "completed",
            "scope": "drift_quality",
            "started_at": f"2026-11-0{index + 1}T00:00:00Z",
            "completed_at": f"2026-11-0{index + 1}T00:00:01Z",
            "source_metadata_ms": 100,
            "daily_profiles_ms": 0,
            "derivation_ms": 0,
            "persistence_ms": 0,
        }
        for index in range(3)
    ]

    diagnostics = build_refresh_diagnostics(runs)

    assert diagnostics["state"] == "ready"
    assert diagnostics["summary"]["median_duration_ms"] == 100
    assert diagnostics["summary"]["dominant_bottleneck_category"] == "source_scan_bound"
    assert diagnostics["summary"]["dominant_bottleneck"] == "Source Scan Bound"
    assert all(run["total_duration_ms"] == 100 for run in diagnostics["recent_runs"])
    assert all(
        run["bottleneck_category"] == "source_scan_bound" for run in diagnostics["recent_runs"]
    )
    assert all(run["source_metadata_pct"] == 100.0 for run in diagnostics["recent_runs"])


def test_build_refresh_diagnostics_prefers_explicit_total_over_partial_stages() -> None:
    runs = [
        {
            "run_id": f"explicit-total-{index}",
            "status": "completed",
            "scope": "drift_quality",
            "started_at": "2026-11-01T00:00:00Z",
            "completed_at": "2026-11-01T00:01:00Z",
            "source_metadata_ms": 100,
            "total_duration_ms": 45_000,
        }
        for index in range(3)
    ]

    diagnostics = build_refresh_diagnostics(runs)

    assert diagnostics["state"] == "incomplete_telemetry"
    assert diagnostics["summary"]["median_duration_ms"] == 45_000
    assert diagnostics["summary"]["dominant_bottleneck_category"] == "incomplete_telemetry"
    assert all(run["total_duration_ms"] == 45_000 for run in diagnostics["recent_runs"])


def test_build_refresh_diagnostics_preserves_partial_failed_and_skipped_runs() -> None:
    failed_runs = [
        {
            "run_id": "fail-no-completed",
            "status": "failed",
            "scope": "drift_quality",
            "started_at": "2026-11-01T00:00:00Z",
            "source_metadata_ms": 100,
        },
        {
            "run_id": "fail-with-completed",
            "status": "failed",
            "scope": "drift_quality",
            "started_at": "2026-11-01T00:00:00Z",
            "completed_at": "2026-11-01T00:00:10Z",
            "source_metadata_ms": 100,
        },
        {
            "run_id": "fail-untimed",
            "status": "failed",
            "scope": "drift_quality",
            "started_at": "2026-11-01T00:00:00Z",
        },
    ]

    failed_diag = build_refresh_diagnostics(failed_runs)

    assert failed_diag["state"] == "failure_heavy"
    assert failed_diag["summary"]["dominant_bottleneck_category"] == "insufficient_data"
    assert failed_diag["summary"]["median_duration_ms"] == 0
    assert [run["total_duration_ms"] for run in failed_diag["recent_runs"]] == [100, 10_000, 0]
    assert all(
        run["bottleneck_category"] == "insufficient_data" for run in failed_diag["recent_runs"]
    )

    skipped_runs = [
        {
            "run_id": "skip-no-completed",
            "status": "skipped",
            "scope": "drift_quality",
            "started_at": "2026-11-01T00:00:00Z",
            "source_metadata_ms": 100,
        },
        {
            "run_id": "skip-with-completed",
            "status": "skipped",
            "scope": "drift_quality",
            "started_at": "2026-11-01T00:00:00Z",
            "completed_at": "2026-11-01T00:00:10Z",
            "source_metadata_ms": 100,
        },
    ]

    skipped_diag = build_refresh_diagnostics(skipped_runs)

    assert skipped_diag["state"] == "insufficient_data"
    assert skipped_diag["summary"]["dominant_bottleneck_category"] == "insufficient_data"
    assert skipped_diag["summary"]["median_duration_ms"] == 0
    assert [run["total_duration_ms"] for run in skipped_diag["recent_runs"]] == [100, 10_000]
    assert all(
        run["bottleneck_category"] == "insufficient_data" for run in skipped_diag["recent_runs"]
    )
