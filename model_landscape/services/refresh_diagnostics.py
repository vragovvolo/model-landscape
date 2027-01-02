from __future__ import annotations

import math
from collections import Counter
from datetime import UTC, datetime
from statistics import median
from typing import Any

_STAGES: tuple[tuple[str, str], ...] = (
    ("source_metadata_ms", "Source Metadata"),
    ("daily_profiles_ms", "Daily Profiles"),
    ("derivation_ms", "Derivation"),
    ("persistence_ms", "Persistence"),
)

_BOTTLENECK_LABELS = {
    "source_scan_bound": "Source Scan Bound",
    "daily_profiles_bound": "Daily Profiles Bound",
    "derivation_bound": "Derivation Bound",
    "persistence_bound": "Persistence Bound",
    "mixed": "Mixed",
    "incomplete_telemetry": "Incomplete Telemetry",
    "insufficient_data": "Insufficient Data",
    "no_runs": "No Runs Yet",
}

_TREND_LABELS = {
    "improving": "Improving",
    "stable": "Stable",
    "degrading": "Degrading",
    "not_enough_history": "Not Enough History",
}

_COMPUTE_FOOTPRINT_LABELS = {
    "no_data": "No compute footprint data yet",
    "low": "Low",
    "elevated": "Elevated",
    "high": "High",
}


def _is_missing_scalar(value: object) -> bool:
    if value is None:
        return True
    if isinstance(value, float):
        return not math.isfinite(value)
    return type(value).__name__ in {"NAType", "NaTType"}


def _safe_optional_int(value: object) -> int | None:
    if (
        _is_missing_scalar(value)
        or isinstance(value, bool)
        or type(value).__name__ in {"bool", "bool_"}
    ):
        return None
    if isinstance(value, str) and not value.strip():
        return None
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(numeric):
        return None
    return int(round(numeric))


def _safe_int(value: object) -> int:
    parsed = _safe_optional_int(value)
    return parsed if parsed is not None else 0


def _safe_str(value: object) -> str:
    if _is_missing_scalar(value):
        return ""
    return str(value).strip()


def _parse_timestamp(value: object) -> datetime | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        try:
            iso_text = value.isoformat()
        except (TypeError, ValueError):
            return None
        try:
            parsed = datetime.fromisoformat(iso_text)
        except ValueError:
            return None
    elif isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        if text.endswith(" UTC"):
            text = f"{text[:-4]}+00:00"
        try:
            parsed = datetime.fromisoformat(text)
        except ValueError:
            return None
    else:
        return None
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


def _timestamp_duration_ms(run: dict[str, Any]) -> int | None:
    started = _parse_timestamp(run.get("started_at"))
    completed = _parse_timestamp(run.get("completed_at"))
    if started is None or completed is None:
        return None
    elapsed_ms = int(round((completed - started).total_seconds() * 1000.0))
    if elapsed_ms < 0:
        return None
    return elapsed_ms


def _stage_timing_summary(run: dict[str, Any]) -> tuple[int, bool]:
    explicit_values = [_safe_optional_int(run.get(column)) for column, _ in _STAGES]
    has_complete_stages = all(value is not None and value >= 0 for value in explicit_values)
    positive_sum = sum(value for value in explicit_values if value is not None and value > 0)
    return positive_sum, has_complete_stages and positive_sum > 0


def _duration_ms(run: dict[str, Any]) -> int:
    total = _safe_optional_int(run.get("total_duration_ms"))
    if total is not None and total > 0:
        return total
    stage_sum, has_usable_stage_telemetry = _stage_timing_summary(run)
    if has_usable_stage_telemetry:
        return stage_sum
    derived_ms = _timestamp_duration_ms(run)
    if derived_ms is not None and derived_ms > 0:
        return derived_ms
    if stage_sum > 0:
        return stage_sum
    return 0


def _stage_breakdown(
    run: dict[str, Any], *, total_duration_ms: int
) -> dict[str, dict[str, float | int | str]]:
    if total_duration_ms <= 0:
        return {
            stage_key: {
                "label": stage_label,
                "ms": max(0, _safe_int(run.get(stage_key))),
                "share_pct": 0.0,
            }
            for stage_key, stage_label in _STAGES
        }
    breakdown: dict[str, dict[str, float | int | str]] = {}
    for stage_key, stage_label in _STAGES:
        stage_ms = max(0, _safe_int(run.get(stage_key)))
        breakdown[stage_key] = {
            "label": stage_label,
            "ms": stage_ms,
            "share_pct": round((stage_ms / total_duration_ms) * 100.0, 1),
        }
    return breakdown


def _classify_bottleneck(
    status: str,
    stage_breakdown: dict[str, dict[str, float | int | str]],
    *,
    total_duration_ms: int,
    has_stage_telemetry: bool,
) -> tuple[str, str]:
    if status != "completed":
        return "insufficient_data", "Insufficient Data"
    if not has_stage_telemetry or total_duration_ms <= 0:
        return "incomplete_telemetry", "Unavailable"
    dominant_stage_key = max(
        stage_breakdown, key=lambda key: float(stage_breakdown[key]["share_pct"])
    )
    dominant_share_pct = float(stage_breakdown[dominant_stage_key]["share_pct"])
    dominant_stage_label = str(stage_breakdown[dominant_stage_key]["label"])
    if dominant_share_pct < 45.0:
        return "mixed", dominant_stage_label
    category_map = {
        "source_metadata_ms": "source_scan_bound",
        "daily_profiles_ms": "daily_profiles_bound",
        "derivation_ms": "derivation_bound",
        "persistence_ms": "persistence_bound",
    }
    return category_map[dominant_stage_key], dominant_stage_label


def _recommendations_for_category(category: str) -> list[str]:
    recommendation_map = {
        "source_scan_bound": [
            "Source scans dominate. Check timestamp partitioning and monitor filters.",
            "For very large bootstraps, narrow the initial source range where possible.",
        ],
        "daily_profiles_bound": [
            "Daily profile generation dominates. Consider more Spark workers for this workload.",
            "For very wide monitors, reduced distribution mode is the next cost lever.",
        ],
        "derivation_bound": [
            "Window derivation dominates. Check affected-window churn and repair horizon size.",
            "For heavy bootstrap/backfill workloads, consider the optional separate bootstrap lane.",
        ],
        "persistence_bound": [
            "Persistence dominates. Check write amplification and the size of the repair/backfill span.",
            "If long repair windows are common, reduce unnecessary rewrites before increasing compute.",
        ],
        "mixed": [
            "No single stage dominates recent successful runs. Review raw stage timings before changing compute.",
        ],
        "incomplete_telemetry": [
            "Stage timing telemetry is unavailable for recent completed runs. Re-run control-plane setup and refresh to record stage durations before tuning compute.",
        ],
        "insufficient_data": [
            "Need at least 3 successful timed runs for stable diagnostics.",
        ],
        "no_runs": [
            "Run the first refresh to start collecting diagnostics.",
        ],
    }
    return recommendation_map.get(category, recommendation_map["insufficient_data"])


def _trend_label(successful_timed_runs: list[dict[str, Any]]) -> str:
    if len(successful_timed_runs) < 6:
        return "not_enough_history"
    recent = successful_timed_runs[:5]
    previous = successful_timed_runs[5:10]
    if len(previous) < 3:
        return "not_enough_history"
    recent_median = median(int(run["total_duration_ms"]) for run in recent)
    previous_median = median(int(run["total_duration_ms"]) for run in previous)
    if previous_median <= 0:
        return "not_enough_history"
    if recent_median <= previous_median * 0.85:
        return "improving"
    if recent_median >= previous_median * 1.15:
        return "degrading"
    return "stable"


def _compute_footprint(successful_timed_runs: list[dict[str, Any]]) -> tuple[str, str]:
    if not successful_timed_runs:
        return "no_data", _COMPUTE_FOOTPRINT_LABELS["no_data"]
    median_duration_ms = int(median(int(run["total_duration_ms"]) for run in successful_timed_runs))
    max_rows_scanned = max(_safe_int(run.get("rows_scanned")) for run in successful_timed_runs)
    if median_duration_ms >= 1_800_000 or max_rows_scanned >= 20_000_000:
        return "high", _COMPUTE_FOOTPRINT_LABELS["high"]
    if median_duration_ms >= 600_000 or max_rows_scanned >= 5_000_000:
        return "elevated", _COMPUTE_FOOTPRINT_LABELS["elevated"]
    return "low", _COMPUTE_FOOTPRINT_LABELS["low"]


def build_refresh_diagnostics(runs: list[dict[str, Any]] | None) -> dict[str, Any]:
    recent_runs = list(runs or [])
    if not recent_runs:
        return {
            "state": "no_runs",
            "summary": {
                "recent_run_count": 0,
                "successful_run_count": 0,
                "success_rate_pct": 0.0,
                "median_duration_ms": 0,
                "dominant_bottleneck": _BOTTLENECK_LABELS["no_runs"],
                "dominant_bottleneck_category": "no_runs",
                "trend": _TREND_LABELS["not_enough_history"],
                "compute_footprint": _COMPUTE_FOOTPRINT_LABELS["no_data"],
                "compute_footprint_category": "no_data",
                "recommendations": _recommendations_for_category("no_runs"),
            },
            "recent_runs": [],
        }

    diagnosed_runs: list[dict[str, Any]] = []
    for run in recent_runs:
        status = _safe_str(run.get("status")).lower()
        total_duration_ms = _duration_ms(run)
        _, has_stage_telemetry = _stage_timing_summary(run)
        stage_breakdown = _stage_breakdown(run, total_duration_ms=total_duration_ms)
        category, dominant_stage_label = _classify_bottleneck(
            status,
            stage_breakdown,
            total_duration_ms=total_duration_ms,
            has_stage_telemetry=has_stage_telemetry,
        )
        recommendation = _recommendations_for_category(category)[0]
        diagnosed_runs.append(
            {
                "run_id": _safe_str(run.get("run_id")),
                "scope": _safe_str(run.get("scope")),
                "status": _safe_str(run.get("status")),
                "started_at": run.get("started_at"),
                "completed_at": run.get("completed_at"),
                "total_duration_ms": total_duration_ms,
                "dominant_stage": dominant_stage_label,
                "bottleneck_category": category,
                "bottleneck_label": _BOTTLENECK_LABELS[category],
                "recommendation": recommendation,
                "source_metadata_pct": float(stage_breakdown["source_metadata_ms"]["share_pct"]),
                "daily_profiles_pct": float(stage_breakdown["daily_profiles_ms"]["share_pct"]),
                "derivation_pct": float(stage_breakdown["derivation_ms"]["share_pct"]),
                "persistence_pct": float(stage_breakdown["persistence_ms"]["share_pct"]),
                "rows_scanned": _safe_int(run.get("rows_scanned")),
            }
        )

    completed_runs = [run for run in diagnosed_runs if run["status"].lower() == "completed"]
    failed_runs = [run for run in diagnosed_runs if run["status"].lower() == "failed"]
    successful_timed_runs = [run for run in completed_runs if int(run["total_duration_ms"]) > 0]
    successful_stage_timed_runs = [
        run
        for run in successful_timed_runs
        if run["bottleneck_category"] not in {"incomplete_telemetry", "insufficient_data"}
    ]
    success_rate_pct = round((len(completed_runs) / max(len(diagnosed_runs), 1)) * 100.0, 1)
    if len(successful_stage_timed_runs) >= 3:
        category_counter = Counter(
            run["bottleneck_category"] for run in successful_stage_timed_runs
        )
        dominant_category = category_counter.most_common(1)[0][0]
        state = "ready"
    elif not completed_runs:
        dominant_category = "insufficient_data"
        state = "failure_heavy" if failed_runs else "insufficient_data"
    elif success_rate_pct < 60.0 and failed_runs:
        if not successful_timed_runs:
            dominant_category = "insufficient_data"
            state = "failure_heavy"
        elif not successful_stage_timed_runs and len(completed_runs) >= 3:
            dominant_category = "incomplete_telemetry"
            state = "incomplete_telemetry"
        else:
            dominant_category = "insufficient_data"
            state = "insufficient_data"
    elif len(completed_runs) >= 3 or not successful_stage_timed_runs:
        dominant_category = "incomplete_telemetry"
        state = "incomplete_telemetry"
    else:
        dominant_category = "insufficient_data"
        state = "insufficient_data"

    compute_footprint_category, compute_footprint_label = _compute_footprint(successful_timed_runs)
    recommendations = list(_recommendations_for_category(dominant_category))
    if success_rate_pct < 60.0 and failed_runs:
        recommendations.insert(
            0, "Recent failures limit timing guidance. Review recent error messages first."
        )
    summary = {
        "recent_run_count": len(diagnosed_runs),
        "successful_run_count": len(completed_runs),
        "success_rate_pct": success_rate_pct,
        "median_duration_ms": int(median(run["total_duration_ms"] for run in successful_timed_runs))
        if successful_timed_runs
        else 0,
        "dominant_bottleneck": _BOTTLENECK_LABELS[dominant_category],
        "dominant_bottleneck_category": dominant_category,
        "trend": _TREND_LABELS[_trend_label(successful_timed_runs)],
        "compute_footprint": compute_footprint_label,
        "compute_footprint_category": compute_footprint_category,
        "recommendations": recommendations,
    }
    return {
        "state": state,
        "summary": summary,
        "recent_runs": diagnosed_runs,
    }
