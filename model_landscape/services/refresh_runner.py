from __future__ import annotations

import inspect
import logging
import threading
import time
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, replace
from datetime import UTC, timedelta
from typing import Literal
from uuid import uuid4

import pandas as pd

from model_landscape.config import settings
from model_landscape.domain.models import MonitorConfig, MonitorRuntimeState
from model_landscape.services.control_plane import ControlPlaneRepository
from model_landscape.services.refresh_engine import (
    build_daily_class_feature_profile_rows,
    build_daily_class_quality_profile_rows,
    build_daily_feature_profile_rows,
    build_daily_label_metric_rows,
    build_daily_performance_profile_rows,
    build_daily_quality_profile_rows,
    build_performance_bin_specs,
    build_quality_rows_from_profile,
    derive_refresh_result_from_daily_profiles,
    generate_window_metadata,
)
from model_landscape.services.spark_refresh import SparkDailyProfiles

RefreshScope = Literal["scheduler", "bootstrap", "drift_quality", "performance_repair"]
logger = logging.getLogger(__name__)

MAX_FAILURE_BACKOFF_MINUTES = 1440
RECENT_LATE_ARRIVAL_WINDOW_DAYS = 7
WindowKey = tuple[str, str, str, str]
WindowTimestampEntry = tuple[str | None, str | None]
_ALL_MONITOR_SCOPES: tuple[str, ...] = ("bootstrap", "drift_quality", "performance_repair")
_TIMING_KWARG_NAMES: tuple[str, ...] = (
    "source_metadata_ms",
    "daily_profiles_ms",
    "derivation_ms",
    "persistence_ms",
    "total_duration_ms",
)
_IN_PROCESS_MODEL_LOCKS_GUARD = threading.Lock()
_IN_PROCESS_MODEL_LOCKS: dict[tuple[int, str], threading.Lock] = {}


class _LeaseLostError(RuntimeError):
    """Raised when a refresh worker no longer holds the per-model lease."""


class _PublicationNotConfirmedError(RuntimeError):
    """Raised when refresh publication could not be confirmed as persisted."""


def _try_acquire_in_process_model_lock(
    repository: object, model_key: str
) -> tuple[tuple[int, str], threading.Lock] | None:
    lock_key = (id(repository), model_key)
    with _IN_PROCESS_MODEL_LOCKS_GUARD:
        if lock_key in _IN_PROCESS_MODEL_LOCKS:
            return None
        lock = threading.Lock()
        lock.acquire()
        _IN_PROCESS_MODEL_LOCKS[lock_key] = lock
        return lock_key, lock


def _release_in_process_model_lock(lock_key: tuple[int, str], lock: threading.Lock) -> None:
    with _IN_PROCESS_MODEL_LOCKS_GUARD:
        if _IN_PROCESS_MODEL_LOCKS.get(lock_key) is lock:
            _IN_PROCESS_MODEL_LOCKS.pop(lock_key, None)
        if lock.locked():
            lock.release()


def _verify_refresh_lease(
    repository: ControlPlaneRepository,
    *,
    model_key: str,
    run_id: str,
    owner_revision: int | None,
) -> bool:
    if owner_revision is None or not hasattr(repository, "verify_refresh_lease"):
        return True
    return bool(
        repository.verify_refresh_lease(
            model_key=model_key,
            run_id=run_id,
            owner_revision=owner_revision,
            now=_utc_now().isoformat(),
        )
    )


def _release_refresh_lease_safely(
    repository: ControlPlaneRepository,
    *,
    model_key: str,
    run_id: str,
    owner_revision: int | None = None,
) -> None:
    if not hasattr(repository, "release_refresh_lease"):
        return
    try:
        repository.release_refresh_lease(
            model_key=model_key,
            run_id=run_id,
            owner_revision=owner_revision,
        )
    except Exception as error:
        logger.warning(
            "Failed to release refresh lease for %s (run_id=%s, revision=%s): %s",
            model_key,
            run_id,
            owner_revision,
            error,
        )


@dataclass(frozen=True)
class RefreshCounts:
    models: int
    drift_rows: int
    quality_rows: int
    performance_rows: int
    incident_rows: int
    failed_models: int = 0


@dataclass(frozen=True)
class MonitorRefreshResult:
    model_key: str
    scope: Literal["bootstrap", "drift_quality", "performance_repair"]
    status: Literal["completed", "skipped", "failed"]
    counts: RefreshCounts
    error: str | None = None
    run_id: str | None = None
    post_publish_errors: tuple[str, ...] = ()


@dataclass(frozen=True)
class RefreshBatchResult:
    requested_scope: RefreshScope
    requested_mode: str
    results: tuple[MonitorRefreshResult, ...]
    requested_model_key: str = ""
    missing_requested_model_key: bool = False
    post_publish_errors: tuple[str, ...] = ()

    @property
    def models(self) -> int:
        return sum(result.counts.models for result in self.results)

    @property
    def selected_models(self) -> int:
        return len(self.results)

    @property
    def succeeded_models(self) -> int:
        return sum(1 for result in self.results if result.status == "completed")

    @property
    def failed_models(self) -> int:
        return sum(1 for result in self.results if result.status == "failed")

    @property
    def skipped_models(self) -> int:
        return sum(1 for result in self.results if result.status == "skipped")

    @property
    def failed_model_keys(self) -> tuple[str, ...]:
        return tuple(result.model_key for result in self.results if result.status == "failed")

    @property
    def failed_errors(self) -> dict[str, str]:
        return {
            result.model_key: str(result.error or "unknown error")
            for result in self.results
            if result.status == "failed"
        }

    @property
    def run_ids(self) -> tuple[str, ...]:
        return tuple(result.run_id for result in self.results if result.run_id)

    @property
    def has_failures(self) -> bool:
        return self.failed_models > 0 or self.missing_requested_model_key

    @property
    def drift_rows(self) -> int:
        return sum(result.counts.drift_rows for result in self.results)

    @property
    def quality_rows(self) -> int:
        return sum(result.counts.quality_rows for result in self.results)

    @property
    def performance_rows(self) -> int:
        return sum(result.counts.performance_rows for result in self.results)

    @property
    def incident_rows(self) -> int:
        return sum(result.counts.incident_rows for result in self.results)


@dataclass(frozen=True)
class RefreshTarget:
    config: MonitorConfig
    scope: Literal["bootstrap", "drift_quality", "performance_repair"]
    scheduled_at: pd.Timestamp


@dataclass(frozen=True)
class TargetSelectionResult:
    targets: tuple[RefreshTarget, ...]
    debug_lines: tuple[str, ...] = ()
    missing_requested_model_key: bool = False


def _utc_now() -> pd.Timestamp:
    return pd.Timestamp.now(tz=UTC)


def _monotonic() -> float:
    return time.monotonic()


def _coerce_timestamp(value: object) -> pd.Timestamp | None:
    if value in (None, "", pd.NaT):
        return None
    timestamp = pd.to_datetime(value, errors="coerce", utc=True)
    if pd.isna(timestamp):
        return None
    return pd.Timestamp(timestamp)


def _frame_date_range(frame: pd.DataFrame, timestamp_col: str) -> tuple[str | None, str | None]:
    if frame.empty or timestamp_col not in frame.columns:
        return None, None
    timestamps = pd.to_datetime(frame[timestamp_col], errors="coerce").dropna()
    if timestamps.empty:
        return None, None
    return str(timestamps.min().date()), str(timestamps.max().date())


def _drift_cadence_delta(preset: str) -> timedelta | None:
    normalized = (preset or "6h").strip().lower()
    if normalized == "hourly":
        return timedelta(hours=1)
    if normalized == "6h":
        return timedelta(hours=6)
    if normalized == "daily":
        return timedelta(days=1)
    return None


def _performance_cadence_delta(preset: str) -> timedelta | None:
    normalized = (preset or "disabled").strip().lower()
    if normalized == "6h_3d_repair":
        return timedelta(hours=6)
    if normalized in {"daily_7d_repair", "daily_14d_repair"}:
        return timedelta(days=1)
    return None


def _performance_repair_days(preset: str) -> int | None:
    normalized = (preset or "disabled").strip().lower()
    if normalized == "6h_3d_repair":
        return 3
    if normalized == "daily_7d_repair":
        return 7
    if normalized == "daily_14d_repair":
        return 14
    return None


def _default_runtime_state(config: MonitorConfig) -> MonitorRuntimeState:
    now = _utc_now().isoformat()
    return MonitorRuntimeState(
        model_key=config.model_key,
        bootstrap_status="pending",
        next_drift_due_at=now if config.schedule_enabled else None,
        next_performance_due_at=(
            now
            if config.schedule_enabled
            and config.has_labels
            and config.performance_cadence_preset != "disabled"
            else None
        ),
        last_run_started_at=None,
        last_run_completed_at=None,
        backoff_until=None,
        consecutive_failures=0,
    )


def _normalize_date(value: pd.Timestamp) -> pd.Timestamp:
    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is not None:
        timestamp = timestamp.tz_convert(UTC).tz_localize(None)
    return timestamp.normalize()


def _coerce_utc_timestamp(value: pd.Timestamp) -> pd.Timestamp:
    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is None:
        return timestamp.tz_localize(UTC)
    return timestamp.tz_convert(UTC)


def _earliest_timestamp_text(existing: str | None, candidate: str | None) -> str | None:
    if candidate is None:
        return existing
    if existing is None:
        return candidate
    existing_ts = _coerce_timestamp(existing)
    candidate_ts = _coerce_timestamp(candidate)
    if existing_ts is None:
        return candidate if candidate_ts is not None else existing
    if candidate_ts is None:
        return existing
    return candidate if candidate_ts < existing_ts else existing


def _settle_cutoff_date(now: pd.Timestamp, *, settle_hours: int | None = None) -> str:
    hours = (
        settings.refresh_window_settle_hours if settle_hours is None else max(int(settle_hours), 0)
    )
    now_utc = _coerce_utc_timestamp(now)
    return (now_utc - timedelta(hours=hours)).date().isoformat()


def _window_settlement_boundary(
    window_end: str, *, settle_hours: int | None = None
) -> pd.Timestamp:
    hours = (
        settings.refresh_window_settle_hours if settle_hours is None else max(int(settle_hours), 0)
    )
    end_day = _coerce_utc_timestamp(pd.Timestamp(window_end))
    end_of_day = end_day.normalize() + timedelta(days=1)
    return end_of_day + timedelta(hours=hours)


def _is_window_settled(
    window_end: str,
    *,
    observed_at: str | None,
    first_created_at: str | None = None,
    now: pd.Timestamp,
    settle_hours: int | None = None,
) -> bool:
    hours = (
        settings.refresh_window_settle_hours if settle_hours is None else max(int(settle_hours), 0)
    )
    now_utc = _coerce_utc_timestamp(now)
    event_boundary = _window_settlement_boundary(window_end, settle_hours=hours)
    window_end_date = pd.Timestamp(window_end).date()
    first_created_ts = _coerce_timestamp(first_created_at)
    observed_ts = _coerce_timestamp(observed_at)
    arrival_lag_days: int | None = None
    if first_created_ts is not None:
        arrival_lag_days = (first_created_ts.date() - window_end_date).days
    if (
        first_created_ts is not None
        and first_created_ts >= event_boundary
        and arrival_lag_days is not None
        and arrival_lag_days <= RECENT_LATE_ARRIVAL_WINDOW_DAYS
    ):
        effective_boundary = first_created_ts + timedelta(hours=hours)
    else:
        effective_boundary = event_boundary
    if now_utc < effective_boundary:
        return False
    if observed_ts is not None:
        return observed_ts >= effective_boundary
    if first_created_ts is not None:
        return first_created_ts >= effective_boundary
    return str(window_end) < _settle_cutoff_date(now_utc, settle_hours=hours)


def _bootstrap_cohort_created_timestamp(
    existing_window_timestamps: Mapping[WindowKey, WindowTimestampEntry],
) -> pd.Timestamp | None:
    """Return the shared creation timestamp of a multi-window bootstrap cohort.

    Windows created together in an initial multi-window bootstrap share the
    earliest creation timestamp and settle on the event-time boundary so
    historical bootstraps do not re-score already-past-boundary windows for
    ``settle_hours``. Incrementally arriving late windows (as well as
    single-window bootstraps) do not match this cohort and receive the full
    ``settle_hours`` arrival-time settlement window.
    """
    parsed_entries: list[tuple[str, pd.Timestamp]] = []
    for key, (_, created_at) in existing_window_timestamps.items():
        created_ts = _coerce_timestamp(created_at)
        if created_ts is not None:
            parsed_entries.append((str(key[3]), created_ts))
    if len(parsed_entries) < 2:
        return None
    earliest_created = min(ts for _, ts in parsed_entries)
    cohort_ends = {window_end for window_end, ts in parsed_entries if ts == earliest_created}
    if len(cohort_ends) > 1:
        return earliest_created
    return None


def _settled_existing_window_keys(
    existing_window_keys: set[WindowKey],
    *,
    now: pd.Timestamp,
    settle_hours: int | None = None,
    existing_window_observations: Mapping[WindowKey, str | None] | None = None,
    existing_window_timestamps: Mapping[WindowKey, WindowTimestampEntry] | None = None,
) -> set[WindowKey]:
    timestamps = existing_window_timestamps
    observations = existing_window_observations or {}
    bootstrap_created_ts = (
        _bootstrap_cohort_created_timestamp(timestamps) if timestamps is not None else None
    )
    settled: set[tuple[str, str, str, str]] = set()
    for key in existing_window_keys:
        if timestamps is not None:
            observed_at, first_created_at = timestamps.get(key, (None, None))
            if bootstrap_created_ts is not None:
                created_ts = _coerce_timestamp(first_created_at)
                if created_ts is not None and created_ts == bootstrap_created_ts:
                    first_created_at = None
        else:
            observed_at = observations.get(key)
            first_created_at = None
        if _is_window_settled(
            str(key[3]),
            observed_at=observed_at,
            first_created_at=first_created_at,
            now=now,
            settle_hours=settle_hours,
        ):
            settled.add(key)
    return settled


def _get_existing_window_keys(
    repository: ControlPlaneRepository,
    model_key: str,
    *,
    ignore_errors: bool = False,
) -> set[tuple[str, str, str, str]]:
    if not hasattr(repository, "get_existing_window_keys"):
        return set()
    if not ignore_errors:
        return set(repository.get_existing_window_keys(model_key) or ())
    try:
        return set(repository.get_existing_window_keys(model_key) or ())
    except Exception as error:
        logger.warning(
            "Could not read existing window keys for %s; treating all windows as new: %s",
            model_key,
            error,
        )
        return set()


def _get_existing_window_timestamps(
    repository: ControlPlaneRepository,
    model_key: str,
    *,
    ignore_errors: bool = False,
) -> dict[tuple[str, str, str, str], tuple[str | None, str | None]]:
    if hasattr(repository, "get_existing_window_timestamps"):
        if not ignore_errors:
            return dict(repository.get_existing_window_timestamps(model_key) or {})
        try:
            return dict(repository.get_existing_window_timestamps(model_key) or {})
        except Exception as error:
            logger.warning(
                "Could not read existing window timestamps for %s; treating all windows as new: %s",
                model_key,
                error,
            )
            return {}
    if hasattr(repository, "get_existing_window_observations"):
        if not ignore_errors:
            observations = dict(repository.get_existing_window_observations(model_key) or {})
        else:
            try:
                observations = dict(repository.get_existing_window_observations(model_key) or {})
            except Exception as error:
                logger.warning(
                    "Could not read existing window observations for %s; "
                    "treating all windows as new: %s",
                    model_key,
                    error,
                )
                return {}
        return {key: (obs, None) for key, obs in observations.items()}
    keys = _get_existing_window_keys(repository, model_key, ignore_errors=ignore_errors)
    return {key: (None, None) for key in keys}


def _get_existing_window_observations(
    repository: ControlPlaneRepository,
    model_key: str,
    *,
    ignore_errors: bool = False,
) -> dict[tuple[str, str, str, str], str | None]:
    return {
        key: observed_at
        for key, (observed_at, _) in _get_existing_window_timestamps(
            repository, model_key, ignore_errors=ignore_errors
        ).items()
    }


def _has_persisted_fixed_baseline_profiles(
    repository: ControlPlaneRepository,
    config: MonitorConfig,
    existing_window_keys: set[tuple[str, str, str, str]],
    *,
    now: pd.Timestamp,
    settle_hours: int | None = None,
    existing_window_observations: Mapping[tuple[str, str, str, str], str | None] | None = None,
) -> bool:
    if (
        not config.baseline.is_fixed
        or not config.baseline.baseline_start
        or not config.baseline.baseline_end
        or not existing_window_keys
    ):
        return False
    matching_keys = [
        key
        for key in existing_window_keys
        if str(key[0]) == config.baseline.baseline_start
        and str(key[1]) == config.baseline.baseline_end
    ]
    if not matching_keys:
        return False
    now_utc = pd.Timestamp(now)
    if now_utc.tzinfo is None:
        now_utc = now_utc.tz_localize(UTC)
    else:
        now_utc = now_utc.tz_convert(UTC)
    baseline_boundary = _window_settlement_boundary(
        config.baseline.baseline_end, settle_hours=settle_hours
    )
    if now_utc < baseline_boundary:
        return False
    if existing_window_observations is not None:
        observed_timestamps = [
            ts
            for key in matching_keys
            if (ts := _coerce_timestamp(existing_window_observations.get(key))) is not None
        ]
        if observed_timestamps:
            if not any(ts >= baseline_boundary for ts in observed_timestamps):
                return False
        elif config.baseline.baseline_end >= _settle_cutoff_date(
            now_utc, settle_hours=settle_hours
        ):
            return False
    elif config.baseline.baseline_end >= _settle_cutoff_date(now_utc, settle_hours=settle_hours):
        return False
    if hasattr(repository, "_load_persisted_daily_feature_profile_df"):
        try:
            frame = repository._load_persisted_daily_feature_profile_df(
                config.model_key,
                config.baseline.baseline_start,
                config.baseline.baseline_end,
            )
            return bool(frame.take(1))
        except Exception:
            return False
    if hasattr(repository, "get_daily_feature_profile_rows"):
        try:
            rows = repository.get_daily_feature_profile_rows(
                config.model_key,
                start_date=config.baseline.baseline_start,
                end_date=config.baseline.baseline_end,
            )
            return bool(rows)
        except Exception:
            return False
    return False


def _date_prefix(value: object) -> str:
    return str(value or "").strip()[:10]


def _open_incidents_before_window_end(
    history_rows: list[dict[str, object]],
    *,
    before_window_end: str,
) -> dict[tuple[str, str, str], dict[str, object]]:
    cutoff = _date_prefix(before_window_end)
    eligible = [row for row in history_rows if _date_prefix(row.get("window_end")) < cutoff]
    ordered = sorted(
        eligible,
        key=lambda row: (
            _date_prefix(row.get("window_end")),
            str(row.get("observed_at") or ""),
        ),
    )
    latest_by_key: dict[tuple[str, str, str], dict[str, object]] = {}
    for row in ordered:
        key = (
            str(row.get("model_key") or ""),
            str(row.get("feature_name") or ""),
            str(row.get("metric_name") or ""),
        )
        latest_by_key[key] = dict(row)
    open_state: dict[tuple[str, str, str], dict[str, object]] = {}
    for key, row in latest_by_key.items():
        status = str(row.get("status") or "").strip().lower()
        event_type = str(row.get("event_type") or "").strip().lower()
        if status == "open" and event_type != "recovered":
            open_state[key] = {
                "model_key": key[0],
                "feature_name": key[1],
                "metric_name": key[2],
                "severity": str(row.get("severity") or ""),
                "status": "open",
                "metric_value": float(row.get("metric_value") or 0.0),
                "window_end": _date_prefix(row.get("window_end")),
                "observed_at": str(row.get("observed_at") or ""),
            }
    return open_state


def _resolve_prior_open_incidents(
    repository: ControlPlaneRepository,
    model_key: str,
    *,
    earliest_due_end: str,
    is_interior_gap_heal: bool,
    is_rescoring_existing: bool,
) -> dict[tuple[str, str, str], dict[str, object]]:
    if is_interior_gap_heal:
        return {}
    current_state = (
        repository.get_current_incident_state(model_key)
        if hasattr(repository, "get_current_incident_state")
        else {}
    )
    cutoff = _date_prefix(earliest_due_end)
    if not cutoff:
        return current_state
    has_overlapping_open = any(
        _date_prefix(row.get("window_end")) >= cutoff for row in current_state.values()
    )
    if not is_rescoring_existing and not has_overlapping_open:
        return current_state
    if hasattr(repository, "get_incident_history"):
        try:
            try:
                history_rows = repository.get_incident_history(model_key, before_window_end=cutoff)
            except TypeError:
                history_rows = repository.get_incident_history(model_key)
        except Exception as error:
            logger.warning(
                "Could not read incident history for %s before %s; filtering open incidents: %s",
                model_key,
                cutoff,
                error,
            )
        else:
            return _open_incidents_before_window_end(history_rows, before_window_end=cutoff)
    return {
        key: dict(row)
        for key, row in current_state.items()
        if _date_prefix(row.get("window_end")) < cutoff
    }


def _inferred_runtime_state(
    repository: ControlPlaneRepository,
    config: MonitorConfig,
    *,
    now: pd.Timestamp | None = None,
    existing_window_keys: set[tuple[str, str, str, str]] | None = None,
) -> MonitorRuntimeState:
    resolved_keys = (
        existing_window_keys
        if existing_window_keys is not None
        else _get_existing_window_keys(repository, config.model_key, ignore_errors=True)
    )
    state = _default_runtime_state(config)
    if not resolved_keys:
        return state
    due_now = now or _utc_now()
    return MonitorRuntimeState(
        model_key=config.model_key,
        bootstrap_status="completed",
        next_drift_due_at=(
            due_now.isoformat()
            if config.schedule_enabled and config.drift_cadence_preset != "manual"
            else None
        ),
        next_performance_due_at=(
            due_now.isoformat()
            if config.schedule_enabled
            and config.has_labels
            and config.performance_cadence_preset not in {"disabled", "manual"}
            else None
        ),
    )


def _next_due_iso(
    completed_at: pd.Timestamp, delta: timedelta | None, enabled: bool = True
) -> str | None:
    if not enabled or delta is None:
        return None
    return (completed_at + delta).isoformat()


def _bootstrap_range(
    config: MonitorConfig, latest_date: pd.Timestamp
) -> tuple[str | None, str | None]:
    latest = _normalize_date(latest_date)
    if config.baseline.kind == "fixed" and config.baseline.baseline_start:
        baseline_start = _normalize_date(pd.Timestamp(config.baseline.baseline_start))
        if baseline_start > latest:
            return None, None
        return config.baseline.baseline_start, latest.date().isoformat()
    lookback_days = config.baseline.max_comparison_days + (2 * config.baseline.n_days) - 2
    start = latest - timedelta(days=max(lookback_days, 0))
    return start.date().isoformat(), latest.date().isoformat()


def _drift_range(
    config: MonitorConfig,
    state: MonitorRuntimeState,
    latest_date: pd.Timestamp,
    *,
    existing_window_keys: set[WindowKey] | None = None,
    existing_window_observations: Mapping[WindowKey, str | None] | None = None,
    existing_window_timestamps: Mapping[WindowKey, WindowTimestampEntry] | None = None,
    data_min_date: pd.Timestamp | None = None,
    now: pd.Timestamp | None = None,
    settle_hours: int | None = None,
    has_persisted_baseline_profiles: bool = False,
) -> tuple[str | None, str | None]:
    latest = _normalize_date(latest_date)
    effective_now = now or _utc_now()
    if config.baseline.kind == "fixed" and config.baseline.baseline_start:
        baseline_start = _normalize_date(pd.Timestamp(config.baseline.baseline_start))
        if baseline_start > latest:
            return None, None
        if existing_window_keys:
            settled_keys = _settled_existing_window_keys(
                existing_window_keys,
                now=effective_now,
                settle_hours=settle_hours,
                existing_window_observations=existing_window_observations,
                existing_window_timestamps=existing_window_timestamps,
            )
            due_metadata = generate_window_metadata(
                min_date=config.baseline.baseline_start,
                max_date=latest.date().isoformat(),
                baseline=config.baseline,
                model_key=config.model_key,
                existing_window_keys=settled_keys,
            )
            if not due_metadata:
                return None, None
            last_due_end = max(str(metadata["window_end"]) for metadata in due_metadata)
            if has_persisted_baseline_profiles:
                first_due_start = min(str(metadata["window_start"]) for metadata in due_metadata)
                return min(first_due_start, last_due_end), last_due_end
            return config.baseline.baseline_start, last_due_end
        return config.baseline.baseline_start, latest.date().isoformat()

    n_days = max(config.baseline.n_days, 1)
    window_span_days = (2 * n_days) - 1
    bootstrap_start_str, _ = _bootstrap_range(config, latest)
    bootstrap_start = _normalize_date(pd.Timestamp(bootstrap_start_str))

    if existing_window_keys:
        settled_keys = _settled_existing_window_keys(
            existing_window_keys,
            now=effective_now,
            settle_hours=settle_hours,
            existing_window_observations=existing_window_observations,
            existing_window_timestamps=existing_window_timestamps,
        )
        if data_min_date is not None:
            effective_min = max(_normalize_date(data_min_date), bootstrap_start)
        else:
            persisted_starts = [
                _normalize_date(pd.Timestamp(key[0]))
                for key in existing_window_keys
                if key and key[0]
            ]
            effective_min = (
                max(min(persisted_starts), bootstrap_start) if persisted_starts else bootstrap_start
            )
        if effective_min > latest:
            return None, None
        due_metadata = generate_window_metadata(
            min_date=effective_min.date().isoformat(),
            max_date=latest.date().isoformat(),
            baseline=config.baseline,
            model_key=config.model_key,
            existing_window_keys=settled_keys,
        )
        if not due_metadata:
            return None, None
        first_due_baseline_start = min(str(metadata["baseline_start"]) for metadata in due_metadata)
        last_due_end = max(str(metadata["window_end"]) for metadata in due_metadata)
        return first_due_baseline_start, last_due_end

    last_refresh = _coerce_timestamp(state.last_drift_refresh_at)
    if last_refresh is None:
        return _bootstrap_range(config, latest)
    anchor = min(_normalize_date(last_refresh), latest)
    start = max(anchor - timedelta(days=max(window_span_days, 0)), bootstrap_start)
    return start.date().isoformat(), latest.date().isoformat()


def _performance_range(
    config: MonitorConfig, latest_date: pd.Timestamp
) -> tuple[str | None, str | None]:
    latest = _normalize_date(latest_date)
    repair_days = _performance_repair_days(config.performance_cadence_preset)
    if repair_days is None:
        return None, None
    if config.baseline.kind == "fixed" and config.baseline.baseline_start:
        baseline_start = _normalize_date(pd.Timestamp(config.baseline.baseline_start))
        if baseline_start > latest:
            return None, None
        return config.baseline.baseline_start, latest.date().isoformat()
    start = latest - timedelta(days=max(repair_days + (2 * config.baseline.n_days) - 2, 0))
    return start.date().isoformat(), latest.date().isoformat()


def _failed_recently(state: MonitorRuntimeState, now: pd.Timestamp) -> bool:
    if state is None:
        return False
    backoff_until = _coerce_timestamp(getattr(state, "backoff_until", None))
    if backoff_until is None:
        return False
    return backoff_until > now


def _is_running(
    repository: ControlPlaneRepository,
    model_key: str,
    scope: str | None = None,
) -> bool:
    if hasattr(repository, "has_running_refresh_run"):
        return bool(repository.has_running_refresh_run(model_key))
    if not hasattr(repository, "get_latest_refresh_run"):
        return False
    if _get_latest_refresh_run(repository, model_key, None, statuses=("running",)) is not None:
        return True
    if isinstance(repository, ControlPlaneRepository):
        return False
    scopes_to_check = (
        (scope, *(candidate for candidate in _ALL_MONITOR_SCOPES if candidate != scope))
        if scope
        else _ALL_MONITOR_SCOPES
    )
    return any(
        _get_latest_refresh_run(repository, model_key, candidate_scope, statuses=("running",))
        is not None
        for candidate_scope in scopes_to_check
    )


def _bootstrap_in_skip_cooldown(
    state: MonitorRuntimeState | object | None,
    now: pd.Timestamp,
) -> bool:
    if state is None:
        return False
    last_status = str(_safe_state_value(state, "last_run_status", "") or "").strip().lower()
    if last_status != "skipped":
        return False
    next_due = _coerce_timestamp(_safe_state_value(state, "next_drift_due_at", None))
    if next_due is None:
        return False
    return next_due > now


def _bootstrap_sort_key(state: MonitorRuntimeState | object | None) -> tuple[int, float]:
    last_status = str(_safe_state_value(state, "last_run_status", "") or "").strip().lower()
    if last_status != "skipped":
        return (0, 0.0)
    last_completed = _coerce_timestamp(_safe_state_value(state, "last_run_completed_at", None))
    return (1, last_completed.timestamp() if last_completed is not None else 0.0)


def _safe_state_value(
    state: MonitorRuntimeState | object | None, field: str, default: object = ""
) -> object:
    if state is None:
        return default
    return getattr(state, field, default)


def _normalized_bootstrap_status(state: MonitorRuntimeState | object | None) -> str:
    value = str(_safe_state_value(state, "bootstrap_status", "pending") or "").strip().lower()
    return value or "pending"


def _positive_selection_limit(configured_limit: int, *, stage: str, debug_lines: list[str]) -> int:
    if configured_limit >= 1:
        return configured_limit
    debug_lines.append(
        f"stage={stage} outcome=warning reason=non_positive_limit_clamped "
        f"configured_limit={configured_limit} effective_limit=1"
    )
    return 1


def _emit_selection_debug_lines(debug_lines: tuple[str, ...]) -> None:
    for line in debug_lines:
        print(f"refresh-control-plane selection: {line}")


def _is_due(next_due_at: str | None, now: pd.Timestamp) -> bool:
    if not next_due_at:
        return False
    due_at = _coerce_timestamp(next_due_at)
    if due_at is None:
        return False
    return due_at <= now


def _select_targets(
    repository: ControlPlaneRepository,
    configs: list[MonitorConfig],
    *,
    model_key: str,
    scope: RefreshScope,
) -> TargetSelectionResult:
    now = _utc_now()
    runtime_states = _list_runtime_states(repository, configs)
    config_map = {config.model_key: config for config in configs}
    table_names = getattr(repository, "table_names", None)
    namespace = getattr(table_names, "namespace", "")
    warehouse_id = getattr(getattr(repository, "_warehouse", None), "_warehouse_id", "")
    debug_lines = [
        f"requested_scope={scope} requested_model_key={model_key or ''} active_configs={len(configs)} "
        f"namespace={namespace} warehouse_id={warehouse_id}",
    ]

    cleaned_model_key = (model_key or "").strip()
    if cleaned_model_key:
        config = config_map.get(cleaned_model_key)
        if not config:
            debug_lines.append(
                f"requested_model_key={cleaned_model_key} outcome=missing_active_config"
            )
            return TargetSelectionResult(
                targets=(),
                debug_lines=tuple(debug_lines),
                missing_requested_model_key=True,
            )
        forced_scope = "bootstrap" if scope == "scheduler" else scope
        if _is_running(repository, config.model_key):
            debug_lines.append(
                f"stage={forced_scope} model_key={cleaned_model_key} outcome=skipped "
                "reason=run_already_running"
            )
            return TargetSelectionResult(targets=(), debug_lines=tuple(debug_lines))
        debug_lines.append(
            f"stage={forced_scope} model_key={cleaned_model_key} "
            "outcome=selected reason=explicit_target"
        )
        return TargetSelectionResult(
            targets=(RefreshTarget(config=config, scope=forced_scope, scheduled_at=now),),
            debug_lines=tuple(debug_lines),
        )

    def runtime_state_for(config: MonitorConfig) -> MonitorRuntimeState:
        return runtime_states.get(config.model_key) or _get_runtime_state(
            repository, config, now=now
        )

    targets: list[RefreshTarget] = []
    selected_model_keys: set[str] = set()

    if scope in {"scheduler", "bootstrap"}:
        pending_bootstraps: list[tuple[tuple[int, float], RefreshTarget]] = []
        configured_bootstrap_limit = settings.max_bootstraps_per_run
        bootstrap_limit = _positive_selection_limit(
            configured_bootstrap_limit,
            stage="bootstrap",
            debug_lines=debug_lines,
        )
        for config in configs:
            state = runtime_state_for(config)
            bootstrap_status = _normalized_bootstrap_status(state)
            if bootstrap_status == "completed":
                debug_lines.append(
                    f"stage=bootstrap model_key={config.model_key} outcome=skipped "
                    f"reason=bootstrap_already_completed bootstrap_status={bootstrap_status}"
                )
                continue
            if _is_running(repository, config.model_key):
                debug_lines.append(
                    f"stage=bootstrap model_key={config.model_key} outcome=skipped "
                    f"reason=run_already_running"
                )
                continue
            if _failed_recently(state, now):
                backoff_until = str(_safe_state_value(state, "backoff_until", "") or "")
                debug_lines.append(
                    f"stage=bootstrap model_key={config.model_key} outcome=skipped "
                    f"reason=recent_failure_backoff backoff_until={backoff_until}"
                )
                continue
            if _bootstrap_in_skip_cooldown(state, now):
                next_due_at = str(_safe_state_value(state, "next_drift_due_at", "") or "")
                debug_lines.append(
                    f"stage=bootstrap model_key={config.model_key} outcome=skipped "
                    f"reason=recent_skip_cooldown next_due_at={next_due_at}"
                )
                continue
            pending_bootstraps.append(
                (
                    _bootstrap_sort_key(state),
                    RefreshTarget(config=config, scope="bootstrap", scheduled_at=now),
                )
            )
        pending_bootstraps.sort(key=lambda item: item[0])
        ordered_bootstraps = [target for _, target in pending_bootstraps]
        selected_bootstraps = ordered_bootstraps[:bootstrap_limit]
        targets.extend(selected_bootstraps)
        selected_model_keys.update(target.config.model_key for target in selected_bootstraps)
        for target in selected_bootstraps:
            debug_lines.append(
                f"stage=bootstrap model_key={target.config.model_key} outcome=selected "
                f"reason=pending_bootstrap"
            )
        for target in ordered_bootstraps[bootstrap_limit:]:
            debug_lines.append(
                f"stage=bootstrap model_key={target.config.model_key} outcome=skipped "
                f"reason=max_bootstraps_per_run_reached configured_limit={configured_bootstrap_limit} "
                f"effective_limit={bootstrap_limit}"
            )
        debug_lines.append(
            f"stage=bootstrap candidates={len(ordered_bootstraps)} selected={len(selected_bootstraps)} "
            f"configured_limit={configured_bootstrap_limit} effective_limit={bootstrap_limit}"
        )
        if scope == "bootstrap":
            return TargetSelectionResult(targets=tuple(targets), debug_lines=tuple(debug_lines))

    if scope in {"scheduler", "drift_quality"}:
        due_drift: list[RefreshTarget] = []
        configured_drift_limit = settings.max_drift_monitors_per_run
        drift_limit = _positive_selection_limit(
            configured_drift_limit,
            stage="drift_quality",
            debug_lines=debug_lines,
        )
        for config in configs:
            if scope == "scheduler" and config.model_key in selected_model_keys:
                continue
            state = runtime_state_for(config)
            if _normalized_bootstrap_status(state) != "completed":
                continue
            if not config.schedule_enabled or config.drift_cadence_preset == "manual":
                continue
            if not _is_due(state.next_drift_due_at, now):
                continue
            if _is_running(repository, config.model_key):
                continue
            if _failed_recently(state, now):
                continue
            due_drift.append(RefreshTarget(config=config, scope="drift_quality", scheduled_at=now))
        if scope == "drift_quality":
            return TargetSelectionResult(
                targets=tuple(due_drift[:drift_limit]), debug_lines=tuple(debug_lines)
            )
        selected_drift = due_drift[:drift_limit]
        targets.extend(selected_drift)
        selected_model_keys.update(target.config.model_key for target in selected_drift)

    if scope in {"scheduler", "performance_repair"}:
        due_performance: list[RefreshTarget] = []
        configured_performance_limit = settings.max_performance_monitors_per_run
        performance_limit = _positive_selection_limit(
            configured_performance_limit,
            stage="performance_repair",
            debug_lines=debug_lines,
        )
        for config in configs:
            if scope == "scheduler" and config.model_key in selected_model_keys:
                continue
            state = runtime_state_for(config)
            if _normalized_bootstrap_status(state) != "completed":
                continue
            if not config.schedule_enabled or not config.has_labels:
                continue
            if config.performance_cadence_preset in {"disabled", "manual"}:
                continue
            if not _is_due(state.next_performance_due_at, now):
                continue
            if _is_running(repository, config.model_key):
                continue
            if _failed_recently(state, now):
                continue
            due_performance.append(
                RefreshTarget(config=config, scope="performance_repair", scheduled_at=now)
            )
        if scope == "performance_repair":
            return TargetSelectionResult(
                targets=tuple(due_performance[:performance_limit]), debug_lines=tuple(debug_lines)
            )
        targets.extend(due_performance[:performance_limit])

    return TargetSelectionResult(targets=tuple(targets), debug_lines=tuple(debug_lines))


def _list_runtime_states(
    repository: ControlPlaneRepository, configs: list[MonitorConfig]
) -> dict[str, MonitorRuntimeState]:
    if hasattr(repository, "list_monitor_runtime_states"):
        return repository.list_monitor_runtime_states([config.model_key for config in configs])
    return {}


def _get_runtime_state(
    repository: ControlPlaneRepository,
    config: MonitorConfig,
    *,
    now: pd.Timestamp | None = None,
) -> MonitorRuntimeState:
    if hasattr(repository, "get_monitor_runtime_state"):
        state = repository.get_monitor_runtime_state(config.model_key)
        if state is not None:
            return state
    return _inferred_runtime_state(repository, config, now=now)


def _upsert_runtime_state(
    repository: ControlPlaneRepository,
    state: MonitorRuntimeState,
    *,
    expected_owner_run_id: str | None = None,
    expected_owner_revision: int | None = None,
) -> None:
    if not hasattr(repository, "upsert_monitor_runtime_state"):
        return
    upsert_fn = repository.upsert_monitor_runtime_state
    if expected_owner_run_id is None and expected_owner_revision is None:
        upsert_fn(state)
        return
    try:
        signature = inspect.signature(upsert_fn)
    except (TypeError, ValueError):
        upsert_fn(state)
        return
    parameters = signature.parameters
    accepts_var_kwargs = any(
        param.kind == inspect.Parameter.VAR_KEYWORD for param in parameters.values()
    )
    extra_kwargs: dict[str, object] = {}
    if expected_owner_run_id is not None and (
        accepts_var_kwargs or "expected_owner_run_id" in parameters
    ):
        extra_kwargs["expected_owner_run_id"] = expected_owner_run_id
    if expected_owner_revision is not None and (
        accepts_var_kwargs or "expected_owner_revision" in parameters
    ):
        extra_kwargs["expected_owner_revision"] = expected_owner_revision
    upsert_fn(state, **extra_kwargs)


def _get_source_date_range(
    repository: ControlPlaneRepository, config: MonitorConfig
) -> tuple[str | None, str | None]:
    if hasattr(repository, "get_source_date_range"):
        return repository.get_source_date_range(config)
    frame = repository.load_monitor_frame(config)
    return _frame_date_range(frame, config.contract.timestamp_col)


def _get_source_profile(
    repository: ControlPlaneRepository,
    config: MonitorConfig,
    *,
    start_date: str | None = None,
    end_date: str | None = None,
) -> dict[str, object]:
    if hasattr(repository, "get_source_profile"):
        return repository.get_source_profile(config, start_date=start_date, end_date=end_date)
    try:
        frame = repository.load_monitor_frame(config, start_date=start_date, end_date=end_date)
    except TypeError:
        frame = repository.load_monitor_frame(config)
    min_date, max_date = _frame_date_range(frame, config.contract.timestamp_col)
    return {
        "total_rows": int(len(frame)),
        "min_date": min_date,
        "max_date": max_date,
        "prediction_mean": pd.to_numeric(
            frame.get(config.contract.prediction_col, pd.Series(dtype=float)), errors="coerce"
        ).mean(),
        "prediction_std": pd.to_numeric(
            frame.get(config.contract.prediction_col, pd.Series(dtype=float)), errors="coerce"
        ).std(),
        "daily_volume": {
            str(index): int(value)
            for index, value in frame.groupby(
                pd.to_datetime(frame[config.contract.timestamp_col], errors="coerce").dt.date
            )
            .size()
            .items()
        }
        if not frame.empty and config.contract.timestamp_col in frame.columns
        else {},
        "null_rates": {
            feature: round(float(frame[feature].isna().mean() * 100), 2)
            for feature in config.contract.feature_columns
            if feature in frame.columns
        },
        "label_row_count": (
            int(
                pd.to_numeric(
                    frame.get(config.contract.label_col, pd.Series(dtype=float)), errors="coerce"
                )
                .notna()
                .sum()
            )
            if config.contract.label_col
            else 0
        ),
    }


def _get_label_watermark(
    repository: ControlPlaneRepository,
    config: MonitorConfig,
    *,
    start_date: str | None = None,
    end_date: str | None = None,
) -> str | None:
    if hasattr(repository, "get_label_watermark"):
        try:
            return repository.get_label_watermark(config, start_date=start_date, end_date=end_date)
        except TypeError:
            return repository.get_label_watermark(config)
    return None


def _has_daily_label_metric_rows(
    repository: ControlPlaneRepository,
    model_key: str,
) -> bool:
    if hasattr(repository, "has_daily_label_metric_rows"):
        try:
            return bool(repository.has_daily_label_metric_rows(model_key))
        except TypeError:
            return bool(repository.has_daily_label_metric_rows(model_key=model_key))
        except Exception:
            # Be conservative for backfills: if we cannot prove current daily facts exist,
            # force recompute instead of skipping on a stale watermark.
            return False
    return False


def _needs_daily_label_metric_backfill(
    repository: ControlPlaneRepository,
    model_key: str,
) -> bool:
    if hasattr(repository, "needs_daily_label_metric_backfill"):
        try:
            return bool(repository.needs_daily_label_metric_backfill(model_key))
        except TypeError:
            return bool(repository.needs_daily_label_metric_backfill(model_key=model_key))
        except Exception:
            return not _has_daily_label_metric_rows(repository, model_key)
    return not _has_daily_label_metric_rows(repository, model_key)


def _merge_daily_rows(
    persisted_rows: list[dict[str, object]],
    current_rows: list[dict[str, object]],
    *,
    key_fields: tuple[str, ...],
) -> list[dict[str, object]]:
    merged: dict[tuple[object, ...], dict[str, object]] = {}
    for row in persisted_rows:
        key = tuple(row.get(field) for field in key_fields)
        merged[key] = dict(row)
    for row in current_rows:
        key = tuple(row.get(field) for field in key_fields)
        merged[key] = dict(row)
    return list(merged.values())


def _load_persisted_daily_rows(
    repository: ControlPlaneRepository,
    config: MonitorConfig,
    *,
    start_date: str,
    end_date: str,
) -> tuple[list[dict[str, object]], list[dict[str, object]], list[dict[str, object]]]:
    quality_rows = (
        repository.get_daily_quality_profile_rows(
            config.model_key, start_date=start_date, end_date=end_date
        )
        if hasattr(repository, "get_daily_quality_profile_rows")
        else []
    )
    feature_rows = (
        repository.get_daily_feature_profile_rows(
            config.model_key, start_date=start_date, end_date=end_date
        )
        if hasattr(repository, "get_daily_feature_profile_rows")
        else []
    )
    performance_rows = (
        repository.get_daily_performance_profile_rows(
            config.model_key, start_date=start_date, end_date=end_date
        )
        if hasattr(repository, "get_daily_performance_profile_rows")
        else []
    )
    return quality_rows, feature_rows, performance_rows


def _get_latest_refresh_run(
    repository: ControlPlaneRepository,
    model_key: str,
    scope: str | None = None,
    *,
    statuses: tuple[str, ...] | None = None,
) -> dict | None:
    if hasattr(repository, "get_latest_refresh_run"):
        return repository.get_latest_refresh_run(model_key, scope, statuses=statuses)
    return None


def _elapsed_ms(started_monotonic: float, ended_monotonic: float | None = None) -> int:
    end = _monotonic() if ended_monotonic is None else ended_monotonic
    return max(0, int(round((end - started_monotonic) * 1000.0)))


def _complete_refresh_run(
    repository: ControlPlaneRepository,
    run_id: str,
    **kwargs: object,
) -> bool:
    complete_fn = repository.complete_refresh_run
    try:
        signature = inspect.signature(complete_fn)
    except (TypeError, ValueError):
        filtered_kwargs = dict(kwargs)
    else:
        parameters = signature.parameters
        accepts_var_kwargs = any(
            param.kind == inspect.Parameter.VAR_KEYWORD for param in parameters.values()
        )
        if accepts_var_kwargs:
            filtered_kwargs = dict(kwargs)
        else:
            filtered_kwargs = {
                key: value
                for key, value in kwargs.items()
                if key not in _TIMING_KWARG_NAMES or key in parameters
            }
    result = complete_fn(run_id, **filtered_kwargs)
    return True if result is None else bool(result)


def _start_refresh_run(repository: ControlPlaneRepository, **kwargs: object) -> str:
    start_fn = repository.start_refresh_run
    try:
        signature = inspect.signature(start_fn)
    except (TypeError, ValueError):
        filtered_kwargs = dict(kwargs)
    else:
        parameters = signature.parameters
        accepts_var_kwargs = any(
            param.kind == inspect.Parameter.VAR_KEYWORD for param in parameters.values()
        )
        if accepts_var_kwargs:
            filtered_kwargs = dict(kwargs)
        else:
            filtered_kwargs = {key: value for key, value in kwargs.items() if key in parameters}
    try:
        return start_fn(**filtered_kwargs)
    except TypeError:
        fallback = {
            "model_key": kwargs["model_key"],
            "requested_mode": kwargs["requested_mode"],
            "run_kind": kwargs["run_kind"],
            "data_min_date": kwargs.get("data_min_date"),
            "data_max_date": kwargs.get("data_max_date"),
        }
        return start_fn(**fallback)


def _update_refresh_run_metadata(repository: ControlPlaneRepository, run_id: str, **kwargs) -> None:
    if hasattr(repository, "update_refresh_run_metadata"):
        repository.update_refresh_run_metadata(run_id, **kwargs)


def _get_stale_running_refresh_runs(
    repository: ControlPlaneRepository, started_before: str
) -> list[dict]:
    if hasattr(repository, "get_stale_running_refresh_runs"):
        return repository.get_stale_running_refresh_runs(started_before)
    return []


def _schedule_state_after_success(
    config: MonitorConfig,
    state: MonitorRuntimeState,
    *,
    scope: Literal["bootstrap", "drift_quality", "performance_repair"],
    completed_at: pd.Timestamp,
    label_watermark: str | None = None,
) -> MonitorRuntimeState:
    drift_next_due = state.next_drift_due_at
    performance_next_due = state.next_performance_due_at
    last_drift_refresh_at = state.last_drift_refresh_at
    last_performance_refresh_at = state.last_performance_refresh_at

    if scope in {"bootstrap", "drift_quality"}:
        last_drift_refresh_at = completed_at.isoformat()
        drift_next_due = _next_due_iso(
            completed_at,
            _drift_cadence_delta(config.drift_cadence_preset),
            enabled=config.schedule_enabled,
        )
    if scope in {"bootstrap", "performance_repair"}:
        last_performance_refresh_at = completed_at.isoformat()
        performance_next_due = _next_due_iso(
            completed_at,
            _performance_cadence_delta(config.performance_cadence_preset),
            enabled=config.schedule_enabled and config.has_labels,
        )

    return MonitorRuntimeState(
        model_key=config.model_key,
        bootstrap_status="completed",
        last_drift_refresh_at=last_drift_refresh_at,
        last_performance_refresh_at=last_performance_refresh_at,
        next_drift_due_at=drift_next_due,
        next_performance_due_at=performance_next_due,
        last_label_watermark=label_watermark
        if label_watermark is not None
        else state.last_label_watermark,
        last_run_status="completed",
        last_run_error=None,
        last_run_started_at=state.last_run_started_at,
        last_run_completed_at=completed_at.isoformat(),
        backoff_until=None,
        consecutive_failures=0,
    )


def _schedule_state_after_skip(
    config: MonitorConfig,
    state: MonitorRuntimeState,
    *,
    scope: Literal["bootstrap", "drift_quality", "performance_repair"],
    completed_at: pd.Timestamp,
    message: str,
) -> MonitorRuntimeState:
    next_drift_due_at = state.next_drift_due_at
    next_performance_due_at = state.next_performance_due_at
    bootstrap_status = state.bootstrap_status
    if scope == "bootstrap":
        bootstrap_status = "pending"
        next_drift_due_at = _next_due_iso(completed_at, timedelta(hours=1), enabled=True)
        if config.has_labels and config.performance_cadence_preset != "disabled":
            next_performance_due_at = _next_due_iso(completed_at, timedelta(hours=1), enabled=True)
    elif scope == "drift_quality":
        next_drift_due_at = _next_due_iso(
            completed_at,
            _drift_cadence_delta(config.drift_cadence_preset),
            enabled=config.schedule_enabled,
        )
    elif scope == "performance_repair":
        next_performance_due_at = _next_due_iso(
            completed_at,
            _performance_cadence_delta(config.performance_cadence_preset),
            enabled=config.schedule_enabled and config.has_labels,
        )
    return MonitorRuntimeState(
        model_key=config.model_key,
        bootstrap_status=bootstrap_status,
        last_drift_refresh_at=state.last_drift_refresh_at,
        last_performance_refresh_at=state.last_performance_refresh_at,
        next_drift_due_at=next_drift_due_at,
        next_performance_due_at=next_performance_due_at,
        last_label_watermark=state.last_label_watermark,
        last_run_status="skipped",
        last_run_error=message,
        last_run_started_at=state.last_run_started_at,
        last_run_completed_at=completed_at.isoformat(),
        backoff_until=None,
        consecutive_failures=0,
    )


def _schedule_state_running(
    state: MonitorRuntimeState,
    *,
    started_at: pd.Timestamp,
) -> MonitorRuntimeState:
    return MonitorRuntimeState(
        model_key=state.model_key,
        bootstrap_status=state.bootstrap_status,
        last_drift_refresh_at=state.last_drift_refresh_at,
        last_performance_refresh_at=state.last_performance_refresh_at,
        next_drift_due_at=state.next_drift_due_at,
        next_performance_due_at=state.next_performance_due_at,
        last_label_watermark=state.last_label_watermark,
        last_run_status="running",
        last_run_error=None,
        last_run_started_at=started_at.isoformat(),
        last_run_completed_at=getattr(state, "last_run_completed_at", None),
        backoff_until=None,
        consecutive_failures=getattr(state, "consecutive_failures", 0),
    )


def _failure_backoff_minutes(consecutive_failures: int) -> int:
    base_minutes = max(int(settings.refresh_failure_backoff_minutes), 0)
    if base_minutes == 0:
        return 0
    exponent = min(max(int(consecutive_failures), 1) - 1, 6)
    return min(base_minutes * (2**exponent), MAX_FAILURE_BACKOFF_MINUTES)


def _schedule_state_after_failure(
    state: MonitorRuntimeState,
    *,
    completed_at: pd.Timestamp,
    error_message: str,
) -> MonitorRuntimeState:
    next_consecutive_failures = max(int(getattr(state, "consecutive_failures", 0) or 0), 0) + 1
    backoff_minutes = _failure_backoff_minutes(next_consecutive_failures)
    return MonitorRuntimeState(
        model_key=state.model_key,
        bootstrap_status=state.bootstrap_status,
        last_drift_refresh_at=state.last_drift_refresh_at,
        last_performance_refresh_at=state.last_performance_refresh_at,
        next_drift_due_at=state.next_drift_due_at,
        next_performance_due_at=state.next_performance_due_at,
        last_label_watermark=state.last_label_watermark,
        last_run_status="failed",
        last_run_error=error_message,
        last_run_started_at=state.last_run_started_at,
        last_run_completed_at=completed_at.isoformat(),
        backoff_until=(completed_at + timedelta(minutes=backoff_minutes)).isoformat(),
        consecutive_failures=next_consecutive_failures,
    )


def _runtime_state_has_newer_run(
    state: MonitorRuntimeState | object,
    *,
    stale_started_at: pd.Timestamp | None,
    stale_cutoff: pd.Timestamp,
) -> bool:
    state_started_at = _coerce_timestamp(_safe_state_value(state, "last_run_started_at", None))
    state_completed_at = _coerce_timestamp(_safe_state_value(state, "last_run_completed_at", None))
    if stale_started_at is not None:
        if state_started_at is not None and state_started_at > stale_started_at:
            return True
        if state_completed_at is not None and state_completed_at >= stale_started_at:
            return True
        return False
    if state_started_at is not None and state_started_at >= stale_cutoff:
        return True
    if state_completed_at is not None and (
        state_started_at is None or state_completed_at >= state_started_at
    ):
        return True
    return False


def _reconcile_stale_running_runs(repository: ControlPlaneRepository, now: pd.Timestamp) -> None:
    stale_cutoff = now - timedelta(minutes=settings.refresh_stale_run_minutes)
    stale_before = stale_cutoff.isoformat()
    stale_runs = _get_stale_running_refresh_runs(repository, stale_before)
    if not stale_runs:
        return
    for row in stale_runs:
        run_id = str(row.get("run_id") or "").strip()
        model_key = str(row.get("model_key") or "").strip()
        if not run_id or not model_key:
            continue
        message = "Marked failed after exceeding stale-run timeout."
        if not _complete_refresh_run(repository, run_id, status="failed", error_message=message):
            logger.info(
                "Skipping runtime-state overwrite for %s during stale-run cleanup of %s "
                "because the run already reached a different terminal state",
                model_key,
                run_id,
            )
            continue
        state = (
            repository.get_monitor_runtime_state(model_key)
            if hasattr(repository, "get_monitor_runtime_state")
            else None
        )
        if state is not None:
            stale_started_at = _coerce_timestamp(row.get("started_at"))
            if _runtime_state_has_newer_run(
                state,
                stale_started_at=stale_started_at,
                stale_cutoff=stale_cutoff,
            ):
                logger.info(
                    "Skipping runtime-state overwrite for %s during stale-run cleanup of %s "
                    "because a newer run already updated monitor_runtime_state",
                    model_key,
                    run_id,
                )
            else:
                _upsert_runtime_state(
                    repository,
                    _schedule_state_after_failure(
                        state,
                        completed_at=now,
                        error_message=message,
                    ),
                    expected_owner_run_id=run_id,
                )
        _release_refresh_lease_safely(
            repository,
            model_key=model_key,
            run_id=run_id,
            owner_revision=None,
        )


def _unexpected_failure_result(target: RefreshTarget, error: Exception) -> MonitorRefreshResult:
    return MonitorRefreshResult(
        model_key=target.config.model_key,
        scope=target.scope,
        status="failed",
        counts=RefreshCounts(
            models=0,
            drift_rows=0,
            quality_rows=0,
            performance_rows=0,
            incident_rows=0,
            failed_models=1,
        ),
        error=str(error),
    )


def _load_window_frame(
    repository: ControlPlaneRepository,
    config: MonitorConfig,
    *,
    range_start: str,
    range_end: str,
) -> pd.DataFrame:
    try:
        return repository.load_monitor_frame(
            config,
            start_date=range_start,
            end_date=range_end,
            feature_columns=config.contract.feature_columns,
            sample_rows_per_day=settings.refresh_sample_rows_per_day,
            max_total_rows=settings.refresh_max_rows_per_window,
        )
    except TypeError:
        try:
            return repository.load_monitor_frame(
                config,
                start_date=range_start,
                end_date=range_end,
                feature_columns=config.contract.feature_columns,
                max_total_rows=settings.refresh_max_rows_per_window,
            )
        except TypeError:
            try:
                return repository.load_monitor_frame(
                    config,
                    start_date=range_start,
                    end_date=range_end,
                    feature_columns=config.contract.feature_columns,
                )
            except TypeError:
                return repository.load_monitor_frame(config)


def _build_range_daily_profiles(
    repository: ControlPlaneRepository,
    config: MonitorConfig,
    *,
    range_start: str,
    range_end: str,
    computed_at: str,
    include_drift_quality: bool,
    include_performance: bool,
    existing_bin_specs: dict[str, tuple[float, ...]] | None = None,
) -> tuple[
    list[dict[str, object]],
    list[dict[str, object]],
    list[dict[str, object]],
    list[dict[str, object]],
    list[dict[str, object]],
    list[dict[str, object]],
    dict[str, tuple[float, ...]],
]:
    if hasattr(repository, "build_daily_profiles"):
        spark_profiles = repository.build_daily_profiles(
            config,
            start_date=range_start,
            end_date=range_end,
            computed_at=computed_at,
            include_drift_quality=include_drift_quality,
            include_performance=include_performance,
            existing_bin_specs=existing_bin_specs,
        )
        if isinstance(spark_profiles, SparkDailyProfiles):
            return (
                list(spark_profiles.daily_quality_profile_rows),
                list(spark_profiles.daily_class_quality_profile_rows),
                list(spark_profiles.daily_feature_profile_rows),
                list(spark_profiles.daily_class_feature_profile_rows),
                list(spark_profiles.daily_performance_profile_rows),
                list(spark_profiles.daily_label_metric_rows),
                dict(spark_profiles.performance_bin_specs),
            )
    range_frame = _load_window_frame(
        repository,
        config,
        range_start=range_start,
        range_end=range_end,
    )
    daily_quality_profile_rows = (
        build_daily_quality_profile_rows(
            config=config, inference_df=range_frame, computed_at=computed_at
        )
        if include_drift_quality
        else []
    )
    daily_class_quality_profile_rows = (
        build_daily_class_quality_profile_rows(
            config=config, inference_df=range_frame, computed_at=computed_at
        )
        if include_drift_quality
        else []
    )
    daily_feature_profile_rows = (
        build_daily_feature_profile_rows(
            config=config, inference_df=range_frame, computed_at=computed_at
        )
        if include_drift_quality
        else []
    )
    daily_class_feature_profile_rows = (
        build_daily_class_feature_profile_rows(
            config=config, inference_df=range_frame, computed_at=computed_at
        )
        if include_drift_quality
        else []
    )
    performance_bin_specs = (
        build_performance_bin_specs(
            config=config,
            inference_df=range_frame,
            existing_specs=existing_bin_specs,
        )
        if include_performance
        else {}
    )
    daily_performance_profile_rows = (
        build_daily_performance_profile_rows(
            config=config,
            inference_df=range_frame,
            computed_at=computed_at,
            bin_specs=performance_bin_specs,
        )
        if include_performance
        else []
    )
    daily_label_metric_rows = (
        build_daily_label_metric_rows(
            config=config, inference_df=range_frame, computed_at=computed_at
        )
        if include_performance
        else []
    )
    return (
        daily_quality_profile_rows,
        daily_class_quality_profile_rows,
        daily_feature_profile_rows,
        daily_class_feature_profile_rows,
        daily_performance_profile_rows,
        daily_label_metric_rows,
        performance_bin_specs,
    )


def _execute_target(
    repository: ControlPlaneRepository,
    target: RefreshTarget,
    *,
    requested_mode: str,
) -> MonitorRefreshResult:
    config = target.config
    scheduled_at_text = target.scheduled_at.isoformat()
    started_at = _utc_now()
    run_kind = "backfill" if target.scope == "bootstrap" else "incremental"

    lease_run_id = str(uuid4())
    owner_revision: int | None = None
    in_process_lock_handle: tuple[tuple[int, str], threading.Lock] | None = None
    if hasattr(repository, "acquire_refresh_lease"):
        lease_seconds = max(int(settings.refresh_stale_run_minutes) * 60, 60)
        owner_revision = repository.acquire_refresh_lease(
            model_key=config.model_key,
            run_id=lease_run_id,
            lease_seconds=lease_seconds,
            now=started_at.isoformat(),
        )
        if owner_revision is None:
            logger.info(
                "Skipping refresh for %s (%s): monitor lease is already held by another worker.",
                config.model_key,
                target.scope,
            )
            return MonitorRefreshResult(
                model_key=config.model_key,
                scope=target.scope,
                status="skipped",
                counts=RefreshCounts(
                    models=0, drift_rows=0, quality_rows=0, performance_rows=0, incident_rows=0
                ),
            )
    else:
        in_process_lock_handle = _try_acquire_in_process_model_lock(repository, config.model_key)
        if in_process_lock_handle is None:
            logger.info(
                "Skipping refresh for %s (%s): monitor is already running in another worker.",
                config.model_key,
                target.scope,
            )
            return MonitorRefreshResult(
                model_key=config.model_key,
                scope=target.scope,
                status="skipped",
                counts=RefreshCounts(
                    models=0, drift_rows=0, quality_rows=0, performance_rows=0, incident_rows=0
                ),
            )

    owner_guard_run_id = lease_run_id if owner_revision is not None else None
    run_id: str | None = None
    published = False
    try:
        preloaded_window_timestamps: dict[WindowKey, WindowTimestampEntry] | None = None
        stored_state = (
            repository.get_monitor_runtime_state(config.model_key)
            if hasattr(repository, "get_monitor_runtime_state")
            else None
        )
        is_uninitialized_lease_row = (
            stored_state is not None
            and _normalized_bootstrap_status(stored_state) == "pending"
            and _safe_state_value(stored_state, "last_run_status", None) in (None, "")
            and _safe_state_value(stored_state, "last_run_started_at", None) in (None, "")
            and _safe_state_value(stored_state, "last_run_completed_at", None) in (None, "")
            and _safe_state_value(stored_state, "last_drift_refresh_at", None) in (None, "")
            and _safe_state_value(stored_state, "last_performance_refresh_at", None) in (None, "")
            and _safe_state_value(stored_state, "next_drift_due_at", None) in (None, "")
            and _safe_state_value(stored_state, "next_performance_due_at", None) in (None, "")
            and _safe_state_value(stored_state, "backoff_until", None) in (None, "")
            and int(_safe_state_value(stored_state, "consecutive_failures", 0) or 0) == 0
        )
        if stored_state is not None and not is_uninitialized_lease_row:
            state = stored_state
        else:
            preloaded_window_timestamps = _get_existing_window_timestamps(
                repository, config.model_key, ignore_errors=True
            )
            state = _inferred_runtime_state(
                repository, config, existing_window_keys=set(preloaded_window_timestamps)
            )
        running_state = _schedule_state_running(state, started_at=started_at)

        target_started_monotonic = _monotonic()
        stage_timings_ms: dict[str, int | None] = {
            "source_metadata_ms": None,
            "daily_profiles_ms": None,
            "derivation_ms": None,
            "persistence_ms": None,
        }
        active_stage: str | None = "source_metadata_ms"
        active_stage_started: float | None = target_started_monotonic

        def _end_stage(now_monotonic: float | None = None) -> float:
            nonlocal active_stage, active_stage_started
            now_value = _monotonic() if now_monotonic is None else now_monotonic
            if active_stage is not None and active_stage_started is not None:
                elapsed = _elapsed_ms(active_stage_started, now_value)
                previous = stage_timings_ms[active_stage]
                stage_timings_ms[active_stage] = elapsed if previous is None else previous + elapsed
            active_stage = None
            active_stage_started = None
            return now_value

        def _begin_stage(stage_name: str) -> None:
            nonlocal active_stage, active_stage_started
            now_value = _end_stage()
            active_stage = stage_name
            active_stage_started = now_value

        def _timing_kwargs() -> dict[str, int | None]:
            now_value = _end_stage()
            return {
                "source_metadata_ms": stage_timings_ms["source_metadata_ms"],
                "daily_profiles_ms": stage_timings_ms["daily_profiles_ms"],
                "derivation_ms": stage_timings_ms["derivation_ms"],
                "persistence_ms": stage_timings_ms["persistence_ms"],
                "total_duration_ms": _elapsed_ms(target_started_monotonic, now_value),
            }

        def _finish_skipped(message: str) -> MonitorRefreshResult:
            assert run_id is not None
            if _complete_refresh_run(
                repository,
                run_id,
                status="skipped",
                error_message=message,
                **_timing_kwargs(),
            ):
                _upsert_runtime_state(
                    repository,
                    _schedule_state_after_skip(
                        config,
                        running_state,
                        scope=target.scope,
                        completed_at=_utc_now(),
                        message=message,
                    ),
                    expected_owner_run_id=owner_guard_run_id,
                    expected_owner_revision=owner_revision,
                )
            return MonitorRefreshResult(
                model_key=config.model_key,
                scope=target.scope,
                status="skipped",
                counts=RefreshCounts(
                    models=0, drift_rows=0, quality_rows=0, performance_rows=0, incident_rows=0
                ),
                run_id=run_id,
            )

        try:
            start_kwargs: dict[str, object] = {
                "model_key": config.model_key,
                "requested_mode": requested_mode,
                "run_kind": run_kind,
                "scope": target.scope,
                "scheduled_at": scheduled_at_text,
            }
            if owner_revision is not None:
                start_kwargs["run_id"] = lease_run_id
            run_id = _start_refresh_run(repository, **start_kwargs)
            _upsert_runtime_state(
                repository,
                running_state,
                expected_owner_run_id=owner_guard_run_id,
                expected_owner_revision=owner_revision,
            )

            now = _utc_now()
            data_min_date, data_max_date = _get_source_date_range(repository, config)
            if not data_max_date:
                _update_refresh_run_metadata(
                    repository,
                    run_id,
                    data_min_date=data_min_date,
                    data_max_date=data_max_date,
                )
                return _finish_skipped("No source rows available for this monitor.")

            latest_date = pd.Timestamp(data_max_date)
            earliest_date = pd.Timestamp(data_min_date) if data_min_date else None
            existing_window_timestamps: dict[WindowKey, WindowTimestampEntry] | None = None
            existing_window_observations: dict[WindowKey, str | None] | None = None
            existing_window_keys: set[WindowKey] | None = None
            effective_existing_window_keys: set[WindowKey] | None = None

            def _skip_no_due_windows() -> MonitorRefreshResult:
                assert run_id is not None
                _update_refresh_run_metadata(
                    repository,
                    run_id,
                    data_min_date=data_min_date,
                    data_max_date=data_max_date,
                )
                return _finish_skipped("No new comparison windows are due for this monitor.")

            if target.scope == "bootstrap":
                range_start, range_end = _bootstrap_range(config, latest_date)
                if range_start is None or range_end is None:
                    return _skip_no_due_windows()
            elif target.scope == "drift_quality":
                existing_window_timestamps = (
                    preloaded_window_timestamps
                    if preloaded_window_timestamps is not None
                    else _get_existing_window_timestamps(repository, config.model_key)
                )
                existing_window_observations = {
                    key: observed_at for key, (observed_at, _) in existing_window_timestamps.items()
                }
                existing_window_keys = set(existing_window_timestamps)
                effective_existing_window_keys = _settled_existing_window_keys(
                    existing_window_keys,
                    now=now,
                    existing_window_timestamps=existing_window_timestamps,
                )
                effective_min_date = data_min_date or (
                    config.baseline.baseline_start if config.baseline.is_fixed else None
                )
                if effective_min_date:
                    due_candidates = generate_window_metadata(
                        min_date=effective_min_date,
                        max_date=data_max_date,
                        baseline=config.baseline,
                        model_key=config.model_key,
                        existing_window_keys=effective_existing_window_keys,
                    )
                    if not due_candidates:
                        return _skip_no_due_windows()
                has_persisted_baseline = _has_persisted_fixed_baseline_profiles(
                    repository,
                    config,
                    existing_window_keys,
                    now=now,
                    existing_window_observations=existing_window_observations,
                )
                range_start, range_end = _drift_range(
                    config,
                    state,
                    latest_date,
                    existing_window_keys=existing_window_keys,
                    existing_window_observations=existing_window_observations,
                    existing_window_timestamps=existing_window_timestamps,
                    data_min_date=earliest_date,
                    now=now,
                    has_persisted_baseline_profiles=has_persisted_baseline,
                )
                if range_start is None or range_end is None:
                    return _skip_no_due_windows()
            else:
                range_start, range_end = _performance_range(config, latest_date)
                if config.baseline.is_fixed and (range_start is None or range_end is None):
                    return _skip_no_due_windows()

            include_drift_quality = target.scope != "performance_repair"
            include_performance = target.scope != "drift_quality"
            captured_label_watermark: str | None = None
            if include_performance and config.has_labels:
                # Capture the label watermark before loading source rows so labels
                # arriving mid-run are still detected by the next performance repair.
                captured_label_watermark = _get_label_watermark(
                    repository,
                    config,
                    start_date=range_start,
                    end_date=range_end,
                )

            profile = _get_source_profile(
                repository, config, start_date=range_start, end_date=range_end
            )
            bounded_min_date = str(profile.get("min_date") or "") or None
            bounded_max_date = str(profile.get("max_date") or "") or None
            _update_refresh_run_metadata(
                repository,
                run_id,
                data_min_date=data_min_date,
                data_max_date=data_max_date,
                range_start=range_start,
                range_end=range_end,
                rows_scanned=int(profile.get("total_rows", 0) or 0),
                label_rows_scanned=int(profile.get("label_row_count", 0) or 0),
            )

            if target.scope == "performance_repair":
                latest_watermark = captured_label_watermark
                has_daily_label_rows = _has_daily_label_metric_rows(repository, config.model_key)
                needs_daily_label_backfill = _needs_daily_label_metric_backfill(
                    repository, config.model_key
                )
                if (
                    latest_watermark
                    and latest_watermark == state.last_label_watermark
                    and state.last_performance_refresh_at
                    and has_daily_label_rows
                    and not needs_daily_label_backfill
                ):
                    return _finish_skipped(
                        "Label watermark has not advanced since the previous performance refresh."
                    )

            if not bounded_max_date or int(profile.get("total_rows", 0) or 0) <= 0:
                return _finish_skipped("No rows found inside the refresh range.")

            metadata_list = generate_window_metadata(
                min_date=bounded_min_date,
                max_date=bounded_max_date,
                baseline=config.baseline,
                model_key=config.model_key,
                existing_window_keys=(
                    effective_existing_window_keys if target.scope == "drift_quality" else None
                ),
            )
            if target.scope == "drift_quality":
                recent_end_floor = (
                    (
                        _normalize_date(latest_date)
                        - timedelta(days=max(config.baseline.max_comparison_days - 1, 0))
                    )
                    .date()
                    .isoformat()
                )
                metadata_list = [
                    metadata
                    for metadata in metadata_list
                    if str(metadata["window_end"]) >= recent_end_floor
                ]
            if target.scope == "performance_repair":
                repair_days = _performance_repair_days(config.performance_cadence_preset)
                if repair_days is not None:
                    cutoff_date = (
                        (_normalize_date(latest_date) - timedelta(days=max(repair_days - 1, 0)))
                        .date()
                        .isoformat()
                    )
                    metadata_list = [
                        metadata
                        for metadata in metadata_list
                        if str(metadata["window_end"]) >= cutoff_date
                    ]
            if not metadata_list:
                return _finish_skipped("No new comparison windows are due for this monitor.")

            computed_at_text = _utc_now().isoformat(timespec="seconds")
            quality_rows = (
                build_quality_rows_from_profile(
                    config=config, profile=profile, computed_at=computed_at_text
                )
                if include_drift_quality
                else []
            )
            existing_bin_specs = (
                repository.get_performance_bin_specs(config.model_key)
                if (include_drift_quality or include_performance)
                and hasattr(repository, "get_performance_bin_specs")
                and target.scope != "bootstrap"
                else {}
            )
            _begin_stage("daily_profiles_ms")
            # Capture observation time immediately before reading source data so
            # settlement reflects when source data was actually observed.
            source_observed_at_text = _utc_now().isoformat()
            (
                daily_quality_profile_rows,
                daily_class_quality_profile_rows,
                daily_feature_profile_rows,
                daily_class_feature_profile_rows,
                daily_performance_profile_rows,
                daily_label_metric_rows,
                performance_bin_specs,
            ) = _build_range_daily_profiles(
                repository,
                config,
                range_start=range_start or bounded_min_date or data_min_date or bounded_max_date,
                range_end=range_end or bounded_max_date,
                computed_at=computed_at_text,
                include_drift_quality=include_drift_quality,
                include_performance=include_performance,
                existing_bin_specs=existing_bin_specs,
            )
            _begin_stage("derivation_ms")
            derivation_start = min(
                [str(metadata["baseline_start"]) for metadata in metadata_list],
                default=range_start or bounded_min_date or data_min_date or bounded_max_date or "",
            )
            derivation_end = max(
                [str(metadata["window_end"]) for metadata in metadata_list],
                default=range_end or bounded_max_date or data_max_date or derivation_start,
            )
            if target.scope == "drift_quality":
                settled_existing_keys = effective_existing_window_keys or set()
                max_settled_existing_end = max(
                    (str(key[3]) for key in settled_existing_keys),
                    default="",
                )
                incident_metadata_list = (
                    [
                        metadata
                        for metadata in metadata_list
                        if str(metadata["window_end"]) > max_settled_existing_end
                    ]
                    if max_settled_existing_end
                    else list(metadata_list)
                )
                incident_window_id_tuple = tuple(
                    str(metadata["window_id"])
                    for metadata in incident_metadata_list
                    if str(metadata.get("window_id") or "")
                )
                incident_window_ids: frozenset[str] | None = frozenset(incident_window_id_tuple)
                is_interior_gap_heal = not incident_metadata_list
                replace_current_incidents: bool | None = bool(incident_metadata_list)
                incident_history_replace_window_ids: tuple[str, ...] | None = (
                    incident_window_id_tuple
                )
                earliest_incident_end = min(
                    (str(metadata["window_end"]) for metadata in incident_metadata_list),
                    default="",
                )
                is_rescoring_existing = bool(
                    existing_window_keys
                    and earliest_incident_end
                    and any(str(key[3]) >= earliest_incident_end for key in existing_window_keys)
                )
                prior_open_incidents = _resolve_prior_open_incidents(
                    repository,
                    config.model_key,
                    earliest_due_end=earliest_incident_end,
                    is_interior_gap_heal=is_interior_gap_heal,
                    is_rescoring_existing=is_rescoring_existing,
                )
            elif target.scope == "performance_repair":
                incident_metadata_list = []
                incident_window_ids = frozenset()
                is_interior_gap_heal = False
                replace_current_incidents = False
                incident_history_replace_window_ids = ()
                prior_open_incidents = {}
            else:
                incident_metadata_list = list(metadata_list)
                incident_window_ids = None
                is_interior_gap_heal = False
                replace_current_incidents = True
                incident_history_replace_window_ids = tuple(
                    str(metadata["window_id"])
                    for metadata in metadata_list
                    if str(metadata.get("window_id") or "")
                )
                prior_open_incidents = {}
            if hasattr(repository, "derive_refresh_result_from_daily_profile_rows"):
                derive_method = repository.derive_refresh_result_from_daily_profile_rows
                derive_kwargs: dict[str, object] = {
                    "config": config,
                    "metadata_list": metadata_list,
                    "current_daily_quality_profile_rows": daily_quality_profile_rows,
                    "current_daily_class_quality_profile_rows": daily_class_quality_profile_rows,
                    "current_daily_feature_profile_rows": daily_feature_profile_rows,
                    "current_daily_class_feature_profile_rows": daily_class_feature_profile_rows,
                    "current_daily_performance_profile_rows": daily_performance_profile_rows,
                    "current_daily_label_metric_rows": daily_label_metric_rows,
                    "derivation_start": derivation_start,
                    "derivation_end": derivation_end,
                    "computed_at": computed_at_text,
                    "prior_open_incidents": prior_open_incidents,
                    "include_drift_quality": include_drift_quality,
                    "include_performance": include_performance,
                }
                derive_sig = inspect.signature(derive_method)
                accepts_var_kwargs = any(
                    param.kind == inspect.Parameter.VAR_KEYWORD
                    for param in derive_sig.parameters.values()
                )
                if accepts_var_kwargs or "scope" in derive_sig.parameters:
                    derive_kwargs["scope"] = target.scope
                if accepts_var_kwargs or "source_observed_at" in derive_sig.parameters:
                    derive_kwargs["source_observed_at"] = source_observed_at_text
                if accepts_var_kwargs or "incident_window_ids" in derive_sig.parameters:
                    derive_kwargs["incident_window_ids"] = incident_window_ids
                derived_result = derive_method(**derive_kwargs)
            else:
                merged_daily_quality_rows = list(daily_quality_profile_rows)
                merged_daily_feature_rows = list(daily_feature_profile_rows)
                merged_daily_performance_rows = list(daily_performance_profile_rows)
                if target.scope != "bootstrap" and derivation_start and derivation_end:
                    if (
                        config.baseline.is_fixed
                        and config.baseline.baseline_start
                        and config.baseline.baseline_end
                        and metadata_list
                    ):
                        current_start_bound = min(
                            str(metadata["window_start"]) for metadata in metadata_list
                        )
                        if current_start_bound > config.baseline.baseline_end:
                            base_quality, base_feature, base_performance = (
                                _load_persisted_daily_rows(
                                    repository,
                                    config,
                                    start_date=config.baseline.baseline_start,
                                    end_date=config.baseline.baseline_end,
                                )
                            )
                            cur_quality, cur_feature, cur_performance = _load_persisted_daily_rows(
                                repository,
                                config,
                                start_date=current_start_bound,
                                end_date=derivation_end,
                            )
                            persisted_quality_rows = _merge_daily_rows(
                                base_quality, cur_quality, key_fields=("profile_date",)
                            )
                            persisted_feature_rows = _merge_daily_rows(
                                base_feature,
                                cur_feature,
                                key_fields=("profile_date", "feature_name"),
                            )
                            persisted_performance_rows = _merge_daily_rows(
                                base_performance,
                                cur_performance,
                                key_fields=(
                                    "profile_date",
                                    "feature_name",
                                    "bin_label",
                                    "metric_name",
                                ),
                            )
                        else:
                            (
                                persisted_quality_rows,
                                persisted_feature_rows,
                                persisted_performance_rows,
                            ) = _load_persisted_daily_rows(
                                repository,
                                config,
                                start_date=derivation_start,
                                end_date=derivation_end,
                            )
                    else:
                        (
                            persisted_quality_rows,
                            persisted_feature_rows,
                            persisted_performance_rows,
                        ) = _load_persisted_daily_rows(
                            repository,
                            config,
                            start_date=derivation_start,
                            end_date=derivation_end,
                        )
                    merged_daily_quality_rows = _merge_daily_rows(
                        persisted_quality_rows,
                        daily_quality_profile_rows,
                        key_fields=("profile_date",),
                    )
                    merged_daily_feature_rows = _merge_daily_rows(
                        persisted_feature_rows,
                        daily_feature_profile_rows,
                        key_fields=("profile_date", "feature_name"),
                    )
                    merged_daily_performance_rows = _merge_daily_rows(
                        persisted_performance_rows,
                        daily_performance_profile_rows,
                        key_fields=("profile_date", "feature_name", "bin_label", "metric_name"),
                    )
                derived_result = derive_refresh_result_from_daily_profiles(
                    config=config,
                    metadata_list=metadata_list,
                    daily_quality_profile_rows=merged_daily_quality_rows,
                    daily_feature_profile_rows=merged_daily_feature_rows,
                    daily_performance_profile_rows=merged_daily_performance_rows,
                    daily_class_quality_profile_rows=daily_class_quality_profile_rows,
                    daily_class_feature_profile_rows=daily_class_feature_profile_rows,
                    daily_label_metric_rows=daily_label_metric_rows,
                    computed_at=computed_at_text,
                    source_observed_at=source_observed_at_text,
                    prior_open_incidents=prior_open_incidents,
                    include_drift_quality=include_drift_quality,
                    include_performance=include_performance,
                    incident_window_ids=incident_window_ids,
                )

            existing_timestamps_map = existing_window_timestamps or {}
            observed_window_rows: list[dict[str, object]] = []
            for row in derived_result.window_rows:
                window_key = (
                    str(row.get("baseline_start") or ""),
                    str(row.get("baseline_end") or ""),
                    str(row.get("window_start") or ""),
                    str(row.get("window_end") or ""),
                )
                _, existing_created_at = existing_timestamps_map.get(window_key, (None, None))
                if existing_created_at:
                    preserved_created_at = (
                        _earliest_timestamp_text(existing_created_at, source_observed_at_text)
                        or existing_created_at
                    )
                else:
                    preserved_created_at = source_observed_at_text
                observed_at = row.get("source_observed_at") or source_observed_at_text
                observed_window_rows.append(
                    {
                        **row,
                        "created_at": preserved_created_at,
                        "source_observed_at": observed_at,
                    }
                )
            if is_interior_gap_heal or not include_drift_quality:
                final_incident_rows = []
                final_incident_history_rows = []
            elif incident_window_ids is not None:
                final_incident_rows = derived_result.incident_rows
                final_incident_history_rows = [
                    row
                    for row in derived_result.incident_history_rows
                    if str(row.get("window_id") or "") in incident_window_ids
                ]
            else:
                final_incident_rows = derived_result.incident_rows
                final_incident_history_rows = derived_result.incident_history_rows

            result = replace(
                derived_result,
                quality_rows=quality_rows,
                window_rows=observed_window_rows,
                incident_rows=final_incident_rows,
                incident_history_rows=final_incident_history_rows,
                daily_quality_profile_rows=(
                    daily_quality_profile_rows or derived_result.daily_quality_profile_rows
                ),
                daily_class_quality_profile_rows=(
                    daily_class_quality_profile_rows
                    or derived_result.daily_class_quality_profile_rows
                ),
                daily_feature_profile_rows=(
                    daily_feature_profile_rows or derived_result.daily_feature_profile_rows
                ),
                daily_class_feature_profile_rows=(
                    daily_class_feature_profile_rows
                    or derived_result.daily_class_feature_profile_rows
                ),
                daily_performance_profile_rows=(
                    daily_performance_profile_rows or derived_result.daily_performance_profile_rows
                ),
                daily_label_metric_rows=(
                    daily_label_metric_rows or derived_result.daily_label_metric_rows
                ),
                performance_bin_specs=performance_bin_specs or derived_result.performance_bin_specs,
                replace_current_incidents=replace_current_incidents,
                incident_history_replace_window_ids=incident_history_replace_window_ids,
            )

            if not any(
                (
                    result.drift_rows,
                    result.quality_rows,
                    result.performance_rows,
                    result.incident_rows,
                    result.incident_history_rows,
                    result.window_rows,
                    result.daily_label_metric_rows,
                    result.daily_performance_profile_rows,
                    result.daily_class_quality_profile_rows,
                    result.daily_class_feature_profile_rows,
                )
            ):
                return _finish_skipped("No comparable windows available.")

            _begin_stage("persistence_ms")
            if not _verify_refresh_lease(
                repository,
                model_key=config.model_key,
                run_id=lease_run_id,
                owner_revision=owner_revision,
            ):
                raise _LeaseLostError(
                    f"Refresh lease ownership lost before persisting results for "
                    f"{config.model_key} (run_id={run_id}, revision={owner_revision})."
                )
            generation_id = run_id
            if target.scope == "bootstrap":
                repository.replace_all_refresh_results(
                    config.model_key, result, source_run_id=generation_id
                )
            else:
                repository.append_refresh_result(
                    config.model_key, result, source_run_id=generation_id
                )

            if not _verify_refresh_lease(
                repository,
                model_key=config.model_key,
                run_id=lease_run_id,
                owner_revision=owner_revision,
            ):
                raise _LeaseLostError(
                    f"Refresh lease ownership lost before publishing results for "
                    f"{config.model_key} (run_id={run_id}, revision={owner_revision})."
                )

            confirmed = _complete_refresh_run(
                repository,
                run_id,
                status="completed",
                window_count=len(result.window_rows),
                drift_row_count=len(result.drift_rows),
                quality_row_count=len(result.quality_rows),
                performance_row_count=len(result.performance_rows),
                incident_row_count=len(result.incident_rows),
                generation_id=generation_id,
                publish=True,
                **_timing_kwargs(),
            )
            if not confirmed:
                raise _PublicationNotConfirmedError(
                    f"Refresh publication was not confirmed for {config.model_key} "
                    f"(run_id={run_id}); run ownership may have been lost or run was already "
                    "terminated."
                )
            published = True
        except Exception as error:
            if published:
                raise
            completed_at = _utc_now()
            error_text = str(error)
            lease_lost = isinstance(error, _LeaseLostError)
            publication_unconfirmed = isinstance(error, _PublicationNotConfirmedError)
            marked_failed = False
            if run_id and not publication_unconfirmed:
                try:
                    marked_failed = _complete_refresh_run(
                        repository,
                        run_id,
                        status="failed",
                        error_message=error_text,
                        **_timing_kwargs(),
                    )
                except Exception as bookkeeping_error:
                    logger.warning(
                        "Failed to record failed refresh run %s for %s: %s",
                        run_id,
                        config.model_key,
                        bookkeeping_error,
                    )
            should_record_failure = (
                not lease_lost and not publication_unconfirmed and (run_id is None or marked_failed)
            )
            if should_record_failure:
                try:
                    failure_state = _schedule_state_after_failure(
                        running_state,
                        completed_at=completed_at,
                        error_message=error_text,
                    )
                    _upsert_runtime_state(
                        repository,
                        failure_state,
                        expected_owner_run_id=owner_guard_run_id,
                        expected_owner_revision=owner_revision,
                    )
                except Exception as bookkeeping_error:
                    logger.warning(
                        "Failed to update monitor runtime state after failure of %s for %s: %s",
                        run_id,
                        config.model_key,
                        bookkeeping_error,
                    )
            return MonitorRefreshResult(
                model_key=config.model_key,
                scope=target.scope,
                status="failed",
                counts=RefreshCounts(
                    models=0,
                    drift_rows=0,
                    quality_rows=0,
                    performance_rows=0,
                    incident_rows=0,
                    failed_models=1,
                ),
                error=error_text,
                run_id=run_id,
            )

        post_publish_errors: list[str] = []
        prune_generations = getattr(repository, "prune_published_generations", None)
        if callable(prune_generations):
            try:
                prune_generations(config.model_key, keep=2)
            except Exception as error:
                logger.warning(
                    "Failed to prune older published generations for %s after publish of %s: %s",
                    config.model_key,
                    run_id,
                    error,
                )
                post_publish_errors.append(f"prune_published_generations: {error}")

        completed_at = _utc_now()
        try:
            _upsert_runtime_state(
                repository,
                _schedule_state_after_success(
                    config,
                    running_state,
                    scope=target.scope,
                    completed_at=completed_at,
                    label_watermark=(
                        captured_label_watermark
                        if include_performance and config.has_labels
                        else None
                    ),
                ),
                expected_owner_run_id=owner_guard_run_id,
                expected_owner_revision=owner_revision,
            )
        except Exception as error:
            logger.warning(
                "Failed to update monitor runtime state for %s after publish of %s: %s",
                config.model_key,
                run_id,
                error,
            )
            post_publish_errors.append(f"upsert_monitor_runtime_state: {error}")

        return MonitorRefreshResult(
            model_key=config.model_key,
            scope=target.scope,
            status="completed",
            counts=RefreshCounts(
                models=1,
                drift_rows=len(result.drift_rows),
                quality_rows=len(result.quality_rows),
                performance_rows=len(result.performance_rows),
                incident_rows=len(result.incident_rows),
            ),
            run_id=run_id,
            post_publish_errors=tuple(post_publish_errors),
        )
    finally:
        if owner_revision is not None:
            _release_refresh_lease_safely(
                repository,
                model_key=config.model_key,
                run_id=lease_run_id,
                owner_revision=owner_revision,
            )
        if in_process_lock_handle is not None:
            _release_in_process_model_lock(*in_process_lock_handle)


def _close_worker_repository(
    parent_repository: ControlPlaneRepository,
    worker_repository: ControlPlaneRepository,
) -> None:
    if worker_repository is parent_repository:
        return
    parent_warehouse = getattr(parent_repository, "_warehouse", None)
    worker_warehouse = getattr(worker_repository, "_warehouse", None)
    if worker_warehouse is None or worker_warehouse is parent_warehouse:
        return
    close_fn = getattr(worker_warehouse, "close", None)
    if callable(close_fn):
        try:
            close_fn()
        except Exception as error:
            logger.warning("Failed to close worker warehouse connection: %s", error)


def _execute_worker_target(
    parent_repository: ControlPlaneRepository,
    worker_repository: ControlPlaneRepository,
    target: RefreshTarget,
    *,
    requested_mode: str,
) -> MonitorRefreshResult:
    try:
        return _execute_target(worker_repository, target, requested_mode=requested_mode)
    finally:
        _close_worker_repository(parent_repository, worker_repository)


def _sync_batch_read_model(
    repository: ControlPlaneRepository,
    *,
    already_synced_on_publish: bool = False,
) -> tuple[str, ...]:
    if already_synced_on_publish:
        return ()
    sync_read_model = getattr(repository, "_sync_read_model", None)
    if not callable(sync_read_model):
        return ()
    try:
        sync_read_model()
    except Exception as error:
        logger.warning("Failed to sync read model after refresh cycle: %s", error)
        return (f"read_model_sync: {error}",)
    return ()


def run_refresh_cycle(
    repository: ControlPlaneRepository,
    model_key: str = "",
    mode: str = "auto",
    scope: RefreshScope = "scheduler",
) -> RefreshBatchResult:
    _reconcile_stale_running_runs(repository, _utc_now())
    configs = repository.list_monitor_configs(status="active")
    selection = _select_targets(repository, configs, model_key=model_key, scope=scope)
    targets = list(selection.targets)
    cleaned_model_key = (model_key or "").strip()
    if scope == "bootstrap" or cleaned_model_key or not targets:
        _emit_selection_debug_lines(selection.debug_lines)

    max_workers = max(1, settings.max_parallel_refresh_workers)
    recommended_worker_cap = getattr(repository, "recommended_max_parallel_refresh_workers", None)
    if callable(recommended_worker_cap):
        try:
            max_workers = min(max_workers, max(1, int(recommended_worker_cap())))
        except Exception:
            max_workers = 1
    results: list[MonitorRefreshResult] = []
    if len(targets) <= 1 or max_workers <= 1 or not hasattr(repository, "fork_for_worker"):
        for target in targets:
            try:
                results.append(_execute_target(repository, target, requested_mode=mode))
            except Exception as error:
                results.append(_unexpected_failure_result(target, error))
        already_synced_on_publish = (
            isinstance(repository, ControlPlaneRepository)
            and type(repository).complete_refresh_run is ControlPlaneRepository.complete_refresh_run
        )
        batch_post_publish_errors = (
            _sync_batch_read_model(
                repository,
                already_synced_on_publish=already_synced_on_publish,
            )
            if any(result.counts.models > 0 for result in results)
            else ()
        )
        return RefreshBatchResult(
            requested_scope=scope,
            requested_mode=mode,
            results=tuple(results),
            requested_model_key=cleaned_model_key,
            missing_requested_model_key=selection.missing_requested_model_key,
            post_publish_errors=batch_post_publish_errors,
        )

    worker_count = min(max_workers, len(targets))
    with ThreadPoolExecutor(
        max_workers=worker_count, thread_name_prefix="model-landscape-refresh"
    ) as executor:
        future_map = {}
        for target in targets:
            worker_repository = repository.fork_for_worker()
            try:
                future = executor.submit(
                    _execute_worker_target,
                    repository,
                    worker_repository,
                    target,
                    requested_mode=mode,
                )
            except Exception:
                _close_worker_repository(repository, worker_repository)
                raise
            future_map[future] = target
        for future in as_completed(future_map):
            try:
                results.append(future.result())
            except Exception as error:
                results.append(_unexpected_failure_result(future_map[future], error))
    batch_post_publish_errors = (
        _sync_batch_read_model(repository)
        if any(result.counts.models > 0 for result in results)
        else ()
    )
    return RefreshBatchResult(
        requested_scope=scope,
        requested_mode=mode,
        results=tuple(results),
        requested_model_key=cleaned_model_key,
        missing_requested_model_key=selection.missing_requested_model_key,
        post_publish_errors=batch_post_publish_errors,
    )
